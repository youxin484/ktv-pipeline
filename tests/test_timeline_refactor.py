from copy import deepcopy

import numpy as np
import pytest

import ja_ctc as ctc
import ktv_pipeline as ktv
from ktv_timing import VocalActivityProfile, minimum_cue_duration, reallocate_collapsed_runs, weighted_glyph_times


def cue(text, start, end, confidence=0.12):
    return {"text": text, "start": start, "end": end, "_ctc_timed": True,
            "_ctc_confidence": confidence, "chars": weighted_glyph_times(text, start, end)}


def profile(*voiced, duration=12):
    rate = 100
    samples = np.zeros(round(duration * rate), dtype=np.float32)
    for start, end in voiced:
        samples[round(start * rate):round(end * rate)] = 0.2
    return VocalActivityProfile(samples, rate)


def test_lrc_repair_absorbs_collapsed_left_neighbor_and_rejects_subminimum_candidate():
    rows = [cue("translation", 1, 1.12), cue("go backwards", 1.13, 1.8),
            cue("neat ending", 7, 8, 0.7)]
    old = deepcopy(rows)
    evidence = profile((1, 5))
    refs = {0: 1.0, 1: 3.0, 2: 7.0}
    good = [cue(rows[0]["text"], 1.00, 2.40), cue(rows[1]["text"], 3, 4)]
    bad = [cue(rows[0]["text"], 1.00, 1.24), good[1]]

    def run(candidate):
        def decode(block, lo, hi):
            assert block == [0, 1]
            assert lo <= 1 and hi <= 7
            return candidate
        ctc.repair_lrc_drift(rows, [0, 1, 2], 12, decode, lambda _: None, references=refs,
                             activity=evidence, language="en")

    run(bad)
    assert rows == old
    run(good)
    assert [(r["start"], r["end"]) for r in rows] == [(1, 2.4), (3, 4), (7, 8)]


def test_collapsed_run_uses_the_voiced_gap_and_stops_at_instrumental_break():
    rows = [cue("never forever", 2.02, 2.14), cue("another memory", 2.18, 2.40),
            cue("final line", 8.5, 10, 0.75)]
    reference = {0: 2, 1: 3.3}
    evidence = profile((1.9, 3.08), (3.28, 4.85), (7, 8))
    assert reallocate_collapsed_runs(rows, 12, evidence, reference, "en") == 2
    first, second, following = rows
    assert first["start"] == pytest.approx(1.9)
    assert second["start"] - first["end"] == pytest.approx(0.04)
    assert second["end"] == pytest.approx(4.85, abs=0.02)
    assert second["end"] < following["start"]
    for row in rows[:2]:
        assert row["end"] - row["start"] >= minimum_cue_duration(row, "en")
        assert all(row["start"] <= a <= b <= row["end"] for a, b in row["chars"])
    assert ktv.smooth_low_confidence_sweeps(rows, evidence, language="en") == 2


def test_medium_intra_word_tear_redecodes_at_the_first_dead_frame():
    text = "dawn"
    row = cue(text, 1, 3.5)
    row["chars"] = [(1, 1.12), (2.1, 2.2), (2.3, 2.4), (3.15, 3.5)]
    evidence = profile((0.9, 1.18), (2.1, 2.8), (3.1, 3.6))
    calls = []

    def decode(block, lo, hi):
        calls.append((block, lo, hi))
        return [cue(text, 0.9, hi)]

    rows = [row]
    ctc.repair_torn_cues(rows, [text], evidence, None, decode, lambda _: None, language="en")
    assert calls == [([text], 0.88, 1.18)]
    assert rows[0]["end"] == 1.18


@pytest.mark.parametrize(("length", "active"), [(2.5, 0.84), (3.0, 0.92), (3.5, 1.0)])
def test_real_sustained_notes_remain_unchanged(length, active):
    end = 1.2 + length
    row = cue("\u96be\u4e2d", 1, end, confidence=0.65)
    row["chars"] = [(1, 1.2), (1.2, end)]
    rows = [row]
    evidence = profile((0.9, 1.2 + length * active))
    assert evidence.active_fraction(1.2, end, ratio=0.12) == pytest.approx(active, abs=0.01)

    def forbid(*_):
        pytest.fail("a sustained note must not be decoded again")

    ctc.repair_torn_cues(rows, [row["text"]], evidence, None, forbid, lambda _: None, language="zh")
    assert rows == [row]
    assert ktv.audit_timeline(rows, 12, evidence, "zh") == []


def test_smoothing_cannot_trim_below_minimum_or_apply_twice():
    row = cue("another memory", 2.0, 2.55)
    rows = [row]
    evidence = profile((2.19, 2.46))
    assert ktv.smooth_low_confidence_sweeps(rows, evidence, language="en") == 1
    assert (row["start"], row["end"]) == (2.0, 2.55)
    assert ktv.smooth_low_confidence_sweeps(rows, evidence, language="en") == 0


def test_ctc_audit_reports_inv3_without_raising_and_still_rejects_overlap(monkeypatch):
    row = cue("another memory", 2.0, 2.15)
    issues = ktv.audit_timeline([row], 12, profile((1, 3)), "en")
    assert len(issues) == 1 and issues[0].startswith("INV-3")
    logs = []
    monkeypatch.setattr(ktv, "log", lambda message, *_: logs.append(message))
    ktv.report_timeline_health(issues)
    assert any("INV-3" in message for message in logs)
    with pytest.raises(ktv.KtvError, match="INV-2"):
        ktv.audit_timeline([row, cue("another cue", 2.1, 3.0)], 12)


def test_isolated_low_energy_bursts_do_not_extend_low_confidence_sweeps():
    row = cue("another memory", 1, 3.2)
    evidence = profile((1.0, 2.4), (2.67, 2.73), (2.91, 2.97))
    assert ktv.smooth_low_confidence_sweeps([row], evidence, language="en") == 1
    assert (row["start"], row["end"]) == pytest.approx((1, 2.4))


def test_a_dead_word_cannot_be_hidden_by_spikes_between_two_ass_waits():
    text = "say dawn"
    row = cue(text, 1, 3)
    row.update(chars=[(1, 1.04), (1.04, 1.1), (1.1, 1.3), None,
                      (1.35, 1.37), (1.8, 1.82), (2.44, 2.47), (2.98, 3)],
               _boundary_pauses={4, 5, 6})
    evidence = profile((0.95, 1.4), (2.9, 3.05))
    assert ctc.torn_cue_end(row, evidence, None) == pytest.approx((1.4, True))


@pytest.mark.parametrize("mode", ["alternating", "roll"])
def test_dual_track_holds_clear_only_the_next_same_track_preview(mode):
    rows = [cue("sing", 1, 2), cue("another", 2.01, 2.2), cue("here", 2.46, 3.0)]
    rows[0]["_sweep_smoothed"] = True
    acoustic = [deepcopy(r["chars"]) for r in rows]
    ass = ktv.build_ass(rows, mode=mode, font="SimHei", font_size=68, lead=0.3, title="test")
    ktv.validate_ass_invariants(rows, ass)
    assert rows[0]["display_end"] > rows[1]["start"]
    assert rows[2]["appear_start"] - rows[0]["display_end"] >= 0.02 - 1e-12
    assert [row["chars"] for row in rows] == acoustic


def test_dry_sustained_vowel_outlasts_a_premature_boundary_peak():
    rms = np.full(180, 0.2)
    rms[155:] = 0.2 * 10 ** (-14 / 20)
    assert ctc.preserve_dry_sustain((0.0, 1.5), 1.6, 3.5, rms, 0, 0.02, 0.25) == pytest.approx(3.1)
    assert ctc.preserve_dry_sustain((0.0, 1.5), 1.6, 2.5, rms, 0, 0.02, 0.25) == pytest.approx(2.5)
    assert ctc.preserve_dry_sustain((0.0, 0.7), 0.8, 3.5, rms, 0, 0.02, 0.25) == pytest.approx(0.8)


@pytest.mark.parametrize("overrun", [0.010, 0.020, 0.050])
def test_sweep_edges_project_frame_drift_without_moving_line_or_pauses(overrun):
    row = cue("甲乙，丙丁", 1.0, 2.0, confidence=0.9)
    row["chars"] = [(0.99, 1.25), (1.24, 1.45), None, (1.6, 1.8), (1.8, 2.0 + overrun)]
    with pytest.raises(ktv.KtvError, match="INV-1"):
        ktv.audit_timeline([row], 3)
    ktv.repair_sweep_edges([row], acoustic_repair=False)
    assert (row["start"], row["end"]) == (1.0, 2.0)
    assert row["chars"] == [(1.0, 1.25), (1.25, 1.45), None, (1.6, 1.8), (1.8, 2.0)]
    assert ktv.audit_timeline([row], 3) == []


def test_overlap_cut_does_not_backdate_last_glyph_into_previous_glyph():
    row = cue("甲乙丙", 1.0, 2.05)
    row["chars"] = [(1.0, 1.5), (1.5, 2.01), (2.01, 2.05)]
    following = cue("丁", 2.02, 3.0)
    ktv.enforce_no_overlap([row, following])
    assert row["end"] == 2.0
    assert row["chars"][-2:] == [(1.5, 2.0), (2.0, 2.0)]
    assert ktv.audit_timeline([row, following], 3) == []


def test_shift_projects_to_cue_and_media_bounds_once_and_keeps_invalid_data_detectable():
    row = cue("甲乙", 1.0, 2.0)
    row["chars"] = [(0.99, 1.25), (1.3, 2.05)]
    ktv.shift_ctc_timeline([row], 0.5, 2.4)
    assert row["chars"] == [(1.5, 1.75), (1.8, 2.4)]
    row["chars"][1] = (1.8, float("inf"))
    ktv.repair_sweep_edges([row], acoustic_repair=False)
    with pytest.raises(ktv.KtvError, match="INV-1"):
        ktv.audit_timeline([row], 3)
