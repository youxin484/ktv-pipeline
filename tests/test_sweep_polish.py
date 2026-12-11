import re
from copy import deepcopy

import numpy as np
import pytest

import ja_ctc as ctc
import ktv_pipeline as ktv


def cue(text, start, end):
    return {"text": text, "start": start, "end": end,
            "chars": ktv.weighted_char_times(text, start, end), "_ctc_timed": True}


def render(entries, mode):
    return ktv.build_ass(entries, mode=mode, font="SimHei", font_size=68, lead=0, title="test")


def test_mixed_sweep_weights_use_japanese_mora_and_english_syllables():
    text = "努力 未来 a beautiful star"
    weights = ktv.phonetic_unit_weights(text, "ja")
    assert sum(weights[0:2]) == pytest.approx(3)
    assert sum(weights[3:5]) == pytest.approx(3)
    assert weights[6] == pytest.approx(0.60)
    assert sum(weights[8:17]) == pytest.approx(2.65)
    assert len(set(weights[8:17])) == 1
    assert sum(weights[18:]) == pytest.approx(1.15)
    same_syllable_count = ktv.phonetic_unit_weights("strengths cat", "en")
    assert sum(same_syllable_count[:9]) == pytest.approx(sum(same_syllable_count[10:]))
    assert ktv.phonetic_unit_weights("未来a", "zh") == (1.35, 1.35, 0.60)
    assert ktv.phonetic_unit_weights("がっきゃー", "ja") == (1.0, 1.0, 0.75, 0.25, 0.85)


def test_low_confidence_cue_stays_inside_vocals_and_yields_to_next_onset(monkeypatch):
    rate = 16000
    waveform = np.zeros(9 * rate, dtype=np.float32)
    waveform[2 * rate:3 * rate] = 0.16
    waveform[4 * rate:6 * rate] = 0.16
    monkeypatch.setattr(ktv, "read_wav_mono", lambda _: (waveform, rate))
    first = {**cue("努力 a star", 1.50, 3.55), "_ctc_confidence": 0.05}
    second = {**cue("次の声", 3.01, 3.99), "_ctc_confidence": 0.8}
    saved = deepcopy(second)
    rows = [first, second]
    assert ktv.smooth_low_confidence_sweeps(rows, "vocals.wav", language="ja") == 1
    assert first["_sweep_before_smoothing"] == (1.50, 3.55)
    assert (first["start"], first["end"]) == pytest.approx((2.0, 3.0))
    assert first["end"] <= second["start"] and second == saved
    ass = render(rows, "alternating")
    ktv.validate_ass_invariants(rows, ass)
    assert first["display_end"] == 3.15 > second["start"]


def test_low_confidence_smoothing_does_not_fill_a_silent_audio_window(monkeypatch):
    monkeypatch.setattr(ktv, "read_wav_mono", lambda _: (np.zeros(48000, dtype=np.float32), 16000))
    entry = {**cue("努力 a star", 1.0, 2.0), "_ctc_confidence": 0.04}
    original = deepcopy(entry)
    assert ktv.smooth_low_confidence_sweeps([entry], "vocals.wav", language="ja") == 0
    assert entry == original


def test_late_confident_cue_recovers_a_vocal_attack_without_sliding_its_neighbor():
    rate = 16000
    waveform = np.zeros((1, 30 * rate), dtype=np.float32)
    waveform[:, 24 * rate + 1920:27 * rate] = 0.2
    entries = [{**cue("前の句", 20.0, 22.63), "_ctc_confidence": 0.4},
               {**cue("新しい声", 24.77, 27.60), "_ctc_confidence": 0.4},
               {**cue("次の句", 28.3, 29.4), "_ctc_confidence": 0.7}]
    previous, following = deepcopy(entries[0]), deepcopy(entries[2])
    calls = []

    def decode(block, lo, hi):
        calls.append((block, lo, hi))
        return [{**cue("新しい声", 24.14, 27.59), "_ctc_confidence": 0.46}]

    ctc.recover_late_cue_onsets(entries, ["before", "line", "next"], waveform, rate, decode,
                               lambda _: None, references={1: 24.16}, starts={})
    assert len(calls) == 1 and calls[0][0] == ["line"]
    assert calls[0][1:] == pytest.approx((24.05, 27.60), abs=0.03)
    assert entries[1]["start"] == 24.14 and entries[1]["_ctc_before_onset_repair"] == 24.77
    assert entries[0] == previous and entries[2] == following


@pytest.mark.parametrize("mode", ["alternating", "bilingual", "next", "roll"])
def test_the_last_glyph_and_ruby_hold_after_the_sweep(mode):
    row = cue("夢", 1, 2)
    row["ruby_tokens"] = [(0, "夢", "ゆめ", 1)]
    ass = render([row], mode)
    ktv.validate_ass_invariants([row], ass)
    sweep, = [line.split(",", 9) for line in ass.splitlines() if line.startswith("Dialogue: 2,")]
    ruby, = [line.split(",", 9) for line in ass.splitlines() if ",KTV_RUBY," in line]
    assert row["sing_end"] == 2 and row["display_end"] == 2.15
    assert sweep[2] == ruby[2] == "0:00:02.15"
    assert re.findall(r"\\kf?(\d+)", sweep[-1]) == ["100"]


def test_hold_is_capped_by_the_next_same_track_event_and_validated():
    entries = [cue("一", 1, 2), cue("二", 2.01, 2.07), cue("三", 2.10, 2.7)]
    ass = render(entries, "alternating")
    assert entries[0]["display_end"] == 2.08
    ktv.validate_ass_invariants(entries, ass)
    invalid = ass.replace("0:00:02.08,KTV_UP", "0:00:02.09,KTV_UP")
    with pytest.raises(ktv.KtvError, match="同轨间隔"):
        ktv.validate_ass_invariants(entries, invalid)
    invalid = ass.replace(r"{\kf100}一", r"{\kf108}一")
    with pytest.raises(ktv.KtvError, match="扫色时长"):
        ktv.validate_ass_invariants(entries, invalid)


def test_display_hold_is_applied_after_alignment_and_does_not_move_the_sweep(monkeypatch):
    row = cue("ラッキーデイ", 19.57, 22.62)
    row.update(_ctc_window=(12.0, 24.2), _lrc_repair_window=(19.5, 22.8))
    acoustic = deepcopy(row)
    held = render([row], "alternating")
    assert {key: row[key] for key in acoustic} == acoustic
    assert row["display_end"] == 22.77
    monkeypatch.setattr(ktv, "SWEEP_HOLD_CS", 0)
    bare = render([row], "alternating")
    assert {key: row[key] for key in acoustic} == acoustic
    assert row["display_end"] == 22.62
    assert held.replace("0:00:22.77,KTV_UP", "0:00:22.62,KTV_UP") == bare


@pytest.mark.parametrize("fault", ["glyph", "wait", "next cue"])
def test_lrc_guard_rolls_back_a_candidate_with_a_new_stall_or_overlap(fault):
    rows = [
        {**cue("prev", 16.0, 18.8), "lrc_start": 16.0},
        {**cue("キーデイ", 21.78, 24.0), "lrc_start": 19.44},
        {**cue("next", 24.77, 26.0), "lrc_start": 24.16},
    ]
    before = deepcopy(rows)

    def decode(block, start, end):
        assert block == [1] and end == 24.77
        if fault == "next cue":
            return [cue("キーデイ", 19.71, 24.85)]
        row = cue("キーデイ", 19.71, 23.0)
        row["chars"] = [(19.71, 19.83), (22.29, 22.5), (22.5, 22.8), (22.8, 23.0)]
        if fault == "wait":
            row["_boundary_pauses"] = {0}
        kind = "wait" if fault == "wait" else "glyph"
        assert ctc.sweep_stalls(row)[kind]
        return [row]

    ctc.repair_lrc_drift(rows, list(range(3)), 30.0, decode, lambda _: None,
                         references={0: 16.0, 1: 19.44, 2: 24.16})
    assert rows == before


def test_repeated_chorus_retries_a_torn_neighbor_without_importing_the_next_cue():
    rows = [cue("努力 未来", 12.2, 12.8), cue("努力 未来", 15.2, 15.8),
            cue("努力 未来", 18.2, 18.8), cue("ラッキーデイ", 21.77, 24.0), cue("next", 24.77, 26.0)]
    refs = {0: 10.0, 1: 13.0, 2: 16.0, 3: 19.44, 4: 24.16}
    attempts = []

    def decode(block, start, end):
        i, = block
        if i < 3:
            return [cue("努力 未来", refs[i] + 0.1, refs[i] + 0.9)]
        assert i == 3
        attempts.append(end)
        if len(attempts) == 1:
            row = cue("ラッキーデイ", 19.71, 24.76)
            row["chars"] = [(19.71, 19.9), (19.9, 20.0), (21.62, 21.74),
                            (24.2, 24.22), (24.4, 24.5), (24.7, 24.76)]
            return [row]
        return [cue("ラッキーデイ", 19.57, 22.62)]

    ctc.repair_lrc_drift(rows, list(range(5)), 30.0, decode, lambda _: None, references=refs)
    assert attempts == pytest.approx([24.77, 22.73])
    assert rows[3]["start"] == 19.57 and rows[3]["end"] == 22.62
    assert not ctc.has_stall(rows[3]) and rows[4]["start"] == 24.77


def test_long_quiet_under_a_single_glyph_redecodes_the_complete_line():
    rate = 16000
    waveform = np.zeros((1, 9 * rate), dtype=np.float32)
    waveform[:, rate:3 * rate] = 0.2
    waveform[:, 7 * rate:8 * rate] = 0.2
    row = {"text": "我会受不了这样", "start": 1.0, "end": 8.0,
           "chars": [(1, 1.3), (1.3, 1.6), (1.6, 1.8), (1.8, 2.0), (2.0, 7.0), (7, 7.4), (7.4, 8)]}
    calls = []

    def decode(lines, begin, end):
        calls.append((lines, begin, end))
        return [cue(row["text"], 1.02, 2.98)]

    rows = [row]
    ctc.repair_torn_cues(rows, [row["text"]], waveform, rate, decode, lambda _: None)
    assert calls == [([row["text"]], 0.88, 3.0)]
    assert rows[0]["end"] == 2.98 and len(rows[0]["chars"]) == 7
    assert rows[0]["_ctc_before_tear_repair"] == (1.0, 8.0)
    waveform.fill(0.2)
    assert ctc.torn_cue_end(row, waveform, rate) is None


def test_failed_local_path_cannot_restore_confirmed_silence():
    rate = 16000
    waveform = np.zeros((1, 7 * rate), dtype=np.float32)
    waveform[:, rate:2 * rate] = 0.2
    waveform[:, 5 * rate:6 * rate] = 0.2
    entries = [{"text": "这样", "start": 1.0, "end": 6.0, "chars": [(1, 5), (5, 6)]}]

    def fail(*args):
        raise ValueError("no CTC path")

    ctc.repair_torn_cues(entries, ["这样"], waveform, rate, fail, lambda _: None)
    assert entries[0]["end"] == 2.0 and entries[0]["_ctc_tear_fallback"]
    assert entries[0]["chars"] == [(1.0, 1.5), (1.5, 2.0)]


def test_tear_repair_does_not_replace_a_long_wait_with_a_new_glyph_stall():
    rate = 16000
    waveform = np.zeros((1, 9 * rate), dtype=np.float32)
    waveform[:, rate:4 * rate] = 0.2
    waveform[:, 7 * rate:8 * rate] = 0.2
    row = {"text": "ラッキ", "start": 1.0, "end": 8.0,
           "chars": [(1, 1.3), (1.3, 1.5), (7, 8)], "_boundary_pauses": {1}}
    attempted = []

    def decode(lines, start, end):
        attempted.append((start, end))
        return [{"start": 1, "end": 3.4, "chars": [(1, 2.8), (2.8, 3), (3, 3.4)]}]

    entries = [row]
    ctc.repair_torn_cues(entries, [row["text"]], waveform, rate, decode, lambda _: None)
    assert attempted == [(0.88, 4.0)]
    assert entries[0] is row


def test_exact_lrc_title_credit_is_not_aligned_as_singing():
    hook = {"text": "我会受不了这样", "lrc_start": 98.43}
    rows = [{"text": "修炼爱情 - 林俊杰 (JJ Lin)", "lrc_start": 0}, hook]
    assert ktv.drop_lrc_title_credit(rows, "林俊杰 修炼爱情") == [hook]
    assert ktv.drop_lrc_title_credit(rows, "another song") == rows


@pytest.mark.parametrize(("confidence", "expected"), [(0.08, True), (0.17, True), (0.45, False)])
def test_only_unreliable_char_timings_are_redistributed(confidence, expected):
    text = "努力 star!"
    row = cue(text, 10.0, 12.0)
    before = [(10, 11.5), (11.5, 11.6), None, (11.6, 11.62), (11.62, 11.65),
              (11.65, 11.70), (11.70, 12.0), None]
    row.update(chars=before.copy(), _ctc_confidence=confidence, _boundary_pauses={1})
    assert ktv.smooth_low_confidence_sweeps([row]) == int(expected)
    assert (row["start"], row["end"]) == (10.0, 12.0)
    if expected:
        voiced = [span for span in row["chars"] if span is not None]
        assert voiced[0][0] == 10.0 and voiced[-1][1] == 12.0
        assert all(a[1] == b[0] for a, b in zip(voiced, voiced[1:]))
        assert max(b - a for a, b in voiced) < 0.8
        assert row["chars"][2] is row["chars"][-1] is None
        assert not row["_boundary_pauses"]
    else:
        assert row["chars"] == before and row["_boundary_pauses"] == {1}


def test_fast_song_dynamic_tempo_cap_trims_bleed_tail_and_keeps_loud_belting():
    rate = 16000
    waveform = np.zeros(30 * rate, dtype=np.float32)
    # 4 confident cues at 0.20 s/unit with strong vocal level 0.20
    entries = []
    for k in range(4):
        s, e = 1.0 + 3.0 * k, 3.0 + 3.0 * k  # 10 morae -> 2.0s = 0.20 s/unit
        waveform[int(s * rate):int(e * rate)] = 0.20
        entries.append({**cue("あいうえおかきくけこ", s, e), "_ctc_confidence": 0.50})
    # Low-conf cue swallowing synth/drum bleed (0.04) across 3.60s (10 morae)
    waveform[14 * rate:int(17.6 * rate)] = 0.04
    bleed = {**cue("あいうえおかきくけこ", 14.0, 17.6), "_ctc_confidence": 0.06}
    # Low-conf cue with genuinely loud dry vocal belting (0.18) across 3.20s
    waveform[19 * rate:int(22.2 * rate)] = 0.18
    belted = {**cue("あいうえおかきくけこ", 19.0, 22.2), "_ctc_confidence": 0.05}
    entries.extend([bleed, belted])

    activity = ktv.VocalActivityProfile(waveform, rate)
    assert ktv.smooth_low_confidence_sweeps(entries, activity, language="ja") == 2
    # Cap = 0.20 * 1.35 * 10 = 2.70s (>= minimum 0.85s)
    assert bleed["end"] - bleed["start"] == pytest.approx(2.70, abs=0.05)
    assert bleed["end"] - bleed["start"] >= ktv.minimum_cue_duration(bleed, "ja")
    # Loud dry belting is NOT chopped
    assert belted["end"] - belted["start"] == pytest.approx(3.20, abs=0.05)


def test_slow_ballad_dynamic_tempo_cap_does_not_trim_slow_singing():
    rate = 16000
    waveform = np.zeros(35 * rate, dtype=np.float32)
    entries = []
    # 4 confident Chinese ballad cues: 5 chars * 1.35 = 6.75 units, 2.70s -> 0.40 s/unit
    for k in range(4):
        s, e = 1.0 + 4.0 * k, 3.7 + 4.0 * k
        waveform[int(s * rate):int(e * rate)] = 0.20
        entries.append({**cue("要忘记多难", s, e), "_ctc_confidence": 0.80})
    # Slow low-confidence cue at 0.48 s/unit (< 1.35 * 0.40 = 0.54 s/unit), quiet backing 0.04
    waveform[18 * rate:int(21.24 * rate)] = 0.04
    slow = {**cue("要忘记多难", 18.0, 21.24), "_ctc_confidence": 0.08}
    entries.append(slow)

    activity = ktv.VocalActivityProfile(waveform, rate)
    assert ktv.smooth_low_confidence_sweeps(entries, activity, language="zh") == 1
    assert slow["end"] - slow["start"] == pytest.approx(3.24, abs=0.05)


def test_repeated_low_conf_refrain_does_not_trespass_into_next_lrc_cue():
    rate = 16000
    waveform = np.full(30 * rate, 0.04, dtype=np.float32)
    activity = ktv.VocalActivityProfile(waveform, rate)
    rows = [
        {**cue("努力 未来 a beautiful star", 13.0, 14.0), "_ctc_confidence": 0.05},
        {**cue("努力 未来 a beautiful star", 17.8, 19.8), "_ctc_confidence": 0.05},
        {**cue("努力 未来 a beautiful star", 20.8, 22.8), "_ctc_confidence": 0.05},
    ]
    refs = {0: 14.0, 1: 16.4, 2: 18.8}
    calls = []

    def decode(block, lo, hi):
        idx, = block
        calls.append((idx, lo, hi))
        return [{**cue("努力 未来 a beautiful star", lo + 0.02, hi - 0.01), "_ctc_confidence": 0.05}]

    ctc.repair_lrc_drift(rows, [0, 1, 2], 30.0, decode, lambda _: None,
                         references=refs, activity=activity, language="ja")
    # Line 0 initially decoded up to refs[1]+0.35 (16.75), then tightened to <= refs[1]-0.02 (16.38)
    assert rows[0]["end"] <= refs[1] - 0.02 + 1e-6
    # Line 1 therefore starts near refs[1] (16.4), NOT pushed late to 16.75
    assert rows[1]["start"] <= refs[1] + 0.05
    assert rows[1]["end"] <= refs[2] - 0.02 + 1e-6
    assert rows[2]["start"] <= refs[2] + 0.05
