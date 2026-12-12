from collections import defaultdict
import json

import numpy as np
import pytest

import auto_ktv
import ja_ctc as ctc
import ktv_pipeline as kp
from training import eval_benchmark as bench
from training.export_dataset import pjs_morae


def test_weighted_split_respects_clock_and_english_words():
    src = [{"text": "あいうえおか きくけこさし すせそたちつ", "lrc_start": 2},
           {"text": "ひらがなと漢字を一緒に書いた長い文章です You and I", "lrc_start": 17},
           {"text": "A long string of English words and spaces in a song", "lrc_start": 29}]
    rows = kp.split_merged_lrc(src, 60, "ja")
    assert [r["lrc_start"] for r in rows[:3]] == pytest.approx([2, 7, 12])
    assert rows[-2]["text"] == "You and I" and rows[-1] == src[-1]
    assert len(rows) == 6 and len(src) == 3


@pytest.mark.parametrize("text,slot", [("短い 言葉", 15), ("ひらがなをたくさん あいうえおかきくけこ", 5),
                                      ("明日のための長い文章ですが分かち書きなし", 18),
                                      ("短い うたを ここで 歌う", 45)])
def test_no_split_without_evidence(text, slot):
    rows = [{"text": text, "lrc_start": 0}]
    assert kp.split_merged_lrc(rows, slot, "ja") == rows
    assert kp.split_merged_lrc([{"text": text}], 20, "ja") == [{"text": text}]


def test_missing_separator_needs_matched_glyphs_and_silence():
    data = np.zeros(16000, dtype=np.float32)
    data[0:3000] = data[5500:8500] = data[11000:15000] = 1
    parts = ["あいうえおか", "きくけこさし", "すせそたちつ"]
    lines = [{"text": parts[0]+parts[1]+" "+parts[2], "lrc_start": 0}]
    words = [(t, a, a+3, .9) for t, a in zip(parts, (0, 5.5, 11))]
    rows = kp.split_merged_lrc(lines, 16, "ja", activity=kp.VocalActivityProfile(data, 1000), words=words)
    assert [r["text"] for r in rows] == parts
    assert [r["lrc_start"] for r in rows] == [0, 5.5, 11]


def test_repeated_edge_uses_independent_masks_and_a_blank():
    torch, audio, bundle = ctc.load_backend()
    vocab = bundle.get_dict(star=None)
    readings, groups, convert = ctc.tokenize_line("t", "en", vocab)
    block = [({"text": "t"}, readings, groups, convert, [vocab["t"]])] * 2
    scores = torch.full((1, 24, len(vocab)), -60.)
    scores[:, :, 0] = 0
    for frame, value in [(3, 7), (15, 15), (18, 12)]:
        scores[:, frame, vocab["t"]] = value
    a, b = ctc.decode_window(block, scores, 0, .02, torch, audio,
                             line_limits=[(0, .2), (.16, .48)], collect_metrics=True)
    assert a["end"] <= .2 and b["start"] >= .16
    assert a["start"] == pytest.approx(.06)
    assert b["start"] - a["end"] >= .0199
    with pytest.raises(ctc.CtcPathError):
        ctc.decode_window(block, scores[:, :2], 0, .02, torch, audio, line_limits=[(0, .02), (.02, .04)])


@pytest.mark.parametrize("invalid,kind", [("Ж", "ValueError"), ("z" * 80, "CtcPathError")])
def test_only_bad_line_gets_estimated_timing(monkeypatch, invalid, kind):
    torch, _, bundle = ctc.load_backend()
    vocab = bundle.get_dict(star=None)

    def predict(wav):
        scores = torch.full((1, 150, len(vocab)), -50.)
        scores[:, :, 0] = 0
        scores[:, 10:30, vocab["a"]] = 10
        scores[:, 120:140, vocab["b"]] = 10
        return scores

    predict.close = lambda: None
    monkeypatch.setattr(ctc, "emission_predictor", lambda *a, **kw: predict)
    monkeypatch.setattr(ctc, "calibrated_lrc_starts", lambda entries, onsets=None: {0: 0, 1: 1, 2: 2})
    lines = [{"text": text, "lrc_start": i} for i, text in enumerate(["a", invalid, "b"])]
    rows = ctc.align_lyrics(lines, None, [], read_wav=lambda _: (np.ones(48000, dtype=np.float32), 16000),
                            device="cpu", language="en", log=lambda _: None, collect_metrics=True)
    assert ctc.ordered_cues(rows, 0, 3)
    assert rows[0]["_ctc_timed"] and rows[2]["_ctc_timed"]
    assert rows[1]["text"] == invalid and rows[1]["_timing_fallback"]
    reason = rows[1]["_alignment_fallback"]
    assert (reason["type"], reason["line"], reason["start"], reason["end"]) == (kind, 2, 1, 2)


def test_local_order_failure_can_restore_valid_rows_or_estimate():
    def broken(*a):
        raise ctc.CtcPathError("unreachable")
    prior = [dict(text="a", start=1, end=2), dict(text="b", start=3, end=4)]
    for backup in (prior, None):
        rows = [dict(text="a", start=3, end=4), dict(text="b", start=1, end=2)]
        ctc.repair_cue_order(rows, ["a", "b"], 5, broken, lambda _: None, references={}, prior=backup)
        assert ctc.ordered_cues(rows, 0, 5)
        assert rows[0]["_alignment_fallback"]["last_line"] == 2
        assert rows[0]["start"] == (1 if backup else 0)


def test_smoothing_respects_verified_break_before_a_word():
    text = "north wind"
    data = np.ones(3000, dtype=np.float32)
    data[1200:1900] = 0
    activity = kp.VocalActivityProfile(data, 1000)
    raw = [(0, .1)] * 6 + [(1.9, 2.0)] * 4
    row = dict(text=text, start=0, end=3, _ctc_raw_chars=raw,
               chars=kp.weighted_glyph_times(text, 0, 3, "en"))
    row["_lrc_reference"] = 1.9
    kp.preserve_word_break(row, activity, "en")
    assert row["start"] == pytest.approx(1.9)


def test_devoiced_vowels_and_nasal_case(tmp_path):
    lab = tmp_path / "example.lab"
    labels = ["n", "A", "I", "U:", "E", "O", "N", "n", "i"]
    lab.write_text("\n".join(f"{i*1000000} {(i+1)*1000000} {p}" for i, p in enumerate(labels)))
    assert "".join(m.text for m in pjs_morae(lab)) == "ないうえおんに"


def test_signed_tail_errors_clean_and_stress(tmp_path):
    errors, expected = defaultdict(list), defaultdict(int)
    for end in (1.9, 2.3, 2):
        bench.reference_errors({"truth": {"line": {"start_s": 1, "end_s": 2}}},
                               {"start": 1, "end": end}, errors, expected)
    assert errors["句尾"] == pytest.approx([100, 300, 0])
    assert errors["句尾偏差"] == pytest.approx([-100, 300, 0])
    data = {"example": (errors, expected, [])}
    report = bench.build_report(data, {}, tmp_path / "model.pt", stressed=data,
                                stressed_by_language={"example": {"ja": data["example"]}})
    assert report.count("句尾有符号偏差") == 2
    assert "| 日语 | example | 3 | +66.67 | +0.00 | -100.00 | +300.00 | 1 | 1 |" in report


def test_alignment_output_only_contains_model_name():
    data = dict(alignment="mms_fa", aligner_checkpoint=r"C:\private\model.pt",
                lyrics_source="lrclib", timeline_warnings=["log"], alignment_fallback_reason=[{"line": 2}])
    info = auto_ktv.alignment_summary(data)
    assert info == dict(backend="mms_fa", checkpoint="model.pt", lyrics_source="lrclib",
                        timeline_warnings=1, local_fallbacks=1)
    assert "private" not in json.dumps(info)
    assert auto_ktv.alignment_summary(dict(data, alignment="stable_ts"))["checkpoint"] is None
