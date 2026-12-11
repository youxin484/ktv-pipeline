import json
from pathlib import Path

import numpy as np
import pytest

import auto_ktv
import ja_ctc
import ktv_pipeline as ktv
from training import eval_benchmark as benchmark
from training import export_dataset as export
from training import train_mms_ctc as trainer
from training.common import RATE, latin_tokens, read_manifest, read_pcm, write_pcm


@pytest.fixture(scope="module")
def backend():
    return ja_ctc.load_backend()


@pytest.mark.parametrize("wrapped", [False, True, "bare-core"])
def test_aligner_checkpoint_loads_with_production_cli(tmp_path, backend, wrapped):
    torch, _, bundle = backend
    tiny = trainer.TinyBundle(bundle)
    expected = tiny.get_model(with_star=False)
    expected.model.aux.bias.data.fill_(0.25)
    path = tmp_path / "model weights.pt"
    state = expected.state_dict()
    if wrapped == "bare-core":
        state = expected.model.state_dict()
    elif wrapped:
        state = {"model_state_dict": state, "vocab": bundle.get_dict(star=None), "meta": {"epoch": 1}}
    torch.save(state, path)
    args = ktv.build_parser().parse_args(["--aligner-ckpt", str(path)])
    logs = []
    loaded = ja_ctc.load_aligner_model(torch, tiny, args.aligner_ckpt, logs.append)
    assert torch.equal(loaded.model.aux.bias, expected.model.aux.bias)
    assert str(path) in logs[0]
    assert ktv.build_parser().parse_args([]).aligner_ckpt is None
    assert auto_ktv.build_parser().parse_args([]).aligner_ckpt is None


def test_checkpoint_rejects_wrong_vocabulary(tmp_path, backend):
    torch, _, bundle = backend
    tiny = trainer.TinyBundle(bundle)
    path = tmp_path / "bad.pt"
    torch.save({"model_state_dict": tiny.get_model(with_star=False).state_dict(), "vocab": {"-": 0}}, path)
    with pytest.raises(ja_ctc.AlignerCheckpointError, match="vocabulary"):
        ja_ctc.load_aligner_model(torch, tiny, path)


def test_auto_forwards_aligner_ckpt(tmp_path, monkeypatch):
    path = tmp_path / "weight with spaces.pt"
    args = auto_ktv.build_parser().parse_args([
        "song", "--ass-only", "--outdir", str(tmp_path), "--aligner-ckpt", str(path),
    ])
    monkeypatch.setattr(auto_ktv, "resolve_video", lambda *a: (tmp_path / "test.mp4", "", ""))

    def pipeline(parsed, **kwargs):
        assert parsed.aligner_ckpt == path
        return {"ok": True, "ass": "test.ass"}

    monkeypatch.setattr(ktv, "pipeline", pipeline)
    assert auto_ktv.run_song("song", args)["ok"]


def test_export_output_filters_stale_fallback_and_bad_bounds(tmp_path):
    work = tmp_path / "song-unicode" / "work"
    stem = work / "demucs" / "v1" / "vocals.wav"
    stem.parent.mkdir(parents=True)
    stem.touch()
    rows = [
        {"text": "春が来た", "start": 1, "end": 3.0, "ctc_window": [0, 5]},
        {"text": "♪", "start": 1, "end": 2, "ctc_window": [0, 5]},
        {"text": "秒", "start": 1, "end": 1.1, "ctc_window": [0, 5]},
        {"text": "長い", "start": 1, "end": 17, "ctc_window": [0, 25]},
        {"text": "昔の記録", "start": 1, "end": 2, "word_timed": True},
        {"text": "均分", "start": 1, "end": 2, "word_timed": True, "timing_fallback": True},
    ]
    (work / "entries_debug.json").write_text(json.dumps(rows), encoding="utf-8")
    (work / "meta.json").write_text('{"song":"A Song","language":"ja"}', encoding="utf-8")
    one, = export.from_output(tmp_path)
    assert (one.audio, one.lang, one.song_id, one.text, one.start, one.end) == (
        stem, "ja", "A Song", "春が来た", 1, 3)
    assert one.truth is None


def test_opencpop_and_group_split(tmp_path, backend, monkeypatch):
    _, _, bundle = backend
    segments = tmp_path / "segments"
    segments.mkdir()
    (segments / "transcriptions.txt").write_text(
        "2001000001|重庆|ch ong q ing|C4 C4|1 1|1 1|0 0\n"
        "2001000002|你好|n i h ao|C4 C4|1 1|1 1|0 0\n"
        "2002000001|晴天|q ing t ian|C4 C4|1 1|1 1|0 0\n", encoding="utf-8")
    clips = list(export.from_opencpop(tmp_path))
    assert [c.song_id for c in clips] == ["opencpop:2001", "opencpop:2001", "opencpop:2002"]
    assert clips[0].audio == segments / "wavs" / "2001000001.wav"
    monkeypatch.setattr(export, "decode_audio", lambda *a: np.zeros(RATE, dtype=np.int16))
    out = tmp_path / "dataset"
    train, val = export.export_clips(clips, out, bundle.get_dict(star=None), "unused")
    assert {r["song_id"] for r in train}.isdisjoint(r["song_id"] for r in val)
    manifest = read_manifest(out / "manifest.jsonl")
    assert len(manifest) == 3 and manifest[0]["tokens"] == "chongqing"
    assert len(read_pcm(manifest[0]["audio_path"])) == RATE
    with pytest.raises(ValueError, match="song_id"):
        export.split_by_song(manifest[:2])


def test_htk_lab_groups_words_and_preserves_truth(tmp_path):
    (tmp_path / "lyric.wav").touch()
    (tmp_path / "lyric.lab").write_text("0 1000000 sil\n1000000 4000000 hello\n"
                                      "4200000 9000000 world\n16000000 22000000 again\n", encoding="utf-8")
    first, second = export.from_lab_dir(tmp_path, lang="en", lab_unit="word", song_map={"lyric": "song A"})
    assert first.text == "hello world"
    assert first.truth == export.Interval(0.1, 0.9, "hello world")
    assert [w.text for w in first.words] == ["hello", "world"]
    assert first.song_id == second.song_id == "song A"


@pytest.mark.parametrize("short", [False, True])
def test_textgrid_matches_lexical_tiers_and_uses_clip_relative_truth(tmp_path, backend, monkeypatch, short):
    _, _, bundle = backend
    for stem in ("take1", "take2"):
        (tmp_path / f"{stem}.wav").touch()
        grid = tmp_path / f"{stem}.TextGrid"
        if short:
            data = ('File type = "ooTextFile short"\n"TextGrid"\n\n0\n2\n<exists>\n2\n'
                    '"IntervalTier"\n"lyrics"\n0\n2\n1\n0.5\n1.5\n"こんにちは"\n'
                    '"IntervalTier"\n"words"\n0\n2\n1\n0.6\n1.45\n"こんにちは"\n')
        else:
            data = ('File type = "ooTextFile"\nObject class = "TextGrid"\n'
                    'item [1]:\n class = "IntervalTier"\n name = "lyrics"\n intervals [1]:\n'
                    ' xmin = 0.5\n xmax = 1.5\n text = "こんにちは"\n'
                    'item [2]:\n class = "IntervalTier"\n name = "words"\n intervals [1]:\n'
                    ' xmin = 0.6\n xmax = 1.45\n text = "こんにちは"\n')
        grid.write_text(data, encoding="utf-8")
    clips = list(export.from_lab_dir(tmp_path))
    assert len(clips) == 2
    assert clips[0].lang == "ja" and clips[0].words[0].end == 1.45
    monkeypatch.setattr(export, "decode_audio", lambda *a: np.zeros(2 * RATE, dtype=np.int16))
    train, _ = export.export_clips(clips, tmp_path / "dst", bundle.get_dict(star=None), "unused")
    assert train[0]["truth"]["line"]["start_s"] == 0.15
    assert train[0]["truth"]["words"][0]["end_s"] == 1.1


@pytest.mark.parametrize(("lang", "text", "expected"), [
    ("zh", "重庆", "chongqing"),
    ("ja", "ずっと眠ってる", "zuttonemutteru"),
    ("en", "Don't go 2", "don'tgotwo"),
])
def test_export_tokens_share_real_mms_fa_vocabulary(backend, lang, text, expected):
    _, _, bundle = backend
    vocab = bundle.get_dict(star=None)
    tokens = latin_tokens(text, lang, vocab)
    assert tokens == expected
    assert all(vocab.get(char, 0) > 0 for char in tokens)


def test_smoke_cli_offline():
    import subprocess
    import sys

    script = Path(trainer.__file__)
    result = subprocess.run([sys.executable, str(script), "--smoke-test", "--smoke-tiny", "--device", "cpu"],
                            capture_output=True, timeout=30, check=True)
    assert b"smoke_test=passed steps=2" in result.stdout


def test_benchmark_reference_and_cached_metrics(tmp_path, backend, monkeypatch):
    torch, torchaudio, bundle = backend
    audio = tmp_path / "clip.wav"
    write_pcm(audio, np.zeros(RATE, dtype=np.int16))
    vocab = bundle.get_dict(star=None)
    scores = torch.full((1, 10, len(vocab)), -50.0)
    scores[:, :, 0] = 0
    scores[:, 1:2, vocab["h"]] = 10
    scores[:, 2:3, vocab["i"]] = 10

    def predict(_):
        return scores

    predict.close = lambda: None
    monkeypatch.setattr(ja_ctc, "emission_predictor", lambda *a, **k: predict)
    row = {"audio_path": audio, "text": "hi", "tokens": "hi", "lang": "en",
           "truth": {"line": {"start_s": 0.1, "end_s": 0.3},
                     "words": [{"text": "hi", "start_s": 0.1, "end_s": 0.31}]}}
    errors, expected, failures = benchmark.evaluate_reference([row], torch, torchaudio, bundle, None, "cpu")
    assert not failures and sum(expected.values()) == 4
    assert errors["句首"] == pytest.approx([0])
    assert errors["词尾"] == pytest.approx([10])

    cases = [("song", audio, [{"text": "hi"}], "en", [], [], [])]
    def fake_align(*args, **kwargs):
        if kwargs["checkpoint"]:
            raise ValueError("test fallback")
        return [{"_ctc_confidence": 0.5, "_ctc_metric_chars": [(0.00, 0.03), (0.03, 0.2)]}]
    monkeypatch.setattr(ja_ctc, "align_lyrics", fake_align)
    monkeypatch.setattr(ktv, "load_asr", lambda *a: object())
    monkeypatch.setattr(ktv, "entries_from_align", lambda *a: [{"text": "hi"}])
    original = benchmark.evaluate_cached(cases, None, "cpu", "medium")
    tuned = benchmark.evaluate_cached(cases, tmp_path / "best.pt", "cpu", "medium")
    assert original[0]["short_count"] == 1 and tuned[0]["fallback_lines"] == 1
    report = benchmark.build_report({"原版": (errors, expected, failures)},
                                    {"原版": original, "微调": tuned}, tmp_path / "best.pt")
    assert "10.00" in report and "50.0%" in report and "test fallback" in report


def test_nus_export_uses_manual_phone_boundaries_and_groups_singers(tmp_path):
    dictionary = tmp_path / "cmudict.dict"
    dictionary.write_text("hi HH AY1\nthere DH EH1 R\nthere(2) DH EH1 R\n", encoding="utf-8")
    for singer in ("ADIZ", "SAMF"):
        audio_dir = tmp_path / "corpus" / singer / "sing"
        trans_dir = tmp_path / "whisper_align" / singer / "sing"
        audio_dir.mkdir(parents=True)
        trans_dir.mkdir(parents=True)
        (audio_dir / "01.wav").touch()
        (audio_dir / "01.txt").write_text(
            "0.0 0.2 sil\n0.2 0.3 hh\n0.3 0.5 ay\n0.5 0.5 sp\n"
            "0.5 0.6 dh\n0.6 0.8 eh\n0.8 0.9 r\n0.9 1.1 sil\n", encoding="utf-8")
        (trans_dir / "01.json").write_text(json.dumps({
            "lyric_words": ["Hi", "there!"],
            "whisper_words": [{"word": "Hi", "start": 0.35, "end": 0.6}],
            "mms_words": [{"word": "Hi", "start": 0.44, "end": 0.49}],
        }), encoding="utf-8")
    clips = list(export.from_nus48e(tmp_path, dictionary))
    assert len(clips) == 2 and {clip.song_id for clip in clips} == {"nus48e:01"}
    assert clips[0].text == "hi there"
    assert clips[0].truth == export.Interval(0.2, 0.9, "hi there")
    assert clips[0].words == (export.Interval(0.2, 0.5, "hi"), export.Interval(0.5, 0.9, "there"))


def test_output_adaptation_cap_and_reference_only_validation():
    rows = [{"source": "nus48e", "song_id": song} for song in ("a", "b") for _ in range(8)]
    rows += [{"source": "output", "song_id": "local"} for _ in range(20)]
    train, val = export.split_with_adaptation(rows, 0.2, 42, 0.20)
    assert len(train) == 10 and sum(row["source"] == "output" for row in train) == 2
    assert len(val) == 8 and all(row["source"] == "nus48e" for row in val)
    assert {r["song_id"] for r in train}.isdisjoint(r["song_id"] for r in val)


def test_gtsinger_singing_json_excludes_speech_and_groups_renditions(tmp_path):
    for folder in ("Chinese", "Japanese", "English"):
        (tmp_path / folder).mkdir()
    for singer, group in (("JA-Soprano-1", "Control_Group"), ("JA-Tenor-1", "Vibrato_Group"),
                          ("JA-Soprano-1", "Paired_Speech_Group")):
        directory = tmp_path / "Japanese" / singer / "Vibrato" / "春・夏" / group
        directory.mkdir(parents=True)
        (directory / "0000.wav").touch()
        (directory / "0000.json").write_text(json.dumps([
            {"word": "<AP>", "start_time": 0, "end_time": 0.3},
            {"word": "春", "start_time": 0.3, "end_time": 0.7},
            {"word": "が", "start_time": 0.7, "end_time": 0.8},
            {"word": "来た", "start_time": 0.8, "end_time": 1.3},
        ]), encoding="utf-8")
    clips = list(export.from_gtsinger(tmp_path))
    assert len(clips) == 2 and {c.song_id for c in clips} == {"song:春夏"}
    assert all(c.text == "春が来た" and c.truth.start == 0.3 for c in clips)
    assert all(c.words[-1] == export.Interval(0.8, 1.3, "来た") for c in clips)


def test_v2_stratifies_without_cross_language_song_leakage():
    assert export.canonical_song("后来") == export.canonical_song("未来へ")
    assert export.canonical_song("最初的梦想") == export.canonical_song("銀の龍の背に乗って")
    rows = [{"lang": lang, "song_id": song} for lang in ("zh", "ja", "en")
            for song in ("cover", f"{lang}1", f"{lang}2")]
    train, val = export.split_by_language_and_song(rows)
    assert {r["lang"] for r in train} == {r["lang"] for r in val} == {"zh", "ja", "en"}
    assert {r["song_id"] for r in train}.isdisjoint(r["song_id"] for r in val)


def test_balance_epoch_raises_minority_share_with_five_repeat_cap():
    import random
    from collections import Counter

    rows = [{"lang": lang, "id": (lang, i)} for lang, n in (("zh", 900), ("en", 100), ("ja", 2))
            for i in range(n)]
    sample = trainer.balanced_epoch(rows, random.Random(42))
    counts = Counter(r["lang"] for r in sample)
    assert len(sample) == len(rows)
    assert 2 < counts["ja"] <= 10 and 100 < counts["en"] < counts["zh"]
    assert max(Counter(r["id"] for r in sample).values()) <= 5


def test_v2_report_lists_language_metrics_and_overall(tmp_path):
    one = ({"句首": [10]}, {"句首": 1}, [])
    report = benchmark.build_report({"微调": one}, {}, tmp_path / "best.pt",
                                    {"微调": {lang: one for lang in ("zh", "ja", "en")}})
    for label in ("中文", "日语", "英语", "总体"):
        assert f"| {label} | 微调 | 句首 | 1/1 | 10.00 |" in report
