#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for qwen_alt.py, 4-tier lyrics funnel (manual -> LRCLIB -> video CC/desc -> Qwen3-ASR -> Whisper), and upload gates."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import bili_dedup
import ktv_pipeline as kp
import qwen_alt


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> Path:
    pcm = np.clip(samples, -1.0, 1.0)
    data = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(data.tobytes())
    return path


def test_segment_vocal_phrases_skips_silence_and_caps_at_25s():
    sr = 16000
    # 10s silence + 40s continuous singing with a quiet valley at 28s + 12s silence + 4s outro singing
    total = np.zeros(sr * 66, dtype=np.float32)
    t40 = np.linspace(0, 40, sr * 40, endpoint=False)
    sing = (0.25 * np.sin(2 * np.pi * 220 * t40)).astype(np.float32)
    # Create a clear breath valley around 18s inside the 40s block (absolute 28s)
    sing[int(sr * 17.6) : int(sr * 18.2)] *= 0.05
    total[sr * 10 : sr * 50] = sing
    t4 = np.linspace(0, 4, sr * 4, endpoint=False)
    total[sr * 62 : sr * 66] = (0.20 * np.sin(2 * np.pi * 260 * t4)).astype(np.float32)

    segs = qwen_alt.segment_vocal_phrases(total, sr, max_chunk_sec=25.0)
    assert len(segs) >= 3
    for s0, s1 in segs:
        assert s1 > s0
        assert (s1 - s0) <= 25.01
    # Must skip the 0-10s intro silence and 50-62s interlude silence
    assert segs[0][0] >= 9.5
    assert segs[-1][0] >= 61.5
    # Adjacent segments must be non-overlapping
    for a, b in zip(segs, segs[1:]):
        assert a[1] <= b[0] + 1e-6


def test_qwen_alt_unavailable_and_vram_cleanup_on_error(monkeypatch, tmp_path):
    # 1) Missing local dir -> unavailable
    empty_dir = tmp_path / "empty_model"
    empty_dir.mkdir()
    monkeypatch.setenv("KTV_QWEN3_ASR_DIR", str(empty_dir))
    monkeypatch.setattr(qwen_alt, "DEFAULT_D_MODEL_DIR", tmp_path / "nope_d")
    monkeypatch.setattr(qwen_alt, "DEFAULT_LOCAL_MODEL_DIR", tmp_path / "nope_local")
    assert qwen_alt.resolve_qwen3_model_dir() is None
    assert qwen_alt.is_qwen3_available() is False
    with pytest.raises(qwen_alt.Qwen3AsrUnavailable):
        qwen_alt.transcribe_vocals_qwen3(tmp_path / "missing.wav")

    # 2) Valid dir present -> finally block MUST invoke _cleanup_cuda even if generate() fails
    valid_dir = tmp_path / "valid_model"
    valid_dir.mkdir()
    (valid_dir / "config.json").write_text("{}", encoding="utf-8")
    (valid_dir / "model.safetensors").write_bytes(b"0")
    wav_path = _write_wav(tmp_path / "v.wav", 0.2 * np.sin(np.linspace(0, 1000, 16000 * 3, dtype=np.float32)))

    cleanup_calls = []
    monkeypatch.setattr(qwen_alt, "_cleanup_cuda", lambda _t: cleanup_calls.append(1))

    class BoomModel:
        def generate(self, **kw):
            raise RuntimeError("boom during generate")

    class DummyProcessor:
        def __call__(self, text, audio, return_tensors="pt"):
            import torch
            return {"input_ids": torch.tensor([[1, 2]])}

    monkeypatch.setattr(
        qwen_alt,
        "_load_qwen3_model_and_processor",
        lambda d, dev: (BoomModel(), DummyProcessor(), "cpu", None),
    )
    with pytest.raises(RuntimeError, match="boom during generate"):
        qwen_alt.transcribe_vocals_qwen3(wav_path, model_dir=valid_dir, device="cpu")
    assert len(cleanup_calls) == 1


def test_qwen_alt_split_and_hallucination_filtering():
    assert qwen_alt.split_chunk_to_lines("♪♪♪ ...", 0.0, 4.0) == []
    assert qwen_alt.split_chunk_to_lines("啊啊啊啊啊啊啊啊", 0.0, 4.0) == []
    lines = qwen_alt.split_chunk_to_lines("Look at that dress. You're my goddess! You are my world.", 10.0, 19.0, language="en")
    assert [ln["text"] for ln in lines] == ["Look at that dress", "You're my goddess", "You are my world"]
    assert lines[0]["start"] == 10.0 and lines[-1]["end"] == 19.0
    assert all(a["end"] <= b["start"] + 1e-6 for a, b in zip(lines, lines[1:]))


def test_video_cc_and_description_lyrics_extraction():
    # 1) VTT CC parsing skips stage directions & duplicates
    vtt = """WEBVTT

00:00:01.000 --> 00:00:03.000
[Music]

00:00:05.200 --> 00:00:08.000
First line of the song

00:00:08.500 --> 00:00:11.000
Second line of the song

00:00:08.500 --> 00:00:11.000
Second line of the song
"""
    cues = kp.parse_cc_subtitle_cues(vtt, ext="vtt")
    assert cues == [(5.2, "First line of the song"), (8.5, "Second line of the song")]

    # 2) Track selector refuses foreign translation subs for a JA song
    subs = {"en": [{"ext": "vtt", "url": "https://example.test/en.vtt"}]}
    assert kp._select_cc_track(subs, language="ja") == (None, None)
    assert kp._select_cc_track(subs, language="en")[0] == "en"

    # 3) Description lyrics extractor filters credits/URLs/hashtags and extracts lyric block
    desc = """
Official Music Video
Stream now: https://example.com/listen
Lyrics: Artist A
Music: Composer B
Director: Staff C
#JPop #OfficialMV

【歌詞】
夜空に浮かぶ星を見上げて
君の声を思い出していた
遠い街の灯りが揺れる
この手を伸ばせば届くかな
変わらない想いを胸に抱いて
明日へと歩いていくよ
涙のあとに光が差す
きっとまた会えるから

Follow us @artist_official
"""
    extracted = kp.extract_lyrics_from_description(desc, language="ja")
    assert len(extracted) == 8
    assert extracted[0] == "夜空に浮かぶ星を見上げて"
    assert not any("https://" in ln or "Director:" in ln or "#JPop" in ln for ln in extracted)


def test_bili_dedup_blocks_asr_and_qwen3_asr_but_allows_cc_and_desc():
    assert bili_dedup.check_auto_upload_eligibility(
        lyrics_source="asr", alignment="mms_fa", timeline_warnings=0,
    )[0] == "skipped_quality"
    assert bili_dedup.check_auto_upload_eligibility(
        lyrics_source="qwen3_asr", alignment="mms_fa", timeline_warnings=0,
    )[0] == "skipped_quality"
    for allowed in ("lrclib", "manual", "video_cc", "video_desc"):
        assert bili_dedup.check_auto_upload_eligibility(
            lyrics_source=allowed, alignment="mms_fa", timeline_warnings=0,
        ) == (None, "")


def _run_mocked_pipeline(monkeypatch, tmp_path, *, manual_lyrics=None, lrc_hit=None, video_hit=None, qwen_hit=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    video = tmp_path / "mv.mp4"
    video.write_bytes(b"mp4")
    outdir = tmp_path / "out"
    outdir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(kp, "require_tool", lambda name, *a: name)
    monkeypatch.setattr(kp, "probe_duration", lambda *a: 120.0)
    monkeypatch.setattr(kp, "probe_video_resolution", lambda *a: (1920, 1080))
    monkeypatch.setattr(kp, "extract_wav", lambda ff, v, w: _write_wav(w, np.zeros(16000 * 2, dtype=np.float32)))
    monkeypatch.setattr(kp, "separate_vocals", lambda wav, d, dev, song="": _write_wav(tmp_path / "vocals.wav", np.zeros(16000 * 2, dtype=np.float32)))
    monkeypatch.setattr(kp, "_cuda_available", lambda: False)
    monkeypatch.setattr(kp, "load_asr", lambda *a, **kw: object())

    whisper_lines = [
        {"text": f"whisper fallback line number {i}", "start": i * 3.0, "end": i * 3.0 + 2.5}
        for i in range(1, 9)
    ]
    fake_result = SimpleNamespace(language="en", segments=[])
    monkeypatch.setattr(kp, "transcribe_audio", lambda *a, **kw: fake_result)
    monkeypatch.setattr(kp, "merge_segments_into_lines", lambda *a: list(whisper_lines))
    monkeypatch.setattr(kp, "asr_anchor_words", lambda *a: [])
    monkeypatch.setattr(kp, "cached_lyrics", lambda *a, **kw: (None, None))

    order = []

    def fake_lrc(*a, **kw):
        order.append("lrclib")
        return lrc_hit if lrc_hit else (None, None)

    def fake_video(*a, **kw):
        order.append("video_cc_desc")
        return video_hit if video_hit else (None, None, "")

    def fake_qwen(*a, **kw):
        order.append("qwen3_asr")
        return qwen_hit

    monkeypatch.setattr(kp, "pick_lrc_text", fake_lrc)
    monkeypatch.setattr(kp, "pick_video_lyrics", fake_video)
    monkeypatch.setattr(kp, "try_qwen3_vocals_asr", fake_qwen)
    monkeypatch.setattr(kp, "resolve_aligner_checkpoint", lambda **kw: None)

    import ja_ctc
    def fake_align(fixed_lines, *a, **kw):
        return [
            {
                "text": ln["text"],
                "trans": "",
                "start": i * 3.0,
                "end": i * 3.0 + 2.5,
                "chars": [(i * 3.0, i * 3.0 + 2.5)] * len(ln["text"]),
            }
            for i, ln in enumerate(fixed_lines, 1)
        ]
    monkeypatch.setattr(ja_ctc, "align_lyrics", fake_align)
    monkeypatch.setattr(kp, "detect_interlude_silences", lambda *a, **kw: [])

    argv = ["--video", str(video), "--outdir", str(outdir), "--ass-only", "--offline-text", "--source", "https://youtu.be/abc12345678"]
    if manual_lyrics:
        lp = tmp_path / "manual.txt"
        lp.write_text("\n".join(manual_lyrics), encoding="utf-8")
        argv += ["--lyrics", str(lp)]
    argv += ["--", "Test Song"]
    ns = kp.build_parser().parse_args(argv)
    summary = kp.pipeline(ns)
    meta = json.loads((outdir / "work" / "meta.json").read_text(encoding="utf-8"))
    return summary, meta, order


def test_four_tier_lyrics_funnel_priority_and_qwen3_fallback(monkeypatch, tmp_path):
    sample_lines = [f"Clean English lyric line number {i} here" for i in range(1, 9)]

    # 顺位 1：显式 --lyrics 优先，不调用 LRCLIB / 视频CC / Qwen3-ASR
    s1, m1, o1 = _run_mocked_pipeline(monkeypatch, tmp_path / "t1", manual_lyrics=sample_lines)
    assert s1["lyrics_source"] == "manual" and m1["lyrics_source"] == "manual"
    assert o1 == []

    # 顺位 2：LRCLIB 命中时，不走视频 CC/简介 或 Qwen3-ASR
    s2, m2, o2 = _run_mocked_pipeline(
        monkeypatch, tmp_path / "t2",
        lrc_hit=(sample_lines, {"source": "100/Test", "language": "en"}),
    )
    assert s2["lyrics_source"] == "lrclib" and m2["lyrics_source"] == "lrclib"
    assert o2 == ["lrclib"]

    # 顺位 3：LRCLIB 未命中 → 视频 CC 软字幕命中，不走 Qwen3-ASR
    s3, m3, o3 = _run_mocked_pipeline(
        monkeypatch, tmp_path / "t3",
        video_hit=(sample_lines, {"source": "video_cc/en", "language": "en", "lrc_starts": [i * 3.0 for i in range(8)]}, "video_cc"),
    )
    assert s3["lyrics_source"] == "video_cc" and m3["lyrics_source"] == "video_cc"
    assert o3 == ["lrclib", "video_cc_desc"]

    # 顺位 4a：前 3 顺位全未命中 → 调用 Qwen3-ASR，meta.json 记录 lyrics_source="qwen3_asr"
    qwen_lines = [{"text": ln, "start": i * 3.0, "end": i * 3.0 + 2.5, "language": "en"} for i, ln in enumerate(sample_lines, 1)]
    s4, m4, o4 = _run_mocked_pipeline(
        monkeypatch, tmp_path / "t4",
        qwen_hit={"lines": qwen_lines, "language": "en", "segments_count": 4, "peak_vram_mb": 4600.0, "elapsed_sec": 3.0},
    )
    assert s4["lyrics_source"] == "qwen3_asr" and m4["lyrics_source"] == "qwen3_asr"
    assert o4 == ["lrclib", "video_cc_desc", "qwen3_asr"]

    # 顺位 4b：Qwen3-ASR 不可用返回 None → 优雅回退原有 Whisper (lyrics_source="asr")
    s5, m5, o5 = _run_mocked_pipeline(monkeypatch, tmp_path / "t5", qwen_hit=None)
    assert s5["lyrics_source"] == "asr" and m5["lyrics_source"] == "asr"
    assert o5 == ["lrclib", "video_cc_desc", "qwen3_asr"]
