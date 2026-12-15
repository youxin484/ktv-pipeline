from __future__ import annotations

import json
import re
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import auto_ktv
import ktv_pipeline as kp


def _write_mono_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> Path:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _harmonic_tone(t: np.ndarray, f0: float = 330.0, amp: float = 0.25, vibrato_hz: float = 5.5) -> np.ndarray:
    phase = 2.0 * np.pi * f0 * t + 0.6 * np.sin(2.0 * np.pi * vibrato_hz * t)
    sig = 0.65 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.10 * np.sin(3.0 * phase)
    return (amp * sig).astype(np.float32)


# ---------------------------------------------------------------- 1. Vocal tail extension (DSP)


def test_extend_sustained_vocal_tails_extends_harmonic_sustain_and_caps_at_margin(tmp_path):
    sr = 16000
    dur = 8.0
    t = np.arange(int(sr * dur), dtype=np.float64) / sr
    audio = np.zeros_like(t, dtype=np.float32)

    # Line 1: sung 0.50 -> 2.10s, aligner cut early at 1.20s, next line at 3.50s (gap 2.30s)
    m1 = (t >= 0.50) & (t <= 2.10)
    audio[m1] = _harmonic_tone(t[m1] - 0.50, f0=330.0, amp=0.28)

    # Line 2: sung 3.50 -> 4.80s, aligner cut at 4.00s, next line at 4.50s (gap 0.50s -> cap at 4.42s)
    m2 = (t >= 3.50) & (t <= 4.80)
    audio[m2] = _harmonic_tone(t[m2] - 3.50, f0=440.0, amp=0.25)

    # Line 3: sung 4.50 -> 5.00s, next line at 5.20s (gap 0.20s < 0.45s -> must NOT extend)
    m3 = (t >= 4.50) & (t <= 5.20)
    audio[m3] = _harmonic_tone(t[m3] - 4.50, f0=392.0, amp=0.25)

    wav = _write_mono_wav(tmp_path / "vocals.wav", audio, sr)
    entries = [
        {"text": "あいう", "start": 0.50, "end": 1.20, "chars": [(0.50, 0.75), (0.75, 0.95), (0.95, 1.20)]},
        {"text": "えお", "start": 3.50, "end": 4.00, "chars": [(3.50, 3.75), (3.75, 4.00)]},
        {"text": "かき", "start": 4.50, "end": 5.00, "chars": [(4.50, 4.75), (4.75, 5.00)]},
        {"text": "くけ", "start": 5.20, "end": 5.80, "chars": [(5.20, 5.50), (5.50, 5.80)]},
    ]

    stats = kp.extend_sustained_vocal_tails(entries, wav)
    assert stats["enabled"] is True
    assert stats["extended_lines"] == 2
    assert stats["avg_extend_sec"] > 0.3

    # Line 1 extended cleanly to ~2.10s (within 60ms)
    assert 2.04 <= entries[0]["end"] <= 2.14
    assert entries[0]["chars"][-1] == (0.95, entries[0]["end"])

    # Line 2 strictly capped at next_start - 0.08s = 4.42s
    assert 4.36 <= entries[1]["end"] <= 4.42 + 1e-6
    assert entries[1]["end"] <= entries[2]["start"] - 0.08 + 1e-6

    # Line 3 gap (0.20s < 0.45s) untouched
    assert entries[2]["end"] == pytest.approx(5.00)


def test_extend_sustained_vocal_tails_rejects_white_noise_and_decaying_reverb(tmp_path):
    sr = 16000
    dur = 7.0
    rng = np.random.default_rng(42)
    t = np.arange(int(sr * dur), dtype=np.float64) / sr
    audio = np.zeros_like(t, dtype=np.float32)

    # Line 1: clean vocal 0.50 -> 1.20s followed immediately by loud white noise / breath 1.20 -> 2.40s
    m1 = (t >= 0.50) & (t <= 1.20)
    audio[m1] = _harmonic_tone(t[m1] - 0.50, f0=310.0, amp=0.28)
    m_noise = (t > 1.20) & (t <= 2.40)
    audio[m_noise] = rng.normal(0.0, 0.14, size=int(np.sum(m_noise))).astype(np.float32)

    # Line 2: clean vocal 3.00 -> 3.60s followed by exponentially decaying diffuse reverb tail 3.60 -> 5.00s
    m2 = (t >= 3.00) & (t <= 3.60)
    audio[m2] = _harmonic_tone(t[m2] - 3.00, f0=350.0, amp=0.30)
    m_rev = (t > 3.60) & (t <= 5.00)
    dt = t[m_rev] - 3.60
    # Diffuse reverb: rapid decay + random-phase reflections
    reverb = np.exp(-dt / 0.12) * rng.normal(0.0, 0.12, size=len(dt))
    audio[m_rev] = reverb.astype(np.float32)

    wav = _write_mono_wav(tmp_path / "noise_reverb.wav", audio, sr)
    entries = [
        {"text": "あいう", "start": 0.50, "end": 1.20, "chars": [(0.50, 0.75), (0.75, 0.95), (0.95, 1.20)]},
        {"text": "えおか", "start": 3.00, "end": 3.60, "chars": [(3.00, 3.20), (3.20, 3.40), (3.40, 3.60)]},
    ]

    stats = kp.extend_sustained_vocal_tails(entries, wav)
    assert stats["extended_lines"] == 0
    assert entries[0]["end"] == pytest.approx(1.20)
    assert entries[1]["end"] == pytest.approx(3.60)


def test_extend_sustained_vocal_tails_enforces_max_extend_cap_and_skips_smoothed(tmp_path):
    sr = 16000
    dur = 10.0
    t = np.arange(int(sr * dur), dtype=np.float64) / sr
    audio = np.zeros_like(t, dtype=np.float32)

    # Continuous 5s sustained tone 0.50 -> 5.50s (aligner cut at 1.00s -> max extend 2.5s => <= 3.50s)
    m1 = (t >= 0.50) & (t <= 5.50)
    audio[m1] = _harmonic_tone(t[m1] - 0.50, f0=330.0, amp=0.25)

    # Smoothed line 6.00 -> 8.00s -> must be skipped
    m2 = (t >= 6.00) & (t <= 8.00)
    audio[m2] = _harmonic_tone(t[m2] - 6.00, f0=330.0, amp=0.25)

    wav = _write_mono_wav(tmp_path / "long.wav", audio, sr)
    entries = [
        {"text": "ああ", "start": 0.50, "end": 1.00, "chars": [(0.50, 0.75), (0.75, 1.00)]},
        {"text": "いい", "start": 6.00, "end": 6.50, "chars": [(6.00, 6.25), (6.25, 6.50)], "_sweep_smoothed": True},
    ]

    stats = kp.extend_sustained_vocal_tails(entries, wav, max_extend=2.5)
    assert stats["extended_lines"] == 1
    assert 3.40 <= entries[0]["end"] <= 3.50 + 1e-6
    assert entries[1]["end"] == pytest.approx(6.50)


# ---------------------------------------------------------------- 2. Optional --bilingual mode


def test_bilingual_cli_defaults_false_and_tail_extend_defaults_true():
    ns_kp = kp.build_parser().parse_args(["Demo"])
    assert ns_kp.bilingual is False
    assert ns_kp.tail_extend is True

    ns_kp_flags = kp.build_parser().parse_args(["Demo", "--bilingual", "--no-tail-extend"])
    assert ns_kp_flags.bilingual is True
    assert ns_kp_flags.tail_extend is False

    ns_auto = auto_ktv.build_parser().parse_args(["Demo"])
    assert ns_auto.bilingual is False
    assert ns_auto.tail_extend is True

    ns_auto_flags = auto_ktv.build_parser().parse_args(["Demo", "--bilingual", "--no-tail-extend"])
    assert ns_auto_flags.bilingual is True
    assert ns_auto_flags.tail_extend is False


def test_netease_tlyric_timestamp_pairing_only_when_bilingual_enabled(monkeypatch):
    raw_orig = "\n".join([
        "[00:00.00]作词：测试作者",
        "[00:10.00]夜空を見上げて君を想う",
        "[00:15.20]遠い記憶が胸を叩く",
        "[00:20.50]風が運ぶ優しいメロディ",
        "[00:26.00]涙の跡を照らす星屑",
        "[00:31.50]もう一度だけ手を繋ぎたい",
        "[00:37.00]終わらない夢の中で歌う",
    ])
    raw_tlyric = "\n".join([
        "[00:00.00]翻译：某字幕组",
        "[00:10.05]仰望夜空思念着你",
        "[00:15.20]遥远的记忆叩击心扉",
        "[00:20.60]微风捎来温柔的旋律",
        "[00:26.00]星尘照亮泪水的痕迹",
        "[00:31.40]好想再一次牵起你的手",
        "[00:37.00]在永不终结的梦中歌唱",
    ])

    monkeypatch.setattr(
        kp,
        "_netease_search",
        lambda q, **kw: [{"id": 12345, "name": "夜空の歌", "artists": ["テスト歌手"], "duration": 210.0}],
    )
    called_tlyric = {"count": 0}

    def fake_fetch_only(song_id, **kw):
        return raw_orig

    def fake_fetch_with_tlyric(song_id, **kw):
        called_tlyric["count"] += 1
        return raw_orig, raw_tlyric

    monkeypatch.setattr(kp, "_netease_fetch_lyric", fake_fetch_only)
    monkeypatch.setattr(kp, "_netease_fetch_lyric_with_tlyric", fake_fetch_with_tlyric)

    # Default include_translation=False: untouched single-language behavior
    lines_mono, meta_mono = kp.pick_netease_lyrics("テスト歌手 - 夜空の歌", 210.0, language="ja", include_translation=False)
    assert len(lines_mono) == 6
    assert "lrc_trans" not in meta_mono
    assert called_tlyric["count"] == 0

    # include_translation=True: tlyric fetched and timestamp-paired (credit line stripped)
    lines_bi, meta_bi = kp.pick_netease_lyrics("テスト歌手 - 夜空の歌", 210.0, language="ja", include_translation=True)
    assert called_tlyric["count"] == 1
    assert lines_bi == lines_mono
    assert meta_bi["lrc_trans"] == [
        "仰望夜空思念着你",
        "遥远的记忆叩击心扉",
        "微风捎来温柔的旋律",
        "星尘照亮泪水的痕迹",
        "好想再一次牵起你的手",
        "在永不终结的梦中歌唱",
    ]


def test_extract_bilingual_translations_from_same_ts_and_alternating_lrc():
    # 1) Same-timestamp JA + EN pairs
    same_ts_lines = [
        "君と歩いた夏の道", "The summer road I walked with you",
        "風がそっと頬を撫でる", "The wind gently brushes my cheek",
        "忘れないよあの約束", "I won't forget that promise",
        "また会える日を信じて", "Believing in the day we meet again",
    ]
    same_ts_starts = [10.0, 10.05, 15.0, 15.0, 20.0, 20.08, 25.0, 25.0]
    pri, starts, trans, cnt = kp.extract_bilingual_translations(same_ts_lines, starts=same_ts_starts, language="ja")
    assert cnt == 4
    assert pri == ["君と歩いた夏の道", "風がそっと頬を撫でる", "忘れないよあの約束", "また会える日を信じて"]
    assert starts == [10.0, 15.0, 20.0, 25.0]
    assert trans == [
        "The summer road I walked with you",
        "The wind gently brushes my cheek",
        "I won't forget that promise",
        "Believing in the day we meet again",
    ]

    # 2) Alternating JA / ZH lines (no timestamps)
    alt_lines = [
        "君と歩いた夏の道", "和你一起走过的夏日道路",
        "風がそっと頬を撫でる", "微风轻轻抚过脸颊",
        "忘れないよあの約束", "不会忘记那个约定",
        "また会える日を信じて", "相信重逢的那一天",
        "遠く離れた空の下", "在遥远分离的天空下",
    ]
    pri2, _, trans2, cnt2 = kp.extract_bilingual_translations(alt_lines, language="ja")
    assert cnt2 == 5
    assert len(pri2) == 5
    assert trans2 == ["和你一起走过的夏日道路", "微风轻轻抚过脸颊", "不会忘记那个约定", "相信重逢的那一天", "在遥远分离的天空下"]


def test_build_ass_bilingual_trans_track_and_default_off_isolation():
    entries = [
        {
            "text": "夜空を見上げて",
            "trans": "仰望夜空",
            "start": 10.0,
            "end": 12.0,
            "chars": [(10.0 + i * 0.28, 10.0 + (i + 1) * 0.28) for i in range(7)],
            "_ctc_timed": True,
        },
        {
            "text": "君を想うよ",
            "trans": "思念着你",
            "start": 12.05,
            "end": 14.0,
            "chars": [(12.05 + i * 0.38, 12.05 + (i + 1) * 0.38) for i in range(5)],
            "_ctc_timed": True,
        },
    ]

    # Default bilingual_track=False: zero Trans style or Dialogue even if trans is populated
    ass_off = kp.build_ass(
        [dict(e) for e in entries],
        mode="alternating",
        font="SimHei",
        font_size=68,
        lead=1.2,
        title="Demo",
        bilingual_track=False,
    )
    assert "Style: Trans," not in ass_off
    assert ",Trans," not in ass_off
    kp.validate_ass_invariants([dict(e) for e in entries], ass_off)

    # Enabled bilingual_track=True: emits Style: Trans & non-overlapping static Trans events
    entries_on = [dict(e) for e in entries]
    ass_on = kp.build_ass(
        entries_on,
        mode="alternating",
        font="SimHei",
        font_size=68,
        lead=1.2,
        title="Demo",
        bilingual_track=True,
    )
    assert "Style: Trans," in ass_on
    trans_dialogues = [ln for ln in ass_on.splitlines() if ln.startswith("Dialogue:") and ",Trans," in ln]
    assert len(trans_dialogues) == 2
    for ln in trans_dialogues:
        assert not re.search(r"\\[kK][fF]?\d+", ln)
        assert r"\pos(960,1036)" in ln
    assert "仰望夜空" in trans_dialogues[0]
    assert "思念着你" in trans_dialogues[1]
    kp.validate_ass_invariants(entries_on, ass_on)


def test_pipeline_bilingual_never_feeds_translation_to_aligner_and_records_meta(tmp_path, monkeypatch):
    sr = 16000
    dur = 30.0
    t = np.arange(int(sr * dur), dtype=np.float64) / sr
    audio = np.zeros_like(t, dtype=np.float32)
    for s0, s1 in [(2.0, 4.5), (5.0, 7.0), (8.0, 10.0), (11.0, 13.0), (14.0, 16.0), (17.0, 19.0)]:
        m = (t >= s0) & (t <= s1)
        audio[m] = _harmonic_tone(t[m] - s0, f0=330.0, amp=0.25)

    wav_src = _write_mono_wav(tmp_path / "vocals_src.wav", audio, sr)
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"fake-mp4")
    outdir = tmp_path / "out"

    monkeypatch.setattr(kp, "require_tool", lambda name, *a, **kw: f"/bin/{name}")
    monkeypatch.setattr(kp, "probe_duration", lambda _ffprobe, _v: dur)
    monkeypatch.setattr(kp, "probe_video_resolution", lambda _ffprobe, _v: (1920, 1080))
    monkeypatch.setattr(kp, "extract_wav", lambda _ffmpeg, _v, wav: wav.write_bytes(wav_src.read_bytes()))
    monkeypatch.setattr(kp, "separate_vocals", lambda wav, *_a, **_kw: wav)
    monkeypatch.setattr(kp, "load_asr", lambda *a, **kw: object())
    monkeypatch.setattr(kp, "transcribe_audio", lambda *a, **kw: SimpleNamespace(language="ja", segments=[]))
    monkeypatch.setattr(kp, "merge_segments_into_lines", lambda _segs: [{"start": 2.0, "end": 4.0, "text": "夜空を見上げて"}])
    monkeypatch.setattr(kp, "pick_lrc_text", lambda *a, **kw: (None, None))

    ja_lines = [
        "夜空を見上げて",
        "遠い記憶を辿る",
        "風が頬を撫でる",
        "涙の跡が光る",
        "手を繋いで歩く",
        "終わらない夢へ",
    ]
    zh_trans = [
        "仰望夜空",
        "追寻遥远记忆",
        "微风轻抚脸颊",
        "泪痕闪烁微光",
        "牵手一同前行",
        "奔向无尽之梦",
    ]
    starts = [2.0, 5.0, 8.0, 11.0, 14.0, 17.0]

    monkeypatch.setattr(
        kp,
        "pick_netease_lyrics",
        lambda *a, include_translation=False, **kw: (
            list(ja_lines),
            {
                "source": "netease/999/demo",
                "language": "ja",
                "lrc_starts": list(starts),
                **({"lrc_trans": list(zh_trans)} if include_translation else {}),
            },
        ),
    )

    seen_align_inputs = []

    def fake_align_lyrics(fixed_in, *_a, **_kw):
        seen_align_inputs.extend(fixed_in)
        out = []
        for idx, row in enumerate(fixed_in):
            # Aligner must NEVER receive translation text
            assert "trans" not in row
            assert all(tr not in row["text"] for tr in zh_trans)
            s0 = starts[idx]
            # Deliberately cut line 0 early at 3.8s while vocal tone sustains to 4.5s
            e0 = 3.8 if idx == 0 else s0 + 1.8
            txt = row["text"]
            step = (e0 - s0) / max(1, len(txt))
            out.append({
                **row,
                "start": s0,
                "end": e0,
                "chars": [(s0 + j * step, s0 + (j + 1) * step) for j in range(len(txt))],
                "_word_timed": True,
                "_ctc_timed": True,
                "_boundary_refined": True,
            })
        return out

    import ja_ctc
    monkeypatch.setattr(ja_ctc, "align_lyrics", fake_align_lyrics)
    monkeypatch.setattr(kp, "calibrate_font_scale", lambda *a, **kw: 1.0)

    args = kp.build_parser().parse_args([
        "テスト - 夜空",
        "--video", str(video),
        "--outdir", str(outdir),
        "--offline-text",
        "--bilingual",
        "--ass-only",
    ])
    summary = kp._pipeline(args, budget=kp.ApiBudget(limit=0))

    assert len(seen_align_inputs) == 6
    assert summary["bilingual_enabled"] is True
    assert summary["bilingual_lines_count"] == 6
    assert summary["vocal_tail_extend"]["enabled"] is True
    assert summary["vocal_tail_extend"]["extended_lines"] >= 1
    assert summary["timeline_warnings"] == []

    meta_json = json.loads((outdir / "work" / "meta.json").read_text(encoding="utf-8"))
    assert meta_json["bilingual_enabled"] is True
    assert meta_json["bilingual_lines_count"] == 6
    assert meta_json["vocal_tail_extend"]["extended_lines"] >= 1
    assert meta_json["vocal_tail_extend"]["avg_extend_sec"] > 0.0

    ass_text = (outdir / "work" / "ktv.ass").read_text(encoding="utf-8-sig")
    assert "Style: Trans," in ass_text
    assert sum(1 for ln in ass_text.splitlines() if ln.startswith("Dialogue:") and ",Trans," in ln) == 6
