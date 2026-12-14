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
    for allowed in ("lrclib", "netease", "manual", "video_cc", "video_desc"):
        assert bili_dedup.check_auto_upload_eligibility(
            lyrics_source=allowed, alignment="mms_fa", timeline_warnings=0,
        ) == (None, "")


def _run_mocked_pipeline(monkeypatch, tmp_path, *, manual_lyrics=None, lrc_hit=None, netease_hit=None, video_hit=None, qwen_hit=None):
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

    def fake_netease(*a, **kw):
        order.append("netease")
        return netease_hit if netease_hit else (None, None)

    def fake_video(*a, **kw):
        order.append("video_cc_desc")
        return video_hit if video_hit else (None, None, "")

    def fake_qwen(*a, **kw):
        order.append("qwen3_asr")
        return qwen_hit

    monkeypatch.setattr(kp, "pick_lrc_text", fake_lrc)
    monkeypatch.setattr(kp, "pick_netease_lyrics", fake_netease)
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

    # 顺位 2a：LRCLIB 命中时，不走网易云 / 视频 CC / Qwen3-ASR
    s2, m2, o2 = _run_mocked_pipeline(
        monkeypatch, tmp_path / "t2",
        lrc_hit=(sample_lines, {"source": "100/Test", "language": "en"}),
    )
    assert s2["lyrics_source"] == "lrclib" and m2["lyrics_source"] == "lrclib"
    assert o2 == ["lrclib"]

    # 顺位 2b：LRCLIB 未命中 → 网易云命中，不走视频 CC/简介 或 Qwen3-ASR
    s2b, m2b, o2b = _run_mocked_pipeline(
        monkeypatch, tmp_path / "t2b",
        netease_hit=(sample_lines, {"source": "netease/12345/Test", "language": "en", "lrc_starts": [i * 3.0 for i in range(8)]}),
    )
    assert s2b["lyrics_source"] == "netease" and m2b["lyrics_source"] == "netease"
    assert o2b == ["lrclib", "netease"]

    # 顺位 3：LRCLIB + 网易云均未命中 → 视频 CC 软字幕命中，不走 Qwen3-ASR
    s3, m3, o3 = _run_mocked_pipeline(
        monkeypatch, tmp_path / "t3",
        video_hit=(sample_lines, {"source": "video_cc/en", "language": "en", "lrc_starts": [i * 3.0 for i in range(8)]}, "video_cc"),
    )
    assert s3["lyrics_source"] == "video_cc" and m3["lyrics_source"] == "video_cc"
    assert o3 == ["lrclib", "netease", "video_cc_desc"]

    # 顺位 4a：前 3 顺位全未命中 → 调用 Qwen3-ASR，meta.json 记录 lyrics_source="qwen3_asr"
    qwen_lines = [{"text": ln, "start": i * 3.0, "end": i * 3.0 + 2.5, "language": "en"} for i, ln in enumerate(sample_lines, 1)]
    s4, m4, o4 = _run_mocked_pipeline(
        monkeypatch, tmp_path / "t4",
        qwen_hit={"lines": qwen_lines, "language": "en", "segments_count": 4, "peak_vram_mb": 4600.0, "elapsed_sec": 3.0},
    )
    assert s4["lyrics_source"] == "qwen3_asr" and m4["lyrics_source"] == "qwen3_asr"
    assert o4 == ["lrclib", "netease", "video_cc_desc", "qwen3_asr"]

    # 顺位 4b：Qwen3-ASR 不可用返回 None → 优雅回退原有 Whisper (lyrics_source="asr")
    s5, m5, o5 = _run_mocked_pipeline(monkeypatch, tmp_path / "t5", qwen_hit=None)
    assert s5["lyrics_source"] == "asr" and m5["lyrics_source"] == "asr"
    assert o5 == ["lrclib", "netease", "video_cc_desc", "qwen3_asr"]


def test_bilingual_translation_filter_handles_same_ts_alternating_blocks_and_preserves_jpop_hooks():
    # 1) 同时间戳（间隔 <= 0.15s）日英双语 LRC/CC 去重
    same_ts_lines = [
        "振り返る道 遠くの空も透き通る鮮やかさで",
        "Looking back at the road, the distant sky is clear and vivid",
        "明日へ進む先も 悲しみと不安交差する日も",
        "Even on the path to tomorrow, even when sadness and anxiety cross",
        "隣にいるよ どんな時も 手を取り合って",
        "I am right next to you, holding hands at any time",
        "君と僕 すべてが宝物",
        "You and me, everything is a treasure",
    ]
    same_ts_starts = [10.0, 10.0, 15.2, 15.30, 20.5, 20.55, 25.0, 25.0]
    cleaned, cleaned_starts, dropped = kp.filter_bilingual_translation_lines(
        same_ts_lines, starts=same_ts_starts, language="ja"
    )
    assert dropped == 4
    assert len(cleaned) == 4 and len(cleaned_starts) == 4
    assert cleaned[0].startswith("振り返る道") and cleaned[-1].startswith("君と僕")
    assert cleaned_starts == [10.0, 15.2, 20.5, 25.0]

    # 2) 无时间戳交替日英双语 CC/简介（一行日语一行英文）
    alt_lines = [
        "夜空に浮かぶ星を見上げて",
        "Looking up at the stars floating in the night sky",
        "君の声を思い出していた",
        "I was remembering your voice",
        "遠い街の灯りが揺れる",
        "The lights of the distant town are swaying",
        "この手を伸ばせば届くかな",
        "If I reach out this hand, will it reach you",
        "変わらない想いを胸に抱いて",
        "Holding unchanging feelings in my chest",
    ]
    c_alt, _, d_alt = kp.filter_bilingual_translation_lines(alt_lines, language="ja")
    assert d_alt == 5 and len(c_alt) == 5
    assert all(not ln.isascii() for ln in c_alt)

    # 3) 整段日语后紧跟整段英文翻译（YouTube 简介常见双语段落）
    ja_block = [
        "夜空に浮かぶ星を見上げて",
        "君の声を思い出していた",
        "遠い街の灯りが揺れる",
        "この手を伸ばせば届くかな",
        "変わらない想いを胸に抱いて",
        "明日へと歩いていくよ",
    ]
    en_block = [
        "Looking up at the stars in the night sky",
        "I kept remembering your gentle voice",
        "The lights of the faraway town sway",
        "Will it reach if I stretch out my hand",
        "Holding these unchanging feelings close",
        "I will keep walking toward tomorrow",
    ]
    c_blk, _, d_blk = kp.filter_bilingual_translation_lines(ja_block + en_block, language="ja")
    assert d_blk == 6 and c_blk == ja_block

    # 4) 正常 J-Pop 零星夹杂英文副歌短句绝不误删
    jpop_lines = [
        "努力 未来 a beautiful star",
        "ランドリー今日はガラ空きでラッキーデイ",
        "かったりい油汚れもこれでバイバイ",
        "誰だ誰だ頭の中呼びかける声は",
        "あれが欲しいこれが欲しいと歌っている",
        "幸せになりたい楽して生きていたい",
        "この手に掴みたいあなたのその胸の中",
        "Oh yeah let's go!",
        "ハッピーで埋め尽くしてレストインピースまで行こうぜ",
        "いつか見た地獄もいいところ愛をばら撒いて",
        "アイラブユー貶してくれ全部奪って笑ってくれマイハニー",
        "Baby hold my hand",
        "努力 未来 a beautiful star",
        "なんか忘れちゃってんだ",
    ]
    c_jpop, _, d_jpop = kp.filter_bilingual_translation_lines(jpop_lines, language="ja")
    assert d_jpop == 0 and c_jpop == jpop_lines


def test_qwen3_lang_hint_and_description_tracklist_rejection():
    ja_rough = [
        {"text": "お手をなでてゆく"},
        {"text": "すっと心地よい風"},
        {"text": "振り返る道 遠くの空も透き通る鮮やかさで"},
        {"text": "はじめて尽くしだよ"},
    ]
    assert kp._infer_qwen3_language_hint(ja_rough, fallback_lang="en") == "ja"

    # Whisper 陷入重复幻觉时放手让 Qwen3 自动检测语种
    stuck_rough = [{"text": "《流氓隊合作》"}] * 8 + [{"text": "今天演出"}] * 2
    assert kp._infer_qwen3_language_hint(stuck_rough, fallback_lang="zh") == ""

    # 简介里 CD 曲目表不得被误判成歌词
    cd_tracklist = """
<収録内容>
CD2枚組 新曲1曲を含む計31曲収録
【disc1 「white wind」】
1 colorless wind / TVアニメ『sola』OPテーマ
2 見上げるあの空で / TVアニメ『sola』グランドEDテーマ
3 宵待雨月 / TVアニメ『sola』イメージソング
4 残酷よ希望となれ / TVアニメ『アイドルマスター』挿入歌
5 未来を開く鍵 / ゲーム主題歌
6 優しい雨 / エンディングテーマ
7 光の道 / オープニングテーマ
8 夢の続き / イメージソング
9 遠い記憶 / 挿入歌
10 最後の歌 / 主題歌
"""
    assert kp.extract_lyrics_from_description(cd_tracklist, language="ja") == []


def test_build_ass_guarantees_zero_same_track_overlap():
    # 故意构造同轨（i=0 与 i=2 都在 KTV_UP，i=1 与 i=3 都在 KTV_DOWN）发生时间重叠的极端输入
    entries = [
        {"text": "第一句上轨超长", "trans": "", "start": 10.0, "end": 12.8, "chars": [(10.0, 12.8)] * 7},
        {"text": "第二句下轨", "trans": "", "start": 10.5, "end": 12.5, "chars": [(10.5, 12.5)] * 5},
        {"text": "第三句上轨紧贴", "trans": "", "start": 12.2, "end": 14.0, "chars": [(12.2, 14.0)] * 7},
        {"text": "第四句下轨紧贴", "trans": "", "start": 12.3, "end": 14.5, "chars": [(12.3, 14.5)] * 7},
    ]
    ass = kp.build_ass(entries, mode="alternating", font="SimHei", font_size=56, lead=0.6, title="overlap-test")
    by_style: dict[str, list[tuple[float, float]]] = {}
    for ln in ass.splitlines():
        if not ln.startswith("Dialogue:"):
            continue
        parts = ln.split(",", 9)
        style = parts[3].strip()
        if style in {"KTV_UP", "KTV_DOWN"}:
            by_style.setdefault(style, []).append((kp._parse_ass_ts(parts[1]), kp._parse_ass_ts(parts[2])))
    for style, spans in by_style.items():
        spans.sort()
        for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
            assert e1 <= s2 + 1e-6, f"{style} overlap detected: {s1}-{e1} vs {s2}-{e2}"


def test_netease_candidate_scoring_credit_stripping_instrumental_and_bilingual_filter(monkeypatch):
    # 1) 精准命中：歌名+歌手+时长吻合
    good = {"id": 1450716116, "name": "宝物", "artists": ["大島はるな"], "duration": 274.0}
    sc_good = kp.score_netease_candidate(good, song="大島はるな 宝物", duration=272.0)
    assert sc_good is not None and sc_good >= 0.90

    # 2) 伴奏 / off vocal 拒收
    off_vocal = {"id": 1450709766, "name": "宝物 (off vocal ver.)", "artists": ["大島はるな"], "duration": 274.0}
    assert kp.score_netease_candidate(off_vocal, song="大島はるな 宝物", duration=272.0) is None

    # 3) 时长严重不符拒收
    wrong_dur = {"id": 999, "name": "宝物", "artists": ["大島はるな"], "duration": 140.0}
    assert kp.score_netease_candidate(wrong_dur, song="大島はるな 宝物", duration=272.0) is None

    # 4) 无关歌曲/错歌手拒收（如 結城アイラ 未来を開く鍵 绝不能匹配到 未来を開いて - 梶浦由記 或 眠りたい人のサプリ音楽）
    wrong1 = {"id": 30413480, "name": "未来を開いて", "artists": ["梶浦由記"], "duration": 122.1}
    wrong2 = {"id": 3334324124, "name": "未来を開く黄金の鍵", "artists": ["眠りたい人のサプリ音楽"], "duration": 250.0}
    assert kp.score_netease_candidate(wrong1, song="結城アイラ 未来を開く鍵", duration=250.0) is None
    assert kp.score_netease_candidate(wrong2, song="結城アイラ 未来を開く鍵", duration=250.0) is None

    # 5) 纯音乐拒收
    assert kp.parse_netease_lyric("[00:00.00]纯音乐，请欣赏") == ([], None)

    # 6) 作词/作曲/编曲/JSON头部清洗 + 同时间戳双语过滤（支持 LRC 与纯文本）
    raw_lrc = """
{"t":0,"c":[{"tx":"作词: "},{"tx":"solfa"}]}
[00:00.00] 作词 : solfa
[00:01.00] 作曲 : ウミガメ
[00:02.00] 编曲 : ウミガメ
[00:03.00] Lyricist: solfa
[00:16.00]おでこを撫でていく
[00:16.00]Brushing gently across my forehead
[00:22.00]すっと、心地良い風
[00:22.05]A cool and comforting breeze
[00:27.00]振り返る道
[00:30.00]遠くの空も透き通る鮮やかさで
[00:41.00]初めてづくしだよ
[00:48.00]明日へ進む先も
"""
    lines, starts = kp.parse_netease_lyric(raw_lrc, language="ja")
    assert len(lines) == 6 and starts == [16.0, 22.0, 27.0, 30.0, 41.0, 48.0]
    assert lines[0] == "おでこを撫でていく"
    assert not any("作词" in ln or "作曲" in ln or "Lyricist" in ln or "Brushing" in ln for ln in lines)

    # 7) 无时间戳纯文本歌词也能解析
    plain = "\n".join([
        "作词：测试",
        "作曲：测试",
        "故事的小黄花 从出生那年就飘着",
        "童年的荡秋千 随记忆一直晃到现在",
        "吹着前奏望着天空 我想起花瓣试着掉落",
        "为你翘课的那一天 花落的那一天",
        "教室的那一间 我怎么看不见",
        "消失的下雨天 我好想再淋一遍",
    ])
    p_lines, p_starts = kp.parse_netease_lyric(plain, language="zh")
    assert len(p_lines) == 6 and p_starts is None
    assert p_lines[0].startswith("故事的小黄花")

    # 8) pick_netease_lyrics 端到端 mock 命中
    monkeypatch.setattr(kp, "_netease_search", lambda q, **kw: [off_vocal, good])
    monkeypatch.setattr(kp, "_netease_fetch_lyric", lambda sid, **kw: raw_lrc if sid == 1450716116 else "")
    picked_lines, picked_meta = kp.pick_netease_lyrics("大島はるな 宝物", 272.0, language="ja")
    assert picked_lines is not None and len(picked_lines) == 6
    assert picked_meta["source"].startswith("netease/1450716116/")
    assert picked_meta["artist"] == "大島はるな" and picked_meta["track"] == "宝物"

