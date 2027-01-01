#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for Bilibili channel dedup, auto-upload guardrails, and staggered scheduling."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

import auto_ktv
import bili_dedup
import ktv_pipeline as kp


def test_strip_ktv_suffixes_and_normalize_song_key():
    assert bili_dedup.normalize_song_key("Man in the Mirror 逐字扫色字幕") == "maninthemirror"
    assert bili_dedup.normalize_song_key("Michael Jackson - Man in the Mirror | KTV逐字扫色字幕") == "michaeljacksonmaninthemirror"
    assert bili_dedup.normalize_song_key("米津玄師 Lemon｜逐字扫色 KTV 字幕（汉字注音）") == "米津玄師lemon"
    assert bili_dedup.normalize_song_key("周杰倫 晴天｜逐字扫色 KTV 字幕（汉字注音）") == "周杰倫晴天"
    assert bili_dedup.normalize_song_key("【KTV】ビビデバ (Official Video)") == "ビビデバ"
    assert bili_dedup.normalize_song_key("ビビデバ 逐字扫色字幕") == "ビビデバ"
    assert bili_dedup.extract_video_id("https://www.youtube.com/watch?v=8ZP5eqm4JqM&t=5") == "yt:8ZP5eqm4JqM"
    assert bili_dedup.extract_video_id("https://youtu.be/8ZP5eqm4JqM") == "yt:8ZP5eqm4JqM"
    assert bili_dedup.extract_video_id("https://www.bilibili.com/video/BV147ywzyEjE/") == "bili:BV147ywzyEjE"
    assert bili_dedup.is_bilibili_source_url("https://www.bilibili.com/video/BV147ywzyEjE") is True
    assert bili_dedup.is_bilibili_source_url("https://b23.tv/abc123") is True
    assert bili_dedup.is_bilibili_source_url("https://www.youtube.com/watch?v=8ZP5eqm4JqM") is False


def test_ledger_sync_ttl_merge_and_duplicate_matching(tmp_path):
    ledger_path = tmp_path / "bilibili_uploaded.json"
    calls = []

    def fake_fetcher(_cookie):
        calls.append(1)
        return {
            "mid": 123456,
            "sync_source": "channel_member",
            "items": [
                {
                    "bvid": "BV1eYC2zEEr5",
                    "title": "ビビデバ 逐字扫色字幕",
                    "song_key": bili_dedup.normalize_song_key("ビビデバ 逐字扫色字幕"),
                    "source_url": "https://www.youtube.com/watch?v=8ZP5eqm4JqM",
                    "video_id": "yt:8ZP5eqm4JqM",
                    "scheduled_at": 2_000_000_000,
                    "uploaded_at": 1_999_980_000,
                    "origin": "channel_member",
                },
                {
                    "bvid": "BV1yZCqz3ESF",
                    "title": "残酷な天使のテーゼ 高橋洋子 逐字扫色字幕",
                    "song_key": bili_dedup.normalize_song_key("残酷な天使のテーゼ 高橋洋子 逐字扫色字幕"),
                    "source_url": "",
                    "video_id": "",
                    "scheduled_at": 0,
                    "uploaded_at": 1_999_000_000,
                    "origin": "channel_member",
                },
            ],
        }

    # 1) 首次同步落盘，TTL 内复用不重拉
    ledger, warn = bili_dedup.sync_channel_ledger("cookies.json", ledger_path, ttl_sec=1800, now=10_000, fetcher=fake_fetcher)
    assert warn == "" and len(calls) == 1 and ledger_path.is_file()
    ledger2, warn2 = bili_dedup.sync_channel_ledger("cookies.json", ledger_path, ttl_sec=1800, now=10_500, fetcher=fake_fetcher)
    assert warn2 == "" and len(calls) == 1 and len(ledger2["channel_items"]) == 2

    # 2) 记录本地台账后合并查重
    bili_dedup.record_local_upload(
        ledger_path,
        song="Michael Jackson - Thriller",
        title="Michael Jackson - Thriller | KTV逐字扫色字幕",
        source_url="https://youtu.be/sOnqjkJTMaA",
        bvid="BV1abc123456",
        scheduled_at=2_000_005_000,
        uploaded_at=10_600,
        auto=True,
    )
    merged = bili_dedup.load_ledger(ledger_path)

    # 同源 video_id 命中（哪怕歌名写成英文 BIBBIDIBA）
    dup_vid = bili_dedup.find_duplicate(merged, song="BIBBIDIBA", title="BIBBIDIBA", source_url="https://youtu.be/8ZP5eqm4JqM")
    assert dup_vid is not None and dup_vid["matched_by"] == "video_id" and dup_vid["bvid"] == "BV1eYC2zEEr5"

    # 剥离固定后缀后同歌名命中
    dup_key = bili_dedup.find_duplicate(merged, song="ビビデバ", title="ビビデバ | KTV逐字扫色字幕", source_url="")
    assert dup_key is not None and dup_key["matched_by"] == "song_key"

    # 歌手/歌名调换词序命中
    dup_tok = bili_dedup.find_duplicate(merged, song="高橋洋子 残酷な天使のテーゼ", title="高橋洋子 残酷な天使のテーゼ", source_url="")
    assert dup_tok is not None and dup_tok["matched_by"] == "token_set" and dup_tok["bvid"] == "BV1yZCqz3ESF"

    # 本地台账命中
    dup_local = bili_dedup.find_duplicate(merged, song="Michael Jackson Thriller", title="Michael Jackson - Thriller", source_url="")
    assert dup_local is not None and dup_local["bvid"] == "BV1abc123456"

    # 未收录新歌不误报
    assert bili_dedup.find_duplicate(merged, song="周杰伦 稻香", title="周杰伦 稻香", source_url="https://youtu.be/sHD_z90ZKV0") is None


def test_fetch_channel_archives_falls_back_to_public_space(monkeypatch, tmp_path):
    cookie = tmp_path / "cookies.json"
    cookie.write_text(json.dumps({
        "cookie_info": {"cookies": [{"name": "SESSDATA", "value": "secret"}, {"name": "DedeUserID", "value": "42"}]},
        "token_info": {"mid": 42},
    }), encoding="utf-8")

    monkeypatch.setattr(bili_dedup, "_fetch_member_archives", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("blocked")))
    monkeypatch.setattr(bili_dedup, "_fetch_public_space_archives", lambda mid, *a, **kw: [
        {"bvid": "BV1pub123456", "title": "晴天 逐字扫色字幕", "song_key": "晴天", "source_url": "", "video_id": "", "scheduled_at": 0, "uploaded_at": 100, "origin": "channel_public"}
    ])

    res = bili_dedup.fetch_channel_archives(cookie)
    assert res["sync_source"] == "channel_public"
    assert res["mid"] == 42
    assert len(res["items"]) == 1 and res["items"][0]["bvid"] == "BV1pub123456"


def test_auto_upload_quality_gate_daily_limit_and_stagger():
    # 1) 质量门禁（允许 B 站源视频参与自动投稿，仍拦截 ASR / 非 MMS_FA / 有时间轴告警）
    assert bili_dedup.check_auto_upload_eligibility(
        lyrics_source="lrclib", alignment="mms_fa", timeline_warnings=0,
        source_url="https://www.youtube.com/watch?v=abc12345678",
    ) == (None, "")
    assert bili_dedup.check_auto_upload_eligibility(
        lyrics_source="lrclib", alignment="mms_fa", timeline_warnings=0,
        source_url="https://www.bilibili.com/video/BV1other12345",
    ) == (None, "")
    assert bili_dedup.check_auto_upload_eligibility(
        lyrics_source="lrclib", alignment="mms_fa", timeline_warnings=0,
        source_url="https://b23.tv/xyz999",
    ) == (None, "")
    assert bili_dedup.check_auto_upload_eligibility(
        lyrics_source="asr", alignment="mms_fa", timeline_warnings=0,
        source_url="https://www.youtube.com/watch?v=abc12345678",
    )[0] == "skipped_quality"
    assert bili_dedup.check_auto_upload_eligibility(
        lyrics_source="lrclib", alignment="stable_ts", timeline_warnings=0,
        source_url="https://www.youtube.com/watch?v=abc12345678",
    )[0] == "skipped_quality"
    assert bili_dedup.check_auto_upload_eligibility(
        lyrics_source="lrclib", alignment="mms_fa", timeline_warnings=2,
        source_url="https://www.youtube.com/watch?v=abc12345678",
    )[0] == "skipped_quality"

    # 2) 每日自动投稿计数（只计当天 auto=True）
    now_ts = time.time()
    ledger = {
        "channel_items": [
            {"scheduled_at": int(now_ts + 5 * 3600)},
        ],
        "local_uploads": [
            {"uploaded_at": int(now_ts - 60), "auto": True, "scheduled_at": int(now_ts + 5 * 3600 + 1800)},
            {"uploaded_at": int(now_ts - 120), "auto": False, "scheduled_at": 0},
            {"uploaded_at": int(now_ts - 48 * 3600), "auto": True, "scheduled_at": 0},
        ],
    }
    assert bili_dedup.count_daily_auto_uploads(ledger, now=now_ts) == 1

    # 3) 错峰排期：最低 4h05m；若已有更晚排期则顺延 >= 30 分钟
    empty_ts = bili_dedup.compute_staggered_schedule_ts({"channel_items": [], "local_uploads": []}, delay_hours=3, now=now_ts)
    assert empty_ts == int(now_ts) + bili_dedup.MIN_SCHEDULE_LEAD_SEC

    staggered = bili_dedup.compute_staggered_schedule_ts(ledger, delay_hours=3, now=now_ts)
    assert staggered == int(now_ts + 5 * 3600 + 1800) + bili_dedup.STAGGER_GAP_SEC


def _stub_run_song_env(monkeypatch, tmp_path, *, summary_overrides=None, source_url="https://www.youtube.com/watch?v=newVideo1234", upload_impl=None, channel_items=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    video = tmp_path / "src.mp4"
    video.write_bytes(b"video")
    ledger_path = tmp_path / "bilibili_uploaded.json"
    dummy_cookie = tmp_path / "dummy_cookies.json"
    dummy_cookie.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(kp, "default_biliup_cookie", lambda: str(dummy_cookie))
    monkeypatch.setattr(auto_ktv, "resolve_video", lambda song, args, budget: (video, source_url, False))
    monkeypatch.setattr(auto_ktv, "trim_downloads", lambda *a, **kw: None)

    def fake_pipeline(ns, *, budget):
        out_mp4 = Path(ns.outdir) / "raw.mp4"
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        out_mp4.write_bytes(b"rendered-mp4")
        cover = Path(ns.outdir) / "cover.jpg"
        cover.write_bytes(b"jpg")
        base = {
            "ok": True,
            "output": str(out_mp4),
            "cover": str(cover),
            "ass": str(Path(ns.outdir) / "ktv.ass"),
            "source": source_url,
            "lines": 40,
            "alignment": "mms_fa",
            "aligner_checkpoint": "models/song-mms-v4.pt",
            "lyrics_source": "lrclib",
            "warnings": [],
            "timeline_warnings": [],
            "alignment_fallback_reason": [],
            "bilibili_meta": {"title": ns.song, "tags": ["KTV"], "desc": "desc"},
        }
        if summary_overrides:
            base.update(summary_overrides)
        return base

    monkeypatch.setattr(kp, "pipeline", fake_pipeline)
    monkeypatch.setattr(
        bili_dedup,
        "fetch_channel_archives",
        lambda _cookie: {"mid": 99, "sync_source": "channel_member", "items": list(channel_items or [])},
    )
    upload_calls = []
    if upload_impl is None:
        def default_upload(*a, **kw):
            upload_calls.append(kw)
            return {"uploaded": True, "cmd": ["biliup"], "bvid": "BV1new123456", "scheduled_at": kw.get("dtime_ts") or 0}
        upload_impl = default_upload
    monkeypatch.setattr(kp, "upload_to_bilibili", upload_impl)
    return ledger_path, upload_calls


def test_auto_upload_bili_pipeline_gates_dedup_limit_and_error_isolation(monkeypatch, tmp_path):
    # 1) 满足全部质量门禁 → 自动错峰投稿，0 Token，写入台账
    ledger_path, calls = _stub_run_song_env(monkeypatch, tmp_path / "ok")
    args = auto_ktv.build_parser().parse_args([
        "New Song", "--offline-text", "--auto-upload-bili",
        "--outdir", str(tmp_path / "ok" / "out"),
        "--cache-downloads", str(tmp_path / "ok" / "dl"),
        "--bili-ledger", str(ledger_path),
    ])
    res = auto_ktv.run_song("New Song", args)
    assert res["ok"] is True
    assert res["api"]["calls"] == 0
    assert res["upload"]["upload_status"] == "uploaded"
    assert res["upload"]["bvid"] == "BV1new123456"
    assert len(calls) == 1 and calls[0]["dtime_ts"] >= int(time.time()) + bili_dedup.MIN_SCHEDULE_LEAD_SEC - 5

    # 2) 同一首歌再点 → 命中本地台账去重跳过
    res_dup = auto_ktv.run_song("New Song", args)
    assert res_dup["ok"] is True
    assert res_dup["upload"]["upload_status"] == "skipped_duplicate"
    assert res_dup["upload"]["duplicate_bvid"] == "BV1new123456"
    assert len(calls) == 1  # 未再次调用 biliup

    # 3) ASR 歌词 / 非 MMS_FA / 时间轴告警 → 质量门禁拦截（仍输出 MP4）
    for overrides, src, expected in [
        ({"lyrics_source": "asr"}, "https://youtu.be/aaa11111111", "skipped_quality"),
        ({"alignment": "stable_ts"}, "https://youtu.be/ccc33333333", "skipped_quality"),
        ({"timeline_warnings": ["warn1"]}, "https://youtu.be/bbb22222222", "skipped_quality"),
    ]:
        sub = tmp_path / expected / src[-6:]
        lp, sub_calls = _stub_run_song_env(monkeypatch, sub, summary_overrides=overrides, source_url=src)
        a = auto_ktv.build_parser().parse_args([
            "Gate Song", "--offline-text", "--auto-upload-bili",
            "--outdir", str(sub / "out"), "--cache-downloads", str(sub / "dl"), "--bili-ledger", str(lp),
        ])
        r = auto_ktv.run_song("Gate Song", a)
        assert r["ok"] is True and Path(r["output"]).is_file()
        assert r["upload"]["upload_status"] == expected
        assert len(sub_calls) == 0

    # 3b) B 站视频源允许自动投稿，但若命中自己频道已有同 BV 仍会被频道防重拦截
    bili_sub = tmp_path / "bili_src_ok"
    lp_bili, bili_calls = _stub_run_song_env(
        monkeypatch, bili_sub,
        source_url="https://www.bilibili.com/video/BV1src012345",
        channel_items=[{
            "bvid": "BV1own012345",
            "title": "频道旧歌 逐字扫色字幕",
            "song_key": "频道旧歌",
            "source_url": "",
            "video_id": "",
        }],
    )
    a_bili = auto_ktv.build_parser().parse_args([
        "Bili Source Song", "--offline-text", "--auto-upload-bili",
        "--outdir", str(bili_sub / "out"), "--cache-downloads", str(bili_sub / "dl"), "--bili-ledger", str(lp_bili),
    ])
    r_bili = auto_ktv.run_song("Bili Source Song", a_bili)
    assert r_bili["ok"] is True and r_bili["upload"]["upload_status"] == "uploaded"
    assert len(bili_calls) == 1
    # 再次点同一站内 BV 源，或直接点自己频道已有 BV，均命中防重跳过
    r_bili_dup = auto_ktv.run_song("Another Name Same Bili Source", a_bili)
    assert r_bili_dup["upload"]["upload_status"] == "skipped_duplicate"
    assert len(bili_calls) == 1
    assert bili_dedup.find_duplicate(
        bili_dedup.load_ledger(lp_bili),
        song="随便名字",
        title="随便名字",
        source_url="https://www.bilibili.com/video/BV1own012345",
    )["bvid"] == "BV1own012345"

    # 4) 每日上限拦截（使用步骤 1 已写入 1 条今日自动投稿的 ledger_path，换一首全新 YouTube 歌）
    _stub_run_song_env(monkeypatch, tmp_path / "cap", source_url="https://youtu.be/fresh9999999")
    monkeypatch.setenv("KTV_BILI_MAX_DAILY_UPLOADS", "1")
    res_cap = auto_ktv.run_song("Another Fresh Song", args)
    assert res_cap["ok"] is True
    assert res_cap["upload"]["upload_status"] == "skipped_daily_limit"
    monkeypatch.delenv("KTV_BILI_MAX_DAILY_UPLOADS", raising=False)

    # 5) B 站上传抛异常时绝不阻断 MP4 输出（upload_status == "upload_failed", ok == True）
    sub_err = tmp_path / "err"
    def boom(*a, **kw):
        raise kp.fail("cookie=secret expired")
    lp_err, _ = _stub_run_song_env(monkeypatch, sub_err, upload_impl=boom)
    a_err = auto_ktv.build_parser().parse_args([
        "Crash Safe Song", "--offline-text", "--auto-upload-bili",
        "--outdir", str(sub_err / "out"), "--cache-downloads", str(sub_err / "dl"), "--bili-ledger", str(lp_err),
    ])
    r_err = auto_ktv.run_song("Crash Safe Song", a_err)
    assert r_err["ok"] is True and Path(r_err["output"]).is_file()
    assert r_err["upload"]["upload_status"] == "upload_failed"
    summary_obj = auto_ktv.upload_summary(r_err["upload"])
    assert summary_obj["status"] == "upload_failed"
    assert "secret" not in json.dumps(summary_obj, ensure_ascii=False)


def test_manual_upload_also_respects_channel_dedup(monkeypatch, tmp_path):
    lp, calls = _stub_run_song_env(
        monkeypatch,
        tmp_path / "manual",
        source_url="https://www.youtube.com/watch?v=8ZP5eqm4JqM",
        channel_items=[{
            "bvid": "BV1eYC2zEEr5",
            "title": "ビビデバ 逐字扫色字幕",
            "song_key": "ビビデバ",
            "source_url": "https://www.youtube.com/watch?v=8ZP5eqm4JqM",
            "video_id": "yt:8ZP5eqm4JqM",
            "scheduled_at": 0,
            "uploaded_at": 1000,
        }],
    )
    args = auto_ktv.build_parser().parse_args([
        "ビビデバ", "--offline-text", "--upload",
        "--outdir", str(tmp_path / "manual" / "out"),
        "--cache-downloads", str(tmp_path / "manual" / "dl"),
        "--bili-ledger", str(lp),
    ])
    res = auto_ktv.run_song("ビビデバ", args)
    assert res["ok"] is True
    assert res["upload"]["upload_status"] == "skipped_duplicate"
    assert res["upload"]["duplicate_bvid"] == "BV1eYC2zEEr5"
    assert len(calls) == 0


def test_offline_default_bili_title_templates_tags_and_80char_cap(monkeypatch, tmp_path):
    # 1) 日语有歌手 / 无歌手
    ja_with_artist = kp.default_meta("米津玄師 - KICK BACK", "https://youtu.be/M2cckDmNLMI", language="ja")
    assert ja_with_artist["title"] == "【KTV字幕】KICK BACK - 米津玄師（逐字扫色·假名注音）"
    assert {"KTV字幕", "逐字歌词", "卡拉OK", "MV", "日文歌", "米津玄師"}.issubset(set(ja_with_artist["tags"]))

    ja_no_artist = kp.default_meta("ビビデバ", "", language="ja")
    assert ja_no_artist["title"] == "【KTV字幕】ビビデバ（逐字扫色·假名注音）"
    assert " - " not in ja_no_artist["title"]

    # 2) 中文有歌手 / 无歌手
    zh_with_artist = kp.default_meta("周杰伦 - 晴天", "", language="zh")
    assert zh_with_artist["title"] == "【KTV字幕】晴天 - 周杰伦（逐字扫色）"
    assert {"KTV字幕", "逐字歌词", "卡拉OK", "MV", "中文歌", "周杰伦"}.issubset(set(zh_with_artist["tags"]))

    zh_no_artist = kp.default_meta("晴天", "", language="zh")
    assert zh_no_artist["title"] == "【KTV字幕】晴天（逐字扫色）"
    assert " - " not in zh_no_artist["title"]

    # 3) 英文（含通过视频标题/频道补全歌手）与无歌手
    en_from_video = kp.default_meta(
        "Thriller", "https://youtu.be/sOnqjkJTMaA", language="en",
        video_title="Thriller (2003 Edit)", video_channel="Michael Jackson",
    )
    assert en_from_video["title"] == "【KTV字幕】Thriller - Michael Jackson（逐字扫色）"
    assert {"KTV字幕", "逐字歌词", "卡拉OK", "MV", "英文歌", "Michael Jackson"}.issubset(set(en_from_video["tags"]))

    en_no_artist = kp.default_meta("Man in the Mirror", "", language="en")
    assert en_no_artist["title"] == "【KTV字幕】Man in the Mirror（逐字扫色）"
    assert " - " not in en_no_artist["title"]

    # 4) 超长 80 字截断：保留前后缀完整且总长 <= 80
    long_track = "这是一个非常非常非常长到超出常规长度的测试歌曲主标题" * 3
    long_artist = "超级无敌特别长的联合演唱艺术家组合名字" * 2
    for lang, expected_suffix in [("ja", "（逐字扫色·假名注音）"), ("zh", "（逐字扫色）"), ("en", "（逐字扫色）")]:
        t_both = kp.format_offline_bili_title(long_track, long_artist, language=lang)
        assert len(t_both) <= 80
        assert t_both.startswith("【KTV字幕】") and t_both.endswith(expected_suffix)
        t_only = kp.format_offline_bili_title(long_track, "", language=lang)
        assert len(t_only) <= 80
        assert t_only.startswith("【KTV字幕】") and t_only.endswith(expected_suffix)
        assert " - " not in t_only

    # 5) 标签去重、数量 <= 10、单项长度 <= 20
    tags = kp.default_offline_tags(language="ja", artist=long_artist, track=long_track)
    assert len(tags) <= 10
    assert len(tags) == len({t.casefold() for t in tags})
    assert all(1 <= len(t) <= 20 for t in tags)

    # 6) auto_ktv 离线模式保留【KTV字幕】完整模板，不破坏 MP4 文件名
    lp, _ = _stub_run_song_env(
        monkeypatch, tmp_path / "title_keep",
        summary_overrides={"bilibili_meta": ja_with_artist},
    )
    args = auto_ktv.build_parser().parse_args([
        "米津玄師 - KICK BACK", "--offline-text",
        "--outdir", str(tmp_path / "title_keep" / "out"),
        "--cache-downloads", str(tmp_path / "title_keep" / "dl"),
        "--bili-ledger", str(lp),
    ])
    out = auto_ktv.run_song("米津玄師 - KICK BACK", args)
    assert out["title"] == "【KTV字幕】KICK BACK - 米津玄師（逐字扫色·假名注音）"
    assert Path(out["output"]).name.endswith("_KTV.mp4")


def test_bili_dedup_cross_format_new_and_old_titles():
    old_items = [
        {"bvid": "BV1eYC2zEEr5", "title": "ビビデバ 逐字扫色字幕", "song_key": bili_dedup.normalize_song_key("ビビデバ 逐字扫色字幕")},
        {"bvid": "BV1YqC2z1EeR", "title": "Man in the Mirror 逐字扫色字幕", "song_key": bili_dedup.normalize_song_key("Man in the Mirror 逐字扫色字幕")},
        {"bvid": "BV1RdCLzwER7", "title": "米津玄師 Lemon｜逐字扫色 KTV 字幕（汉字注音）", "song_key": bili_dedup.normalize_song_key("米津玄師 Lemon｜逐字扫色 KTV 字幕（汉字注音）")},
        {"bvid": "BV1LdCLzAEry", "title": "周杰倫 晴天｜逐字扫色 KTV 字幕（汉字注音）", "song_key": bili_dedup.normalize_song_key("周杰倫 晴天｜逐字扫色 KTV 字幕（汉字注音）")},
        {"bvid": "BV1yZCqz3ESF", "title": "残酷な天使のテーゼ 高橋洋子 逐字扫色字幕", "song_key": bili_dedup.normalize_song_key("残酷な天使のテーゼ 高橋洋子 逐字扫色字幕")},
        {"bvid": "BV1old123456", "title": "Michael Jackson - Thriller | KTV逐字扫色字幕", "song_key": bili_dedup.normalize_song_key("Michael Jackson - Thriller | KTV逐字扫色字幕")},
    ]
    old_ledger = {"channel_items": old_items, "local_uploads": []}

    new_titles_expect_bvid = [
        ("【KTV字幕】ビビデバ（逐字扫色·假名注音）", "BV1eYC2zEEr5"),
        ("【KTV字幕】Man in the Mirror（逐字扫色）", "BV1YqC2z1EeR"),
        ("【KTV字幕】Lemon - 米津玄師（逐字扫色·假名注音）", "BV1RdCLzwER7"),
        ("【KTV字幕】晴天 - 周杰倫（逐字扫色）", "BV1LdCLzAEry"),
        ("【KTV字幕】残酷な天使のテーゼ - 高橋洋子（逐字扫色·假名注音）", "BV1yZCqz3ESF"),
        ("【KTV字幕】Thriller - Michael Jackson（逐字扫色）", "BV1old123456"),
    ]
    for new_title, expected_bvid in new_titles_expect_bvid:
        dup = bili_dedup.find_duplicate(old_ledger, song="", title=new_title, source_url="")
        assert dup is not None and dup["bvid"] == expected_bvid, f"failed matching {new_title}"

    # 反向：台账存新格式标题，旧格式/纯歌名请求同样命中判重
    new_ledger = {
        "channel_items": [
            {"bvid": bv, "title": nt, "song_key": bili_dedup.normalize_song_key(nt)}
            for nt, bv in new_titles_expect_bvid
        ],
        "local_uploads": [],
    }
    for old_item in old_items:
        dup = bili_dedup.find_duplicate(new_ledger, song="", title=old_item["title"], source_url="")
        assert dup is not None and dup["bvid"] == old_item["bvid"]


def test_bili_status_summary_classification_snapshot_and_cli_json(tmp_path, monkeypatch, capsys):
    now_ts = 1_750_000_000
    cookie = tmp_path / "cookies.json"
    cookie.write_text(
        json.dumps({"cookie_info": {"cookies": [{"name": "SESSDATA", "value": "secret_sess_xyz"}]}}),
        encoding="utf-8",
    )
    ledger_path = tmp_path / "bilibili_uploaded.json"
    summary_path = tmp_path / "bilibili_status_summary.json"

    sample_items = [
        {
            "bvid": "BV1pub000001",
            "title": "【KTV字幕】晴天 - 周杰伦（逐字扫色）",
            "song_key": "晴天周杰伦",
            "state": 0,
            "state_desc": "开放浏览",
            "reject_reason": "",
            "scheduled_at": 0,
            "uploaded_at": now_ts - 3600,
        },
        {
            "bvid": "BV1sch000002",
            "title": "【KTV字幕】KICK BACK - 米津玄師（逐字扫色·假名注音）",
            "song_key": "kickback米津玄師",
            "state": -40,
            "state_desc": "定时发布",
            "reject_reason": "",
            "scheduled_at": now_ts + 18000,
            "uploaded_at": now_ts - 600,
        },
        {
            "bvid": "BV1rev000003",
            "title": "【KTV字幕】Thriller - Michael Jackson（逐字扫色）",
            "song_key": "thrillermichaeljackson",
            "state": -1,
            "state_desc": "审核中",
            "reject_reason": "",
            "scheduled_at": 0,
            "uploaded_at": now_ts - 300,
        },
        {
            "bvid": "BV1abn000004",
            "title": "【KTV字幕】蝴蝶 - 陶喆（逐字扫色）",
            "song_key": "蝴蝶陶喆",
            "state": -2,
            "state_desc": "退回仅自见",
            "reject_reason": "稿件中发现问题。",
            "scheduled_at": 0,
            "uploaded_at": now_ts - 1200,
        },
        {
            "bvid": "BV1abn000005",
            "title": "【KTV字幕】锁定曲（逐字扫色）",
            "song_key": "锁定曲",
            "state": -4,
            "state_desc": "稿件锁定",
            "reject_reason": "",
            "scheduled_at": 0,
            "uploaded_at": now_ts - 900,
        },
    ]

    summary = bili_dedup.audit_channel_status(
        cookie,
        ledger_path,
        summary_path,
        now=now_ts,
        fetcher=lambda _ck: {"mid": 123456, "sync_source": "channel_member", "items": sample_items},
    )
    assert summary["total"] == 5
    assert summary["counts"] == {"published": 1, "scheduled": 1, "reviewing": 1, "abnormal": 2}
    assert len(summary["abnormal_items"]) == 2
    assert summary["abnormal_items"][0]["bvid"] == "BV1abn000004"
    assert summary["abnormal_items"][0]["song"] == "蝴蝶 - 陶喆"
    assert "退回仅自见" in summary["abnormal_items"][0]["reason"]
    assert "稿件中发现问题" in summary["abnormal_items"][0]["reason"]
    assert summary["abnormal_items"][1]["bvid"] == "BV1abn000005"
    assert summary["abnormal_items"][1]["reason"] == "稿件锁定"

    # Snapshot persisted & strictly free of credentials/cookies
    assert summary_path.is_file()
    raw_snap = summary_path.read_text(encoding="utf-8")
    assert "secret_sess_xyz" not in raw_snap
    assert "SESSDATA" not in raw_snap
    assert "mid" not in json.loads(raw_snap)

    # Human-readable formatter
    text = bili_dedup.format_status_summary_text(summary)
    assert "总计 5（已发布 1 / 定时 1 / 审核中 1 / 异常 2）" in text
    assert "蝴蝶 - 陶喆" in text

    # CLI --status-summary --json reuses warm TTL cache without refetching
    monkeypatch.setattr(
        bili_dedup,
        "fetch_channel_archives",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should reuse warm cache")),
    )
    rc = bili_dedup.main([
        "--cookie", str(cookie),
        "--ledger", str(ledger_path),
        "--summary-out", str(summary_path),
        "--status-summary",
        "--json",
    ])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out.strip())
    assert cli_out["total"] == 5
    assert cli_out["counts"]["abnormal"] == 2


def test_upload_existing_reuse_dedup_cap_missing_and_human_approved(tmp_path, monkeypatch, capsys):
    now_ts = 1_750_000_000
    cookie = tmp_path / "cookies.json"
    cookie.write_text("{}", encoding="utf-8")
    ledger_path = tmp_path / "bilibili_uploaded.json"

    def _mk_song_dir(name: str, meta_overrides: dict | None = None, *, with_mp4: bool = True, with_meta: bool = True) -> Path:
        song_dir = tmp_path / "output" / name
        work_dir = song_dir / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        if with_mp4:
            (song_dir / f"{name}_KTV.mp4").write_bytes(b"rendered-mp4-bytes")
            (song_dir / f"{name}_cover.jpg").write_bytes(b"jpg-bytes")
        if with_meta:
            payload = {
                "song": name,
                "source": f"https://www.youtube.com/watch?v={name[:11].ljust(11, 'x')}",
                "language": "ja",
                "lyrics_source": "lrclib",
                "alignment": "mms_fa",
                "timeline_warnings": [],
                "bilibili": {
                    "title": f"【KTV字幕】{name}（逐字扫色·假名注音）",
                    "tags": ["KTV字幕", "逐字歌词"],
                    "desc": "existing desc",
                },
            }
            if meta_overrides:
                payload.update(meta_overrides)
            (work_dir / "meta.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return song_dir

    # Never allow pipeline/download to be called during --upload-existing
    monkeypatch.setattr(kp, "pipeline", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not re-render")))
    monkeypatch.setattr(kp, "download_mv", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not re-download")))
    monkeypatch.setattr(
        bili_dedup,
        "fetch_channel_archives",
        lambda _ck: {
            "mid": 99,
            "sync_source": "channel_member",
            "items": [
                {
                    "bvid": "BV1rev999999",
                    "title": "【KTV字幕】AlreadyReviewing（逐字扫色·假名注音）",
                    "song_key": bili_dedup.normalize_song_key("AlreadyReviewing"),
                    "source_url": "https://www.youtube.com/watch?v=AlreadyRevi",
                    "video_id": "yt:AlreadyRevi",
                    "state": -1,
                    "state_desc": "审核中",
                    "scheduled_at": 0,
                }
            ],
        },
    )

    upload_calls = []

    def fake_upload(mp4, cover, meta, **kw):
        upload_calls.append({"mp4": Path(mp4), "cover": Path(cover) if cover else None, "meta": meta, "kw": kw})
        return {"uploaded": True, "bvid": f"BV1ok000000{len(upload_calls)}", "scheduled_at": kw.get("dtime_ts") or 0}

    monkeypatch.setattr(kp, "upload_to_bilibili", fake_upload)

    def _make_args(target, *, human_approved=False):
        argv = [
            "--upload-existing", str(target),
            "--bili-ledger", str(ledger_path),
            "--biliup-cookie", str(cookie),
        ]
        if human_approved:
            argv.append("--human-approved")
        return auto_ktv.build_parser().parse_args(argv)

    # 1) 缺文件 / 缺 meta.json -> status=missing
    missing_dir = _mk_song_dir("NoMp4Song", with_mp4=False, with_meta=True)
    r_miss = auto_ktv.upload_existing_output(missing_dir, _make_args(missing_dir), now=now_ts)
    assert r_miss["status"] == "missing" and r_miss["ok"] is False

    no_meta_dir = _mk_song_dir("NoMetaSong", with_mp4=True, with_meta=False)
    r_nometa = auto_ktv.upload_existing_output(no_meta_dir, _make_args(no_meta_dir), now=now_ts)
    assert r_nometa["status"] == "missing" and r_nometa["ok"] is False

    # 2) qwen3_asr + 非致命告警：无 --human-approved 时被门禁拦截；加 --human-approved 放行复用投稿并写回 meta.json
    qwen_dir = _mk_song_dir("QwenDemo", {
        "lyrics_source": "qwen3_asr",
        "timeline_warnings": ["INV-3 minor warning"],
    })
    r_gate = auto_ktv.upload_existing_output(qwen_dir, _make_args(qwen_dir, human_approved=False), now=now_ts)
    assert r_gate["status"] == "error" and "human-approved" in r_gate["reason"]
    assert len(upload_calls) == 0

    r_ok = auto_ktv.upload_existing_output(qwen_dir / "QwenDemo_KTV.mp4", _make_args(qwen_dir / "QwenDemo_KTV.mp4", human_approved=True), now=now_ts)
    assert r_ok["ok"] is True
    assert r_ok["status"] == "scheduled"
    assert r_ok["bvid"] == "BV1ok0000001"
    assert r_ok["schedule_time"] >= now_ts + bili_dedup.MIN_SCHEDULE_LEAD_SEC
    assert len(upload_calls) == 1
    assert upload_calls[0]["cover"] is not None and upload_calls[0]["cover"].name == "QwenDemo_cover.jpg"

    saved_meta = json.loads((qwen_dir / "work" / "meta.json").read_text(encoding="utf-8"))
    assert saved_meta["upload"]["bvid"] == "BV1ok0000001"
    assert saved_meta["upload"]["human_approved"] is True
    assert saved_meta["upload"]["reused_existing"] is True

    # 3) 同一首歌再投 & 频道审核中稿件均命中 duplicate 拒重投
    r_dup_local = auto_ktv.upload_existing_output(qwen_dir, _make_args(qwen_dir, human_approved=True), now=now_ts + 10)
    assert r_dup_local["status"] == "duplicate" and r_dup_local["bvid"] == "BV1ok0000001"

    rev_dir = _mk_song_dir("AlreadyReviewing")
    r_dup_rev = auto_ktv.upload_existing_output(rev_dir, _make_args(rev_dir, human_approved=True), now=now_ts + 10)
    assert r_dup_rev["status"] == "duplicate" and r_dup_rev["bvid"] == "BV1rev999999"
    assert len(upload_calls) == 1

    # 4) 达到每日投稿上限 -> status=cap_reached
    fresh_dir = _mk_song_dir("FreshAfterCap")
    monkeypatch.setenv("KTV_BILI_MAX_DAILY_UPLOADS", "1")
    r_cap = auto_ktv.upload_existing_output(fresh_dir, _make_args(fresh_dir, human_approved=True), now=now_ts + 20)
    assert r_cap["status"] == "cap_reached" and r_cap["ok"] is False
    monkeypatch.delenv("KTV_BILI_MAX_DAILY_UPLOADS", raising=False)

    # 5) CLI --upload-existing 输出单行结构化 JSON
    capsys.readouterr()
    rc = auto_ktv.main([
        "--upload-existing", str(fresh_dir),
        "--human-approved",
        "--bili-ledger", str(ledger_path),
        "--biliup-cookie", str(cookie),
    ])
    assert rc == 0
    lines = [ln.strip() for ln in capsys.readouterr().out.splitlines() if ln.strip().startswith("{")]
    assert lines
    cli_res = json.loads(lines[-1])
    assert cli_res["status"] == "scheduled"
    assert cli_res["bvid"] == "BV1ok0000002"


def test_biliup_submit_defaults_to_web_and_sanitizes_errors(monkeypatch, tmp_path):
    monkeypatch.delenv("KTV_BILIUP_SUBMIT", raising=False)
    monkeypatch.setattr(kp, "find_biliup", lambda: "biliup")
    res_web = kp.upload_to_bilibili(
        tmp_path / "demo_KTV.mp4", None, {"title": "demo"}, source_url="",
        tid=130, dtime=0, cookie=None, dry_run=True,
    )
    assert res_web["cmd"][res_web["cmd"].index("--submit") + 1] == "web"

    monkeypatch.setenv("KTV_BILIUP_SUBMIT", "app")
    res_app = kp.upload_to_bilibili(
        tmp_path / "demo_KTV.mp4", None, {"title": "demo"}, source_url="",
        tid=130, dtime=0, cookie=None, dry_run=True,
    )
    assert res_app["cmd"][res_app["cmd"].index("--submit") + 1] == "app"

    monkeypatch.setenv("KTV_BILIUP_SUBMIT", "invalid_mode")
    assert kp.default_biliup_submit() == "web"

    err = RuntimeError(
        "INFO SESSDATA=secret_val_123 access_token=tok_xyz\n"
        'Error: ResponseData { code: 21566, message: "投稿过于频繁" }'
    )
    sanitized = auto_ktv._sanitize_upload_error(err)
    assert "21566" in sanitized
    assert "secret_val_123" not in sanitized
    assert "tok_xyz" not in sanitized
