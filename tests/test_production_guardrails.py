from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import auto_ktv
import ktv_pipeline as kp


# ---------------------------------------------------------------- 1. Anti-modded audio selection


@pytest.mark.parametrize(
    "bad_title",
    [
        "Artist - Midnight Sky (Slowed + Reverb)",
        "Artist - Midnight Sky (Reverb)",
        "Artist - Midnight Sky | Echo Version",
        "Artist - Midnight Sky (Nightcore)",
        "Artist - Midnight Sky [8D Audio]",
        "Artist - Midnight Sky (Bass Boosted)",
        "Artist - Midnight Sky (Sped Up)",
        "Artist - Midnight Sky (Pitched Up)",
        "Artist - Midnight Sky (1 Hour)",
        "Artist - Midnight Sky (10 Hours)",
        "Artist - Midnight Sky (Seamless Loop)",
        "Artist - Midnight Sky（升调版）",
        "Artist - Midnight Sky（单曲循环 1小时）",
    ],
)
def test_modded_audio_keywords_strongly_penalized_and_beaten_by_official(bad_title):
    song = "Artist - Midnight Sky"
    modded = {
        "id": "mod",
        "title": bad_title,
        "channel": "Edits Channel",
        "duration": 210,
        "view_count": 2_000_000,
        "■Lyrics\n機械の箱を机の横に置きます\n青色の紙を棚の上に並べます\n今日の記録を三つの欄に分けます\n小さな工具を順番に点検しています\n次の段階では時間を正確に測ります\n表示された文字を画面の端まで読みます\n机の上の各部品を写真で確認してから戻します\n新しい手順を説明してから全員で試します\n": "",
        "url": "https://youtu.be/mod",
    }
    official = {
        "id": "off",
        "title": "Artist - Midnight Sky (Official Audio)",
        "channel": "Artist - Topic",
        "duration": 205,
        "view_count": 15_000,
        "■Lyrics\n機械の箱を机の横に置きます\n青色の紙を棚の上に並べます\n今日の記録を三つの欄に分けます\n小さな工具を順番に点検しています\n次の段階では時間を正確に測ります\n表示された文字を画面の端まで読みます\n机の上の各部品を写真で確認してから戻します\n新しい手順を説明してから全員で試します\n": "Provided to YouTube by Label",
        "url": "https://youtu.be/off",
    }
    assert kp.has_modded_audio_penalty(modded, song=song) is True
    assert kp.has_strong_mv_penalty(modded, song=song) is True
    assert kp.score_mv_candidate(modded, song=song, rank=0) < 0
    assert kp.score_mv_candidate(official, song=song, rank=3) > 50
    best, idx = kp.pick_offline_mv(song, [modded, official])
    assert best["id"] == "off" and idx == 2


def test_pick_offline_mv_rejects_when_all_relevant_candidates_are_modded():
    song = "Artist - Midnight Sky"
    cands = [
        {
            "id": "m1",
            "title": "Artist - Midnight Sky (Slowed & Reverb)",
            "channel": "Slowed Vibes",
            "duration": 240,
            "view_count": 500_000,
            "url": "https://youtu.be/m1",
        },
        {
            "id": "m2",
            "title": "Artist - Midnight Sky (Nightcore / Pitched)",
            "channel": "Nightcore Mix",
            "duration": 175,
            "view_count": 300_000,
            "url": "https://youtu.be/m2",
        },
    ]
    with pytest.raises(kp.KtvError, match="混响/变速/循环等二创"):
        kp.pick_offline_mv(song, cands)


def test_explicit_modded_query_is_not_penalized():
    cand = {
        "id": "nc",
        "title": "Artist - Midnight Sky (Nightcore)",
        "channel": "Nightcore Mix",
        "duration": 180,
        "view_count": 100_000,
        "url": "https://youtu.be/nc",
    }
    assert kp.has_modded_audio_penalty(cand, song="Artist Midnight Sky Nightcore") is False
    best, _ = kp.pick_offline_mv("Artist Midnight Sky Nightcore", [cand])
    assert best["id"] == "nc"


# ---------------------------------------------------------------- 2. Bilibili yt-dlp 403/567 protection


@pytest.mark.parametrize(
    "bili_url",
    [
        "https://www.bilibili.com/video/BV1xx411c7mD/",
        "https://b23.tv/abc1234",
    ],
)
def test_fetch_video_metadata_json_attaches_bili_referer_ua_and_cookies(tmp_path, monkeypatch, bili_url):
    cookie_json = tmp_path / "cookies.json"
    cookie_json.write_text(
        json.dumps(
            {
                "cookie_info": {
                    "cookies": [
                        {"name": "SESSDATA", "value": "dummy_sess", "domain": ".bilibili.com", "path": "/"}
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(kp, "default_biliup_cookie", lambda: str(cookie_json))
    monkeypatch.setattr(kp, "ytdlp_base", lambda: ["yt-dlp"])
    monkeypatch.setattr(kp, "ytdlp_runtime_args", lambda: [])

    captured_cmd = []
    seen_cookie_path = []

    def fake_run_cmd(cmd, **kw):
        captured_cmd.extend(cmd)
        if "--cookies" in cmd:
            ck = Path(cmd[cmd.index("--cookies") + 1])
            seen_cookie_path.append(ck)
            assert ck.is_file()
        return SimpleNamespace(rc=0, stdout=json.dumps({"title": "Demo Bili", "■Lyrics\n機械の箱を机の横に置きます\n青色の紙を棚の上に並べます\n今日の記録を三つの欄に分けます\n小さな工具を順番に点検しています\n次の段階では時間を正確に測ります\n表示された文字を画面の端まで読みます\n机の上の各部品を写真で確認してから戻します\n新しい手順を説明してから全員で試します\n": "lyrics"}), stderr="")

    monkeypatch.setattr(kp, "run_cmd", fake_run_cmd)
    meta = kp._fetch_video_metadata_json(bili_url, proxy="", cookies="")

    assert meta == {"title": "Demo Bili", "■Lyrics\n機械の箱を机の横に置きます\n青色の紙を棚の上に並べます\n今日の記録を三つの欄に分けます\n小さな工具を順番に点検しています\n次の段階では時間を正確に測ります\n表示された文字を画面の端まで読みます\n机の上の各部品を写真で確認してから戻します\n新しい手順を説明してから全員で試します\n": "lyrics"}
    assert "Referer:https://www.bilibili.com/" in captured_cmd
    assert kp.BILI_DESKTOP_USER_AGENT in captured_cmd
    assert "--cookies" in captured_cmd
    assert seen_cookie_path and not seen_cookie_path[0].exists()


def test_ytdlp_site_args_falls_back_to_netscape_bilibili_cookies_txt(tmp_path, monkeypatch):
    monkeypatch.setattr(kp, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(kp, "default_biliup_cookie", lambda: str(tmp_path / "missing_cookies.json"))
    bili_txt = tmp_path / "bilibili_cookies.txt"
    bili_txt.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")

    with kp.ytdlp_site_args("https://www.bilibili.com/video/BV1xx411c7mD/", "") as args:
        assert "Referer:https://www.bilibili.com/" in args
        assert kp.BILI_DESKTOP_USER_AGENT in args
        assert "--cookies" in args
        assert args[args.index("--cookies") + 1] == str(bili_txt)

    with kp.ytdlp_site_args("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "") as yt_args:
        assert "Referer:https://www.bilibili.com/" not in yt_args


# ---------------------------------------------------------------- 3. Pure-ASR gibberish breaker & meta.json


def test_detect_asr_gibberish_preserves_normal_multilingual_mixed_singing():
    zh_en_mixed = [
        "我想你 every single day",
        "别放手 hold my hand tonight",
        "记录数据 local files",
        "检查结果 ready to go",
        "书架上的纸盒 今天放在桌子旁边",
        "我们记录每一个文字的显示时间",
        "下一项测试将检查左右两个位置",
        "画面里的数字依照顺序排列",
    ]
    assert kp.detect_asr_gibberish(zh_en_mixed, duration=215.0, language="zh") is None

    ja_en_mixed = [
        "記録 手順 a new test",
        "資料 番号 check again",
        "次の 作業 ready now",
        "機械の箱を机の横に置きます",
        "青色の紙を棚の上に並べます",
        "今日の記録を三つの欄に分けます",
    ]
    assert kp.detect_asr_gibberish(ja_en_mixed, duration=195.0, language="ja") is None


def test_pipeline_asr_gibberish_breaker_writes_meta_json_before_abort(tmp_path, monkeypatch):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"fake-video")
    outdir = tmp_path / "out"

    monkeypatch.setattr(kp, "require_tool", lambda name, *a, **kw: f"/bin/{name}")
    monkeypatch.setattr(kp, "probe_duration", lambda _ffprobe, _v: 185.0)
    monkeypatch.setattr(kp, "probe_video_resolution", lambda _ffprobe, _v: (1920, 1080))
    monkeypatch.setattr(kp, "extract_wav", lambda _ffmpeg, _v, wav: wav.write_bytes(b"RIFF"))
    monkeypatch.setattr(kp, "separate_vocals", lambda wav, *_a, **_kw: wav)
    monkeypatch.setattr(kp, "load_asr", lambda *a, **kw: object())
    monkeypatch.setattr(
        kp,
        "transcribe_audio",
        lambda *a, **kw: SimpleNamespace(language="zh", segments=[]),
    )
    monkeypatch.setattr(
        kp,
        "merge_segments_into_lines",
        lambda _segs: [{"start": 1.0, "end": 3.0, "text": "寫ờ 懂 發 dehydrate"}],
    )
    monkeypatch.setattr(kp, "pick_lrc_text", lambda *a, **kw: (None, None))
    monkeypatch.setattr(kp, "pick_netease_lyrics", lambda *a, **kw: (None, None))
    monkeypatch.setattr(kp, "pick_video_lyrics", lambda *a, **kw: (None, None, ""))

    gibberish_segments = [
        {"start": i * 8.0, "end": i * 8.0 + 3.0, "text": txt}
        for i, txt in enumerate([
            "寫ờ 懂 發 dehydrate",
            "事 instability",
            "大 Indiana",
            "寻思 他姐 Volkswagen",
            "你 shortly",
            "㐀㐁㐂乱码",
        ])
    ]
    monkeypatch.setattr(
        kp,
        "try_qwen3_vocals_asr",
        lambda *a, **kw: {"language": "zh", "lines": gibberish_segments},
    )

    align_called = {"value": False}

    def fail_if_render_or_align(*a, **kw):
        align_called["value"] = True
        raise AssertionError("Alignment/rendering must not run after ASR gibberish breaker")

    monkeypatch.setattr(kp, "render_video", fail_if_render_or_align)

    args = kp.build_parser().parse_args([
        "Unknown Track",
        "--video", str(video),
        "--outdir", str(outdir),
        "--offline-text",
        "--ass-only",
    ])
    with pytest.raises(kp.KtvError, match="--lyrics"):
        kp._pipeline(args, budget=kp.ApiBudget(limit=0))

    assert align_called["value"] is False
    meta_path = outdir / "work" / "meta.json"
    assert meta_path.is_file()
    meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta_data["ok"] is False
    assert meta_data["aborted"] is True
    assert meta_data["abort_stage"] == "asr_gibberish_breaker"
    assert meta_data["lyrics_source"] == "qwen3_asr"
    assert meta_data["abort_reason"]
    assert any("听写熔断" in w for w in meta_data["warnings"])


# ---------------------------------------------------------------- 4. Safe LRU / TTL cache recycling


def test_cache_env_parsers_and_defaults(monkeypatch):
    monkeypatch.delenv("KTV_CACHE_TTL_DAYS", raising=False)
    monkeypatch.delenv("KTV_CACHE_MAX_GB", raising=False)
    assert auto_ktv.cache_ttl_days_from_env() == 14.0
    assert auto_ktv.cache_max_bytes_from_env() == 20 * (1024**3)

    monkeypatch.setenv("KTV_CACHE_TTL_DAYS", "7")
    monkeypatch.setenv("KTV_CACHE_MAX_GB", "0.5")
    assert auto_ktv.cache_ttl_days_from_env() == 7.0
    assert auto_ktv.cache_max_bytes_from_env() == int(0.5 * (1024**3))

    monkeypatch.setenv("KTV_CACHE_TTL_DAYS", "0")
    monkeypatch.setenv("KTV_CACHE_MAX_GB", "0")
    assert auto_ktv.cache_ttl_days_from_env() == 0.0
    assert auto_ktv.cache_max_bytes_from_env() == 0

    monkeypatch.setenv("KTV_CACHE_TTL_DAYS", "-5")
    monkeypatch.setenv("KTV_CACHE_MAX_GB", "not-a-number")
    assert auto_ktv.cache_ttl_days_from_env() == 14.0
    assert auto_ktv.cache_max_bytes_from_env() == 20 * (1024**3)


def test_prune_cache_ttl_lru_temp_and_hard_protections(tmp_path):
    now = 1_750_000_000.0
    day = 86400.0

    cache_dir = tmp_path / ".ktv_cache"
    dl_root = cache_dir / "downloads"
    outdir = tmp_path / "output"
    models_dir = tmp_path / "models"
    (cache_dir / "tmp").mkdir(parents=True)
    outdir.mkdir(parents=True)
    models_dir.mkdir(parents=True)

    # 1) Downloads: 1 expired, 1 old-over-cap, 1 fresh active, 1 fresh kept
    def _mk_dl(hex_char: str, size: int, age_days: float, filename: str = "mv.mp4") -> Path:
        folder = dl_root / auto_ktv.OFFLINE_PICK_CACHE_VERSION / (hex_char * 20 + "-1080")
        folder.mkdir(parents=True, exist_ok=True)
        p = folder / filename
        p.write_bytes(b"x" * size)
        side = Path(str(p) + ".source.json")
        side.write_text("{}", encoding="utf-8")
        ts = now - age_days * day
        os.utime(p, (ts, ts))
        os.utime(side, (ts, ts))
        return p

    dl_expired = _mk_dl("a", 100, age_days=20.0)
    dl_lru_old = _mk_dl("b", 100, age_days=5.0)
    dl_active = _mk_dl("c", 100, age_days=30.0)  # expired but active -> MUST survive
    dl_fresh = _mk_dl("d", 100, age_days=1.0)
    # Mistakenly placed protected KTV output inside download folder -> MUST survive
    dl_protected_ktv = _mk_dl("e", 100, age_days=40.0, filename="Song_KTV.mp4")

    # 2) Temp & cache_dir files
    old_tmp = cache_dir / "tmp" / "scratch.wav"
    old_tmp.write_bytes(b"123456")
    os.utime(old_tmp, (now - 20 * day, now - 20 * day))

    fresh_tmp = cache_dir / "tmp" / "recent.wav"
    fresh_tmp.write_bytes(b"123456")
    os.utime(fresh_tmp, (now - 1 * day, now - 1 * day))

    old_hex_json = cache_dir / ("f" * 32 + ".json")
    old_hex_json.write_text("{}", encoding="utf-8")
    os.utime(old_hex_json, (now - 20 * day, now - 20 * day))

    # Protected ledger/cookies/outputs/weights inside cache_dir & outdir & models_dir
    ledger = cache_dir / "bilibili_uploaded.json"
    ledger.write_text("{}", encoding="utf-8")
    os.utime(ledger, (now - 90 * day, now - 90 * day))

    protected_in_tmp = [
        cache_dir / "tmp" / "final_KTV.mp4",
        cache_dir / "tmp" / "ktv.ass",
        cache_dir / "tmp" / "meta.json",
        cache_dir / "tmp" / "song-mms-v4.pt",
        outdir / "Demo" / "Demo_KTV.mp4",
        outdir / "Demo" / "work" / "ktv.ass",
        outdir / "Demo" / "work" / "meta.json",
        models_dir / "song-mms-v5-ja.pt",
    ]
    for p in protected_in_tmp:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"important")
        os.utime(p, (now - 100 * day, now - 100 * day))

    stats = auto_ktv.prune_cache(
        dl_root,
        cache_dir=cache_dir,
        ttl_days=14.0,
        max_bytes=220,  # allows active(100) + fresh(100) = 200; evicts dl_lru_old(100)
        active=dl_active,
        outdir=outdir,
        now=now,
    )

    assert not dl_expired.exists()
    assert not Path(str(dl_expired) + ".source.json").exists()
    assert not dl_lru_old.exists()
    assert dl_active.exists()
    assert dl_fresh.exists()
    assert dl_protected_ktv.exists()

    assert not old_tmp.exists()
    assert not old_hex_json.exists()
    assert fresh_tmp.exists()
    assert ledger.exists()
    assert all(p.exists() for p in protected_in_tmp)

    assert stats["expired_files"] == 1
    assert stats["lru_evicted_files"] == 1
    assert stats["temp_removed_files"] == 2
    assert stats["removed_files"] == 4
    assert stats["remaining_bytes"] == 200


def test_prune_cache_refuses_to_touch_outdir_or_models_even_if_passed_directly(tmp_path):
    outdir = tmp_path / "output"
    fake_dl = outdir / "v2" / ("a" * 20 + "-1080") / "video.mp4"
    fake_dl.parent.mkdir(parents=True)
    fake_dl.write_bytes(b"x" * 100)
    os.utime(fake_dl, (1000, 1000))

    stats = auto_ktv.prune_cache(outdir, cache_dir=outdir, ttl_days=1.0, max_bytes=1, outdir=outdir)
    assert stats["removed_files"] == 0
    assert fake_dl.exists()


def test_cli_prune_cache_standalone(tmp_path, monkeypatch, capsys):
    cache_dir = tmp_path / ".ktv_cache"
    dl_root = cache_dir / "downloads"
    outdir = tmp_path / "output"
    outdir.mkdir()

    folder = dl_root / auto_ktv.OFFLINE_PICK_CACHE_VERSION / ("9" * 20 + "-1080")
    folder.mkdir(parents=True)
    old_mv = folder / "old.mp4"
    old_mv.write_bytes(b"12345678")
    os.utime(old_mv, (1_000_000, 1_000_000))

    kept_out = outdir / "Song_KTV.mp4"
    kept_out.write_bytes(b"output")
    os.utime(kept_out, (1_000_000, 1_000_000))

    monkeypatch.setenv("KTV_CACHE_TTL_DAYS", "14")
    monkeypatch.setenv("KTV_CACHE_MAX_GB", "20")
    rc = auto_ktv.main([
        "--prune-cache",
        "--cache-downloads", str(dl_root),
        "--cache-dir", str(cache_dir),
        "--outdir", str(outdir),
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "【缓存清理】" in out
    assert not old_mv.exists()
    assert kept_out.exists()


# ---------------------------------------------------------------- 5. Anti-Whisper English translation drift & INV-5


def test_infer_title_language_hint_detects_kana_and_ignores_bracket_tags():
    assert kp.infer_title_language_hint("tayori 月の唄") == "ja"
    assert kp.infer_title_language_hint("YOASOBI アイドル") == "ja"
    assert kp.infer_title_language_hint("Moon Serenade", "tayori - 月の唄 (Official Video)") == "ja"
    # Bracketed fan-sub tags must NOT trigger false JA hint on English/Chinese songs
    assert kp.infer_title_language_hint("Michael Jackson - Thriller (日本語字幕)") == ""
    assert kp.infer_title_language_hint("周杰伦 晴天", "Jay Chou - Sunny Day") == ""


def test_pick_video_lyrics_prefers_native_cc_over_english_translation_when_whisper_drifts(monkeypatch):
    fake_meta = {
        "title": "Artist - Moon Serenade",
        "language": "ja",
        "description": "■Lyrics\n資料の番号を照合して確認します\n机の横に青い箱を置きます\n今日の記録を三つに分けます\n各部品を書類で確認します\n次の手順では時間を測ります\n表示された文字を読みます\n番号を書いて箱を閉じます\n作業の終了を報告します\n",
        "subtitles": {
            "en": [{"ext": "vtt", "url": "https://sub.test/en.vtt"}],
            "ja-ABEK-LQ5PvM": [{"ext": "vtt", "url": "https://sub.test/ja.vtt"}],
        },
    }
    en_vtt = "WEBVTT\n\n" + "\n\n".join(
        f"00:0{i}.000 --> 00:0{i}.800\nEnglish translated line number {i}" for i in range(1, 8)
    )
    ja_vtt = "WEBVTT\n\n" + "\n\n".join(
        f"00:0{i}.000 --> 00:0{i}.800\n資料の番号を照合して確認します{i}" for i in range(1, 8)
    )

    monkeypatch.setattr(kp, "_fetch_video_metadata_json", lambda *a, **kw: fake_meta)

    class _FakeResp:
        def __init__(self, body: str):
            self._body = body.encode("utf-8")

        def read(self):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(
        kp.urllib.request,
        "urlopen",
        lambda req, timeout=12: _FakeResp(ja_vtt if "ja.vtt" in req.full_url else en_vtt),
    )

    # Whisper drifted to language="en" (explicit_language=False) -> must pick native JA CC track
    lines, meta, kind = kp.pick_video_lyrics(
        "https://www.youtube.com/watch?v=demo1234567",
        language="en",
        asr_text="Listen closely to the sound of the town",
        song="tayori 月の唄",
        explicit_language=False,
    )
    assert kind == "video_cc"
    assert meta["source"] == "video_cc/ja-ABEK-LQ5PvM"
    assert meta["language"] == "ja"
    assert lines[0].startswith("資料の番号")

    # Explicit --language en -> strictly respects user choice
    lines_en, meta_en, kind_en = kp.pick_video_lyrics(
        "https://www.youtube.com/watch?v=demo1234567",
        language="en",
        asr_text="English translated line number 1 2 3 4 5 6 7",
        song="tayori 月の唄",
        explicit_language=True,
    )
    assert kind_en == "video_cc"
    assert meta_en["source"] == "video_cc/en"
    assert lines_en[0].startswith("English translated")


def test_audit_timeline_inv5_flags_whole_song_acoustic_mismatch_and_allows_normal():
    def _mk_entries(confs):
        rows = []
        for i, c in enumerate(confs):
            s = 2.0 + i * 3.0
            e = s + 2.0
            rows.append({
                "text": "あいうえお",
                "start": s,
                "end": e,
                "chars": [(s + j * 0.4, s + (j + 1) * 0.4) for j in range(5)],
                "_ctc_confidence": c,
            })
        return rows

    bad = _mk_entries([0.18, 0.20, 0.19, 0.22, 0.15, 0.21, 0.23, 0.17, 0.24, 0.26])
    warns_bad = kp.audit_timeline(bad, duration=60.0, language="ja")
    assert any("INV-5" in w for w in warns_bad)

    normal = _mk_entries([0.55, 0.42, 0.61, 0.21, 0.48, 0.39, 0.50, 0.44, 0.35, 0.60])
    warns_ok = kp.audit_timeline(normal, duration=60.0, language="ja")
    assert not any("INV-5" in w for w in warns_ok)

