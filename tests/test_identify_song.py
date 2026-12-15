"""Unit tests for identify_song.py and auto_ktv direct URL handling."""

import json
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import auto_ktv
import identify_song as ident
import ktv_pipeline as ktv


@pytest.mark.parametrize(("url", "expected_kind", "expected_source"), [
    ("https://www.youtube.com/watch?v=8ZP5eqm4JqM", "video_url", "youtube"),
    ("https://youtu.be/8ZP5eqm4JqM?si=abc", "video_url", "youtube"),
    ("https://music.youtube.com/watch?v=abc", "video_url", "youtube"),
    ("https://www.bilibili.com/video/BV1xx411c7mD", "video_url", "bilibili"),
    ("https://b23.tv/abcdefg", "video_url", "bilibili"),
    ("https://music.163.com/#/song?id=186016", "music_url", "netease"),
    ("https://y.music.163.com/m/song?id=186016", "music_url", "netease"),
    ("https://y.qq.com/n/ryqq/songDetail/0039MnYb0qxYhV", "music_url", "qqmusic"),
    ("https://c.y.qq.com/base/fcgi-bin/u?__=abc", "music_url", "qqmusic"),
    ("https://i.y.qq.com/v8/playsong.html?songmid=abc", "music_url", "qqmusic"),
])
def test_validate_url_allows_only_whitelisted_domains(url, expected_kind, expected_source):
    _, kind, source = ident.validate_url(url)
    assert (kind, source) == (expected_kind, expected_source)


@pytest.mark.parametrize("bad_url", [
    "http://127.0.0.1:3100/api",
    "http://localhost:8080/test",
    "http://192.168.1.1/admin",
    "http://10.0.0.1/internal",
    "http://[::1]:3002/",
    "file:///C:/Windows/System32/drivers/etc/hosts",
    "javascript:alert(1)",
    "https://evil.example.com/watch?v=1",
    "https://youtube.com.evil.com/watch?v=1",
    "https://user:pass@www.youtube.com/watch?v=1",
])
def test_validate_url_blocks_ssrf_and_non_whitelist_urls(bad_url):
    with pytest.raises(ValueError):
        ident.validate_url(bad_url)
    res = ident.identify_url(bad_url)
    assert res["ok"] is False


def test_redirect_to_internal_or_non_whitelist_host_is_blocked(monkeypatch):
    resp = MagicMock(status_code=302, headers={"location": "http://127.0.0.1:3100/secret"})
    monkeypatch.setattr(ident.requests, "get", lambda *a, **k: resp)
    monkeypatch.setattr(ident, "_host_resolves_public", lambda host: True)
    res = ident.identify_url("https://b23.tv/redirect-me")
    assert res["ok"] is False
    assert resp.close.called


def test_identify_url_parses_netease_and_qqmusic_metadata(monkeypatch):
    netease_html = "<html><head><title>晴天 - 周杰伦 - 单曲 - 网易云音乐</title></head></html>"
    resp1 = MagicMock(status_code=200, headers={}, text=netease_html, encoding="utf-8")
    resp1.raise_for_status = lambda: None
    monkeypatch.setattr(ident, "_safe_http_get", lambda url, timeout=10.0: (url, resp1))
    r1 = ident.identify_url("https://music.163.com/#/song?id=186016")
    assert r1 == {
        "ok": True, "kind": "music_url", "artist": "周杰伦", "title": "晴天",
        "query": "周杰伦 - 晴天", "source": "netease",
    }

    qq_html = '<html><script>var g={"songname":"Lemon","singer":[{"name":"米津玄師"}]};</script></html>'
    resp2 = MagicMock(status_code=200, headers={}, text=qq_html, encoding="utf-8")
    resp2.raise_for_status = lambda: None
    monkeypatch.setattr(ident, "_safe_http_get", lambda url, timeout=10.0: ("https://y.qq.com/n/ryqq/songDetail/1", resp2))
    r2 = ident.identify_url("https://c.y.qq.com/base/fcgi-bin/u?__=abc")
    assert r2["ok"] is True and r2["query"] == "米津玄師 - Lemon" and r2["source"] == "qqmusic"


def test_identify_audio_cleans_temp_file_and_handles_missing_shazamio(tmp_path, monkeypatch):
    src = tmp_path / "voice.ogg"
    src.write_bytes(b"fake-audio")
    created = tmp_path / "sliced.wav"
    created.write_bytes(b"RIFF....")

    monkeypatch.setattr(ident, "extract_middle_clip", lambda p, clip_seconds=12.0: created)

    async def fake_rec(path, timeout=15.0):
        assert path == created
        return {"track": {"title": "BIBBIDIBA", "subtitle": "Hoshimachi Suisei"}}

    monkeypatch.setattr(ident, "_shazam_recognize", fake_rec)
    res = ident.identify_audio(src)
    assert res == {
        "ok": True, "kind": "song", "artist": "Hoshimachi Suisei",
        "title": "BIBBIDIBA", "query": "Hoshimachi Suisei - BIBBIDIBA", "source": "shazam",
    }
    assert not created.exists()

    # Graceful error when audio file missing
    assert ident.identify_audio(tmp_path / "missing.wav")["ok"] is False


def test_identify_lyrics_direct_and_fallback_cross_verify(monkeypatch):
    def fake_lrc(q, timeout=10.0):
        if q == "晴天":
            return [{
                "artistName": "周杰伦", "trackName": "晴天", "duration": 269,
                "plainLyrics": "故事的小黄花\n从出生那年就飘着", "syncedLyrics": "[00:28.00] 故事的小黄花",
            }]
        return []

    monkeypatch.setattr(ident, "_lrclib_search", fake_lrc)
    monkeypatch.setattr(ident, "_netease_lyrics_candidates", lambda s, timeout=5.0: [("GYBeat", "晴天", True)])
    res = ident.identify_lyrics("故事的小黄花")
    assert res["ok"] is True
    assert res["query"] == "周杰伦 - 晴天"
    assert res["source"] == "lrclib"


def test_auto_ktv_direct_url_enforces_600s_limit_and_derives_song_title(tmp_path, monkeypatch):
    fake_video = tmp_path / "cache" / "v2" / "x" / "Hoshimachi Suisei - BIBBIDIBA (official).mp4"
    fake_video.parent.mkdir(parents=True)
    fake_video.write_bytes(b"mp4")

    # Over 600s must fail BEFORE downloading
    monkeypatch.setattr(ktv, "probe_url_candidate", lambda url, p, c: {
        "id": "long1", "title": "1 Hour Mix", "duration": 3600, "channel": "Mix", "url": url,
    })
    args = auto_ktv.build_parser().parse_args([
        "https://www.youtube.com/watch?v=long1", "--offline-text", "--ass-only",
        "--outdir", str(tmp_path / "out"), "--cache-downloads", str(tmp_path / "cache"),
    ])
    with pytest.raises(ktv.KtvError, match="10 分钟以内"):
        auto_ktv.resolve_video("https://www.youtube.com/watch?v=long1", args, ktv.ApiBudget(0))

    # Valid <=600s video resolves clean Artist - Title for pipeline & LRCLIB
    monkeypatch.setattr(ktv, "probe_url_candidate", lambda url, p, c: {
        "id": "8ZP5eqm4JqM", "title": "Hoshimachi Suisei - BIBBIDIBA (official)",
        "duration": 172, "channel": "Suisei Channel", "url": "https://www.youtube.com/watch?v=8ZP5eqm4JqM",
    })
    monkeypatch.setattr(ktv, "download_mv", lambda cand, dest, p, c, h: fake_video)
    monkeypatch.setattr(ktv, "require_tool", lambda name, *a, **k: name)
    monkeypatch.setattr(ktv, "run_cmd", lambda *a, **k: types.SimpleNamespace(stdout="1080\n", rc=0))
    captured = {}

    def fake_pipeline(ns, budget=None):
        captured["song"] = ns.song
        captured["max_duration"] = ns.max_duration
        return {"ok": True, "ass": str(tmp_path / "a.ass"), "alignment": "mms_fa"}

    monkeypatch.setattr(ktv, "pipeline", fake_pipeline)
    summary = auto_ktv.run_song("https://youtu.be/8ZP5eqm4JqM?si=tracking", args)
    assert summary["ok"] is True
    assert captured["song"] == "Hoshimachi Suisei - BIBBIDIBA"
    assert captured["max_duration"] == 600.0
