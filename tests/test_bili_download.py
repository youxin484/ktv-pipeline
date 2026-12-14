"""Tests for Bilibili yt-dlp Referer/UA headers, temporary Netscape cookies, and 403/567 fallback."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import ktv_pipeline as kp


def _write_mock_cookies_json(path: Path) -> Path:
    payload = {
        "cookie_info": {
            "cookies": [
                {
                    "name": "SESSDATA",
                    "value": "mock_sess_val_123",
                    "domain": ".bilibili.com",
                    "path": "/",
                    "expires": 1893456000,
                    "secure": True,
                },
                {
                    "name": "bili_jct",
                    "value": "mock_csrf_val_456",
                    "domain": ".bilibili.com",
                    "path": "/",
                    "expires": 1893456000,
                    "secure": False,
                },
            ]
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_is_bilibili_url():
    assert kp.is_bilibili_url("https://www.bilibili.com/video/BV1kznW6xEjk/")
    assert kp.is_bilibili_url("https://m.bilibili.com/video/BV1kznW6xEjk")
    assert kp.is_bilibili_url("https://bilibili.com/video/BV1kznW6xEjk")
    assert kp.is_bilibili_url("https://b23.tv/abc1234")
    assert not kp.is_bilibili_url("https://www.youtube.com/watch?v=JoiN_iyMLno")
    assert not kp.is_bilibili_url("https://evil-bilibili.com/video/BV1kznW6xEjk")
    assert not kp.is_bilibili_url("")


def test_bili_netscape_cookies_file_generates_and_cleans_up_on_normal_and_error_exit(tmp_path):
    src = _write_mock_cookies_json(tmp_path / "cookies.json")

    captured_path = None
    with kp.bili_netscape_cookies_file(src) as tmp_cookie:
        assert tmp_cookie is not None
        captured_path = tmp_cookie
        assert tmp_cookie.is_file()
        lines = tmp_cookie.read_text(encoding="utf-8").splitlines()
        assert lines[0] == "# Netscape HTTP Cookie File"
        assert len(lines) == 3
        cols = lines[1].split("\t")
        assert cols == [".bilibili.com", "TRUE", "/", "TRUE", "1893456000", "SESSDATA", "mock_sess_val_123"]
        cols2 = lines[2].split("\t")
        assert cols2 == [".bilibili.com", "TRUE", "/", "FALSE", "1893456000", "bili_jct", "mock_csrf_val_456"]

    assert captured_path is not None and not captured_path.exists()

    # Exception inside context must still delete the temporary cookie file in finally.
    captured_err_path = None
    with pytest.raises(RuntimeError, match="boom"):
        with kp.bili_netscape_cookies_file(src) as tmp_cookie:
            captured_err_path = tmp_cookie
            assert tmp_cookie is not None and tmp_cookie.is_file()
            raise RuntimeError("boom")
    assert captured_err_path is not None and not captured_err_path.exists()

    # Missing cookies.json yields None cleanly.
    with kp.bili_netscape_cookies_file(tmp_path / "missing.json") as missing_cookie:
        assert missing_cookie is None


def test_ytdlp_site_args_bilibili_vs_youtube(tmp_path, monkeypatch):
    src = _write_mock_cookies_json(tmp_path / "cookies.json")
    monkeypatch.setattr(kp, "default_biliup_cookie", lambda: str(src))

    tmp_cookie_used = None
    with kp.ytdlp_site_args("https://www.bilibili.com/video/BV1kznW6xEjk/", "") as args:
        assert "--add-header" in args
        assert "Referer:https://www.bilibili.com/" in args
        assert "--user-agent" in args
        assert kp.BILI_DESKTOP_USER_AGENT in args
        assert "--cookies" in args
        idx = args.index("--cookies")
        tmp_cookie_used = Path(args[idx + 1])
        assert tmp_cookie_used.is_file()
    assert tmp_cookie_used is not None and not tmp_cookie_used.exists()

    # Non-Bilibili URL does not receive Bilibili Referer.
    with kp.ytdlp_site_args("https://www.youtube.com/watch?v=JoiN_iyMLno", "") as yt_args:
        assert "Referer:https://www.bilibili.com/" not in yt_args


def test_probe_url_candidate_bilibili_attaches_headers_cookies_and_retries(tmp_path, monkeypatch):
    src = _write_mock_cookies_json(tmp_path / "cookies.json")
    monkeypatch.setattr(kp, "default_biliup_cookie", lambda: str(src))
    monkeypatch.setattr(kp, "ytdlp_base", lambda: ["yt-dlp"])
    monkeypatch.setattr(kp, "ytdlp_runtime_args", lambda: [])

    seen_cmds = []
    cookie_paths = []

    def fake_run_cmd(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        if "--cookies" in cmd:
            p = Path(cmd[cmd.index("--cookies") + 1])
            assert p.is_file()
            cookie_paths.append(p)
        if len(seen_cmds) == 1:
            return SimpleNamespace(rc=1, stdout="", tail="ERROR: HTTP Error 567: Unknown Status")
        meta = {
            "id": "BV1kznW6xEjk",
            "title": "Holding Hands",
            "duration": 301.6,
            "uploader": "tester",
            "webpage_url": "https://www.bilibili.com/video/BV1kznW6xEjk/",
        }
        return SimpleNamespace(rc=0, stdout=json.dumps(meta), tail="")

    monkeypatch.setattr(kp, "run_cmd", fake_run_cmd)
    cand = kp.probe_url_candidate("https://www.bilibili.com/video/BV1kznW6xEjk/", "", "")
    assert cand["id"] == "BV1kznW6xEjk"
    assert len(seen_cmds) == 2
    assert "Referer:https://www.bilibili.com/" in seen_cmds[0]
    assert "--retries" in seen_cmds[1]
    assert cookie_paths and all(not p.exists() for p in cookie_paths)


def test_download_mv_bilibili_fallback_on_403_567_and_cleans_cookie(tmp_path, monkeypatch):
    src = _write_mock_cookies_json(tmp_path / "cookies.json")
    monkeypatch.setattr(kp, "default_biliup_cookie", lambda: str(src))
    monkeypatch.setattr(kp, "ytdlp_base", lambda: ["yt-dlp"])
    monkeypatch.setattr(kp, "ytdlp_runtime_args", lambda: [])
    monkeypatch.setattr(kp, "which_tool", lambda *a, **kw: None)

    seen_cmds = []
    cookie_paths = []
    out_file = tmp_path / "ok.mp4"

    def fake_run_cmd(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        if "--cookies" in cmd:
            p = Path(cmd[cmd.index("--cookies") + 1])
            assert p.is_file()
            cookie_paths.append(p)
        if len(seen_cmds) == 1:
            return SimpleNamespace(rc=1, stdout="", tail="ERROR: HTTP Error 403: Forbidden\nHTTP Error 567")
        out_file.write_bytes(b"fake-mp4-data")
        return SimpleNamespace(rc=0, stdout=str(out_file) + "\n", tail="")

    monkeypatch.setattr(kp, "run_cmd", fake_run_cmd)
    cand = {"url": "https://www.bilibili.com/video/BV1kznW6xEjk/", "title": "Holding Hands"}
    result = kp.download_mv(cand, tmp_path / "dl", proxy="", cookies="", max_height=1080)
    assert result == out_file
    assert len(seen_cmds) == 2
    # Primary uses Referer + UA + --cookies + --http-chunk-size 2M
    assert "Referer:https://www.bilibili.com/" in seen_cmds[0]
    assert "--user-agent" in seen_cmds[0]
    assert "--http-chunk-size" in seen_cmds[0]
    # Fallback switches to compatible mp4/m4a format and adds --retries
    assert "--retries" in seen_cmds[1]
    assert seen_cmds[1][seen_cmds[1].index("-f") + 1] != seen_cmds[0][seen_cmds[0].index("-f") + 1]
    # Temp cookie file cleaned up in finally
    assert cookie_paths and all(not p.exists() for p in cookie_paths)
