import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

import auto_ktv as auto
import ktv_pipeline as kp


@pytest.mark.parametrize("flags", [[], ["--offline-text"]])
def test_no_relaxation(monkeypatch, tmp_path, flags):
    rows = [{"duration": d} for d in (None, 40, 901, 3600)]
    monkeypatch.setattr(kp, "search_candidates", lambda *a: rows)
    args = auto.build_parser().parse_args(["曲", "--cache-downloads", str(tmp_path), *flags])
    with pytest.raises(kp.KtvError, match="未找到 15 分钟以内的合适版本"):
        auto.resolve_video("曲", args, kp.ApiBudget(2))
    assert kp.filter_candidates(rows, 60, 0) == rows[2:]
    assert kp.filter_candidates([{"duration": 720}, {"duration": 900}], 60, 900) == [{"duration": 720}, {"duration": 900}]


@pytest.mark.parametrize("parser", [kp.build_parser, auto.build_parser])
def test_limit_must_be_finite(parser):
    for value in ["nan", "inf", "-1"]:
        with pytest.raises(SystemExit):
            parser().parse_args(["曲", "--max-duration", value])


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("limit,duration,ok", [(900, 900.01, False), (900, 900, True),
                                                (0, 3600, True), (0, float("nan"), False)])
def test_probe_before_audio(monkeypatch, tmp_path, cached, limit, duration, ok):
    video = tmp_path / "v2" / ("a" * 20 + "-1080") / "demo.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"data")
    os.utime(video, (1, 1))
    if cached:
        kp.write_song_cache(Path(str(video) + ".source.json"), "demo", {"pick_version": "v2", "height": 1080})
    def search(*a):
        assert not cached
        return [dict(title="demo", channel="artist", url="url", duration=240)]
    monkeypatch.setattr(kp, "search_candidates", search)
    monkeypatch.setattr(kp, "download_mv", lambda *a: video)
    monkeypatch.setattr(kp, "require_tool", lambda name, *a: name)
    monkeypatch.setattr(kp, "_prepare_runtime", lambda: None)
    def probe(cmd, **kwargs):
        assert cmd[0] == "ffprobe" and Path(cmd[-1]) == video
        return SimpleNamespace(rc=0, stdout=str(duration) if "format=duration" in cmd else "1080")
    monkeypatch.setattr(kp, "run_cmd", probe)
    monkeypatch.setattr(kp, "probe_video_resolution", lambda *a: (1920, 1080))
    class AudioReached(Exception):
        pass
    def audio(*a):
        raise AudioReached
    monkeypatch.setattr(kp, "extract_wav", audio)
    args = auto.build_parser().parse_args(["demo", "--offline-text", "--cache-downloads", str(tmp_path),
                                           "--outdir", str(tmp_path / "out"), "--max-duration", str(limit)])
    with pytest.raises(AudioReached if ok else kp.KtvError, match=None if ok else "时长"):
        auto.run_song("demo", args)
    assert video.stat().st_mtime > 1


def test_silent_process_tree_timeout(tmp_path):
    marker = tmp_path / "survived"
    sub = f"import time,pathlib;time.sleep(2);pathlib.Path({str(marker)!r}).touch()"
    parent = f"import subprocess,sys,time;subprocess.Popen([sys.executable,'-c',{sub!r}]);time.sleep(8)"
    start = time.monotonic()
    with pytest.raises(kp.KtvError, match="超时"):
        kp.run_cmd([sys.executable, "-c", parent], check=False, echo=False, timeout=0.8)
    assert time.monotonic() - start < 6
    time.sleep(2)
    assert not marker.exists()


def test_resource_budgets(tmp_path, monkeypatch):
    calls = []
    def run(cmd, **opts):
        calls.append(opts["timeout"])
        raise kp.fail("stop")
    monkeypatch.setattr(kp, "run_cmd", run)
    monkeypatch.setattr(kp.shutil, "disk_usage", lambda p: SimpleNamespace(free=10 * 1024**3))
    wav = tmp_path / "demo.wav"
    wav.write_bytes(b"data")
    for call in [lambda: kp.search_candidates("曲", 1, None, None),
                 lambda: kp.download_mv({"url": "url"}, tmp_path, None, None),
                 lambda: kp.separate_vocals(wav, tmp_path, "cpu", song="曲")]:
        with pytest.raises(kp.KtvError, match="stop"):
            call()
    assert calls == [60, 300, 480]
    monkeypatch.setattr(kp.shutil, "disk_usage", lambda p: SimpleNamespace(free=10 * 1024**3 - 1))
    with pytest.raises(kp.KtvError, match="10 GiB"):
        kp.download_mv({"url": "url"}, tmp_path, None, None)
    assert len(calls) == 3


def test_lru_protects_readers_and_other_files(tmp_path):
    assert auto.DOWNLOAD_LIMIT == 20 * 1024**3
    media = []
    for i in range(4):
        video = tmp_path / "v2" / ("%020x-1080" % i) / "file.mp4"
        video.parent.mkdir(parents=True)
        video.write_bytes(b"1")
        Path(str(video) + ".source.json").write_text("{}")
        os.utime(video, (1 + i, 1 + i))
        media.append(video)
    other = [tmp_path / "cookies.json", tmp_path / "v2" / "user.mp4", media[2].parent / "config.json"]
    for p in other:
        p.write_bytes(b"keep")
    with kp.cache_lock(media[0].parent):
        auto.trim_downloads(tmp_path, limit=3, active=media[1])
        assert [v.exists() for v in media] == [True, True, False, True]
    assert not Path(str(media[2]) + ".source.json").exists()
    auto.trim_downloads(tmp_path, limit=2)
    assert not media[0].exists()
    assert all(p.read_bytes() == b"keep" for p in other)

def test_aborted_fragment_counts_towards_limit(tmp_path):
    folder = tmp_path / "v2" / ("5" * 20 + "-1080")
    folder.mkdir(parents=True)
    fragment = folder / "file.f123.webm.part"
    fragment.write_bytes(b"partial")
    unrelated = folder / "notes.part"
    unrelated.write_bytes(b"keep")
    auto.trim_downloads(tmp_path, limit=1)
    assert not fragment.exists() and unrelated.read_bytes() == b"keep"
