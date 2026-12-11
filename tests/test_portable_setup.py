import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import ktv_pipeline as ktv


@pytest.fixture
def checkout(monkeypatch, tmp_path):
    root = tmp_path / "moved checkout"
    root.mkdir()
    (root / "bin").mkdir()
    monkeypatch.setattr(ktv, "PROJECT_ROOT", root)
    other = tmp_path / "unrelated working directory"
    other.mkdir()
    monkeypatch.chdir(other)
    for setting in ktv._LOCAL_PATH_SETTINGS | {"DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL"}:
        monkeypatch.setenv(setting, "")
    return root


def executable(directory, name):
    path = directory / (f"{name}.exe" if os.name == "nt" else name)
    path.touch()
    return path


@pytest.mark.parametrize(("name", "setting"), [
    ("ffmpeg", "FFMPEG_BIN"), ("ffprobe", "FFPROBE_BIN"),
    ("biliup", "BILIUP_BIN"), ("deno", "DENO_BIN"),
])
def test_bundled_binary_wins_over_config_and_path(name, setting, checkout, monkeypatch):
    local = executable(checkout / "bin", name)
    fallback = executable(checkout, name)
    monkeypatch.setenv(setting, str(fallback))
    monkeypatch.setattr(ktv.shutil, "which", lambda _: str(fallback))
    assert ktv.which_tool(name, setting) == str(local)
    if name == "biliup":
        assert ktv.find_biliup() == str(local)


def test_unbundled_tools_resolve_config_relative_to_checkout_then_path(checkout, monkeypatch):
    alt = checkout / "alternate tools"
    alt.mkdir()
    override = executable(alt, "ffmpeg")
    global_path = executable(Path.cwd(), "ffmpeg")
    executable(checkout, "ffmpeg")  # A loose executable beside the source is not bundled.
    monkeypatch.setenv("FFMPEG_BIN", str(override.relative_to(checkout)))
    monkeypatch.setattr(ktv.shutil, "which", lambda _: str(global_path))
    assert ktv.which_tool("ffmpeg", "FFMPEG_BIN") == str(override)
    override.unlink()
    assert ktv.which_tool("ffmpeg", "FFMPEG_BIN") == str(global_path)


def test_config_and_default_paths_follow_the_checkout(checkout, monkeypatch):
    (checkout / ".env").write_text(
        'DEEPSEEK_BASE_URL="https://example.invalid/chat"\n'
        "DEEPSEEK_API_KEY=from-file\n"
        'BILIUP_COOKIE="private state/cookies.json"\n'
        "TORCH_HOME=.ktv_cache/torch\n",
        encoding="utf-8-sig",
    )
    monkeypatch.setenv("DEEPSEEK_API_KEY", "from-process")
    settings = ktv.build_parser().parse_args([])
    assert settings.outdir == str(checkout / "output")
    assert settings.cache_dir == str(checkout / ".ktv_cache")
    assert settings.biliup_cookie == str(checkout / "private state" / "cookies.json")
    assert os.environ["DEEPSEEK_API_KEY"] == "from-process"
    assert os.environ["DEEPSEEK_BASE_URL"] == "https://example.invalid/chat"
    assert os.environ["TORCH_HOME"] == str(checkout / ".ktv_cache" / "torch")
    youtube = checkout / "www.youtube.com_cookies.txt"
    youtube.touch()
    assert ktv.ytdlp_cookie_args(None) == ["--cookies", str(youtube)]


def test_local_config_cannot_mistake_the_endpoint_for_a_secret(checkout):
    (checkout / ".env").write_text("DEEPSEEK_BASE_URL=https://example.invalid/chat\n", encoding="utf-8")
    assert not ktv.deepseek_key_available()
    (checkout / "key.txt").write_text("sk-legacy-test\n", encoding="utf-8")
    assert ktv.deepseek_key_available()
    assert os.environ["DEEPSEEK_API_KEY"] == "sk-legacy-test"


def test_downloader_gets_full_local_paths_for_js_and_ffmpeg(checkout, monkeypatch):
    deno = executable(checkout / "bin", "deno")
    ffmpeg = executable(checkout / "bin", "ffmpeg")
    sys_node = executable(Path.cwd(), "node")
    monkeypatch.setattr(ktv.shutil, "which", lambda name: str(sys_node) if name == "node" else None)
    assert ktv.ytdlp_base() == [sys.executable, "-m", "yt_dlp"]

    def run(cmd, **_):
        assert cmd[cmd.index("--js-runtimes") + 1] == f"deno:{deno}"
        assert "--no-js-runtimes" in cmd
        assert cmd[cmd.index("--ffmpeg-location") + 1] == str(ffmpeg)
        assert all(not part.startswith("node:") for part in cmd)
        video = Path(cmd[cmd.index("-o") + 1]).with_name("cached.mp4")
        video.touch()
        return SimpleNamespace(rc=0, stdout=str(video))

    monkeypatch.setattr(ktv, "run_cmd", run)
    assert ktv.download_mv({"url": "https://example.invalid/mv"}, checkout / "media", None, None).is_file()
    deno.unlink()
    assert ktv.ytdlp_runtime_args() == ["--no-js-runtimes", "--js-runtimes", f"node:{sys_node}"]


def test_child_process_path_prepends_bin_once(checkout, monkeypatch):
    old = str(Path.cwd() / "global tools")
    monkeypatch.setenv("PATH", old)
    ktv._prepare_runtime()
    ktv._prepare_runtime()
    assert os.environ["PATH"].split(os.pathsep) == [str(checkout / "bin"), old]
