#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ktv_pipeline.py —— 全本地、几乎零 Token 的 KTV 逐字扫色字幕流水线。

设计原则（硬约束）：
1. 大模型（DeepSeek）永远不接触时间戳、毫秒数、ASS 代码。所有音频处理、时序对齐、
   字幕排版、扫色标签、分轨、压制、抽帧全部由本地开源工具 + 纯 Python 完成。
2. 整首歌最多 2 次 deepseek-chat 调用：
   - 调用 #1：仅当需要搜索/下载 MV 时，用「编号|时长|频道|标题」让模型挑官方 MV；
   - 调用 #2：ASR 出文本后，剥掉时间轴，用「行号|文本」让模型校正歌词并生成投稿元数据。
   任何情况下都不会出现第 3 次调用（ApiBudget 会在结构上拦住）。
3. 固定 System Prompt，命中 DeepSeek 前缀缓存（prompt_cache_hit_tokens 会打印出来）。

用法示例：
    python ktv_pipeline.py "夜に駆ける YOASOBI"
    python ktv_pipeline.py --video "media/某首歌.mp4"
    python ktv_pipeline.py "某首歌" --upload
    python ktv_pipeline.py --self-test
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import difflib
from functools import lru_cache
import gc
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
from urllib.parse import urlparse
import urllib.request
from pathlib import Path

from ktv_timing import (
    VocalActivityProfile, ass_silent_indices, ass_unvoiced, collapsed,
    cue_units, minimum_cue_duration, phonetic_unit_weights, project_char_spans, weighted_glyph_times,
)

def to_kana_flat(text: str) -> str:
    """日文归一成平假名（汉字/假名），非日文原样小写。"""
    t = re.sub(r"\s+", "", text or "")
    if not t:
        return ""
    if not re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", t):
        return t.lower()
    try:
        toks = ja_tokens(t)
    except Exception:
        toks = []
    if toks:
        return "".join((h or o) for o, h in toks)
    return t.lower()


VERSION = "1.2.0"

PROJECT_ROOT = Path(__file__).resolve().parent
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
_LOCAL_PATH_SETTINGS = frozenset({
    "FFMPEG_BIN", "FFPROBE_BIN", "BILIUP_BIN", "BILIUP_COOKIE", "DENO_BIN", "YTDLP_BIN",
    "TORCH_HOME", "XDG_CACHE_HOME", "HF_HOME",
})


def project_path(value):
    return PROJECT_ROOT / Path(os.path.expandvars(str(value))).expanduser()


def _load_local_env() -> None:
    """Read known settings from the checkout, with process settings taking precedence."""
    valid = _LOCAL_PATH_SETTINGS | {"DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL"}
    try:
        lines = (PROJECT_ROOT / ".env").read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError):
        lines = ()
    for line in lines:
        key, separator, value = line.removeprefix("export ").partition("=")
        key, value = key.strip(), value.strip()
        if not separator or key not in valid or os.environ.get(key, "").strip():
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if value:
            os.environ[key] = str(project_path(value)) if key in _LOCAL_PATH_SETTINGS else value

    if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        try:
            lines = (PROJECT_ROOT / "key.txt").read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeError):
            return
        for line in lines:
            line = line.strip()
            key, separator, value = line.partition("=")
            if separator and key.strip() == "DEEPSEEK_API_KEY":
                value = value.strip().strip('"').strip("'")
            elif not separator and line.startswith("sk-"):
                value = line
            else:
                continue
            if value:
                os.environ["DEEPSEEK_API_KEY"] = value
                break


DEEPSEEK_MODEL = "deepseek-chat"  # 硬编码：本项目只用 chat 模型，推理模型一律不使用

# ----------------------------------------------------------------------------
# 固定 System Prompt（每次请求字符串完全一致 → 命中前缀缓存，缓存命中部分不计费）
# -------------------------------------------------------------------------

SYSTEM_PROMPT_PICK = (
    "你是MV挑选器。用户给出一首歌的名字和若干候选视频（编号|时长|频道|标题）。"
    "你只输出一个整数编号，代表最接近官方原版MV的那一条。"
    "判断优先级：官方频道/官方账号 > 标题含官方、MV、Music Video、完整版 > 播放量更高的完整曲目；"
    "坚决排除翻唱、翻跳、切片、短版、reaction、教程、合集、直播录屏。"
    "只输出数字，不要标点、不要解释、不要换行。"
)

SYSTEM_PROMPT_LYRICS = (
    "你是卡拉OK歌词校对器与B站投稿元数据生成器。输入是某首歌的语音识别（ASR）结果，按行号给出，"
    "可能包含错字、漏字、语气词、乱码、重复片段。你要结合歌曲常识把每一行还原成正确歌词。\n"
    "严格遵守以下输出契约：\n"
    "1) 只输出纯文本，不要解释、不要Markdown、不要代码块、不要空行。\n"
    "2) 第一行固定为：[META] 标题 | 标签1,标签2,标签3,标签4 | 一句话简介\n"
    "   - 标题不超过60字，不要书名号；标签固定4个，用英文逗号分隔；简介不超过60字。\n"
    "3) 之后每行对应输入的一个行号，行号必须与输入完全一致，不合并、不拆分、不新增、不遗漏。\n"
    "4) 双语模式：行号|修正后原词|中文翻译；单语模式：行号|修正后原词。\n"
    "5) 原词保留原本语言（日文/英文/韩文等）的写法；翻译只翻这一行，不扩写、不加注释。\n"
    "6) 行内绝对不能出现竖线字符，也不要在行号前加任何前缀。"
)

MEDIA_SUFFIX = {".mp4", ".mkv", ".webm", ".mov", ".flv", ".m4a", ".mp3"}

# ASS 颜色（&HAABBGGRR）。PrimaryColour=已扫色，SecondaryColour=未扫色
ASS_HIGHLIGHT = "&H0000D7FF"  # 金色
ASS_BASE = "&H00FFFFFF"       # 白色
ASS_OUTLINE = "&H00000000"
ASS_SHADOW = "&H80000000"


# ----------------------------------------------------------------------------
# 日志 / 错误 / 通用工具
# ----------------------------------------------------------------------------


def _fix_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def log(msg: str, level: str = "信息") -> None:
    print("[%s] %s" % (level, msg), file=sys.stderr, flush=True)


PROGRESS_CB = None  # type: ignore[var-annotated]


def emit(step: str, message: str) -> None:
    log(message)
    cb = PROGRESS_CB
    if cb is not None:
        try:
            cb(step, message)
        except Exception:
            pass


class KtvError(Exception):
    """带中文说明的可预期错误。"""


def fail(msg: str) -> "KtvError":
    return KtvError(msg)


@contextmanager
def _process_tree(proc):
    """Windows 保留作业句柄，即使根进程先退出也可终止仍占用管道的后代。"""
    if os.name != "nt":
        import signal
        def stop():
            os.killpg(proc.pid, signal.SIGKILL)
        yield stop
        return

    import ctypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = ctypes.c_void_p
    job = ctypes.c_void_p(kernel.CreateJobObjectW(None, None))
    try:
        assigned = job and kernel.AssignProcessToJobObject(job, ctypes.c_void_p(int(proc._handle)))

        def stop():
            if assigned and kernel.TerminateJobObject(job, 1):
                return
            if proc.poll() is None:
                subprocess.run(["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
        yield stop
    finally:
        if job:
            kernel.CloseHandle(job)


def run_cmd(cmd, cwd=None, echo=True, check=True, timeout=None, env=None):
    cmd = [str(c) for c in cmd]
    if echo:
        log("$ " + " ".join(cmd), "命令")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            bufsize=1,
            start_new_session=timeout is not None and os.name != "nt",
        )
    except FileNotFoundError as exc:
        raise fail("找不到可执行文件：%s（%s）。请先安装并加入 PATH。" % (cmd[0], exc))
    except OSError as exc:
        raise fail("启动命令失败：%s（%s）" % (" ".join(cmd), exc))

    lines = []
    tail = []
    assert proc.stdout is not None
    def read_output():
        with proc.stdout:
            for raw in proc.stdout:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                lines.append(line)
                tail.append(line)
                if len(tail) > 50:
                    del tail[:-50]
                if echo:
                    print("   " + line[:600], file=sys.stderr, flush=True)

    if timeout is None:
        read_output()
        rc = proc.wait()
    else:
        # stdout 可能一直无换行，甚至被孙进程继承。主线程只等到统一截止时间。
        deadline = time.monotonic() + timeout
        with _process_tree(proc) as stop:
            reader = threading.Thread(target=read_output, daemon=True)
            reader.start()
            try:
                rc = proc.wait(timeout=max(0, deadline - time.monotonic()))
                reader.join(max(0, deadline - time.monotonic()))
                if reader.is_alive():
                    raise subprocess.TimeoutExpired(cmd, timeout)
            except subprocess.TimeoutExpired:
                try:
                    stop()
                except (OSError, subprocess.TimeoutExpired):
                    pass
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=5)
                reader.join(1)
                raise fail("命令执行超时（%g 秒）：%s" % (timeout, Path(cmd[0]).name)) from None

    class Result:
        pass

    res = Result()
    res.rc = rc
    res.stdout = "\n".join(lines)
    res.tail = "\n".join(tail[-30:])
    if rc != 0 and check:
        raise fail("命令执行失败（退出码 %s）：\n%s\n%s" % (rc, " ".join(cmd[:6]), res.tail))
    return res


def bundled_tool(name):
    filename = f"{name}.exe" if os.name == "nt" else name
    path = PROJECT_ROOT / "bin" / filename
    return str(path) if path.is_file() else None


def configured_tool(env_key):
    value = os.environ.get(env_key, "").strip() if env_key else ""
    path = project_path(value) if value else None
    return str(path.resolve()) if path is not None and path.is_file() else None


def which_tool(name: str, env_key=None):
    _load_local_env()
    return bundled_tool(name) or configured_tool(env_key) or shutil.which(name)


def _prepare_runtime():
    _load_local_env()
    # Whisper and Demucs also launch FFmpeg themselves by executable name.
    bin_dir = str(PROJECT_ROOT / "bin")
    override = configured_tool("FFMPEG_BIN")
    priority = [bin_dir] + ([str(Path(override).parent)] if override else [])
    original = os.environ.get("PATH", "").split(os.pathsep)
    keys = {os.path.normcase(os.path.normpath(path)) for path in priority}
    os.environ["PATH"] = os.pathsep.join(
        dict.fromkeys(priority + [path for path in original
                                 if path and os.path.normcase(os.path.normpath(path)) not in keys])
    )


def require_tool(name: str, env_key, hint: str) -> str:
    path = which_tool(name, env_key)
    if not path:
        raise fail("未找到 %s。%s" % (name, hint))
    return path


def probe_duration(ffprobe: str, media: Path) -> float:
    res = run_cmd(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(media)],
        echo=False, timeout=30,
        check=False,
    )
    try:
        return float(res.stdout.strip().splitlines()[-1]) if res.rc == 0 else 0.0
    except Exception:
        return 0.0


def probe_video_resolution(ffprobe: str, media: Path) -> tuple[int, int]:
    res = run_cmd(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "json", str(media)],
        echo=False,
        check=False,
    )
    try:
        stream = (json.loads(res.stdout).get("streams") or [])[0]
        width, height = int(stream["width"]), int(stream["height"])
    except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        raise fail("无法读取视频分辨率：%s" % media)
    if width <= 0 or height <= 0:
        raise fail("视频分辨率无效：%dx%d" % (width, height))
    return width, height


def ass_canvas_for_video(video_w: int, video_h: int, base_height: int = 1080) -> tuple[int, int]:
    if video_w <= 0 or video_h <= 0 or base_height <= 0:
        raise fail("视频或 ASS 画布分辨率无效：%sx%s" % (video_w, video_h))
    return max(1, int(round(base_height * video_w / video_h))), base_height


def slugify(text: str, limit: int = 40) -> str:
    s = re.sub(r"[\\/:*?\"<>|｜\r\n\t]", "_", text).strip()
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" ._")[:limit].strip(" .") or "ktv"
    return s


def fmt_ass_time(seconds: float) -> str:
    cs = int(round(max(0.0, seconds) * 100))
    h = cs // 360000
    m = (cs // 6000) % 60
    s = (cs % 6000) / 100.0
    return "%d:%02d:%05.2f" % (h, m, s)


def fmt_mmss(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return "%d:%02d" % (seconds // 60, seconds % 60)


def ass_escape(text: str) -> str:
    """去掉 ASS 里会被当成绘制指令/overriding tag 的字符。"""
    if not text:
        return ""
    s = re.sub(r"[\x00-\x1f]", " ", text)
    s = s.replace("\\", "＼").replace("{", "｛").replace("}", "｝")
    return s


def ffmpeg_filter_path(path) -> str:
    """把 Windows 绝对路径安全地塞进 ffmpeg 的 filtergraph（实测标定）。

    ffmpeg 对 -vf 的值是「两层解析」：先 filtergraph 拆链（`,;[]`），再拆滤镜参数（`:`）。
    实测在 1920x1080 中文目录 + 盘符冒号下：
      - 盘符冒号必须两个反斜杠（`F\\\\:/a/b.ass`），一个会被当成参数分隔符 → rc!=0；
      - `,;[]` 只需一个反斜杠；
      - 单引号无法转义（两种写法都失败），调用方要改走「切到 .ass 所在目录 + 相对路径」。
    """
    s = str(path).replace("\\", "/")
    out = []
    for ch in s:
        if ch == ":":
            out.append("\\\\:")
        elif ch in ",;[]":
            out.append("\\" + ch)
        else:
            out.append(ch)
    return "".join(out)


def filter_path_unsupported(path) -> bool:
    """该路径里的字符无法在 filtergraph 中表达（只能靠相对路径兜底）。"""
    return "'" in str(path)


# ----------------------------------------------------------------------------
# DeepSeek 调用（stdlib urllib，无第三方依赖；严格 2 次配额）
# ----------------------------------------------------------------------------


class ApiBudget:
    def __init__(self, limit: int = 2):
        self.limit = limit
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cache_hit_tokens = 0
        self.cache_miss_tokens = 0

    def consume(self, tag: str) -> None:
        if self.calls >= self.limit:
            raise fail(
                "本流水线把 DeepSeek 调用严格限制在 %d 次以内（已用完 %d 次，当前请求：%s）。"
                "请检查是否误加了额外调用，或改用 --offline-text 走纯本地流程。" % (self.limit, self.calls, tag)
            )
        self.calls += 1


def _post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:400]
        except Exception:
            pass
        raise fail("DeepSeek 返回 HTTP %s：%s" % (exc.code, detail))
    except urllib.error.URLError as exc:
        raise fail("无法连接 DeepSeek：%s（检查网络/代理，或 DEEPSEEK_BASE_URL）" % exc.reason)
    except TimeoutError:
        raise fail("DeepSeek 请求超时")
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        raise fail("DeepSeek 返回的不是 JSON：%s" % body[:400])


def deepseek_chat(
    *,
    budget: ApiBudget,
    messages,
    max_tokens: int,
    tag: str,
    cache_dir=None,
    temperature: float = 0.0,
    timeout: float = 180.0,
) -> str:
    """发一次 chat/completions，打印 token 用量。命中本地缓存时不消耗配额。"""
    _load_local_env()
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise fail(
            "缺少 DEEPSEEK_API_KEY（环境变量、项目根目录 .env 或 key.txt 均未找到）。\n"
            "  Windows:  set DEEPSEEK_API_KEY=sk-xxxx   （或 setx 永久生效后重开终端）\n"
            "  Linux/macOS: export DEEPSEEK_API_KEY=sk-xxxx\n"
            "  或者：把 key 写进项目根目录 key.txt（内容形如 DEEPSEEK_API_KEY=sk-xxxx）\n"
            "也可以用 --offline-text 跳过全部模型调用（纯本地出片，只是歌词=ASR原文）。"
        )

    base_url = os.environ.get("DEEPSEEK_BASE_URL", DEEPSEEK_URL).strip() or DEEPSEEK_URL
    model = DEEPSEEK_MODEL
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
    }

    cache_path = None
    if cache_dir:
        key_src = json.dumps([model, messages, max_tokens], ensure_ascii=False, sort_keys=True)
        key = hashlib.sha1(key_src.encode("utf-8")).hexdigest()
        cache_path = Path(cache_dir) / ("%s_%s.json" % (tag, key))
    if cache_path is not None and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            log("[缓存] %s 命中本地响应缓存，本次不消耗任何 token" % tag)
            return cached["text"]
        except Exception:
            pass

    budget.consume(tag)
    started = time.time()
    data = _post_json(
        base_url,
        payload,
        {"Content-Type": "application/json", "Authorization": "Bearer " + api_key},
        timeout,
    )
    choices = data.get("choices") or []
    if not choices:
        raise fail("DeepSeek 响应缺少 choices：%s" % json.dumps(data, ensure_ascii=False)[:400])
    text = (choices[0].get("message") or {}).get("content") or ""

    usage = data.get("usage") or {}
    budget.prompt_tokens += int(usage.get("prompt_tokens") or 0)
    budget.completion_tokens += int(usage.get("completion_tokens") or 0)
    budget.cache_hit_tokens += int(usage.get("prompt_cache_hit_tokens") or 0)
    budget.cache_miss_tokens += int(usage.get("prompt_cache_miss_tokens") or 0)
    log(
        "[API] %s 用时 %.1fs | prompt_tokens=%s completion_tokens=%s total_tokens=%s "
        "prompt_cache_hit_tokens=%s prompt_cache_miss_tokens=%s"
        % (
            tag,
            time.time() - started,
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
            usage.get("total_tokens"),
            usage.get("prompt_cache_hit_tokens"),
            usage.get("prompt_cache_miss_tokens"),
        )
    )

    if cache_path is not None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps({"text": text, "usage": usage}, ensure_ascii=False, indent=1), encoding="utf-8"
            )
        except Exception:
            pass
    return text


def deepseek_key_available() -> bool:
    _load_local_env()
    return bool(os.environ.get("DEEPSEEK_API_KEY", "").strip())


# ----------------------------------------------------------------------------
# 1) 搜索候选 + 让模型挑官方 MV
# ----------------------------------------------------------------------------


def ytdlp_base():
    _load_local_env()
    executable = bundled_tool("yt-dlp") or configured_tool("YTDLP_BIN")
    if executable:
        return [executable]
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        executable = shutil.which("yt-dlp")
        if executable:
            return [executable]
        raise fail("未找到 yt-dlp。请运行 setup_windows.ps1，或将 yt-dlp.exe 放入项目 bin 目录。")
    return [sys.executable, "-m", "yt_dlp"]


BILI_DESKTOP_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_BILI_HTTP_BLOCK_RE = re.compile(r"HTTP Error\s*(?:403|567)\b|\b403:\s*Forbidden\b|\b567\b", re.IGNORECASE)


def is_bilibili_url(url: str) -> bool:
    """判断 URL 是否属于 B 站（bilibili.com 或 b23.tv）。"""
    raw = str(url or "").strip()
    if not raw:
        return False
    try:
        host = (urlparse(raw).hostname or "").strip().lower().rstrip(".")
    except Exception:
        return False
    return host in {"bilibili.com", "b23.tv"} or host.endswith(".bilibili.com") or host.endswith(".b23.tv")


def _is_bili_http_block(text: str) -> bool:
    return bool(_BILI_HTTP_BLOCK_RE.search(str(text or "")))


def _sanitize_netscape_field(value) -> str:
    return str(value or "").replace("\r", "").replace("\n", "").replace("\t", "").strip()


@contextmanager
def bili_netscape_cookies_file(cookie_json_path: str | Path | None = None):
    """只读解析本地 cookies.json 中的 cookie_info.cookies，生成临时 Netscape cookies.txt 并在退出时立即清理。"""
    src = Path(cookie_json_path) if cookie_json_path else (
        Path(default_biliup_cookie()) if default_biliup_cookie() else (PROJECT_ROOT / "cookies.json")
    )
    if not src.is_file():
        yield None
        return

    lines = ["# Netscape HTTP Cookie File"]
    try:
        data = json.loads(src.read_text(encoding="utf-8"))
        raw_cookies = (data.get("cookie_info") or {}).get("cookies") or []
        for item in raw_cookies:
            if not isinstance(item, dict):
                continue
            name = _sanitize_netscape_field(item.get("name"))
            val = item.get("value")
            if not name or val is None:
                continue
            value = _sanitize_netscape_field(val)
            domain = _sanitize_netscape_field(item.get("domain")) or ".bilibili.com"
            include_subdomains = "TRUE" if domain.startswith(".") else "FALSE"
            cookie_path = _sanitize_netscape_field(item.get("path")) or "/"
            secure = "TRUE" if item.get("secure") else "FALSE"
            try:
                expires = max(0, int(item.get("expires") or 0))
            except (TypeError, ValueError):
                expires = 0
            lines.append(f"{domain}\t{include_subdomains}\t{cookie_path}\t{secure}\t{expires}\t{name}\t{value}")
    except Exception:
        yield None
        return

    if len(lines) <= 1:
        yield None
        return

    tmp_path = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix="ktv-bili-ck-", suffix=".txt")
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(lines) + "\n")
        yield tmp_path
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


@contextmanager
def ytdlp_site_args(url: str, cookies, *, cookie_json_path: str | Path | None = None):
    """按站点返回 yt-dlp 附加参数：B 站自动附 Referer/桌面 UA 与临时 Netscape Cookie，其他站点保持原逻辑。"""
    if not is_bilibili_url(url):
        yield ytdlp_cookie_args(cookies)
        return

    extra = [
        "--add-header", "Referer:https://www.bilibili.com/",
        "--user-agent", BILI_DESKTOP_USER_AGENT,
    ]
    if cookies:
        yield ["--cookies-from-browser", cookies, *extra]
        return

    with bili_netscape_cookies_file(cookie_json_path) as tmp_cookie:
        if tmp_cookie is not None:
            yield [*extra, "--cookies", str(tmp_cookie)]
        else:
            for name in ("bilibili_cookies.txt", "www.bilibili.com_cookies.txt"):
                path = PROJECT_ROOT / name
                if path.is_file():
                    yield [*extra, "--cookies", str(path)]
                    return
            yield extra


def ytdlp_cookie_args(cookies):
    """显式指定浏览器 Cookie 时优先使用；否则根目录有 Cookie 导出文件就自动挂载。"""
    if cookies:
        return ["--cookies-from-browser", cookies]
    for name in ("youtube_cookies.txt", "www.youtube.com_cookies.txt"):
        path = PROJECT_ROOT / name
        if path.is_file():
            return ["--cookies", str(path)]
    return []


def ytdlp_runtime_args():
    """Pass explicit JS executable paths so yt-dlp uses the same lookup order."""
    runtimes = ("deno", "node")
    local = [(name, bundled_tool(name)) for name in runtimes]
    resolved = local if any(path for _, path in local) else [
        (name, which_tool(name, "DENO_BIN" if name == "deno" else None)) for name in runtimes
    ]
    options = [arg for name, path in resolved if path for arg in ("--js-runtimes", f"{name}:{path}")]
    return ["--no-js-runtimes", *options] if options else []


def _strip_query_bracket_gloss(song: str) -> str:
    """Strip parenthetical/bracketed translations or subtitles like 'Rendezvous（幽会）' -> 'Rendezvous'."""
    raw = str(song or "").strip()
    if not raw:
        return ""
    cleaned = re.sub(r"\s*[\(（\[【][^()（）\[\]【】]*[\)）\]】]\s*", " ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -–—/｜|·,，")
    return cleaned


def search_candidates(song: str, count: int, proxy, cookies):
    def _search_once(query: str):
        cmd = ytdlp_base() + [
            "--flat-playlist",
            "--dump-json",
            "--skip-download",
            "--no-warnings",
            "ytsearch%d:%s" % (count, query),
        ]
        if proxy:
            cmd += ["--proxy", proxy]
        cmd += ytdlp_cookie_args(cookies)
        cmd += ytdlp_runtime_args()
        res = run_cmd(cmd, echo=False, check=False, timeout=60)
        found = []
        for line in res.stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            found.append(obj)
        return found, res

    entries, res = _search_once(song)
    if not entries:
        fallback_q = _strip_query_bracket_gloss(song)
        if fallback_q and fallback_q.casefold() != str(song or "").strip().casefold():
            log("[搜索] 原关键词「%s」无结果，自动去掉括号译名/副标题重试：%s" % (song, fallback_q), "提示")
            entries, res = _search_once(fallback_q)
    if not entries:
        raise fail("yt-dlp 没搜到任何结果（关键词：%s）。\n%s\n换个关键词，或直接用 --video 指定本地文件。" % (song, res.tail))

    cands = []
    for obj in entries:
        vid = obj.get("id") or ""
        url = obj.get("webpage_url") or obj.get("url") or ("https://www.youtube.com/watch?v=%s" % vid if vid else "")
        cands.append(
            {
                "id": vid,
                "title": (obj.get("title") or "").strip(),
                "duration": obj.get("duration"),
                "channel": (obj.get("channel") or obj.get("uploader") or obj.get("channel_id") or "").strip(),
                "url": url,
                "view_count": obj.get("view_count") or 0,
                "description": (obj.get("description") or "").strip(),
                "channel_is_verified": bool(obj.get("channel_is_verified")),
            }
        )
    return cands


def probe_url_candidate(url: str, proxy, cookies) -> dict:
    """Fetch single-video metadata via yt-dlp without downloading (for direct URL mode)."""
    def _build_probe_cmd(site_args, extra=None):
        cmd = ytdlp_base() + [
            "--no-playlist",
            "--dump-single-json",
            "--skip-download",
            "--no-warnings",
        ]
        if proxy:
            cmd += ["--proxy", proxy]
        cmd += site_args
        cmd += ytdlp_runtime_args()
        if extra:
            cmd += extra
        cmd.append(url)
        return cmd

    def _parse_single_json(stdout: str):
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    parsed = json.loads(line)
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    continue
        return None

    with ytdlp_site_args(url, cookies) as site_args:
        res = run_cmd(_build_probe_cmd(site_args), echo=False, check=False, timeout=45)
        obj = _parse_single_json(res.stdout)
        if obj is None and is_bilibili_url(url) and _is_bili_http_block(res.tail):
            res = run_cmd(
                _build_probe_cmd(site_args, ["--retries", "3", "--fragment-retries", "3"]),
                echo=False,
                check=False,
                timeout=60,
            )
            obj = _parse_single_json(res.stdout)

    if not isinstance(obj, dict):
        raise fail("yt-dlp 无法解析该链接（%s）。\n%s" % (url[:120], res.tail))
    vid = obj.get("id") or ""
    resolved_url = obj.get("webpage_url") or url
    return {
        "id": vid,
        "title": (obj.get("title") or "").strip(),
        "duration": obj.get("duration"),
        "channel": (obj.get("channel") or obj.get("uploader") or obj.get("channel_id") or "").strip(),
        "url": resolved_url,
        "view_count": obj.get("view_count") or 0,
        "description": (obj.get("description") or "").strip(),
        "channel_is_verified": bool(obj.get("channel_is_verified")),
    }


# 离线选片（零 Token）通用打分规则：规避剪短版/翻唱/二创/纯伴奏，偏向官方原版/Topic 标准单曲。
_OFFLINE_STRONG_PENALTY_TERMS = (
    ("shortened", r"\bshortened(?:\s+version)?\b"),
    ("short ver", r"\bshort\s+ver(?:sion)?\.?\b"),
    ("tv size", r"\btv[\s\-_]*(?:size|ver(?:sion)?)\b"),
    ("cut ver", r"\bcut\s+ver(?:sion)?\b"),
    ("teaser", r"\bteaser\b"),
    ("trailer", r"\btrailer\b"),
    ("preview", r"\bpreview\b"),
    ("预告", r"预告|預告"),
    ("试听", r"试听|試聽"),
    ("片段", r"片段|剪辑|剪輯"),
    ("cover", r"\bcover\b"),
    ("piano cover", r"\bpiano\s+(?:cover|ver(?:sion)?|arrangement)\b|钢琴版|鋼琴版|ピアノ(?:アレンジ|カバー)"),
    ("翻唱", r"翻唱|歌ってみた|弾いてみた|踊ってみた|吹奏楽|弹唱|彈唱|演奏"),
    ("reaction", r"\breact(?:ions?|s\s+to)?\b|リアクション"),
    ("reverb", r"\breverb(?:ed)?\b|混响|混響|リバーブ"),
    ("echo", r"\becho\b|回声|回聲|エコー"),
    ("bass boosted", r"\bbass[\s\-_]*boost(?:ed)?\b|重低音"),
    ("nightcore", r"\bnightcore\b|\bdaycore\b|\bnightstep\b"),
    ("sped up", r"\bsped[\s\-_]*up\b|\bspeed[\s\-_]*up\b|加速版|加速"),
    ("slowed", r"\bslowed\b|\bslow\s*down\b|降速版|降速|变速|變速"),
    ("pitched", r"\bpitch(?:ed)?(?:\s*(?:up|down|shift(?:ed)?))?\b|升调|升調|降调|降調|变调|變調"),
    ("1 hour", r"\b(?:1|10|24)\s*(?:hours?|hrs?)\b|(?:1|10|24)\s*(?:小时|小時)"),
    ("loop", r"\bloop(?:ed|ing)?\b|单曲循环|單曲循環|循环版|循環版"),
    ("karaoke", r"\bkaraoke\b|カラオケ|卡拉\s*ok|\bktv\s*版"),
    ("instrumental", r"\binstrumental\b|\boff[\s\-_]*vocal\b|\bbacking\s+track\b|オフボーカル|ガイドメロディ|\binst\.?\b"),
    ("伴奏", r"伴奏|纯音乐|純音樂|消音|无人声|無人聲"),
    ("8d", r"\b(?:8d|3d|16d|32d)\b"),
    ("remix", r"\bremix\b|\bmashup\b|\bbootleg\b"),
    ("acapella", r"\ba\s*cappella\b|\bacapella\b"),
    ("parody", r"\bparody\b|恶搞|惡搞|鬼畜"),
    ("tutorial", r"\btutorial\b|\blesson\b|教学|教學"),
    ("movieclips", r"\bmovieclips\b"),
)

_OFFLINE_MODERATE_PENALTY_TERMS = (
    ("lyrics", r"\blyrics?\b|\blyric\s+video\b|\bcolor\s+coded\b|歌词版|歌詞版|歌詞付き|字幕版|中字|和訳|가사|해석|번역"),
    ("live", r"\blive\b|\bconcert\b|\bfancam\b|现场|現場|演唱会|演唱會|直拍"),
    ("first take", r"\bthe\s+first\s+take\b"),
)

_OFFLINE_OFFICIAL_TITLE_RE = re.compile(
    r"\bofficial\s+(?:(?:4k|hd)\s+)?(?:music\s+video|video|mv|audio)\b"
    r"|[\(\[【（]\s*official\s*[\)\]】）]"
    r"|官方\s*mv|官方版|官方完整版|完整版|公式\s*(?:mv|ミュージックビデオ)",
    re.I,
)


_OFFLINE_MODDED_AUDIO_LABELS = frozenset({
    "reverb", "echo", "bass boosted", "nightcore", "sped up",
    "slowed", "pitched", "1 hour", "loop", "8d",
})


def _extract_cand_title_channel(title, channel: str = "") -> tuple[str, str]:
    if isinstance(title, dict):
        return str(title.get("title") or ""), str(channel or title.get("channel") or "")
    return str(title or ""), str(channel or "")


def has_strong_mv_penalty(title, channel: str = "", song: str = "") -> bool:
    """Return True if a candidate title/channel hits a non-standard strong penalty (karaoke/cover/inst/etc.)."""
    t_str, c_str = _extract_cand_title_channel(title, channel)
    haystack = unicodedata.normalize("NFKC", f"{t_str} {c_str}")
    song_norm = unicodedata.normalize("NFKC", song or "")
    return any(
        re.search(pattern, haystack, flags=re.I) and not re.search(pattern, song_norm, flags=re.I)
        for _label, pattern in _OFFLINE_STRONG_PENALTY_TERMS
    )


def has_modded_audio_penalty(title, channel: str = "", song: str = "") -> bool:
    """Return True if candidate hits audio-altering derivative keywords (slowed/reverb/nightcore/pitched/loop/etc.)."""
    t_str, c_str = _extract_cand_title_channel(title, channel)
    haystack = unicodedata.normalize("NFKC", f"{t_str} {c_str}")
    song_norm = unicodedata.normalize("NFKC", song or "")
    return any(
        re.search(pattern, haystack, flags=re.I) and not re.search(pattern, song_norm, flags=re.I)
        for label, pattern in _OFFLINE_STRONG_PENALTY_TERMS
        if label in _OFFLINE_MODDED_AUDIO_LABELS
    )


_MV_RELEVANCE_MIN = 0.35
_EN_REL_STOPWORDS = frozenset({"the", "a", "an", "of", "to", "in", "on", "at", "by", "for", "and", "or", "feat", "ft"})


@lru_cache(maxsize=512)
def _ja_romaji_key(text: str) -> str:
    try:
        import pykakasi

        conv = pykakasi.kakasi().convert(text)
        raw = "".join(item.get("hepburn") or "" for item in conv).lower()
        return "".join(ch for ch in raw if "a" <= ch <= "z")
    except Exception:
        return ""


@lru_cache(maxsize=512)
def _zh_pinyin_key(text: str) -> str:
    try:
        from pypinyin import Style, lazy_pinyin

        raw = "".join(lazy_pinyin(text, style=Style.NORMAL)).lower()
        return "".join(ch for ch in raw if "a" <= ch <= "z")
    except Exception:
        return ""


def _collapse_spelled_hyphens(text: str) -> str:
    # Collapse spelled-out titles like "L-O-V-E" -> "love" so they don't shatter into single letters.
    return re.sub(
        r"(?<![a-z0-9])([a-z])(?:-[a-z]){2,}(?![a-z0-9])",
        lambda m: m.group(0).replace("-", ""),
        text,
        flags=re.I,
    )


def _rel_tokens(text: str) -> list[str]:
    norm = _collapse_spelled_hyphens(unicodedata.normalize("NFKC", str(text or "")).casefold())
    raw = re.findall(r"[a-z0-9]+|[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+", norm)
    tokens = [t for t in raw if t]
    meaningful = [t for t in tokens if not (t.isascii() and len(t) == 1)]
    return meaningful or tokens


def _token_match_score(qtok: str, target_norm: str, target_tokens: list[str], target_pinyin: str) -> float:
    if not qtok or not target_norm:
        return 0.0
    if qtok.isascii():
        if qtok in target_tokens:
            return 1.0
        # Match joined tokens (e.g. "kickback" vs "kick back") or prefix/suffix for >=4 chars
        joined = "".join(t for t in target_tokens if t.isascii())
        if len(qtok) >= 4 and qtok in joined:
            return 0.9
        if len(qtok) >= 4:
            for t in target_tokens:
                if t.isascii() and (t.startswith(qtok) or qtok.startswith(t)) and min(len(t), len(qtok)) >= 4:
                    return 0.85
        if len(qtok) >= 6:
            best = max((difflib.SequenceMatcher(None, qtok, t).ratio() for t in target_tokens if t.isascii() and len(t) >= 5), default=0.0)
            if best >= 0.80:
                return best
        return 0.0

    # CJK / Kana / Hangul token
    if qtok in target_norm:
        return 1.0
    if len(qtok) >= 2:
        # Character overlap for slight Traditional/Simplified or spacing differences
        chars = [ch for ch in qtok if ch.isalnum()]
        if chars:
            hit = sum(1 for ch in chars if ch in target_norm) / len(chars)
            if hit >= 0.75:
                return hit
    # Simplified <-> Traditional Chinese via Pinyin
    if re.search(r"[\u3400-\u9fff]", qtok):
        q_py = _zh_pinyin_key(qtok)
        if len(q_py) >= 4 and target_pinyin and q_py in target_pinyin:
            return 0.95
    # Kana / Kanji <-> Romaji (e.g., ビビデバ <-> BIBBIDIBA, カタオモイ <-> Kataomoi)
    if re.search(r"[\u3040-\u30ff\u3400-\u9fff]", qtok):
        q_rom = _ja_romaji_key(qtok)
        if len(q_rom) >= 4:
            ascii_targets = [t for t in target_tokens if t.isascii() and len(t) >= 4]
            joined_ascii = "".join(ascii_targets)
            if q_rom in joined_ascii:
                return 0.92
            best = max((difflib.SequenceMatcher(None, q_rom, t).ratio() for t in ascii_targets), default=0.0)
            if best >= 0.75:
                return best
    return 0.0


def _group_relevance(tokens: list[str], target_norm: str, target_tokens: list[str], target_pinyin: str) -> float:
    if not tokens:
        return 1.0
    weights = []
    hits = []
    for tok in tokens:
        w = 0.35 if tok in _EN_REL_STOPWORDS and len(tokens) > 1 else 1.0
        weights.append(w)
        hits.append(w * _token_match_score(tok, target_norm, target_tokens, target_pinyin))
    total_w = sum(weights)
    return sum(hits) / total_w if total_w > 0 else 0.0


def _mv_candidate_relevance_single(cand: dict, song_raw: str) -> dict:
    title_norm = _collapse_spelled_hyphens(unicodedata.normalize("NFKC", str(cand.get("title") or "")).casefold())
    channel_norm = _collapse_spelled_hyphens(unicodedata.normalize("NFKC", str(cand.get("channel") or "")).casefold())
    meta_norm = f"{title_norm} {channel_norm}".strip()
    title_tokens = _rel_tokens(title_norm)
    meta_tokens = _rel_tokens(meta_norm)
    title_py = _zh_pinyin_key(title_norm) if re.search(r"[\u3400-\u9fff]", title_norm) else ""
    meta_py = _zh_pinyin_key(meta_norm) if re.search(r"[\u3400-\u9fff]", meta_norm) else ""

    # Parse candidate's own Artist / Track side when formatted like "Aimer 『Kataomoi』" or "Artist - Title"
    cand_artist_raw, cand_track_raw = parse_artist_track_from_title(
        str(cand.get("title") or ""), "", str(cand.get("channel") or "")
    )
    cand_artist_norm = _collapse_spelled_hyphens(unicodedata.normalize("NFKC", f"{cand_artist_raw} {channel_norm}").casefold())
    cand_artist_tokens = _rel_tokens(cand_artist_norm)
    cand_artist_py = _zh_pinyin_key(cand_artist_norm) if re.search(r"[\u3400-\u9fff]", cand_artist_norm) else ""

    cand_track_norm = _collapse_spelled_hyphens(unicodedata.normalize("NFKC", cand_track_raw or str(cand.get("title") or "")).casefold())
    cand_track_tokens = _rel_tokens(cand_track_norm)
    cand_track_py = _zh_pinyin_key(cand_track_norm) if re.search(r"[\u3400-\u9fff]", cand_track_norm) else ""

    exp_artist, exp_track = parse_explicit_artist_track(song_raw)
    artist_tokens: list[str] = []
    track_tokens: list[str] = []

    if exp_artist and exp_track:
        artist_tokens = _rel_tokens(exp_artist)
        track_tokens = _rel_tokens(exp_track)
    else:
        space_parts = [p for p in _collapse_spelled_hyphens(song_raw).split() if p]
        if len(space_parts) >= 2:
            # Check if leading token(s) clearly match the candidate's artist/channel (e.g. "Vaundy 僕は今日も", "aimer L-O-V-E")
            lead1_tokens = _rel_tokens(space_parts[0])
            lead1_is_artist = bool(lead1_tokens) and _group_relevance(
                lead1_tokens, cand_artist_norm, cand_artist_tokens, cand_artist_py
            ) >= 0.8
            if lead1_is_artist:
                artist_tokens = lead1_tokens
                track_tokens = _rel_tokens(" ".join(space_parts[1:]))
            elif len(space_parts) >= 3:
                lead2_tokens = _rel_tokens(" ".join(space_parts[:2]))
                if lead2_tokens and _group_relevance(
                    lead2_tokens, cand_artist_norm, cand_artist_tokens, cand_artist_py
                ) >= 0.8:
                    artist_tokens = lead2_tokens
                    track_tokens = _rel_tokens(" ".join(space_parts[2:]))
        if not track_tokens:
            track_tokens = _rel_tokens(song_raw)

    # When artist is identified (explicitly or via artist-prefix), verify track against candidate's track/title!
    if artist_tokens:
        artist_rel = _group_relevance(artist_tokens, meta_norm, meta_tokens, meta_py)
        # Check track against candidate track side only when candidate's parsed artist actually matches the query artist
        # (so reversed "Title - Artist" uploads still match cleanly).
        cand_artist_only_norm = _collapse_spelled_hyphens(unicodedata.normalize("NFKC", cand_artist_raw).casefold())
        cand_artist_only_tokens = _rel_tokens(cand_artist_only_norm)
        cand_artist_only_py = _zh_pinyin_key(cand_artist_only_norm) if re.search(r"[\u3400-\u9fff]", cand_artist_only_norm) else ""
        cand_artist_matches = bool(cand_artist_raw) and (
            _group_relevance(artist_tokens, cand_artist_only_norm, cand_artist_only_tokens, cand_artist_only_py) >= 0.6
        )
        track_rel_side = _group_relevance(track_tokens, cand_track_norm, cand_track_tokens, cand_track_py)
        track_rel_title = _group_relevance(track_tokens, title_norm, title_tokens, title_py)
        track_rel = track_rel_side if (cand_track_raw and cand_artist_matches) else track_rel_title
    else:
        artist_rel = 0.0
        track_rel = _group_relevance(track_tokens, title_norm, title_tokens, title_py)

    return {
        "track_rel": round(track_rel, 4),
        "artist_rel": round(artist_rel, 4),
        "relevant": track_rel >= _MV_RELEVANCE_MIN,
    }


def mv_candidate_relevance(cand: dict, song: str = "") -> dict:
    """Measure how well a YouTube candidate matches the requested song title (and optional artist)."""
    song_raw = unicodedata.normalize("NFKC", str(song or "")).strip()
    if not song_raw:
        return {"track_rel": 1.0, "artist_rel": 0.0, "relevant": True}
    best = _mv_candidate_relevance_single(cand, song_raw)
    stripped = unicodedata.normalize("NFKC", _strip_query_bracket_gloss(song)).strip()
    if stripped and stripped.casefold() != song_raw.casefold():
        alt = _mv_candidate_relevance_single(cand, stripped)
        if (alt["track_rel"], alt["artist_rel"]) > (best["track_rel"], best["artist_rel"]):
            return alt
    return best


def score_mv_candidate(cand: dict, song: str = "", rank: int = 0) -> float:
    """Zero-token heuristic score for ranking YouTube MV candidates."""
    title = str(cand.get("title") or "")
    channel = str(cand.get("channel") or "")
    desc = str(cand.get("description") or "")
    title_norm = unicodedata.normalize("NFKC", title)
    channel_norm = unicodedata.normalize("NFKC", channel)
    song_norm = unicodedata.normalize("NFKC", song or "")
    haystack_meta = f"{title_norm} {channel_norm}"

    score = 0.0

    # 1) 非标准版 / 魔改 / 衍生二创强降权（若用户主动搜了该词，则不扣分）
    for _label, pattern in _OFFLINE_STRONG_PENALTY_TERMS:
        if re.search(pattern, haystack_meta, flags=re.I) and not re.search(pattern, song_norm, flags=re.I):
            score -= 110.0

    # 2) 歌词字幕搬运 / 现场版轻度降权（仍优于短版/翻唱/伴奏）
    for _label, pattern in _OFFLINE_MODERATE_PENALTY_TERMS:
        if re.search(pattern, title_norm, flags=re.I) and not re.search(pattern, song_norm, flags=re.I):
            score -= 18.0

    # 3) 官方 MV / 官方音频 / Topic 频道适度加权
    if _OFFLINE_OFFICIAL_TITLE_RE.search(title_norm):
        score += 25.0
    if "provided to youtube" in desc.lower() or channel_norm.lower().endswith(" - topic"):
        score += 22.0
    if cand.get("channel_is_verified") or re.search(r"\b(?:vevo|official)\b", channel_norm, flags=re.I):
        score += 6.0

    # 4) 合理单曲时长加权（约 90s-480s）与温和播放量区分度
    dur = cand.get("duration")
    if isinstance(dur, (int, float)) and dur > 0:
        if 90.0 <= float(dur) <= 480.0:
            score += 12.0
        elif 60.0 <= float(dur) < 90.0 or 480.0 < float(dur) <= 900.0:
            score += 5.0
        else:
            score -= 20.0
    views = cand.get("view_count")
    if isinstance(views, (int, float)) and views >= 1000:
        score += min(8.0, max(0.0, math.log10(float(views)) - 3.0) * 1.4)

    # 5) 歌名/歌手相关性强权重与无关热门顶包重扣分
    if song_norm:
        rel = mv_candidate_relevance(cand, song_norm)
        score += 45.0 * rel["track_rel"]
        score += 20.0 * rel["artist_rel"]
        if not rel["relevant"]:
            score -= 110.0
    score += max(0.0, 6.0 - 1.2 * max(0, int(rank)))
    return round(score, 3)


def pick_offline_mv(song: str, cands):
    """Pick the best MV candidate without calling any LLM; returns (candidate, 1-based index)."""
    if not cands:
        raise fail("没有可用的视频候选。")
    evaluated = []
    for i, cand in enumerate(cands):
        rel = mv_candidate_relevance(cand, song)
        sc = score_mv_candidate(cand, song=song, rank=i)
        evaluated.append((rel["relevant"], sc, -i, i, cand, rel))
    relevant_items = [item for item in evaluated if item[0]]
    if song and not relevant_items:
        top_titles = " / ".join(str(c.get("title") or "")[:36] for c in cands[:3])
        log("[离线选片] 全部 %d 条候选与《%s》相关性过低（例如：%s）" % (len(cands), song, top_titles), "警告")
        raise fail("未找到与《%s》高度匹配的原版 MV，请补充歌手名如 /ktv 歌手 - 歌名 或直接发视频链接" % song)
    pool = relevant_items or evaluated
    if song and relevant_items and all(has_modded_audio_penalty(item[4], song=song) for item in relevant_items):
        top_titles = " / ".join(str(item[4].get("title") or "")[:36] for item in relevant_items[:3])
        log("[离线选片] 全部相关候选均命中混响/变速/循环等二创音源（例如：%s）" % top_titles, "警告")
        raise fail("未找到《%s》的干净原版音源（搜索结果均为混响/变速/循环等二创版），请补充歌手名如 /ktv 歌手 - 歌名 或直接发原版视频链接" % song)
    _, best_score, _, best_idx, best, best_rel = max(pool)
    log(
        "[离线选片] 选中第 %d/%d 条（评分 %.1f，相关度 %.2f）：%s（%s｜%s）"
        % (best_idx + 1, len(cands), best_score, best_rel["track_rel"],
           best["title"][:60], best["channel"][:20], fmt_mmss(best.get("duration") or 0))
    )
    return best, best_idx + 1


def _is_exotic_asr_char(ch: str, lang: str = "") -> bool:
    """Detect rare CJK extension / unexpected script chars typical of Whisper noise hallucinations."""
    cp = ord(ch)
    if ch == "\ufffd":
        return True
    # CJK Extension A, CJK Compatibility Ideographs, CJK Extension B-G
    if (0x3400 <= cp <= 0x4DBF) or (0xF900 <= cp <= 0xFAFF) or (0x20000 <= cp <= 0x323AF):
        return True
    # Latin Extended Additional (e.g. Vietnamese stacked diacritics like 'ờ') in zh/ja/en songs
    if 0x1E00 <= cp <= 0x1EFF and lang in {"zh", "ja", "en", ""}:
        return True
    # Unexpected non-CJK/non-Latin scripts inside zh/ja/en songs
    if lang in {"zh", "ja", "en"} and (
        (0x0400 <= cp <= 0x052F)      # Cyrillic
        or (0x0590 <= cp <= 0x06FF)   # Hebrew / Arabic
        or (0x0900 <= cp <= 0x0E7F)   # Indic / Thai
        or (0xAC00 <= cp <= 0xD7AF)   # Hangul
    ):
        return True
    return False


def detect_asr_gibberish(lines, duration: float, language: str = "") -> str | None:
    """Return a concise reason string if pure-ASR output looks like unusable gibberish/hallucination."""
    clean_lines = [str(x or "").strip() for x in (lines or []) if str(x or "").strip()]
    if not clean_lines:
        return "纯 ASR 未识别出有效歌词"

    lang = language_code(language) if language else ""
    n_lines = len(clean_lines)

    # 1) 生僻 CJK 扩展区 / 异常语系乱码字符（例如高混响音频下 Whisper 吐出的越南语变音符或扩展区汉字）
    exotic_chars = 0
    exotic_lines = 0
    for ln in clean_lines:
        hits = sum(1 for ch in ln if _is_exotic_asr_char(ch, lang))
        if hits:
            exotic_chars += hits
            exotic_lines += 1
    if exotic_chars >= 3 or (n_lines >= 6 and exotic_lines / n_lines >= 0.12) or (exotic_chars >= 2 and n_lines <= 12):
        return "纯 ASR 包含多处生僻/异常乱码字符（%d 处）" % exotic_chars

    # 2) 高频单行碎片化中英乱拼（如「寫ờ 懂 發 dehydrate」「事 instability」「寻思 他姐 Volkswagen」）
    mash_lines = 0
    unique_mash = set()
    for ln in clean_lines:
        cjk_chars = re.findall(r"[\u3400-\u9fff\u3040-\u30ff]", ln)
        en_words = re.findall(r"[A-Za-z]{2,}", ln)
        if not cjk_chars or not en_words:
            continue
        if not any(len(w) >= 3 for w in en_words):
            continue
        cjk_runs = re.findall(r"[\u3400-\u9fff\u3040-\u30ff]+", ln)
        short_cjk_runs = sum(1 for run in cjk_runs if len(run) <= 2)
        is_fragment_mash = (
            (len(cjk_chars) <= 2 and len(en_words) <= 2)
            or (short_cjk_runs >= 2 and len(en_words) == 1)
        )
        if is_fragment_mash:
            mash_lines += 1
            unique_mash.add(re.sub(r"\s+", " ", ln.casefold()))
    if len(unique_mash) >= 3 and mash_lines / n_lines >= 0.25:
        return "纯 ASR 出现高频碎片化中英乱拼（%d/%d 行）" % (mash_lines, n_lines)

    # 3) 完整歌曲（>=90s）有效行极少或通篇极短碎片词
    if duration and float(duration) >= 90.0:
        valid_lines = 0
        tiny_lines = 0
        total_sig = 0
        total_units = 0
        for ln in clean_lines:
            cjk_n = len(re.findall(r"[\u3400-\u9fff\u3040-\u30ff]", ln))
            en_words = re.findall(r"[A-Za-z0-9]+", ln)
            sig = _sig_count(ln)
            units = cjk_n + len(en_words)
            total_sig += sig
            total_units += units
            if sig >= 2:
                valid_lines += 1
            if cjk_n <= 2 and len(en_words) <= 1 and units <= 2:
                tiny_lines += 1
        if valid_lines < 6 or total_sig < 25:
            return "纯 ASR 仅识别出极少有效歌词（%d 行/%d 字符，歌曲 %.0f 秒）" % (valid_lines, total_sig, float(duration))
        mean_units = total_units / n_lines
        if n_lines >= 6 and (tiny_lines / n_lines) >= 0.60 and mean_units < 2.6:
            return "纯 ASR 输出以零散碎片词为主（%.0f%% 为超短碎片，均长 %.1f）" % (100.0 * tiny_lines / n_lines, mean_units)

    # 4) Whisper 死循环重复幻觉（同一句话占全曲 >=70% 且唯一句极少）
    if n_lines >= 12:
        norm_counts: dict[str, int] = {}
        for ln in clean_lines:
            key = re.sub(r"[\s\W_]+", "", ln.casefold())
            if key:
                norm_counts[key] = norm_counts.get(key, 0) + 1
        if norm_counts:
            top_count = max(norm_counts.values())
            if top_count >= 10 and len(norm_counts) <= 3 and top_count / n_lines >= 0.70:
                return "纯 ASR 出现严重重复幻觉（同一句重复 %d/%d 次）" % (top_count, n_lines)

    return None


def duration_limit(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError("时长必须是非负有限数，0 表示不限")
    return seconds


def filter_candidates(cands, min_dur: float, max_dur: float):
    kept = [c for c in cands if isinstance(c.get("duration"), (int, float))
            and math.isfinite(c["duration"]) and min_dur <= c["duration"]
            and (max_dur == 0 or c["duration"] <= max_dur)]
    if not kept:
        if max_dur:
            raise fail("未找到 %g 分钟以内的合适版本" % (max_dur / 60))
        raise fail("未找到符合最低时长要求的合适版本")
    if len(kept) < len(cands):
        log("[过滤] 剔除了 %d 条时长不符合要求的候选" % (len(cands) - len(kept)))
    return kept


def pick_official_mv(song, cands, budget, cache_dir):
    if not deepseek_key_available():
        log("[提示] 未配置 DEEPSEEK_API_KEY，模型选片不可用；改用离线规则打分选片。")
        return pick_offline_mv(song, cands)
    rows = []
    for i, c in enumerate(cands, 1):
        rows.append(
            "%d|%s|%s|%s"
            % (i, fmt_mmss(c.get("duration") or 0), c["channel"][:30], c["title"][:80])
        )
    prompt = "歌曲：%s\n候选（编号|时长|频道|标题）：\n%s\n只回复最像官方原版MV的编号（一个整数）：" % (song, "\n".join(rows))
    try:
        text = deepseek_chat(
            budget=budget,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_PICK},
                {"role": "user", "content": prompt},
            ],
            max_tokens=8,
            tag="call1_pick",
            cache_dir=cache_dir,
            temperature=0.0,
        )
    except KtvError as exc:
        log("[提示] DeepSeek 选片调用失败；改用离线规则打分选片。原因：%s" % exc)
        return pick_offline_mv(song, cands)
    m = re.search(r"\d+", text)
    if not m:
        raise fail("模型没有返回合法编号（原文：%r）。请重试，或用 --video 指定本地文件。" % text[:80])
    idx = int(m.group(0))
    if not (1 <= idx <= len(cands)):
        raise fail("模型返回编号 %d 超出候选范围 1~%d（原文：%r）" % (idx, len(cands), text[:80]))
    return cands[idx - 1], idx


def download_mv(cand, dest_dir: Path, proxy, cookies, max_height: int = 1080) -> Path:
    # yt-dlp's title alone is not unique, and a 4K download must not shadow a capped one.
    key = hashlib.sha256(cand["url"].encode("utf-8")).hexdigest()[:20]
    dest_dir = dest_dir.resolve() / f"{key}-{max_height}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest_dir).free < 10 * 1024**3:
        raise fail("下载盘剩余空间不足 10 GiB，已暂停新增下载")
    height_filter = f"[height<={max_height}]" if max_height else ""
    ffmpeg = which_tool("ffmpeg", "FFMPEG_BIN")

    def _build_download_cmd(fmt: str, site_args, extra=None):
        cmd = ytdlp_base() + [
            "--no-playlist",
            "--no-warnings",
            "--no-progress",
            "-f",
            fmt,
            "--merge-output-format",
            "mp4",
            "-o",
            str(dest_dir / "%(title).80s.%(ext)s"),
            "--print",
            "after_move:filepath",
        ]
        if max_height and int(max_height) > 0:
            # 只取不超过该高度的最佳视频流，避免批量跑出 4K / 1.4GB 的大文件
            cmd += ["-S", "res:%d" % int(max_height)]
        if proxy:
            cmd += ["--proxy", proxy]
        cmd += site_args
        cmd += ytdlp_runtime_args()
        if ffmpeg:
            cmd += ["--ffmpeg-location", ffmpeg]
        if extra:
            cmd += extra
        cmd.append(cand["url"])
        return cmd

    def _extract_media_path(res) -> Path | None:
        for line in reversed(res.stdout.splitlines()) if res.rc == 0 else ():
            line = line.strip().strip('"')
            if not line:
                continue
            p = Path(line)
            if p.suffix.lower() in MEDIA_SUFFIX and p.exists():
                return p
        return None

    primary_fmt = f"bv*{height_filter}+ba/b{height_filter}"
    fallback_fmt = f"b{height_filter}[ext=mp4]/bv*{height_filter}[ext=mp4]+ba[ext=m4a]/b{height_filter}/best"
    is_bili = is_bilibili_url(cand["url"])
    primary_extra = ["--http-chunk-size", "2M"] if is_bili else None
    with ytdlp_site_args(cand["url"], cookies) as site_args:
        res = run_cmd(_build_download_cmd(primary_fmt, site_args, primary_extra), echo=True, check=False, timeout=300)
        found = _extract_media_path(res)
        if found is not None:
            return found
        if is_bili and _is_bili_http_block(res.tail):
            log("[提示] B站下载遇 403/567，自动切换兼容单流/mp4+m4a 格式并重试一次…")
            res = run_cmd(
                _build_download_cmd(
                    fallback_fmt,
                    site_args,
                    ["--http-chunk-size", "1M", "--retries", "3", "--fragment-retries", "3", "--sleep-requests", "1"],
                ),
                echo=True,
                check=False,
                timeout=300,
            )
            found = _extract_media_path(res)
            if found is not None:
                return found
    raise fail("下载失败（yt-dlp 退出码 %s）：\n%s" % (res.rc, res.tail))


# ----------------------------------------------------------------------------
# 2) 音频 / 人声分离 / ASR
# ----------------------------------------------------------------------------


def extract_wav(ffmpeg: str, video: Path, out_wav: Path) -> Path:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(out_wav)],
        echo=False,
    )
    if not out_wav.exists() or out_wav.stat().st_size == 0:
        raise fail("抽取音频失败：%s 没有生成有效 WAV，请确认视频里确实有音轨。" % out_wav)
    return out_wav


def vocals_cache_path(wav: Path, out_dir: Path, song: str) -> Path:
    digest = hashlib.sha256()
    with wav.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    key = hashlib.sha256(f"{_norm_song(song)}\0{digest.hexdigest()}".encode("utf-8")).hexdigest()
    return out_dir / key / "vocals.wav"


def separate_vocals(wav: Path, out_dir: Path, device: str = "auto", *, song: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cached = vocals_cache_path(wav, out_dir, song)
    if cached.is_file() and cached.stat().st_size > 1000:
        log("复用已分离的人声：%s" % cached)
        return cached
    devices = ("cuda", "cpu") if device != "cpu" and _cuda_available() else ("cpu",)
    for on_device in devices:
        with tempfile.TemporaryDirectory(dir=out_dir) as staging:
            res = run_cmd(
                [sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs",
                 "-d", on_device, "-o", staging, str(wav)],
                echo=False, check=False, timeout=480,
            )
            candidate = Path(staging) / "htdemucs" / wav.stem / "vocals.wav"
            if res.rc == 0 and candidate.is_file() and candidate.stat().st_size > 1000:
                cached.parent.mkdir(parents=True, exist_ok=True)
                candidate.replace(cached)
                return cached
            if on_device == "cuda":
                log("Demucs CUDA 分离失败，重试 CPU", "警告")
    raise fail("Demucs 未生成有效的人声 WAV：%s" % res.tail)


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def release_cuda_memory() -> None:
    """主动触发 GC 并释放 PyTorch CUDA 缓存池，避免批处理或子进程（Demucs/NVENC）显存不足。"""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def load_asr(model_name: str, device: str):
    try:
        import stable_whisper
    except ImportError:
        raise fail(
            "未安装 stable-ts。请执行：%s -m pip install -U stable-ts\n"
            "（GPU 建议先装 CUDA 版 torch，CPU 也能跑，只是慢一些。）" % sys.executable
        )
    try:
        return stable_whisper.load_model(model_name, device=device)
    except TypeError:
        return stable_whisper.load_model(model_name)


VOICE_KWARGS = dict(vad=True)          # 默认：只开 VAD，保持旧时间轴行为
STRICT_VAD = False                     # 由 --strict-vad 打开，打开后才收紧过滤参数


def voice_kwargs():
    kw = dict(VOICE_KWARGS)
    if STRICT_VAD:
        kw.update(
            vad_threshold=0.5,
            only_voice_freq=True,
            suppress_silence=True,
            min_word_dur=0.08,
        )
    return kw


def call_with_compat(fn, *args, **kwargs):
    """调用 stable-ts 接口，遇到不支持的参数就逐个剔除后重试（不崩）。"""
    dropped = []
    while True:
        try:
            return fn(*args, **kwargs)
        except TypeError as exc:
            msg = str(exc)
            hit = None
            for key in list(kwargs.keys()):
                if key in msg:
                    hit = key
                    break
            if hit is None:
                raise
            kwargs.pop(hit)
            dropped.append(hit)
            continue
        finally:
            if dropped:
                log("[提示] 当前 stable-ts 不支持参数 %s，已忽略" % ",".join(sorted(set(dropped))), "提示")
                dropped = []


def transcribe_audio(model, audio: Path, language):
    kwargs = dict(word_timestamps=True, regroup=True, verbose=None)
    kwargs.update(voice_kwargs())
    if language:
        kwargs["language"] = language
    try:
        return call_with_compat(model.transcribe, str(audio), **kwargs)
    except Exception as exc:
        if "out of memory" in str(exc).lower() and _cuda_available():
            log("[警告] 显存不足，ASR 回退到 CPU（会明显变慢）", "警告")
            try:
                if hasattr(model, "cpu"):
                    model.cpu()
            except Exception:
                pass
            release_cuda_memory()
            fallback = load_asr("small", "cpu")
            return call_with_compat(fallback.transcribe, str(audio), **kwargs)
        raise


def asr_anchor_words(result):
    return [(word.word, float(word.start), float(word.end), float(getattr(word, "probability", 0) or 0))
            for segment in result.segments for word in (getattr(segment, "words", None) or [])
            if word.word and word.start is not None and word.end is not None and word.end >= word.start]


SENT_END = "。．.!?！？…♪:：;；"
CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
LATIN_RE = re.compile(r"[A-Za-z]")


def _script_of(text: str) -> str:
    if CJK_RE.search(text):
        return "cjk"
    if LATIN_RE.search(text):
        return "latin"
    return "other"


def _split_words_balanced(text, max_chars):
    """拉丁文本按词边界递归二分：左右长度尽量接近，每段不超过 max_chars。"""
    if len(text) <= max_chars:
        return [text]
    words = text.split()
    if len(words) <= 1:
        return [text[k:k + max_chars] for k in range(0, len(text), max_chars)]
    best_k, best_diff = 1, None
    for k in range(1, len(words)):
        diff = abs(len(" ".join(words[:k])) - len(" ".join(words[k:])))
        if best_diff is None or diff < best_diff:
            best_k, best_diff = k, diff
    return (_split_words_balanced(" ".join(words[:best_k]), max_chars)
            + _split_words_balanced(" ".join(words[best_k:]), max_chars))


def _split_long_part(text, start, end, max_chars):
    """单条 ASR 片段过长时切成 <= max_chars 的均衡碎片，时间按字符数比例分配。

    纯确定性切分（拉丁按词边界均衡二分、CJK 按字符均分），
    避免出现宽过画布的一行，也避免出现 "up." 这种一个词的残句。
    """
    if len(text) <= max_chars:
        return [(text, start, end)]
    if _script_of(text) == "latin":
        pieces = _split_words_balanced(text, max_chars)
    else:
        count = max(2, (len(text) + max_chars - 1) // max_chars)
        width = (len(text) + count - 1) // count
        pieces = [text[k:k + width] for k in range(0, len(text), width)]
    pieces = [pc.strip() for pc in pieces if pc.strip()] or [text]

    span = max(0.0, float(end) - float(start))
    total = float(sum(len(pc) for pc in pieces) or 1)
    t, out = float(start), []
    for pc in pieces:
        d = span * len(pc) / total
        out.append((pc, t, min(float(end), t + d)))
        t += d
    return out



def merge_segments_into_lines(segments, max_chars=22, max_gap=0.8, hard_cap=60):
    """把 ASR 碎片合并成「歌词行」。纯规则，不依赖模型。

    断行依据：字符上限、停顿间隔、句子终止符、书写系统切换（中日文 ↔ 拉丁）。
    1080p 画布 + 68px 字号下，22 个全角字符约 1500px，留足两侧安全边。
    """
    parts = []
    for seg in segments:
        text = (getattr(seg, "text", "") or "").strip()
        if not text:
            continue
        if not any(ch.isalnum() for ch in text):
            continue
        parts.append((text, float(seg.start or 0.0), float(seg.end or 0.0)))

    expanded = []
    for text, start, end in parts:
        expanded.extend(_split_long_part(text, start, end, max_chars))
    parts = expanded

    lines = []
    cur_text = ""
    cur_start = 0.0
    cur_end = 0.0
    for i, (text, start, end) in enumerate(parts):
        if not cur_text:
            cur_text, cur_start, cur_end = text, start, end
        else:
            gap = start - cur_end
            too_long = len(cur_text) + len(text) + 1 > max_chars
            script_switch = _script_of(cur_text) != _script_of(text) and len(cur_text) >= 8
            if gap > max_gap or too_long or script_switch or len(cur_text) > hard_cap:
                lines.append({"text": cur_text, "start": cur_start, "end": cur_end})
                cur_text, cur_start, cur_end = text, start, end
                continue
            cur_text = cur_text + " " + text
            cur_end = end
        if cur_text and cur_text[-1] in SENT_END and len(cur_text) >= 6:
            lines.append({"text": cur_text, "start": cur_start, "end": cur_end})
            cur_text = ""
    if cur_text:
        lines.append({"text": cur_text, "start": cur_start, "end": cur_end})
    return [ln for ln in lines if any(ch.isalnum() for ch in ln["text"])]


def _sig_count(text: str) -> int:
    return sum(1 for ch in text if ch.isalnum())


def split_text_to_weights(text: str, weights):
    """把一段连续文本按权重切成若干片（片数与 ASR 段一致）。"""
    total_w = sum(weights) or 1
    n = len(text)
    out = []
    acc = 0
    prev = 0
    for w in weights:
        acc += w
        cut = int(round(n * acc / total_w))
        cut = max(prev, min(n, cut))
        out.append(text[prev:cut])
        prev = cut
    if prev < n:
        out[-1] += text[prev:]
    return out


def entries_from_segments(fixed, rough, words):
    """按 ASR 段落窗口逐行匹配：每行只在相邻 4 个 ASR 段里找最像的，取其真实起止。

    这样既不依赖强制对齐，也不会像全局 difflib 那样跨半首歌去凑字。
    """
    def flat(x):
        return re.sub(r"\s+", "", x or "")

    entries = []
    j = 0
    total = len(rough)
    for f in fixed:
        text = (f.get("text") or "").strip()
        if not text:
            continue
        if j >= total:
            return None
        target = flat(text)
        best_k, best_r = j, -1.0
        for k in range(j, min(total, j + 4)):
            r = difflib.SequenceMatcher(None, to_kana_flat(target), to_kana_flat(rough[k]["text"])).ratio()
            if r > best_r:
                best_k, best_r = k, r
        if best_r < 0.12 and j < total:
            best_k = j
        seg = rough[best_k]
        start, end = float(seg["start"]), float(seg["end"])
        if end < start + 0.3:
            end = start + 0.3
        span_words = [w for w in words if w[1] >= start - 0.2 and w[2] <= end + 0.2]
        chars = []
        used = 0
        for w in span_words:
            cnt = len(flat(w[0]))
            if used >= len(text):
                break
            take = min(cnt, len(text) - used)
            step = (float(w[2]) - float(w[1])) / max(1, take)
            for q in range(take):
                chars.append((float(w[1]) + step * q, float(w[1]) + step * (q + 1)))
            used += take
        if len(chars) < len(text):
            chars.extend(uniform_char_times(text[used:], start, end))
        entries.append({"text": text, "trans": f.get("trans", ""), "start": start, "end": end,
                        "chars": chars[: len(text)]})
        j = best_k + 1
    return entries or None


MAX_WORD_DUR = 2.2   # 单字最长扫色秒数（超过压到上限并记体检项）
GAP_WARN = 1.0       # 字间空隙超过它记体检项
FAST_WARN = 0.08     # 平均每字低于它 → 偏快
SLOW_WARN = 1.2      # 平均每字高于它 → 偏慢


def postprocess_entries(entries, offset=0.0):
    """整体偏移 → 单字时长上限 → 严格单调；顺带收集可疑项给体检打印。"""
    issues = []
    for e in entries:
        text = e.get("text") or ""
        try:
            a, b = float(e["start"]) + offset, float(e["end"]) + offset
        except Exception:
            continue
        a = max(0.0, a)
        if e.get("_ctc_timed"):
            # The CTC path already orders every lyric token across the song.
            e["start"], e["end"] = a, max(a, b)
            project_char_spans(e, offset=offset)
            continue
        if b < a + 0.05:
            b = a + 0.05
        out = []
        cur = a
        silent = ass_silent_indices(text)
        for i, item in enumerate(e.get("chars") or []):
            if item is None or i in silent:
                out.append(None)
                continue
            s, t = float(item[0]) + offset, float(item[1]) + offset
            s = max(s, cur)
            if t < s + 0.02:
                t = s + 0.02
            if t - s > MAX_WORD_DUR:
                issues.append("「%s」单字 %.2fs 超过 %.1fs，已压到上限" % (text[:14], t - s, MAX_WORD_DUR))
                t = s + MAX_WORD_DUR
            if s - cur > GAP_WARN:
                issues.append("「%s」字间空隙 %.2fs（%.2f→%.2f）" % (text[:14], s - cur, cur, s))
            out.append((s, t))
            cur = t
        voiced = [span for span in out if span is not None]
        if out:
            e["chars"] = out
        if voiced:
            b = max(b, voiced[-1][1])
            if b > voiced[-1][1] + 0.3:
                b = voiced[-1][1]
            avg = (voiced[-1][1] - voiced[0][0]) / len(voiced)
            if avg < FAST_WARN:
                issues.append("「%s」平均 %.2fs/字，偏快" % (text[:14], avg))
            elif avg > SLOW_WARN:
                issues.append("「%s」平均 %.2fs/字，偏慢" % (text[:14], avg))
        e["start"], e["end"] = a, b
    return entries, issues


def shift_ctc_timeline(entries, offset, duration):
    """Apply the requested display offset once, clipping at media boundaries."""
    def clip(time):
        return min(duration, max(0.0, time + offset))

    shifted = []
    for entry in entries:
        start, end = clip(entry["start"]), clip(entry["end"])
        if end <= start and (entry["end"] + offset <= 0 or entry["start"] + offset >= duration):
            continue
        entry["start"], entry["end"] = start, end
        project_char_spans(entry, offset=offset)
        shifted.append(entry)
    return shifted


def audit_timeline(entries, duration, activity=None, language="", *, offset=0.0):
    """Fail on invalid timing, report acoustic quality risks without stopping rendering."""
    from ja_ctc import silent_sweep_stalls

    warnings = []
    previous_end = 0.0
    for i, row in enumerate(entries, 1):
        start, end, text = row["start"], row["end"], row["text"]
        label = f"L{i:02d} 「{text}」"
        if not (0 <= start < end <= duration):
            raise fail(f"INV-1 {label} 无效演唱区间 {start:.3f}–{end:.3f}")
        if start < previous_end - 1e-8:
            raise fail(f"INV-2 {label} 与上一句重叠 {previous_end - start:.3f}s")
        previous_end = end
        chars = list(voiced_spans(text, row.get("chars", ())))
        cursor = start
        for j, (a, b) in chars:
            if not all(map(math.isfinite, (a, b))) or not (cursor - 1e-7 <= a <= b <= end + 1e-7):
                raise fail(f"INV-1 {label} 第 {j + 1} 字时间越界或倒流 {a:.3f}–{b:.3f}")
            cursor = b
        if collapsed(row, language):
            warnings.append(f"INV-3 {label} {end - start:.2f}s < {minimum_cue_duration(row, language):.2f}s"
                            f"（{cue_units(row, language):.2f} 发音单位）")
        if activity is not None:
            acoustic = dict(row, start=start - offset, end=end - offset,
                            chars=[None if span is None else (span[0] - offset, span[1] - offset)
                                   for span in row["chars"]])
            for kind, left, right in silent_sweep_stalls(acoustic, activity, audit=True):
                if kind == "wait":
                    raise fail(f"INV-4 {label} 句内静默等待超过 1.5s")
                warnings.append(f"INV-4 {label} 扫色内连续低能量 {left:.2f}–{right:.2f}s")
    confs = [
        float(row["_ctc_confidence"])
        for row in entries
        if isinstance(row.get("_ctc_confidence"), (int, float))
        and not isinstance(row.get("_ctc_confidence"), bool)
        and math.isfinite(float(row["_ctc_confidence"]))
    ]
    if len(confs) >= 8:
        mean_conf = statistics.mean(confs)
        low_ratio = sum(1 for c in confs if c < 0.25) / len(confs)
        if mean_conf < 0.22 and low_ratio >= 0.70:
            warnings.append(
                f"INV-5 整曲声学对齐置信度过低（均值 {mean_conf:.2f}，{low_ratio * 100:.0f}% 句 < 0.25），"
                "疑似歌词语种或曲目与人声不匹配"
            )
    return warnings


def enforce_no_overlap(entries):
    """铁律1：相邻演唱不得重叠。

    前一段尾部截到 next.start-0.02（截后仍 ≥0.05s 才截），否则把下一段整体往后推。
    """
    es = [e for e in entries if e.get("start") is not None and e.get("end") is not None]
    for i in range(len(es) - 1):
        cur, nxt = es[i], es[i + 1]
        a, b = float(cur["start"]), float(cur["end"])
        c = float(nxt["start"])
        if c >= b:
            continue
        new_b = c - 0.02
        orig = b - a
        # 截完只剩不到六成 → 说明是后一句被对齐吸到了同一段，改为把后一句整体后推
        keep = new_b - a
        if keep >= 0.05 and (orig <= 0.0 or keep >= 0.6 * orig):
            cur["end"] = new_b
            project_char_spans(cur)
        else:
            shift = b + 0.02 - c
            nxt["start"] = c + shift
            nxt["end"] = float(nxt["end"]) + shift
            project_char_spans(nxt, offset=shift)
    return entries


def report_timeline_health(issues):
    """时间轴体检：打印 postprocess_entries 收集到的可疑项。"""
    issues = [i for i in (issues or []) if i]
    if not issues:
        log("[体检] ✅ 时间轴体检通过，未发现明显跑轴句")
        return
    log("[体检] ⚠ 发现 %d 处可疑时间轴（最多显示 12 条）：" % len(issues), "警告")
    for item in issues[:12]:
        log("    " + item, "警告")


def timing_from_words(fixed, words):
    """用 ASR 词级时间给修正后的歌词行逐字定时。

    修正文本与 ASR 原文有出入时，强制对齐容易整体错位；这里改成
    「字符级顺序 difflib 匹配」：把每行字符按顺序锚到 ASR 的字符流上，
    命中字符直接取该词的起止时间，未命中的按前一个时间填充，保证单调。
    """
    chars = []
    src = []
    for w in words:
        text = (w[0] or "").strip()
        if not text:
            continue
        for c in text:
            chars.append((c, float(w[1]), float(w[2])))
            src.append(c)
    src_s = "".join(src)
    if not src_s:
        return None

    entries = []
    cursor = 0
    for f in fixed:
        raw_text = f.get("text") or ""
        non_ws = [idx for idx, ch in enumerate(raw_text) if not ch.isspace()]
        target = "".join(raw_text[idx] for idx in non_ws)
        if not target:
            continue
        sm = difflib.SequenceMatcher(None, target, src_s[cursor:], autojunk=False)
        idxmap = {}
        for a, b, n in sm.get_matching_blocks():
            for k in range(n):
                idxmap[a + k] = cursor + b + k
        if not idxmap:
            return None
        picked = sorted(idxmap.values())
        ctimes = []
        last = (chars[picked[0]][1], chars[picked[0]][2])
        for i in range(len(target)):
            j = idxmap.get(i)
            if j is not None:
                last = (chars[j][1], chars[j][2])
            ctimes.append([last[0], last[1]])
        for i in range(1, len(ctimes)):
            if ctimes[i][0] < ctimes[i - 1][0]:
                ctimes[i][0] = ctimes[i - 1][0]
            if ctimes[i][1] < ctimes[i][0] + 0.02:
                ctimes[i][1] = ctimes[i][0] + 0.02
        start = float(ctimes[0][0])
        end = max(float(ctimes[-1][1]), start + 0.3)
        aligned_chars = [None] * len(raw_text)
        for pos, (a, b) in zip(non_ws, ctimes):
            aligned_chars[pos] = (a, b)
        _fill_punct(aligned_chars)
        entries.append(
            {
                "text": raw_text,
                "trans": f.get("trans", ""),
                "start": start,
                "end": end,
                "chars": aligned_chars,
            }
        )
        cursor = picked[-1] + 1
    if len(entries) != len([f for f in fixed if (f.get("text") or "").strip()]):
        return None
    return entries



def _kana_slots(words):
    """把对齐出的假名词拆成逐拍槽位（小假名 0 拍，并入前一拍）。"""
    slots = []
    for w in words or []:
        t = re.sub(r"\s+", "", w[0] or "")
        if not t:
            continue
        s, e = float(w[1]), float(w[2])
        ws = [0.0 if c in SMALL_KANA else 1.0 for c in t]
        tot = sum(ws)
        if tot <= 0:
            ws = [1.0] * len(t)
            tot = float(len(t))
        dur = max(0.02, e - s)
        cur = s
        for c, wgt in zip(t, ws):
            d = dur * wgt / tot
            if wgt > 0:
                slots.append((c, cur, cur + d))
            cur += d
    return slots


def _chars_from_slots(text, slots, line_start, line_end, *, japanese=True):
    """把假名槽位时间按拍数权重映射回原文字符（汉字按读音拍数摊到字）。"""
    chars = [None] * len(text)
    silent = ass_silent_indices(text)
    sig = [i for i in range(len(text)) if i not in silent]
    if not sig:
        return [(line_start, line_start)] * len(text)
    if not slots:
        return uniform_char_times(text, line_start, line_end) or [(line_start, line_end)] * len(text)
    w = phonetic_unit_weights(text, "ja" if japanese else "zh")
    w = [0.0 if text[i] in SMALL_KANA else max(0.0, float(w[i])) for i in sig]
    tot = sum(w)
    if tot <= 0:
        w = [1.0] * len(sig)
        tot = float(len(sig))
    n = len(slots)
    shares = [n * w[k] / tot for k in range(len(sig))]
    take_list = [int(x) for x in shares]
    rem = n - sum(take_list)
    if rem > 0:
        order = sorted(range(len(sig)), key=lambda k: -(shares[k] - take_list[k]))
        for k in order[:rem]:
            take_list[k] += 1
    elif rem < 0:
        order = sorted(range(len(sig)), key=lambda k: (shares[k] - take_list[k]))
        for k in order[: -rem]:
            if take_list[k] > 0:
                take_list[k] -= 1
    si = 0
    last_end = float(line_start)
    for k, i in enumerate(sig):
        take = max(0, min(take_list[k], n - si))
        if take == 0:
            chars[i] = (last_end, last_end + 0.02)
            continue
        grp = slots[si: si + take]
        chars[i] = (float(grp[0][1]), float(grp[-1][2]))
        last_end = chars[i][1]
        si += take
    for previous, i in zip(sig, sig[1:]):
        a, b = chars[i]
        if a < chars[previous][1]:
            chars[i] = (chars[previous][1], max(b, chars[previous][1] + 0.02))
    _fill_punct(chars)
    return chars


def read_wav_mono(path):
    """读 WAV 成单声道 float32：兼容 16bit PCM 与 32bit float、多声道（demucs 输出是 44.1k 立体声）。"""
    import wave

    import numpy as np

    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        width = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if width == 4:
        data = np.frombuffer(raw, dtype=np.float32).astype(np.float32)
    elif width == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
    if nch > 1:
        data = data.reshape(-1, nch).mean(axis=1)
    return data, sr


def trim_to_vocal_activity(entries, wav_path, *, ratio=0.12, floor=0.006,
                           min_silence=0.35, merge_gap=0.16, hop=0.02,
                           max_fallback_char=0.90):
    """Trim line windows at vocal activity, including a long quiet gap before later vocals.

    Alignment windows sometimes swallow the next lyric after a long instrumental break.
    Use the Demucs vocal stem to find activity runs; when a long internal silence splits
    the window, keep the run attached to the window's onset. Re-time fallback-distributed
    characters over this voiced span instead of retaining their stale, wider window.
    """
    try:
        import numpy as np
        data, sr = read_wav_mono(wav_path)
    except Exception as exc:
        log("[提示] 人声活动裁剪跳过（读音频失败：%s）" % exc, "提示")
        return entries
    hop_n = max(1, round(sr * hop))
    nfr = len(data) // hop_n
    if not nfr:
        return entries
    rms = np.sqrt((data[:nfr * hop_n].reshape(nfr, hop_n) ** 2).mean(axis=1) + 1e-12)
    previous_end = 0.0
    audio_duration = len(data) / sr
    for e in entries:
        if e.get("_boundary_refined"):
            previous_end = max(previous_end, e["end"])
            continue
        try:
            start, end = float(e["start"]), float(e["end"])
        except (KeyError, TypeError, ValueError):
            continue
        chars = e.get("chars") or []
        text = e["text"]
        voiced_chars = [pair for _, pair in voiced_spans(text, chars)]
        hint_chars = [pair for _, pair in voiced_spans(text, e.get("_ctc_raw_chars") or chars)]
        end = voiced_tail_end(text, chars, start, end)
        char_start_hint = min((float(pair[0]) for pair in hint_chars), default=start)
        char_end_hint = max((float(pair[1]) for pair in hint_chars), default=end)
        # CTC can expose a reliable first glyph before its line-level span. Let
        # that hint widen the search, but never cross the preceding lyric.
        analysis_start = max(previous_end + 0.02,
                             min(start - 0.30, char_start_hint - 0.10))
        analysis_end = min(audio_duration, max(end, char_end_hint + 0.10))
        i0, i1 = max(0, int(analysis_start / hop)), min(nfr, int(analysis_end / hop) + 1)
        if i1 - i0 < 4:
            previous_end = max(previous_end, end)
            continue
        segment = rms[i0:i1]
        peak = float(segment.max(initial=0))
        threshold = max(floor, peak * ratio)
        active = segment >= threshold
        # Activity bursts within a word are merged; only phrase-sized gaps split a window.
        runs = []
        idx = 0
        while idx < len(active):
            if not active[idx]:
                idx += 1
                continue
            j = idx + 1
            while j < len(active) and active[j]:
                j += 1
            if j - idx >= max(2, round(0.06 / hop)):
                runs.append([idx, j])
            idx = j
        if not runs:
            previous_end = max(previous_end, end)
            continue
        merged = [runs[0]]
        for lo, hi in runs[1:]:
            if (lo - merged[-1][1]) * hop <= merge_gap:
                merged[-1][1] = hi
            else:
                merged.append([lo, hi])
        # A long gap followed by more vocals usually means the line window swallowed
        # a later lyric. Keep the first vocal phrase anchored to this entry.
        chosen = [merged[0][0], merged[-1][1]]
        if len(merged) > 1:
            gaps = [(merged[k + 1][0] - merged[k][1], k) for k in range(len(merged) - 1)]
            gap_frames, gap_idx = max(gaps)
            gap_end = (i0 + merged[gap_idx][1]) * hop
            aligned_tail_before_gap = bool(voiced_chars) and char_end_hint <= gap_end + 0.15
            if (gap_frames * hop >= min_silence and (merged[0][0] * hop <= 0.40)
                    and (e.get("_timing_fallback") or aligned_tail_before_gap)):
                chosen = merged[gap_idx]
        new_start = max(0.0, (i0 + chosen[0]) * hop)
        new_end = min(len(data) / sr, (i0 + chosen[1]) * hop + 0.06)
        if (not e.get("_timing_fallback") and char_start_hint < new_start
                and start - char_start_hint <= 1.5):
            hint_frame = min(nfr - 1, max(0, int(char_start_hint / hop)))
            if (new_start - char_start_hint <= 1.5
                    and rms[hint_frame] >= threshold):
                # A CTC onset supported by the vocal envelope is more precise
                # than a later broad RMS run boundary.
                new_start = char_start_hint
        if new_end <= new_start + 0.08:
            previous_end = max(previous_end, end)
            continue
        old_start, old_end = start, end
        fallback = bool(e.get("_timing_fallback"))
        e["start"], e["end"] = new_start, new_end
        if fallback:
            text = e.get("text") or ""
            chars = weighted_char_times(text, new_start, new_end)
            # Keep any single mora/character bounded even if the vocal window is long.
            chars = [((pair[0], min(pair[1], pair[0] + max_fallback_char))
                      if pair is not None else None) for pair in chars]
            voiced_ends = [b for _, (a, b) in voiced_spans(text, chars) if b > a]
            if voiced_ends:
                e["end"] = max(voiced_ends)
        else:
            clipped = []
            silent = ass_silent_indices(text)
            for i, item in enumerate(chars):
                if item is None or i in silent:
                    clipped.append(None)
                    continue
                a, b = float(item[0]), float(item[1])
                a, b = max(new_start, a), min(new_end, b)
                if b <= a:
                    b = min(new_end, a + 0.02)
                clipped.append((a, b))
            raw_chars = e.get("_ctc_raw_chars") or []
            raw_first = next(voiced_spans(text, raw_chars), None)
            if raw_first and raw_first[0] < len(clipped) and clipped[raw_first[0]] is not None:
                idx, (raw_a, raw_b) = raw_first[0], raw_first[1]
                raw_a, raw_b = float(raw_a), float(raw_b)
                frame = min(nfr - 1, max(0, int(raw_a / hop)))
                if (0 <= raw_a - new_start <= 0.10 and raw_b > raw_a
                        and raw_a <= clipped[idx][0] - 0.03 and rms[frame] >= threshold):
                    # Keep the acoustic CTC first glyph when its start is backed by
                    # vocals; repaired word priors can otherwise delay the sweep.
                    clipped[idx] = (raw_a, min(new_end, raw_b))
            # Snap a slightly late first aligned glyph to the vocal RMS rise.
            # The correction is deliberately bounded so a true pickup is retained.
            first = next((i for i, _ in voiced_spans(text, clipped)), None)
            if first is not None:
                a, b = clipped[first]
                if 0.0 < a - new_start <= 0.12 and b > new_start:
                    clipped[first] = (new_start, b)
            chars = clipped
        if chars:
            e["chars"] = chars
            project_char_spans(e)
        if abs(new_start - old_start) > 0.03 or new_end < old_end - 0.10:
            log("[人声裁剪]「%s」%.2f–%.2fs → %.2f–%.2fs" %
                ((e.get("text") or "")[:14], old_start, old_end, e["start"], e["end"]))
        previous_end = max(previous_end, float(e["end"]))
    return entries


def smooth_short_char_spans(entries, *, threshold=0.03, minimum=0.06):
    """Smooth micro-spikes within a continuous word or pronunciation group."""
    for entry in entries:
        if entry.get("_sweep_smoothed"):
            continue
        text = entry.get("text") or ""
        chars = list(entry.get("chars") or [])
        sig = [i for i, _ in voiced_spans(text, chars)]
        word_starts = entry.get("_boundary_word_starts", ())
        pauses = entry.get("_boundary_pauses", ())
        # Work only on contiguous voiced runs so pauses and line boundaries stay put.
        groups = []
        for idx in sig:
            if not chars[idx] or len(chars[idx]) < 2:
                continue
            if (groups and idx not in word_starts and groups[-1][-1] not in pauses and idx == groups[-1][-1] + 1
                    and chars[idx][0] <= chars[groups[-1][-1]][1] + 0.08):
                groups[-1].append(idx)
            else:
                groups.append([idx])
        for group in groups:
            spans = [list(map(float, chars[i])) for i in group]
            if entry.get("_boundary_refined"):
                for left, right in zip(spans, spans[1:]):
                    left[1] = right[0]
            durations = [max(0.0, b - a) for a, b in spans]
            changed = False
            for j, duration in enumerate(durations):
                if duration > threshold + 1e-8:
                    continue
                need = max(0.0, minimum - duration)
                donors = list(range(j + 1, len(durations))) + list(range(j - 1, -1, -1))
                for donor in donors:
                    available = max(0.0, durations[donor] - max(0.06, minimum))
                    take = min(need, available)
                    durations[donor] -= take
                    durations[j] += take
                    need -= take
                    changed |= take > 0
                    if need <= 1e-9:
                        break
            if changed:
                cursor = spans[0][0]
                for idx, dur in zip(group, durations):
                    chars[idx] = (cursor, cursor + dur)
                    cursor += dur
        entry["chars"] = chars
        project_char_spans(entry)
    return entries


def _song_tempo_reference(entries, activity, language, offset=0.0):
    """Estimate this song's median sec/unit and vocal RMS p90 from confident cues."""
    rates = []
    peaks = []
    for entry in entries:
        confidence = entry.get("_ctc_confidence")
        if confidence is None or confidence < 0.20 or entry.get("_timeline_reallocated"):
            continue
        units = cue_units(entry, language)
        span = entry["end"] - entry["start"]
        if units < 3.0 or span <= 0:
            continue
        rates.append(span / units)
        if activity is not None:
            peaks.append(activity.p90(entry["start"] - offset, entry["end"] - offset))
    if len(rates) < 4:
        return None, None
    return statistics.median(rates), (statistics.median(peaks) if peaks else None)


def preserve_word_break(entry, activity, language):
    """Prevent proportional smoothing of a weak line from sweeping through a known pause."""
    from ja_ctc import silent_sweep_stalls

    text, raw = entry["text"], entry.get("_ctc_raw_chars")
    if not raw or len(raw) != len(text) or not re.search(r"[A-Za-z]\s+[A-Za-z]", text):
        return
    stalls = silent_sweep_stalls(entry, activity, audit=True)
    start, end = entry["start"], entry["end"]
    ref = entry.get("_lrc_reference")
    if not stalls and ref is None:
        return
    for a, b in activity.silence_runs(start, end, ratio=0.12, min_dur=0.45):
        overlaps_stall = any(a < right and b > left for _, left, right in stalls)
        # A verified onset after the break excludes the preceding phrase's sustain.
        if ref is not None and abs(ref - b) <= 0.20 and end - b >= minimum_cue_duration(entry, language):
            proposal = dict(entry, start=b, chars=weighted_glyph_times(text, b, end, language))
        elif overlaps_stall:
            # Only split the sweep when a raw word onset agrees with the measured gap.
            cut = next((m.start() for m in re.finditer(r"(?<=\s)[A-Za-z]", text)
                        if raw[m.start()] and abs(raw[m.start()][0] - b) <= 0.20), None)
            if (not cut or b - a > 1.45 or a - start < minimum_cue_duration({"text": text[:cut]}, language)
                    or end - b < minimum_cue_duration({"text": text[cut:]}, language)):
                continue
            chars = (weighted_glyph_times(text[:cut], start, a, language)
                     + weighted_glyph_times(text[cut:], b, end, language))
            last = max((i for i in range(cut) if i not in ass_silent_indices(text)), default=None)
            if last is None:
                continue
            proposal = dict(entry, chars=chars, _boundary_pauses={last})
        else:
            continue
        for j in ass_silent_indices(text):
            proposal["chars"][j] = None
        if not silent_sweep_stalls(proposal, activity, audit=True):
            entry.update(proposal)
            return


def smooth_low_confidence_sweeps(entries, vocal_audio=None, *, language="", offset=0.0):
    """Apply one weighted sweep inside each accepted acoustic interval."""
    activity = vocal_audio
    if vocal_audio is not None and not isinstance(vocal_audio, VocalActivityProfile):
        activity = VocalActivityProfile(*read_wav_mono(vocal_audio))
    song_median_rate, song_vocal_p90 = _song_tempo_reference(entries, activity, language, offset)
    smoothed = 0
    for index, entry in enumerate(entries):
        reallocated = entry.get("_timeline_reallocated")
        confidence = entry.get("_ctc_confidence")
        if entry.get("_sweep_smoothed") or (not reallocated and (confidence is None or confidence >= 0.20)):
            continue
        text = entry["text"]
        spans = list(voiced_spans(text, entry.get("chars") or []))
        if not reallocated and len(spans) < 2:
            continue
        original = start, end = entry["start"], entry["end"]
        minimum = minimum_cue_duration(entry, language)
        dynamic_cap = (max(minimum, song_median_rate * 1.35 * cue_units(entry, language))
                       if song_median_rate is not None else None)
        durations = [b[1][0] - a[1][0] for a, b in zip(spans, spans[1:])]
        if not reallocated and confidence >= 0.15:
            durations.append(end - spans[-1][1][0])
            exceeds_tempo = dynamic_cap is not None and (end - start) > dynamic_cap
            if not exceeds_tempo and max(durations) < max(0.35, 4 * statistics.median(durations)):
                continue
        if index + 1 < len(entries):
            end = min(end, entries[index + 1]["start"])
        if end <= start:
            continue
        if activity is not None:
            voiced = activity.voiced_bounds(start - offset, end - offset, edge_window=0.20)
            if not voiced and not reallocated:
                continue
            if voiced:
                trimmed = voiced[1] - voiced[0]
                near_minimum = end - start < 1.2 * minimum
                if trimmed >= minimum and (not near_minimum or trimmed >= 0.60 * (end - start)):
                    start, end = voiced[0] + offset, voiced[1] + offset
        if dynamic_cap is not None and end - start > dynamic_cap:
            allow_cap = True
            if activity is not None and song_vocal_p90 and song_vocal_p90 > 0:
                lo_t, hi_t = activity.bounds(start - offset + dynamic_cap, end - offset)
                if hi_t > lo_t:
                    import numpy as np

                    tail_med = float(np.median(activity.rms[lo_t:hi_t]))
                    if tail_med >= 0.50 * song_vocal_p90:
                        allow_cap = False
            if allow_cap:
                end = start + dynamic_cap
        silent = ass_silent_indices(text)
        entry["start"], entry["end"] = start, end
        entry["chars"] = [span if i not in silent else None for i, span in
                          enumerate(weighted_glyph_times(text, start, end, language))]
        entry["_boundary_pauses"] = set()
        entry["_sweep_smoothed"] = True
        entry["_sweep_before_smoothing"] = original
        if activity is not None and not offset:
            preserve_word_break(entry, activity, language)
        smoothed += 1
    return smoothed


def trim_tail_silence(entries, wav_path, ratio=0.12, hop=0.02, min_gap=0.25):
    """句尾静音截断：从 end 向左扫 RMS，低于「本句峰值*ratio」且长度 ≥ min_gap 的尾段切掉。

    只收缩 end 并把越过新 end 的字符钳到新 end，句内已对齐的词级时间原样保留。
    """
    try:
        import numpy as np

        data, sr = read_wav_mono(wav_path)
    except Exception as exc:
        log("[提示] 句尾静音截断跳过（读音频失败：%s）" % exc, "提示")
        return entries
    hop_n = max(1, int(sr * hop))
    nfr = len(data) // hop_n
    if nfr <= 0 or not entries:
        return entries
    frames = data[: nfr * hop_n].reshape(nfr, hop_n)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    for e in entries:
        if e.get("_boundary_refined"):
            continue
        try:
            a, b = float(e["start"]), float(e["end"])
        except Exception:
            continue
        i0 = max(0, int(a / hop))
        i1 = min(nfr - 1, int(b / hop))
        if i1 <= i0 + 2:
            continue
        seg_peak = float(rms[i0: i1 + 1].max()) or 1.0
        thr = seg_peak * ratio
        j = i1
        while j > i0 and rms[j] < thr:
            j -= 1
        cut = (i1 - j) * hop
        new_end = (j + 1) * hop
        if cut < min_gap or new_end <= a + 0.3 or new_end >= b:
            continue
        chars = e.get("chars") or []
        e["end"] = new_end
        if chars:
            silent = ass_silent_indices(e["text"])
            e["chars"] = [None if i in silent else span for i, span in enumerate(chars)]
            project_char_spans(e)
    return entries


def extend_tail_by_vocals(entries, wav_path, *, hop=0.02):
    """Extend short final glyphs into sustained vocal decay without moving onsets."""
    import numpy as np

    samples, rate = read_wav_mono(wav_path)
    window = max(1, round(rate * hop))
    frames = len(samples) // window
    if not frames:
        return {"extended": 0, "median_before": 0.0, "median_after": 0.0}
    rms = np.sqrt(np.square(samples[:frames * window].reshape(frames, window)).mean(axis=1))
    hop = window / rate
    noise = max(0.002, float(np.percentile(rms, 15)) * 2.5)
    quiet_frames = max(1, round(0.10 / hop))
    before, after = [], []
    ordered = sorted(entries, key=lambda e: e["start"])
    for i, entry in enumerate(ordered):
        if entry.get("_boundary_refined"):
            continue
        chars = entry.get("chars") or []
        spans = list(voiced_spans(entry["text"], chars))
        if not spans:
            continue
        idx, (start, old_end) = spans[-1]
        before.append(old_end - start)
        next_start = ordered[i + 1]["start"] if i + 1 < len(ordered) else float("inf")
        limit = min(start + 1.2, len(samples) / rate, next_start - 0.05)
        new_end = old_end
        if old_end - start < 0.25 and limit > old_end:
            first = max(0, int(old_end / hop))
            context = rms[max(0, first - round(0.24 / hop)):first + 1]
            threshold = max(noise, float(np.max(context, initial=0)) * 0.10)
            quiet = 0
            new_end = limit
            # Look slightly beyond the cap so silence beginning just before it
            # can still be confirmed without extending the subtitle into silence.
            for frame in range(first, min(frames, int(limit / hop) + quiet_frames)):
                quiet = quiet + 1 if rms[frame] <= threshold else 0
                if quiet >= quiet_frames:
                    new_end = min(limit, (frame - quiet + 1) * hop)
                    break
            new_end = max(old_end, new_end)
            if new_end > old_end:
                chars[idx] = (start, new_end)
                entry["end"] = max(entry["end"], new_end)
        after.append(new_end - start)
    return {
        "extended": sum(b > a for a, b in zip(before, after)),
        "median_before": round(statistics.median(before), 3) if before else 0.0,
        "median_after": round(statistics.median(after), 3) if after else 0.0,
    }


def _frame_harmonic_f0(frame, rate: int, *, fmin: float = 80.0, fmax: float = 880.0) -> tuple[float, float]:
    """Compute normalized autocorrelation harmonicity [0, 1] and F0 (Hz) for a mono vocal frame."""
    import numpy as np

    n = len(frame)
    if n < 32 or rate <= 0:
        return 0.0, 0.0
    x = np.asarray(frame, dtype=np.float64)
    x = x - np.mean(x)
    energy = float(np.dot(x, x))
    if energy <= 1e-10:
        return 0.0, 0.0

    lag_min = max(2, int(rate / fmax))
    lag_max = min(n // 2, int(rate / fmin))
    if lag_max <= lag_min:
        return 0.0, 0.0

    nfft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, n=nfft)
    acf = np.fft.irfft(spec * np.conj(spec), n=nfft)[: lag_max + 1]

    cum = np.empty(n + 1, dtype=np.float64)
    cum[0] = 0.0
    np.cumsum(x * x, out=cum[1:])

    lags = np.arange(lag_min, lag_max + 1)
    denom = np.sqrt(np.maximum(cum[n - lags] * (cum[n] - cum[lags]), 1e-18))
    r = acf[lags] / denom

    best_idx = int(np.argmax(r))
    best_r = float(r[best_idx])
    if best_r <= 0.0:
        return 0.0, 0.0
    chosen = best_idx
    if len(r) >= 3:
        peaks = np.where((r[1:-1] >= r[:-2]) & (r[1:-1] >= r[2:]) & (r[1:-1] >= 0.90 * best_r))[0] + 1
        if len(peaks):
            chosen = int(peaks[0])
            best_r = float(r[chosen])
    tau = int(lags[chosen])
    return max(0.0, min(1.0, best_r)), float(rate) / float(tau)


def extend_sustained_vocal_tails(
    entries,
    wav_path,
    *,
    hop: float = 0.02,
    win: float = 0.04,
    min_gap: float = 0.45,
    margin: float = 0.08,
    max_extend: float = 2.5,
    min_extend: float = 0.06,
    rms_ratio_floor: float = 0.25,
    line_peak_ratio: float = 0.15,
    min_harmonicity: float = 0.60,
    max_pitch_ratio: float = 1.35,
    max_dip_frames: int = 1,
) -> dict:
    """Conservatively extend early-cut sustained vocal tails using RMS + F0/harmonic continuity.

    Designed for post-alignment DSP on Demucs 16kHz mono vocals:
      - Only considers lines with >= min_gap (0.45s) before the next line.
      - Never crosses next_start - margin (0.08s), audio duration, or old_end + max_extend (2.5s).
      - Requires both vocal energy above noise/relative floor AND periodic harmonic F0 continuity,
        so breath noise, unvoiced hiss, and diffuse reverb tails are never extended.
    """
    import numpy as np

    stats = {
        "enabled": True,
        "extended_lines": 0,
        "avg_extend_sec": 0.0,
        "max_extend_sec": 0.0,
        "total_extend_sec": 0.0,
    }
    if not entries or not wav_path:
        return stats
    samples, rate = read_wav_mono(wav_path)
    if len(samples) == 0 or rate <= 0:
        return stats

    audio_dur = len(samples) / float(rate)
    hop_samples = max(1, round(rate * hop))
    win_samples = max(hop_samples, round(rate * win))
    hop_sec = hop_samples / float(rate)
    n_frames = 1 + max(0, (len(samples) - win_samples) // hop_samples)
    if n_frames <= 0:
        return stats

    # Fast vectorized frame RMS across entire vocal stem for global noise floor & local p75/p90
    strides = (samples.strides[0] * hop_samples, samples.strides[0])
    framed = np.lib.stride_tricks.as_strided(
        samples, shape=(n_frames, win_samples), strides=strides
    )
    frame_rms = np.sqrt(np.mean(np.square(framed, dtype=np.float32), axis=1))
    noise_floor = max(0.003, min(0.015, float(np.percentile(frame_rms, 10)) * 2.5))

    ordered = sorted(entries, key=lambda e: float(e["start"]))
    deltas: list[float] = []

    for i, entry in enumerate(ordered):
        if entry.get("_sweep_smoothed"):
            continue
        chars = entry.get("chars") or []
        spans = list(voiced_spans(entry["text"], chars))
        if not spans:
            continue
        last_idx, (last_start, old_end) = spans[-1]
        old_end = float(old_end)
        last_start = float(last_start)
        next_start = float(ordered[i + 1]["start"]) if i + 1 < len(ordered) else float("inf")
        if next_start - old_end < min_gap:
            continue
        limit = min(old_end + max_extend, next_start - margin, audio_dur)
        if limit <= old_end + min_extend:
            continue

        # Reference energy at the end of the final voiced glyph and across the line
        anc_lo = max(0, int(max(last_start, old_end - 0.16) / hop_sec))
        anc_hi = min(n_frames, max(anc_lo + 1, int(math.ceil(old_end / hop_sec))))
        anchor_rms = float(np.percentile(frame_rms[anc_lo:anc_hi], 75))
        if anchor_rms <= noise_floor:
            continue

        line_lo = max(0, int(max(0.0, float(entry["start"])) / hop_sec))
        line_hi = min(n_frames, max(line_lo + 1, anc_hi))
        line_p90 = float(np.percentile(frame_rms[line_lo:line_hi], 90))
        rms_thresh = max(noise_floor, anchor_rms * rms_ratio_floor, line_p90 * line_peak_ratio)

        # Verify harmonic voiced tone exists right at the cut boundary (rejects crisp consonant/silence stops)
        seed_lo = max(0, int(max(last_start, old_end - 0.06) / hop_sec))
        seed_hi = min(n_frames, max(seed_lo + 1, int(math.ceil(min(limit, old_end + 0.04) / hop_sec))))
        seed_f0s: list[float] = []
        for k in range(seed_lo, seed_hi):
            if float(frame_rms[k]) < rms_thresh:
                continue
            harm, f0 = _frame_harmonic_f0(framed[k], rate)
            if harm >= min_harmonicity and f0 > 0.0:
                seed_f0s.append(f0)
        if not seed_f0s:
            continue
        ref_f0 = float(statistics.median(seed_f0s))

        # Track forward frame-by-frame until energy or harmonic/pitch continuity breaks
        scan_lo = max(0, int(old_end / hop_sec))
        scan_hi = min(n_frames, int(limit / hop_sec))
        last_good_end = old_end
        bad_streak = 0
        for k in range(scan_lo, scan_hi):
            t_end = min(limit, (k + 1) * hop_sec)
            if t_end <= old_end:
                continue
            ok = False
            if float(frame_rms[k]) >= rms_thresh:
                harm, f0 = _frame_harmonic_f0(framed[k], rate)
                if harm >= min_harmonicity and f0 > 0.0:
                    pitch_ratio = max(f0, ref_f0) / min(f0, ref_f0)
                    if pitch_ratio <= max_pitch_ratio:
                        ok = True
                        ref_f0 = 0.75 * ref_f0 + 0.25 * f0
            if ok:
                last_good_end = t_end
                bad_streak = 0
            else:
                bad_streak += 1
                if bad_streak > max_dip_frames:
                    break

        delta = last_good_end - old_end
        if delta >= min_extend:
            chars[last_idx] = (last_start, last_good_end)
            entry["end"] = max(float(entry["end"]), last_good_end)
            entry["_tail_extended_sec"] = round(delta, 3)
            deltas.append(delta)

    if deltas:
        stats["extended_lines"] = len(deltas)
        stats["avg_extend_sec"] = round(sum(deltas) / len(deltas), 3)
        stats["max_extend_sec"] = round(max(deltas), 3)
        stats["total_extend_sec"] = round(sum(deltas), 3)
    return stats


# 只过滤 ()、（）、[]、【】 整行包裹的和声/伴唱；
# 日式引号 「」『』 常是主唱的正常独白台词，绝不能删
_BACKING_LINE = re.compile(r"\(.*\)|（.*）|\[.*\]|【.*】")


def _is_backing_line(text: str) -> bool:
    if not _BACKING_LINE.fullmatch(text):
        return False
    opening, closing = text[0], text[-1]
    depth = 1
    for ch in text[1:-1]:
        if ch == opening:
            depth += 1
        elif ch == closing:
            depth -= 1
            if depth == 0:
                return False  # The opening bracket closed before the end of the line.
    return depth == 1


def drop_backing_lines(lines, label: str = "歌词"):
    """过滤由配对括号整行包裹的伴唱，保留日式引号里的主唱台词。"""
    kept, dropped = [], []
    for ln in lines:
        text = (ln.get("text") or "").strip()
        if _is_backing_line(text):
            dropped.append(text)
        else:
            kept.append(ln)
    if dropped:
        log("[提示] %s里过滤掉 %d 行整行括号包裹的伴唱：%s"
            % (label, len(dropped), "；".join(d[:26] for d in dropped[:3])), "提示")
    return kept


def entries_from_align(model, audio, fixed, language):
    """强制对齐主链路：model.align() 按行拿真实词级时间，不依赖盲听段数。

    对齐用平假名文本（汉字读音不干扰声学匹配），再把假名槽位时间映射回原汉字行。
    """
    lines = [{"text": (f.get("text") or "").strip(), "trans": f.get("trans", "")} for f in fixed]
    lines = [ln for ln in lines if ln["text"]]
    if not lines:
        return None
    japanese = language_code(language) == "ja"
    alignment_lines = [{"text": to_kana_flat(ln["text"]) or ln["text"]} for ln in lines] if japanese else lines
    per_line = align_lines(model, audio, alignment_lines, language)
    if not per_line or len(per_line) != len(lines):
        return None
    spans = []
    reliable = []
    for info in per_line:
        words = info["words"]
        st, en = float(info["start"]), float(info["end"])
        ok = bool(words)
        if words:
            ws0 = min(float(w[1]) for w in words)
            ws1 = max(float(w[2]) for w in words)
            gaps = max((float(words[i + 1][1]) - float(words[i][2]) for i in range(len(words) - 1)), default=0.0)
            if (ws1 - ws0) < 0.2 or en <= st + 0.05:
                ok = False  # 段落/词被压成零点（stable-ts 报 failed to align）→ 不可信
            elif (ws1 - ws0) > 10.0 or gaps > 4.0:
                ok = False  # 词被撒到几个相距很远的点上 → 这次对齐不可信
            elif ws0 < st - 1.0 or ws1 > en + 1.0:
                ok = False  # 词落在段落时间窗之外 → 对齐错位
            if en <= st or (en - st) > 12.0:
                st, en = ws0, ws1
        reliable.append(ok)
        spans.append((st, en) if (ok and en > st + 0.05) else None)
    # 空行（对齐没拿到词）：用前后行的空档补一个可唱的窗口
    bad = 0
    for i, sp in enumerate(spans):
        if sp is not None:
            continue
        prev_end = next((spans[j][1] for j in range(i - 1, -1, -1) if spans[j]), 0.0)
        next_start = next((spans[j][0] for j in range(i + 1, len(spans)) if spans[j]), prev_end + 1.0)
        st = prev_end + 0.02
        en = max(st + 0.6, min(next_start - 0.02, st + 6.0))
        spans[i] = (st, en)
        bad += 1
    if bad:
        log("[提示] %d 行对齐不可靠，已按相邻行空档插值（不删行）" % bad, "提示")

    # 两行被对齐吸进同一段（本行挤成 <0.09s/字，且紧贴下一行）→ 按字数重新瓜分合并窗口
    merged = 0
    for i in range(len(spans) - 1):
        st, en = spans[i]
        sig = max(1, sum(not ass_unvoiced(c) for c in lines[i]["text"]))
        nxt_st, nxt_en = spans[i + 1]
        if (en - st) / sig >= 0.09 or nxt_st > en + 0.1:
            continue
        sig2 = max(1, sum(not ass_unvoiced(c) for c in lines[i + 1]["text"]))
        total = nxt_en - st
        if total <= 0.3:
            continue
        cut = st + total * sig / float(sig + sig2)
        spans[i] = (st, cut - 0.02)
        spans[i + 1] = (cut + 0.02, nxt_en)
        reliable[i] = False
        reliable[i + 1] = False
        merged += 1
    if merged:
        log("[提示] %d 组相邻行被对齐吸到同一段，已按字数重新瓜分窗口" % merged, "提示")
    entries = []
    for ln, info, (start, end), ok in zip(lines, per_line, spans, reliable):
        slots = _kana_slots(info["words"]) if ok else []
        sig_n = sum(not ass_unvoiced(c) for c in ln["text"])
        timing_fallback = not bool(slots)
        if slots and len(slots) < 0.5 * max(1, sig_n):
            slots = []  # 词太少（对齐只给了 1~2 个词）→ 按拍数加权，别把整行挤到最后一个字上
            timing_fallback = True
        chars = _chars_from_slots(ln["text"], slots, start, end, japanese=japanese)
        if not timing_fallback:
            start = tighten_first_voiced_glyph(ln["text"], chars, start)
        # 守卫：ASS 的 \kf 取「下一个字起点 − 这个字起点」，所以真正的冻结点是**起始间隔**。
        # 任何相邻起点间隔或单字时长超过上限（对齐把整段静音塞进了一个字）→ 整行按拍数重排。
        spans = [pair for _, pair in voiced_spans(ln["text"], chars)]
        if spans:
            starts = [float(a) for a, _ in spans]
            max_gap = max((starts[i + 1] - starts[i] for i in range(len(starts) - 1)), default=0.0)
            max_dur = max(float(b) - float(a) for a, b in spans)
            if max(max_gap, max_dur) > MAX_WORD_DUR:
                log("[提示] 「%s」有字冻结 %.1fs，已按拍数重排本行" % (ln["text"][:12], max(max_gap, max_dur)), "提示")
                chars = (weighted_char_times if japanese else uniform_char_times)(ln["text"], start, end)
                timing_fallback = True
        entries.append(
            {
                "text": ln["text"],
                "trans": ln["trans"],
                "start": start,
                "end": end,
                "chars": chars,
                "_word_timed": True,
                "_timing_fallback": timing_fallback,
            }
        )
    return entries or None


def align_lines(model, audio: Path, lines, language):
    """强制对齐：newline 分隔 + original_split=True → 每个 segment 就是一行。

    返回 (words_per_line, seg_times) 或 None（失败时由调用方走比例兜底）。
    """
    texts = [ln["text"] for ln in lines]
    full = "\n".join(texts)
    lang = language or getattr(model, "default_language", None)
    if lang is None:
        # transcribe 的 result.language 会带过来，这里只兜底
        lang = "en"
    try:
        align_kwargs = dict(original_split=True)
        align_kwargs.update(voice_kwargs())
        align_kwargs.setdefault("vad", True)
        align_kwargs.setdefault("suppress_silence", True)
        result = call_with_compat(model.align, str(audio), full, language=lang, **align_kwargs)
    except Exception as exc:
        log("[警告] 强制对齐失败（%s），改用粗对齐比例分配时间。" % exc, "警告")
        return None
    if result is None:
        return None

    segs = list(result.segments)
    if len(segs) != len(texts):
        log("[警告] 对齐段数 %d ≠ 歌词行数 %d，改用逐词重映射。" % (len(segs), len(texts)), "警告")

    per_line = []
    if len(segs) == len(texts):
        for seg in segs:
            words = []
            for w in getattr(seg, "words", None) or []:
                if w.start is None or w.end is None:
                    continue
                words.append((w.word or "", float(w.start), float(w.end)))
            per_line.append({"start": float(seg.start), "end": float(seg.end), "words": words})
        return per_line

    flat = []
    try:
        for w in result.all_words():
            if w.start is None or w.end is None:
                continue
            flat.append((w.word or "", float(w.start), float(w.end)))
    except Exception:
        for seg in segs:
            for w in getattr(seg, "words", None) or []:
                if w.start is None or w.end is None:
                    continue
                flat.append((w.word or "", float(w.start), float(w.end)))
    if not flat:
        return None

    spans = map_lines_to_words(flat, texts)
    if spans is None:
        return None
    out = []
    for a, b in spans:
        ws = flat[a:b]
        if ws:
            out.append({"start": ws[0][1], "end": ws[-1][2], "words": ws})
        else:
            out.append({"start": 0.0, "end": 0.0, "words": []})
    return out


def map_lines_to_words(words, texts):
    """按「有效字符数」把逐词时间轴切给每一行（确定性、单调）。"""
    lc = [_sig_count(t) for t in texts]
    wc = [_sig_count(w[0]) for w in words]
    total_l = sum(lc)
    total_w = sum(wc)
    if total_l == 0 or total_w == 0:
        return None
    if abs(total_l - total_w) > max(12, int(0.18 * total_l)):
        return None
    spans = []
    wi = 0
    carry = 0
    for need in lc:
        target = need - carry
        carry = 0
        start = wi
        acc = 0
        if target > 0:
            while wi < len(words) and acc < target:
                acc += wc[wi]
                wi += 1
        if acc > target:
            carry = acc - target
        spans.append((start, wi))
    return spans


SMALL_KANA = "ゃゅょぁぃぅぇぉゎャュョァィゥェォヮ"


def kana_mora(hira: str) -> int:
    """数日语拍数：普通假名 1 拍；っ/ー 各 1 拍；小假名（拗音）不单独计拍。"""
    n = 0
    for ch in hira or "":
        if ass_unvoiced(ch):
            continue
        if ch in SMALL_KANA:
            continue
        n += 1
    return max(1, n) if hira.strip() else 0


def _kakasi_boundary_override(text: str, pos: int, orig: str):
    """Split a known pykakasi lexicalization error at its written word boundary."""
    if orig == "今立" and text.startswith("今立ち", pos):
        return [("今", "いま"), ("立", "た")]
    if orig in ("舐", "舐む") and text.startswith("舐む", pos):
        return [("舐", "な"), ("む", "む")] if orig.endswith("む") else [("舐", "な")]
    return None


def ja_tokens(text: str):
    """[(原词, 假名读音)]；pykakasi 缺失时返回空列表。"""
    global _kakasi
    if _kakasi is None:
        try:
            import pykakasi

            _kakasi = pykakasi.kakasi()
        except Exception:
            log("[提示] 未安装 pykakasi，日语注音/拍数加权不可用：pip install pykakasi", "提示")
            _kakasi = False
    if not _kakasi:
        return []
    try:
        from ja_ctc import contextual_japanese_reading

        out = []
        pos = 0
        for item in _kakasi.convert(text):
            orig = item.get("orig") or ""
            override = _kakasi_boundary_override(text, pos, orig)
            if override:
                out.extend(override)
                pos += len(orig)
                continue
            hira = contextual_japanese_reading(
                orig, item.get("hira") or orig, text[:pos], text[pos + len(orig):]
            )
            out.append((orig, hira))
            pos += len(orig)
        return out
    except Exception:
        return []


def weighted_char_times(text: str, start: float, end: float):
    """Estimate per-glyph sweep times using the shared pronunciation weights."""
    return weighted_glyph_times(text, start, end)


def uniform_char_times(text: str, start: float, end: float):
    """整行均匀分配每个字符的 [起, 止]。"""
    chars = list(text)
    silent = ass_silent_indices(text)
    sig = [i for i in range(len(chars)) if i not in silent]
    if not sig:
        return None
    span = max(0.0, end - start)
    step = span / len(sig)
    times = [None] * len(chars)
    for k, idx in enumerate(sig):
        t0 = start + step * k
        t1 = start + step * (k + 1)
        times[idx] = (t0, t1)
    _fill_punct(times)
    return times


def _fill_punct(times):
    last = None
    for i, item in enumerate(times):
        if item is not None:
            last = item
        elif last is not None:
            times[i] = (last[1], last[1])
    nxt = None
    for i in range(len(times) - 1, -1, -1):
        if times[i] is None:
            times[i] = (nxt[0], nxt[0]) if nxt else (0.0, 0.0)
        else:
            nxt = times[i]
    for i in range(len(times)):
        if times[i] is None:
            times[i] = (0.0, 0.0)


# -----------------------------------------------------------------------------
# 3) 调 DeepSeek 校正歌词 + 生成投稿元数据（唯一一次歌词 API 调用）
# -----------------------------------------------------------------------------


def build_lyrics_request(song: str, lines, bilingual: bool):
    rows = ["%d|%s" % (i, ln["text"].replace("|", "｜")) for i, ln in enumerate(lines, 1)]
    head = (
        "歌曲：%s\n模式：%s\n行数：%d\n\n【语音识别结果（行号|文本）】\n"
        % (song, "双语（原词 + 中文翻译）" if bilingual else "单语（只校正原词）", len(lines))
    )
    mode_line = "行号|修正后原词|中文翻译" if bilingual else "行号|修正后原词"
    tail = "\n\n按契约输出：第一行 [META]，随后 %d 行，格式 `%s`，行号必须与上面一一对应。" % (len(lines), mode_line)
    return head + "\n".join(rows) + tail


def parse_meta_line(text: str, song: str):
    raw = text.strip()
    raw = re.sub(r"^\[META\]\s*", "", raw, flags=re.I)
    parts = [p.strip() for p in raw.split("|")]
    title = parts[0] if parts else ""
    tags = []
    desc = ""
    if len(parts) >= 2:
        tags = [t.strip() for t in re.split(r"[,，、]", parts[1]) if t.strip()]
    if len(parts) >= 3:
        desc = "|".join(parts[2:]).strip()
    return {"title": title, "tags": tags, "desc": desc}


_LRC_STAMP = re.compile(r"\[(\d+):(\d+(?:[.:]\d+)?)\]")


def parse_lrc_rows(lyrics):
    rows = []
    for line in (lyrics or "").splitlines():
        tail = line.strip()
        stamps = []
        while match := _LRC_STAMP.match(tail):
            stamps.append(int(match[1]) * 60 + float(match[2].replace(":", ".")))
            tail = tail[match.end():].lstrip()
        if tail and not re.fullmatch(r"\[[A-Za-z]+:[^\]]*\]", tail):
            rows.extend((stamp, tail) for stamp in (stamps or [None]))
    return rows


def _lrc_request(endpoint, timeout):
    try:
        import urllib.request

        req = urllib.request.Request(
            "https://lrclib.net/api/" + endpoint, headers={"User-Agent": "ktv-pipeline/1.1"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)
    except Exception:
        return None


def _parse_lrc_items(data):
    out = []
    for item in data or []:
        synced = parse_lrc_rows(item.get("syncedLyrics"))
        rows = parse_lrc_rows(item.get("plainLyrics")) or synced
        if len(rows) >= 8:
            out.append({"id": item.get("id"), "duration": item.get("duration"), "trackName": item.get("trackName"),
                        "artistName": item.get("artistName"), "rows": rows, "synced_rows": synced})
    return out


def _lrc_candidates(song: str, timeout: int = 20):
    """Keep catalog timestamps separately from the lyrics displayed on screen."""
    import urllib.parse

    data = _lrc_request("search?q=" + urllib.parse.quote(song), timeout)
    return _parse_lrc_items(data)


def _lrc_candidates_by_artist_track(track_name: str, artist_name: str, timeout: int = 20):
    """Query LRCLIB structured endpoint with explicit track_name and artist_name."""
    import urllib.parse

    params = {}
    if track_name:
        params["track_name"] = track_name
    if artist_name:
        params["artist_name"] = artist_name
    if not params:
        return []
    data = _lrc_request("search?" + urllib.parse.urlencode(params), timeout)
    return _parse_lrc_items(data)


def _norm_song(text) -> str:
    """歌名归一：去掉空格标点并转小写，用于判断缓存是否属于同一首歌。"""
    normalized = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return "".join(ch for ch in normalized if unicodedata.category(ch)[0] in "LMN")


def clean_lrc_query(text):
    text = unicodedata.normalize("NFKC", text).replace("*", "")
    text = re.sub(r"\([^()]*\)|\[[^\[\]]*\]|【[^】]*】", " ", text)
    text = re.split(r"(?:^|\s)(?:feat|ft|featuring)\.?\s+", text, maxsplit=1, flags=re.I)[0]
    return " ".join(text.strip(" 「」『』-–—").split())


def split_merged_lrc(lines, duration, language, *, activity=None, words=()):
    """保留原 LRC 缓存。只在有可靠时间槽的多段东亚歌词上生成子句锚点。"""
    result = []
    cjk = re.compile(r"[\u3041-\u30ff\u3400-\u9fff々\uff66-\uff9f]")
    for i, row in enumerate(lines):
        text = row["text"]
        start = row.get("lrc_start")
        end = lines[i + 1].get("lrc_start") if i + 1 < len(lines) else duration
        if (not all(isinstance(t, (int, float)) and math.isfinite(t) for t in (start, end))
                or not 0 <= start < end <= duration or end - start < 8 or row.get("trans")):
            result.append(row)
            continue
        # 英文串内部空格不构成分句点，句读符号留在前句。
        cuts = {m.end() for m in re.finditer(r"\s+|[，、。！？；…]+", text)
                if m.start() and m.end() < len(text)
                and (cjk.match(text[m.start()-1]) or cjk.match(text[m.end()]))}
        width = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
        long_line = len(cjk.findall(text)) >= 18 or width >= 40
        if not cuts or len(cjk.findall(text)) < 8 or (not long_line and len(cuts) < 3):
            result.append(row)
            continue

        # 有些合并行只保留了一部分分隔符。仅当相邻字都匹配 ASR 且人声确有长停顿时补切。
        indexes = [j for j, ch in enumerate(text) if ch.isalnum()]
        transcript = [(ch, a, b) for word, a, b, *_ in words if start - 1 <= a < end
                      for ch in word if ch.isalnum()]
        match = difflib.SequenceMatcher(None, "".join(text[j] for j in indexes).lower(),
                                       "".join(t[0] for t in transcript).lower(), autojunk=False)
        hits = {indexes[a+j]: transcript[b+j][1:] for a, b, size in match.get_matching_blocks()
                for j in range(size)}
        if len(hits) < 0.60 * len(indexes):
            hits.clear()
        gaps = activity.silence_runs(start, end, ratio=0.12, min_dur=1.5) if activity is not None else []
        inside = [(a, b) for a, b in gaps if a > start + 0.5 and b < end - 0.5]
        if not long_line and len(inside) < 3:
            result.append(row)
            continue
        for j in sorted(hits):
            if (j - 1 in hits and cjk.match(text[j]) and cjk.match(text[j-1])
                    and any(hits[j-1][0] <= a + 0.25 and abs(hits[j][0] - b) <= 0.65
                            for a, b in inside)):
                cuts.add(j)
        points = [0, *sorted(cuts), len(text)]
        parts = [(a, b, text[a:b].strip()) for a, b in zip(points, points[1:]) if text[a:b].strip()]
        if (len(parts) < 2 or end - start < 1.5 * len(parts)
                or any(sum(ch.isalnum() for ch in part) < 2 for _, _, part in parts)):
            result.append(row)
            continue
        weights = [cue_units({"text": part}, language) for _, _, part in parts]
        # 排除末尾长间奏，按拍数分配先验，匹配充分时吸附到实际发声起点。
        finish = gaps[-1][0] if gaps and gaps[-1][1] >= end - 0.5 else end
        if finish - start < 1.5 * len(parts):
            result.append(row)
            continue
        cursor = start
        for k, (a, b, part) in enumerate(parts):
            stamp = start + (finish - start) * sum(weights[:k]) / sum(weights)
            onset = next((hits[j][0] for j in range(a, min(b, a + 3)) if j in hits), None)
            if k and onset is not None and abs(onset - stamp) <= max(2.0, (finish - start) * 0.25):
                stamp = onset
            if k and (len(inside) == len(parts) - 1 or (not long_line and len(inside) >= len(parts) - 1)):
                attack = float(inside[k-1][1])
                stamp = onset if onset is not None and abs(onset - attack) <= 0.7 else attack
            stamp = min(finish - (len(parts) - k) * 0.75, max(stamp, cursor))
            result.append({**row, "text": part, "lrc_start": stamp})
            cursor = stamp + 0.75
    return result


def drop_lrc_title_credit(lines, song):
    """Drop an exact title/artist credit that a synced catalog put before the lyrics."""
    if not lines:
        return lines
    parts = re.split(r"\s+[-–—]\s+", lines[0]["text"], maxsplit=1)
    if len(parts) == 2:
        a, b = (_norm_song(clean_lrc_query(part)) for part in parts)
        query = _norm_song(clean_lrc_query(song))
        intro_credit = (len(lines) > 1 and lines[0].get("lrc_start", math.inf) <= 1
                        and lines[1].get("lrc_start", 0) >= 10 and query in {a, b})
        if a and b and (query in {a + b, b + a} or intro_credit):
            log("[歌词] 跳过同步歌词里的歌名与歌手署名")
            return lines[1:]
    return lines


_TITLE_NOISE_SUFFIX_RE = re.compile(
    r"(?:\s*[-–—|｜/]\s*|\s+)(?:official\s+(?:(?:4k|hd)\s+)?(?:music\s+video|video|mv|audio|lyric\s+video)"
    r"|shortened\s+version|short\s+ver(?:sion)?\.?|lyric\s+video|lyrics|music\s+video|mv|4k|hd|官方\s*mv|官方版|完整版)\s*$",
    re.I,
)

_NON_ARTIST_CHANNEL_RE = re.compile(
    r"\b(?:lyrics?|lyriclandia|karaoke|nightcore|movieclips|music\s+video|vevo\s+music|subtitles?)\b|字幕|翻译|翻譯|搬运|搬運|歌词|歌詞",
    re.I,
)


def _strip_title_noise(text: str) -> str:
    cleaned = clean_lrc_query(text)
    while cleaned:
        updated = _TITLE_NOISE_SUFFIX_RE.sub("", cleaned).strip(" -–—|｜/")
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned


def _clean_channel_artist(channel: str) -> str:
    text = unicodedata.normalize("NFKC", str(channel or "")).strip()
    if not text or _NON_ARTIST_CHANNEL_RE.search(text):
        return ""
    text = re.sub(r"\s*[-–—]\s*topic\s*$", "", text, flags=re.I)
    text = re.sub(r"\s+official(?:\s+youtube)?(?:\s+channel)?\s*$", "", text, flags=re.I)
    return " ".join(text.strip(" -–—|｜").split())


def parse_artist_track_from_title(video_title: str, song: str = "", channel: str = "") -> tuple[str, str]:
    """Extract (artist, track) from a downloaded video's original title or channel."""
    raw = unicodedata.normalize("NFKC", str(video_title or "")).strip()
    song_clean = _strip_title_noise(song)
    song_key = _norm_song(song_clean)

    # 先砍掉末尾管道符后的附加信息（例如 "... | Official Video"）
    main_title = re.split(r"\s+[|｜]\s+", raw, maxsplit=1)[0].strip()

    # 1) 常见 "Artist - Title (...)" 或 "Title - Artist (...)"
    halves = re.split(r"\s+[-–—]\s+", main_title, maxsplit=1)
    if len(halves) == 2:
        left = _strip_title_noise(halves[0])
        right = _strip_title_noise(halves[1])
        if left and right:
            left_key, right_key = _norm_song(left), _norm_song(right)
            if song_key:
                right_match = bool(right_key) and (song_key in right_key or right_key in song_key)
                left_match = bool(left_key) and (song_key in left_key or left_key in song_key)
                if left_match and not right_match:
                    return right, left
            return left, right

    # 2) 中日文 MV 常见的 "歌手【歌名】Official MV" / "歌手「歌名」"
    bracket = re.search(r"^(?P<artist>.+?)\s*[【「『《](?P<track>[^】」』》]+)[】」』》]", main_title)
    if bracket:
        artist = _strip_title_noise(bracket.group("artist"))
        track = _strip_title_noise(bracket.group("track"))
        if artist and track and (not song_key or song_key in _norm_song(track) or _norm_song(track) in song_key):
            return artist, track

    # 3) Topic / 官方单曲标题不含 " - "（例如 title="Thriller (2003 Edit)", channel="Michael Jackson"）
    artist_from_channel = _clean_channel_artist(channel)
    track_from_title = _strip_title_noise(main_title) or song_clean
    if artist_from_channel and track_from_title and _norm_song(artist_from_channel) != _norm_song(track_from_title):
        return artist_from_channel, track_from_title

    return "", ""


def parse_explicit_artist_track(song: str) -> tuple[str, str]:
    """Parse explicit user-specified 'Artist - Track', 'Artist / Track', or 'Artist《Track》'."""
    raw = unicodedata.normalize("NFKC", str(song or "")).strip()
    if not raw or re.match(r"^https?:", raw, flags=re.I):
        return "", ""

    # 1) 歌手《歌名》 / 歌手【歌名】 / 歌手「歌名」 / 歌手『歌名』
    bracket = re.match(r"^(?P<artist>.+?)\s*[《【「『](?P<track>[^》】」』]+)[》】」』](?:\s*.*)$", raw)
    if bracket:
        artist = _strip_title_noise(bracket.group("artist"))
        track = _strip_title_noise(bracket.group("track"))
        if artist and track:
            return artist, track

    # 2) 歌手 - 歌名（要求两侧留白，避免拆碎 Jay-Z / A-ha 等连字符词）
    dash_parts = re.split(r"\s+[-–—]\s+", raw, maxsplit=1)
    if len(dash_parts) == 2:
        artist = _strip_title_noise(dash_parts[0])
        track = _strip_title_noise(dash_parts[1])
        if artist and track:
            return artist, track

    # 3) 歌手 / 歌名（排除本地路径或含扩展名字符串）
    if "\\" not in raw and not re.search(r"\.[a-z0-9]{2,4}$", raw, flags=re.I):
        slash_parts = re.split(r"\s*[/／]\s*", raw, maxsplit=1)
        if len(slash_parts) == 2:
            artist = _strip_title_noise(slash_parts[0])
            track = _strip_title_noise(slash_parts[1])
            if artist and track:
                return artist, track

    return "", ""


def lrc_queries(song, video_title=""):
    exp_artist, exp_track = parse_explicit_artist_track(song)
    if exp_artist and exp_track:
        return f"{exp_track} {exp_artist}", [exp_track]
    clean = clean_lrc_query(song)
    for source in (video_title, song):
        halves = re.split(r"\s+[-–—]\s+", unicodedata.normalize("NFKC", source), maxsplit=1)
        if len(halves) == 2:
            artist, title = map(clean_lrc_query, halves)
            if artist and title and _norm_song(title) in _norm_song(clean):
                return f"{title} {artist}", [title]
    words = clean.split()
    # Bare "artist title" and "title artist" searches both occur in the CLI.
    return clean, list(dict.fromkeys((" ".join(words[1:]), " ".join(words[:-1])))) if len(words) > 1 else []


def cache_matches_song(data, song):
    key = _norm_song(song)
    return bool(key) and data.get("song_key") == key == _norm_song(data.get("song"))


def write_song_cache(path, song, data):
    key = _norm_song(song)
    if (not key or ("song" in data and _norm_song(data["song"]) != key)
            or ("song_key" in data and data["song_key"] != key)):
        raise ValueError("缓存歌名无效或与当前歌曲不符")
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as fh:
        temporary = Path(fh.name)
        try:
            json.dump({**data, "song": song, "song_key": key}, fh, ensure_ascii=False, indent=1)
        except BaseException:
            fh.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


LYRIC_SELECTION_VERSION = 2


def cached_lyrics(cache_path, song):
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        lines = data["lines"]
        if not cache_matches_song(data, song):
            return None, None
        if (re.match(r"^\d+/", str(data.get("source") or ""))
                and data.get("selection_version") != LYRIC_SELECTION_VERSION):
            return None, None
        if isinstance(lines, list) and lines and all(isinstance(s, str) and s.strip() for s in lines):
            return lines, data
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None, None


def lrc_starts_for_lines(lines, synced_rows):
    timed = sorted(((stamp, _norm_song(text)) for stamp, text in synced_rows
                    if stamp is not None and _norm_song(text)), key=lambda pair: pair[0])
    starts = [None] * len(lines)
    matcher = difflib.SequenceMatcher(None, [_norm_song(line) for line in lines],
                                      [key for _, key in timed], autojunk=False)
    for line, ref, size in matcher.get_matching_blocks():
        for i in range(size):
            starts[line + i] = timed[ref + i][0]
    return starts


def hydrate_lrc_starts(cache_path, song, lines, meta):
    """Refresh a known LRCLIB record without replacing locally verified lyric text."""
    record = re.match(r"^(\d+)/", str(meta.get("source") or ""))
    if "lrc_starts" in meta or not record:
        return meta
    item = _lrc_request(f"get/{record[1]}", 8)
    if not isinstance(item, dict):
        return meta
    starts = lrc_starts_for_lines(lines, parse_lrc_rows(item.get("syncedLyrics")))
    meta = {**meta, "lrc_starts": starts}
    try:
        write_song_cache(cache_path, song, meta)
    except OSError as exc:
        log(f"同步歌词参考缓存写入失败：{exc}", "警告")
    if any(stamp is not None for stamp in starts):
        log(f"[LRCLIB] 补齐 {sum(t is not None for t in starts)} 行同步时间参考")
    return meta


def lyric_signature(text, language):
    text = unicodedata.normalize("NFKC", text).casefold()
    if language == "zh":
        from pypinyin import lazy_pinyin

        output = []
        for part in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+(?:['’][a-z]+)*", text):
            if re.fullmatch(r"[\u3400-\u9fff]+", part):
                output.extend(lazy_pinyin(part, errors=list))
            else:
                output.append(part.replace("’", "'"))
        return output
    if language == "ja":
        text = " ".join(to_kana_flat(part) for part in text.split())
    return re.findall(r"[a-z0-9]+(?:['’][a-z]+)*|[^\W\d_a-z]", text)


def lyric_match_positions(reference, lyrics):
    """Find ordered matches across repeated verses without double-counting words."""
    if len(reference) * len(lyrics) > 1_500_000:
        matcher = difflib.SequenceMatcher(None, reference, lyrics, autojunk=False)
        return [(a + i, b + i) for a, b, size in matcher.get_matching_blocks() for i in range(size)]
    width = len(lyrics) + 1
    previous = [0] * width
    directions = []
    for token in reference:
        current = [0] * width
        row = bytearray(width)
        for j, lyric in enumerate(lyrics, 1):
            if token == lyric:
                current[j] = previous[j - 1] + 1
                row[j] = 1
            elif previous[j] >= current[j - 1]:
                current[j] = previous[j]
            else:
                current[j] = current[j - 1]
                row[j] = 2
        directions.append(row)
        previous = current
    i, j = len(reference), len(lyrics)
    pairs = []
    while i and j:
        step = directions[i - 1][j]
        if step == 1:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif step == 2:
            j -= 1
        else:
            i -= 1
    pairs.reverse()
    # An isolated matching particle or word in MV dialogue is weak evidence.
    return [pair for index, pair in enumerate(pairs)
            if any(abs(a - pair[0]) <= 3 and abs(b - pair[1]) <= 3
                   for a, b in pairs[max(0, index - 1):index] + pairs[index + 1:index + 2])]


_LYRIC_CREDIT = re.compile(
    r"^(?:[词詞曲]|作[词詞曲]|填[词詞]|譜曲|谱曲|[編编]曲|演唱|制作人|歌手|專輯|专辑|"
    r"lyrics(?:\s+by)?|written by|composed by|performed by)\s*[:：]", re.I,
)


def clean_lrc_lines(item, language):
    lines = [text.strip() for _, text in item["rows"] if text.strip() and not _LYRIC_CREDIT.match(text.strip())]
    title = lyric_signature(item.get("trackName") or "", language)
    artist = lyric_signature(item.get("artistName") or "", language)
    if lines and title and artist and re.search(r"\s[-–—]\s", lines[0]):
        if lyric_signature(lines[0], language) in (title + artist, artist + title):
            lines = lines[1:]
    return lines


def pick_lrc_text(song, duration, asr_text, cache_path, min_score=0.45, *, language="", asr_words=(),
                  video_title="", video_channel=""):
    """Rank lyrics by ordered text, local vocal coverage and singable line lengths."""
    cached, data = cached_lyrics(cache_path, song)
    if cached:
        return cached, data
    primary, title_queries = lrc_queries(song, video_title)
    reference, audio_weights = [], []
    for word, start, end, confidence in asr_words:
        tokens = lyric_signature(word, language)
        if tokens:
            reference.extend(tokens)
            weight = min(0.8, max(0.0, end - start) / len(tokens)) * max(0.25, min(1.0, confidence))
            audio_weights.extend([weight] * len(tokens))
    if not reference:
        reference = lyric_signature(asr_text, language)
    reference_time = sum(audio_weights)
    def ranked(items):
        return score_lrc_candidates(items, duration, language, reference, audio_weights, reference_time)

    def qualifies(hit):
        return hit[0] >= min_score and (not min_score or hit[3]["overlap"] >= min_score * 0.8)

    primary_hits = []
    best = None
    explicit_artist, explicit_track = parse_explicit_artist_track(song)
    if explicit_artist and explicit_track:
        log(f"LRCLIB 显式歌手/歌名精确查询：artist={explicit_artist} | track={explicit_track}", "提示")
        explicit_hits = ranked(_lrc_candidates_by_artist_track(explicit_track, explicit_artist))
        primary_hits.extend(explicit_hits)
        best = max((hit for hit in explicit_hits if qualifies(hit)), default=None, key=lambda hit: hit[0])

    if best is None:
        fuzzy_hits = ranked(_lrc_candidates(primary)) if primary else []
        primary_hits.extend(fuzzy_hits)
        qualified = [hit for hit in fuzzy_hits if qualifies(hit)]
        best = max(qualified, default=None, key=lambda hit: hit[0])
    if best is None:
        fallbacks = []
        for title in title_queries:
            log(f"LRCLIB 歌名回退查询：{title}", "提示")
            items = [item for item in _lrc_candidates(title)
                     if _norm_song(clean_lrc_query(item.get("trackName") or "")) == _norm_song(title)]
            fallbacks.extend(hit for hit in ranked(items) if qualifies(hit))
        best = min(fallbacks, default=None, key=lambda hit: (hit[4], -hit[0]))
    if best is None and (video_title or video_channel):
        artist, track = parse_artist_track_from_title(video_title, song=song, channel=video_channel)
        if artist and track:
            same_as_explicit = (
                bool(explicit_artist and explicit_track)
                and _norm_song(artist) == _norm_song(explicit_artist)
                and _norm_song(track) == _norm_song(explicit_track)
            )
            sec_hits = []
            if not same_as_explicit:
                log(f"LRCLIB 视频标题二次精确查询：artist={artist} | track={track}", "提示")
                structured = _lrc_candidates_by_artist_track(track, artist)
                sec_hits = ranked(structured)
                sec_qualified = [hit for hit in sec_hits if qualifies(hit)]
                best = max(sec_qualified, default=None, key=lambda hit: hit[0])
            if best is None:
                combined = f"{artist} {track}"
                tried = {primary, *title_queries}
                if combined not in tried:
                    extra_hits = ranked(_lrc_candidates(combined))
                    sec_hits.extend(extra_hits)
                    best = max((hit for hit in extra_hits if qualifies(hit)), default=None, key=lambda hit: hit[0])
            if sec_hits:
                primary_hits.extend(sec_hits)
    if best is None:
        if primary_hits:
            score, _, _, stats, _ = max(primary_hits, key=lambda hit: hit[0])
            log("LRCLIB 最佳候选综合 %.2f、文本重合 %.2f，证据不足" % (score, stats["overlap"]))
        return None, None
    score, it, lines, stats, _ = best
    data = {"song": song, "language": language, "source": "%s/%s" % (it.get("id"), (it.get("trackName") or "")[:40]),
            "artist": str(it.get("artistName") or "").strip(),
            "track": str(it.get("trackName") or "").strip(),
            "score": round(score, 3), "lines": lines, "selection_version": LYRIC_SELECTION_VERSION,
            "selection": stats, "lrc_starts": lrc_starts_for_lines(lines, it.get("synced_rows", []))}
    try:
        write_song_cache(cache_path, song, data)
    except (OSError, ValueError) as exc:
        log("歌词缓存写入失败：%s" % exc, "警告")
    log("选定歌词 %s，%d 行，有效字词 %d，文本覆盖 %.1f%%，人声覆盖 %.1f%%，综合 %.3f"
        % (data["source"], len(lines), stats["effective_chars"], 100 * stats["text_coverage"],
           100 * stats["vocal_coverage"], score))
    return lines, data


def score_lrc_candidates(items, duration, language, reference, audio_weights, reference_time):
    ranked = []
    for it in items:
        lines = clean_lrc_lines(it, language)
        flat = [token for line in lines for token in lyric_signature(line, language)]
        if not flat:
            continue
        matches = lyric_match_positions(reference, flat)
        overlap = 2 * len(matches) / (len(reference) + len(flat))
        coverage = len(matches) / max(1, len(reference))
        covered_seconds = sum(audio_weights[i] for i, _ in matches) if reference_time else 0.0
        time_coverage = covered_seconds / reference_time if reference_time else coverage
        line_loads = [sum(1 for c in line if c.isalpha() and not c.isascii())
                      + 2 * len(re.findall(r"[a-z0-9]+", line, re.I | re.ASCII)) for line in lines]
        long_lines = sum(max(0, load - 13) for load in line_loads) / max(1, sum(line_loads))
        unsupported = sum(len(re.findall(r"[\u3105-\u312f]", text)) for text in lines) / max(1, sum(line_loads))
        try:
            catalog_duration = float(it.get("duration") or 0)
        except (ValueError, TypeError):
            catalog_duration = 0
        delta = abs(catalog_duration - duration) if 0 < catalog_duration < float("inf") and duration else float("inf")
        duration_bonus = 0.025 / (1 + delta / 12)
        score = (0.45 * overlap + 0.25 * coverage + 0.30 * time_coverage
                 - 0.45 * long_lines - 0.65 * unsupported + duration_bonus)
        stats = {
            "overlap": round(overlap, 3), "effective_chars": len(flat), "matched_chars": len(matches),
            "text_coverage": round(coverage, 3), "vocal_coverage": round(time_coverage, 3),
            "matched_vocal_seconds": round(covered_seconds, 2), "long_line_penalty": round(long_lines, 3),
        }
        ranked.append((score, it, lines, stats, delta))
    return ranked


ASR_LYRICS_WARNING = "【歌词降级】LRCLIB 未找到可用歌词，本次字幕基于 ASR，可能有错词。可用 --lyrics <歌词文件> 指定正确歌词后重跑。"


def read_manual_lyrics(path):
    try:
        lines = Path(path).expanduser().read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        raise fail(f"无法读取 --lyrics 文件 {path}：{exc}") from exc
    clean = [re.sub(r"^(?:\[\d+:\d+(?:\.\d+)?\]\s*)+", "", line.strip()) for line in lines]
    clean = [line for line in clean if line and not re.fullmatch(r"\[[A-Za-z]+:[^\]]*\]", line)]
    if not any(any(not ass_unvoiced(ch) for ch in line) for line in clean):
        raise fail(f"--lyrics 文件没有可用歌词：{path}")
    return clean


_VIDEO_DESC_META_RE = re.compile(
    r"(?:https?://|www\.|youtu\.be/|twitter\.com|x\.com|instagram\.com|tiktok\.com|spotify\.com|music\.apple\.com"
    r"|provided\s+to\s+youtube|auto-generated\s+by\s+youtube|all\s+rights\s+reserved|subscribe|follow\s+(?:us|me|on)\b|(?:^|\s)@[A-Za-z0-9_.-]{2,}"
    r"|(?:収録内容|収録曲|トラックリスト|track\s*list|disc\s*\d|CD\s*\d+枚組|OPテーマ|EDテーマ|イメージソング|挿入歌|主題歌|エンディングテーマ|オープニングテーマ)"
    r"|^\s*(?:@|#|\d{1,2}:\d{2}\b|\d{1,2}\s+.+\s*/\s*|\d{1,2}\.\s+|℗|©|▶|▼|■|●|※|http|<収録)"
    r"|^\s*(?:lyrics?|words?|music|composed?|arranged?|arrangement|vocal|vocals?|singer|mix(?:ing)?|master(?:ing)?|"
    r"director|movie|video|illust(?:ration)?|art(?:work)?|guitar|bass|drums?|piano|keyboard|prod(?:ucer|uced)?|"
    r"label|release|album|single|stream(?:ing)?|download|official|links?|credits?|staff|cast|"
    r"作[词詞]|作[曲]|编[曲]|編[曲]|演[唱]|歌|混[音]|母[带帶]|吉[他]|贝[斯]|貝[斯]|制[作]|製[作]|发[行]|發[行]|"
    r"監[督]|監[修]|動[画畫]|イ[ラ]スト|映[像]|出[演]|協[力]|提[供])\s*[:：\-—])",
    re.I,
)
_VIDEO_DESC_LYRICS_HEADER_RE = re.compile(
    r"^\s*(?:[\[【\(（]?\s*(?:lyrics?|歌词|歌詞)\s*[\]】\)）]?)\s*[:：\-—]*\s*$",
    re.I,
)
_CC_STAGE_TAG_RE = re.compile(
    r"^\s*[\[\(（【]\s*(?:music|applause|laughter|cheering|singing|instrumental|silence|音乐|掌声|笑声|伴奏|間奏|拍手|音楽)[^\]\)）】]*[\]\)）】]\s*$",
    re.I,
)


def _detect_text_lang(text: str) -> str:
    if re.search(r"[\u3041-\u30fa\uff66-\uff9f]", text):
        return "ja"
    cjk = len(re.findall(r"[\u3400-\u9fff]", text))
    lat = len(re.findall(r"[A-Za-z]", text))
    if cjk > 0 and cjk >= lat * 0.4:
        return "zh"
    if lat >= 12:
        return "en"
    return ""


def _char_overlap_ratio(cand_text: str, ref_text: str) -> float:
    """Script-aware bigram overlap check against ASR reference (avoids false hits on common single kana)."""
    c_norm = re.sub(r"[^a-z0-9\u3040-\u30ff\u3400-\u9fff]+", "", unicodedata.normalize("NFKC", cand_text or "").casefold())
    r_norm = re.sub(r"[^a-z0-9\u3040-\u30ff\u3400-\u9fff]+", "", unicodedata.normalize("NFKC", ref_text or "").casefold())
    if len(c_norm) < 12 or len(r_norm) < 12:
        return 1.0
    c_bg = {c_norm[i : i + 2] for i in range(len(c_norm) - 1)}
    r_bg = {r_norm[i : i + 2] for i in range(len(r_norm) - 1)}
    return len(c_bg & r_bg) / max(1, min(len(c_bg), len(r_bg)))


def _classify_lyric_line_lang(text: str) -> str:
    """Classify a single lyric line as 'ja', 'zh', 'en', 'mixed', or 'other'."""
    s = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not s:
        return "other"
    kana = len(re.findall(r"[\u3041-\u30fa\uff66-\uff9f]", s))
    hanzi = len(re.findall(r"[\u3400-\u9fff]", s))
    lat_words = re.findall(r"[A-Za-z]{2,}", s)
    lat_chars = sum(len(w) for w in lat_words)
    cjk_total = kana + hanzi
    if cjk_total > 0 and lat_chars >= 4 and len(lat_words) >= 2:
        # Genuine bilingual/code-switched single line (e.g. "記録 未来 a practical test")
        return "mixed"
    if kana > 0:
        return "ja"
    if hanzi > 0:
        return "zh"
    if lat_chars >= 2 or re.search(r"[A-Za-z]", s):
        return "en"
    return "other"


def _infer_qwen3_language_hint(rough: list[dict], fallback_lang: str = "") -> str:
    """Infer dominant singing language from Whisper rough lines to prevent Qwen3-ASR English translation drift."""
    if not rough:
        return language_code(fallback_lang) if fallback_lang else ""
    kana = hanzi = lat = 0
    norm_lines = []
    for item in rough:
        txt = str(item.get("text") or "").strip()
        if not txt:
            continue
        norm_lines.append(re.sub(r"[\s\W_]+", "", txt.casefold()))
        kana += len(re.findall(r"[\u3041-\u30fa\uff66-\uff9f]", txt))
        hanzi += len(re.findall(r"[\u3400-\u9fff]", txt))
        lat += len(re.findall(r"[A-Za-z]", txt))
    # If Whisper fell into a severe repetition hallucination (e.g. repeating one phrase >40% of lines), let Qwen3 auto-detect
    if len(norm_lines) >= 8:
        counts: dict[str, int] = {}
        for k in norm_lines:
            if k:
                counts[k] = counts.get(k, 0) + 1
        if counts and max(counts.values()) / len(norm_lines) >= 0.45:
            return ""
    cjk = kana + hanzi
    # Weight CJK chars ~2.2x vs single Latin letters so character counts are comparable
    ja_score = (kana + hanzi) * 2.2 if kana >= max(4, int(cjk * 0.15)) else 0.0
    zh_score = hanzi * 2.2 if (hanzi >= 6 and kana < max(4, int(cjk * 0.15))) else 0.0
    en_score = float(lat)
    total = ja_score + zh_score + en_score
    if total <= 0:
        return language_code(fallback_lang) if fallback_lang else ""
    best_lang, best_val = max((("ja", ja_score), ("zh", zh_score), ("en", en_score)), key=lambda x: x[1])
    if best_val / total >= 0.60:
        return best_lang
    return language_code(fallback_lang) if fallback_lang else ""


def extract_bilingual_translations(
    lines: list[str],
    *,
    starts: list | None = None,
    language: str = "",
    same_ts_eps: float = 0.15,
) -> tuple[list[str], list | None, list[str], int]:
    """Separate primary-language lyric lines from bilingual translation lines (LRC / CC / description).

    Returns (primary_lines, primary_starts, paired_translations, dropped_or_extracted_count).
    Preserves J-Pop English hooks; pairs same-timestamp, alternating, or equal-length block translations.
    """
    if not lines or len(lines) < 2:
        out_lines = list(lines or [])
        return out_lines, starts, [""] * len(out_lines), 0

    has_starts = isinstance(starts, list) and len(starts) == len(lines)
    items = [
        {
            "text": str(lines[i]),
            "start": starts[i] if has_starts else None,
            "lang": _classify_lyric_line_lang(lines[i]),
            "trans": "",
        }
        for i in range(len(lines))
    ]

    # Determine primary singing language
    counts = {"ja": 0, "zh": 0, "en": 0}
    for it in items:
        if it["lang"] in counts:
            counts[it["lang"]] += 1
    total_lang = sum(counts.values())
    if total_lang == 0:
        out_lines = list(lines)
        return out_lines, starts, [""] * len(out_lines), 0

    hint = language_code(language) if language else ""
    if hint in counts and counts[hint] >= max(2, int(total_lang * 0.20)):
        primary = hint
    elif counts["ja"] >= max(3, int(total_lang * 0.25)) and counts["ja"] >= counts["zh"]:
        # Japanese songs with bilingual EN/ZH translation always have distinctive kana lines
        primary = "ja" if counts["ja"] >= counts["en"] * 0.6 else "en"
    else:
        primary = max(counts, key=counts.get)

    def _matches_primary(line_lang: str) -> bool:
        if line_lang in {primary, "mixed"}:
            return True
        # Kanji-only lines inside a Japanese song belong to Japanese (unless ZH is an explicit secondary translation language)
        if primary == "ja" and line_lang == "zh" and counts["zh"] < max(4, int(total_lang * 0.25)):
            return True
        return False

    removed_total = 0

    # Pass 1: Same-timestamp bilingual pairing/deduplication (LRC / CC with synced timestamps)
    if has_starts:
        kept_p1 = []
        i = 0
        n = len(items)
        while i < n:
            ti = items[i]["start"]
            if not isinstance(ti, (int, float)) or isinstance(ti, bool):
                kept_p1.append(items[i])
                i += 1
                continue
            j = i + 1
            while j < n:
                tj = items[j]["start"]
                if isinstance(tj, (int, float)) and not isinstance(tj, bool) and abs(float(tj) - float(ti)) <= same_ts_eps:
                    j += 1
                else:
                    break
            group = items[i:j]
            if len(group) >= 2:
                langs_in_group = {g["lang"] for g in group if g["lang"] in {"ja", "zh", "en"}}
                if len(langs_in_group) >= 2:
                    pri_rows = [g for g in group if _matches_primary(g["lang"])]
                    sec_rows = [g for g in group if not _matches_primary(g["lang"])]
                    chosen = pri_rows if pri_rows else [group[0]]
                    if pri_rows and sec_rows:
                        sec_text = " / ".join(g["text"].strip() for g in sec_rows if g["text"].strip())
                        if sec_text and not chosen[0]["trans"]:
                            chosen[0]["trans"] = sec_text
                    removed_total += len(group) - len(chosen)
                    kept_p1.extend(chosen)
                else:
                    kept_p1.extend(group)
            else:
                kept_p1.extend(group)
            i = j
        items = kept_p1

    # Pass 2: Alternating bilingual lines & appended full-song translation blocks
    if len(items) >= 8:
        n = len(items)
        sec_candidates = [lg for lg in ("en", "zh", "ja") if lg != primary]
        drop_indices: set[int] = set()
        alt_sec_indices: set[int] = set()
        block_runs: list[list[int]] = []
        for sec in sec_candidates:
            sec_idx = [idx for idx, it in enumerate(items) if it["lang"] == sec]
            # For JA primary, kanji-only lines only count as ZH translation if there are substantial pure-ZH lines
            if len(sec_idx) < 4 or (len(sec_idx) / n) < 0.25:
                continue

            # 2a) High-frequency alternating pattern (A/B/A/B...)
            alt_pairs = 0
            for idx in range(n - 1):
                l1, l2 = items[idx]["lang"], items[idx + 1]["lang"]
                if (_matches_primary(l1) and l2 == sec) or (l1 == sec and _matches_primary(l2)):
                    alt_pairs += 1
            if alt_pairs >= 4 and (alt_pairs / max(1, n - 1)) >= 0.35:
                drop_indices.update(sec_idx)
                alt_sec_indices.update(sec_idx)
                continue

            # 2b) Separate full-song / long-verse translation block (>= 6 contiguous secondary lines alongside >= 6 primary lines)
            pri_runs = []
            sec_runs = []
            cur_p = 0
            cur_s_start = None
            cur_s_idxs: list[int] = []
            for idx, it in enumerate(items):
                lg = it["lang"]
                if lg == sec:
                    if cur_p:
                        pri_runs.append(cur_p)
                        cur_p = 0
                    if cur_s_start is None:
                        cur_s_start = idx
                    cur_s_idxs.append(idx)
                elif _matches_primary(lg):
                    cur_p += 1
                    if cur_s_idxs:
                        sec_runs.append(list(cur_s_idxs))
                        cur_s_idxs = []
                        cur_s_start = None
                else:
                    # 'other' neutral line does not break an ongoing run
                    pass
            if cur_p:
                pri_runs.append(cur_p)
            if cur_s_idxs:
                sec_runs.append(list(cur_s_idxs))

            max_pri = max(pri_runs, default=0)
            long_sec_runs = [run for run in sec_runs if len(run) >= 6]
            if max_pri >= 6 and long_sec_runs:
                for run in long_sec_runs:
                    # Verify lines look like full translated sentences/verses (mean >= 3 units), not 1-word chants
                    mean_units = sum(
                        len(re.findall(r"[\u3400-\u9fff\u3040-\u30ff]", items[k]["text"]))
                        + len(re.findall(r"[A-Za-z0-9']+", items[k]["text"]))
                        for k in run
                    ) / len(run)
                    if mean_units >= 3.0:
                        drop_indices.update(run)
                        block_runs.append(run)

        if drop_indices and (len(items) - len(drop_indices)) >= 4:
            # Pair alternating secondary lines with their adjacent kept primary line
            for idx in sorted(alt_sec_indices):
                sec_txt = items[idx]["text"].strip()
                if not sec_txt:
                    continue
                target = None
                if idx - 1 >= 0 and (idx - 1) not in drop_indices and not items[idx - 1]["trans"]:
                    target = idx - 1
                elif idx + 1 < n and (idx + 1) not in drop_indices and not items[idx + 1]["trans"]:
                    target = idx + 1
                if target is not None:
                    items[target]["trans"] = sec_txt

            kept_p2 = [it for idx, it in enumerate(items) if idx not in drop_indices]
            # Pair full-song appended translation block when line count matches primary 1-to-1
            if len(block_runs) == 1 and len(block_runs[0]) == len(kept_p2):
                for dst, src_idx in zip(kept_p2, block_runs[0]):
                    if not dst["trans"]:
                        dst["trans"] = items[src_idx]["text"].strip()

            removed_total += len(drop_indices)
            items = kept_p2

    out_lines = [it["text"] for it in items]
    out_starts = [it["start"] for it in items] if has_starts else starts
    out_trans = [it["trans"] for it in items]
    return out_lines, out_starts, out_trans, removed_total


def filter_bilingual_translation_lines(
    lines: list[str],
    *,
    starts: list | None = None,
    language: str = "",
    same_ts_eps: float = 0.15,
) -> tuple[list[str], list | None, int]:
    """Strip bilingual translation lines from LRC / video CC / video description while preserving J-Pop English hooks."""
    out_lines, out_starts, _out_trans, removed_total = extract_bilingual_translations(
        lines, starts=starts, language=language, same_ts_eps=same_ts_eps
    )
    return out_lines, out_starts, removed_total


_NETEASE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://music.163.com/",
}
_NETEASE_INSTRUMENTAL_RE = re.compile(
    r"纯音乐[，,\s]*(?:敬?请欣赏|请您欣赏)|没有填词的纯音乐|^\s*(?:pure\s+music|instrumental)\s*$",
    re.I,
)
_NETEASE_NON_VOCAL_TITLE_RE = re.compile(
    r"\b(?:off\s*vocal|instrumental|karaoke|inst\.?|bgm)\b|伴奏|纯音乐|カラオケ",
    re.I,
)
_NETEASE_VARIANT_TITLE_RE = re.compile(
    r"\b(?:remix|house\s+ver|dj|cover|live|acoustic|piano\s+ver|music\s+box|sped\s+up|slowed)\b|翻唱|现场版",
    re.I,
)
_NETEASE_CREDIT_LINE_RE = re.compile(
    r"^\s*(?:[\[\(（【]?\s*(?:"
    r"作[词詞]|作[曲]|编[曲]|編[曲]|制[作]人|製[作]人|制[作]|製[作]|混[音]|录[音]|錄[音]|母[带帶]|"
    r"吉[他]|贝[斯]|貝[斯]|鼓|键[盘盤]|弦[乐樂]|和[声聲]|合[声聲]|监[制製]|出[品]|发[行]|發[行]|"
    r"企[划劃]|统[筹籌]|演[唱]|歌[手]?|原[唱]|翻[唱]|人[声聲]|配[唱]|声[乐樂]|策[划劃]|文[案]|"
    r"封[面]|海[报報]|美[工]|题[字]|鸣[谢謝]|版[权權]|曲[绘繪]|调[校教]|調[校教]|[词詞]作|曲作|"
    r"[词詞]|曲|SP|OP|"
    r"lyricists?|lyrics?|words?|composers?|composed\s+by|music|arrangers?|arranged\s+by|arrangement|"
    r"producers?|produced\s+by|vocals?|singer|mix(?:ing)?|master(?:ing)?|recording|guitar|bass|drums?|piano|strings|chorus"
    r")\s*[\]\)）】]?\s*[:：/\-—])",
    re.I,
)
_LRC_TS_TAG_RE = re.compile(r"\[(\d{1,2}):(\d{2}(?:\.\d{1,3})?)\]")
_LRC_META_TAG_RE = re.compile(r"^\s*\[(?:ti|ar|al|by|offset|re|ve|length|id)\s*:[^\]]*\]\s*$", re.I)


def _netease_search(query: str, *, limit: int = 6, timeout: int = 8) -> list[dict]:
    """Query NetEase Cloud Music public search endpoint without cookies (hard 8s timeout)."""
    q = str(query or "").strip()
    if not q:
        return []
    body = urllib.parse.urlencode({"s": q, "type": "1", "limit": str(limit)}).encode("utf-8")
    headers = {**_NETEASE_HEADERS, "Content-Type": "application/x-www-form-urlencoded"}
    endpoints = (
        "https://music.163.com/api/cloudsearch/pc",
        "https://music.163.com/api/search/get",
    )
    for url in endpoints:
        try:
            req = urllib.request.Request(url, data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            if not isinstance(data, dict) or int(data.get("code", -1)) != 200:
                continue
            result = data.get("result")
            if not isinstance(result, dict):
                continue
            songs = result.get("songs") or []
            out: list[dict] = []
            for s in songs:
                if not isinstance(s, dict) or not s.get("id"):
                    continue
                artists = [
                    str(a.get("name") or "").strip()
                    for a in (s.get("ar") or s.get("artists") or [])
                    if isinstance(a, dict) and a.get("name")
                ]
                dur_ms = s.get("dt") or s.get("duration") or 0
                out.append({
                    "id": int(s["id"]),
                    "name": str(s.get("name") or "").strip(),
                    "artists": artists,
                    "duration": float(dur_ms) / 1000.0 if dur_ms else 0.0,
                })
            if out:
                return out
        except Exception as exc:
            log("[网易云] 搜索接口异常（%s）：%s" % (url.rsplit("/", 1)[-1], exc), "提示")
            continue
    return []


_TLYRIC_CREDIT_RE = re.compile(
    r"^\s*(?:翻[译譯]|译[者文詞词]|譯[者文詞]|校[对對]|润[色飾]|時[轴軸]|时间轴|translator|translated\s+by)\s*[:：/\-—]",
    re.I,
)


def _netease_fetch_lyric(song_id: int, *, timeout: int = 8) -> str:
    """Fetch original-language lyric track (lrc.lyric only; never tlyric) from NetEase."""
    url = f"https://music.163.com/api/song/lyric?id={int(song_id)}&lv=1&kv=1&tv=-1"
    try:
        req = urllib.request.Request(url, headers=_NETEASE_HEADERS)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        if not isinstance(data, dict):
            return ""
        lrc = data.get("lrc")
        if not isinstance(lrc, dict):
            return ""
        return str(lrc.get("lyric") or "")
    except Exception as exc:
        log("[网易云] 歌词接口异常（id=%s）：%s" % (song_id, exc), "提示")
        return ""


def _netease_fetch_lyric_with_tlyric(song_id: int, *, timeout: int = 8) -> tuple[str, str]:
    """Fetch both lrc.lyric and tlyric.lyric from NetEase (used only when --bilingual is enabled)."""
    url = f"https://music.163.com/api/song/lyric?id={int(song_id)}&lv=1&kv=1&tv=1"
    try:
        req = urllib.request.Request(url, headers=_NETEASE_HEADERS)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        if not isinstance(data, dict):
            return "", ""
        lrc = data.get("lrc")
        tlyric = data.get("tlyric")
        orig_raw = str(lrc.get("lyric") or "") if isinstance(lrc, dict) else ""
        trans_raw = str(tlyric.get("lyric") or "") if isinstance(tlyric, dict) else ""
        return orig_raw, trans_raw
    except Exception as exc:
        log("[网易云] 双语歌词接口异常（id=%s）：%s" % (song_id, exc), "提示")
        return "", ""


def pair_netease_tlyric(
    orig_lines: list[str],
    orig_starts: list[float] | None,
    raw_tlyric: str,
    *,
    max_delta: float = 0.65,
) -> list[str]:
    """Align NetEase tlyric.lyric translations to original lyric lines by timestamp (or 1-to-1 fallback)."""
    n = len(orig_lines or [])
    if n == 0:
        return []
    raw = str(raw_tlyric or "").strip()
    if not raw:
        return [""] * n

    timed_trans: list[tuple[float, str]] = []
    plain_trans: list[str] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s or _LRC_META_TAG_RE.match(s) or (s.startswith("{") and s.endswith("}")):
            continue
        ts_matches = list(_LRC_TS_TAG_RE.finditer(s))
        body = _LRC_TS_TAG_RE.sub("", s).strip()
        if not body or _NETEASE_INSTRUMENTAL_RE.search(body):
            continue
        if _NETEASE_CREDIT_LINE_RE.match(body) or _TLYRIC_CREDIT_RE.match(body) or _CC_STAGE_TAG_RE.match(body):
            continue
        if _sig_count(body) == 0:
            continue
        if ts_matches:
            for m in ts_matches:
                t_sec = int(m.group(1)) * 60.0 + float(m.group(2))
                timed_trans.append((round(t_sec, 3), body))
        else:
            plain_trans.append(body)

    paired = [""] * n
    has_starts = isinstance(orig_starts, list) and len(orig_starts) == n
    if has_starts and timed_trans:
        timed_trans.sort(key=lambda item: item[0])
        used: set[int] = set()
        for i, stamp in enumerate(orig_starts):
            if not isinstance(stamp, (int, float)) or isinstance(stamp, bool):
                continue
            t0 = float(stamp)
            best_j = None
            best_diff = max_delta + 1e-6
            for j, (tj, _txt) in enumerate(timed_trans):
                if j in used:
                    continue
                diff = abs(tj - t0)
                if diff <= max_delta and diff < best_diff:
                    best_diff = diff
                    best_j = j
            if best_j is not None:
                used.add(best_j)
                paired[i] = timed_trans[best_j][1]
    elif plain_trans and len(plain_trans) == n:
        paired = list(plain_trans)
    return paired


def score_netease_candidate(
    cand: dict,
    *,
    song: str,
    duration: float,
    video_title: str = "",
    video_channel: str = "",
) -> float | None:
    """Strictly score a NetEase search candidate; returns None if title/artist/duration mismatch."""
    name = str(cand.get("name") or "").strip()
    if not name:
        return None
    artists_str = " ".join(str(a or "").strip() for a in (cand.get("artists") or []) if a)
    song_norm = unicodedata.normalize("NFKC", str(song or "")).strip()

    # 1) 拒绝伴奏/纯音乐/卡拉OK版本（除非用户主动搜了伴奏）
    if _NETEASE_NON_VOCAL_TITLE_RE.search(name) and not _NETEASE_NON_VOCAL_TITLE_RE.search(song_norm):
        return None

    # 2) 时长硬门槛：与当前视频实际时长偏差过大直接拒收
    cand_dur = float(cand.get("duration") or 0.0)
    dur_score = 0.5
    if duration and float(duration) > 0 and cand_dur > 0:
        max_delta = min(45.0, max(25.0, float(duration) * 0.15))
        diff = abs(cand_dur - float(duration))
        if diff > max_delta:
            return None
        dur_score = max(0.0, 1.0 - diff / max_delta)

    # 3) 歌名 + 歌手强相关性校验
    cand_meta = {
        "title": f"{artists_str} - {name}" if artists_str else name,
        "channel": artists_str,
    }
    rel = mv_candidate_relevance(cand_meta, song_norm)
    best_track_rel = float(rel["track_rel"])
    best_artist_rel = float(rel["artist_rel"])

    # 若原请求仅传歌名/URL，也可结合视频标题解析出的 (artist, track) 辅助校验
    if video_title or video_channel:
        vt_artist, vt_track = parse_artist_track_from_title(video_title, song=song_norm, channel=video_channel)
        if vt_track:
            alt_query = f"{vt_artist} - {vt_track}" if vt_artist else vt_track
            alt_rel = mv_candidate_relevance(cand_meta, alt_query)
            if alt_rel["track_rel"] > best_track_rel:
                best_track_rel = float(alt_rel["track_rel"])
                best_artist_rel = max(best_artist_rel, float(alt_rel["artist_rel"]))

    if best_track_rel < 0.60:
        return None

    # 若用户显式指定了歌手（歌手 - 歌名），要求歌手也有合理重合
    exp_artist, exp_track = parse_explicit_artist_track(song_norm)
    if exp_artist and exp_track and best_artist_rel < 0.50:
        return None

    # 若网易云曲名是 Remix/Live/Cover 等衍生版且用户没搜该词，施加降权
    variant_penalty = 0.35 if (
        _NETEASE_VARIANT_TITLE_RE.search(name) and not _NETEASE_VARIANT_TITLE_RE.search(song_norm)
    ) else 0.0

    score = 0.55 * best_track_rel + 0.25 * best_artist_rel + 0.20 * dur_score - variant_penalty
    return round(score, 4) if score >= 0.55 else None


def parse_netease_lyric_bilingual(
    raw_lyric: str,
    raw_tlyric: str = "",
    *,
    language: str = "",
    asr_text: str = "",
) -> tuple[list[str], list[float] | None, list[str]]:
    """Parse NetEase lrc.lyric + optional tlyric.lyric, returning (primary_lines, starts, paired_translations)."""
    raw = str(raw_lyric or "").strip()
    if not raw or _NETEASE_INSTRUMENTAL_RE.search(raw):
        return [], None, []

    timed_rows: list[tuple[float, str]] = []
    plain_rows: list[str] = []

    for line in raw.splitlines():
        s = line.strip()
        if not s or _LRC_META_TAG_RE.match(s):
            continue
        # Skip NetEase JSON-formatted credit lines like {"t":0,"c":[{"tx":"作词: "}...]}
        if s.startswith("{") and s.endswith("}"):
            continue
        ts_matches = list(_LRC_TS_TAG_RE.finditer(s))
        body = _LRC_TS_TAG_RE.sub("", s).strip()
        if not body or _NETEASE_INSTRUMENTAL_RE.search(body):
            continue
        if _NETEASE_CREDIT_LINE_RE.match(body) or _CC_STAGE_TAG_RE.match(body):
            continue
        if _sig_count(body) == 0:
            continue
        if ts_matches:
            for m in ts_matches:
                t_sec = int(m.group(1)) * 60.0 + float(m.group(2))
                timed_rows.append((round(t_sec, 3), body))
        else:
            plain_rows.append(body)

    if timed_rows:
        timed_rows.sort(key=lambda item: item[0])
        lines = [txt for _, txt in timed_rows]
        starts: list[float] | None = [t0 for t0, _ in timed_rows]
    else:
        lines = plain_rows
        starts = None

    # 清理原词轨内可能混入的双语翻译行（并保留提取出的译文供双语模式使用）
    lines, starts, inline_trans, _ = extract_bilingual_translations(lines, starts=starts, language=language)

    if len(lines) < 6 or sum(_sig_count(ln) for ln in lines) < 20:
        return [], None, []

    # 同语种时与初筛 ASR 做最低 bigram 重合度核验，防同名不同曲错配
    joined = " ".join(lines)
    if asr_text and _detect_text_lang(joined) and _detect_text_lang(joined) == _detect_text_lang(asr_text):
        if _char_overlap_ratio(joined, asr_text) < 0.08:
            return [], None, []

    tlyric_paired = pair_netease_tlyric(lines, starts, raw_tlyric)
    merged_trans = [
        (tlyric_paired[i] or (inline_trans[i] if i < len(inline_trans) else ""))
        for i in range(len(lines))
    ]
    return lines, starts, merged_trans


def parse_netease_lyric(
    raw_lyric: str,
    *,
    language: str = "",
    asr_text: str = "",
) -> tuple[list[str], list[float] | None]:
    """Parse NetEase lrc.lyric (synced LRC or plain text), strip credits & bilingual translations."""
    lines, starts, _trans = parse_netease_lyric_bilingual(
        raw_lyric, "", language=language, asr_text=asr_text
    )
    return lines, starts


def pick_netease_lyrics(
    song: str,
    duration: float,
    *,
    language: str = "",
    asr_text: str = "",
    video_title: str = "",
    video_channel: str = "",
    include_translation: bool = False,
) -> tuple[list[str] | None, dict | None]:
    """Tier 2b lyrics source: NetEase Cloud Music public search + original-language LRC (and optional tlyric)."""
    queries: list[str] = []
    raw_song = str(song or "").strip()
    if raw_song:
        queries.append(raw_song)
        stripped = _strip_query_bracket_gloss(raw_song)
        if stripped and stripped.casefold() != raw_song.casefold():
            queries.append(stripped)
    if video_title or video_channel:
        vt_artist, vt_track = parse_artist_track_from_title(video_title, song=raw_song, channel=video_channel)
        if vt_artist and vt_track:
            q_vt = f"{vt_artist} {vt_track}"
            if q_vt.casefold() not in {x.casefold() for x in queries}:
                queries.append(q_vt)

    seen_ids: set[int] = set()
    scored_cands: list[tuple[float, dict]] = []
    for q in queries[:2]:
        for cand in _netease_search(q, limit=6, timeout=8):
            cid = int(cand["id"])
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            sc = score_netease_candidate(
                cand, song=raw_song, duration=duration,
                video_title=video_title, video_channel=video_channel,
            )
            if sc is not None:
                scored_cands.append((sc, cand))
        if scored_cands:
            break

    scored_cands.sort(key=lambda item: item[0], reverse=True)
    for sc, cand in scored_cands[:3]:
        if include_translation:
            raw_lrc, raw_tlyric = _netease_fetch_lyric_with_tlyric(cand["id"], timeout=8)
            if not raw_lrc:
                continue
            lines, starts, trans_list = parse_netease_lyric_bilingual(
                raw_lrc, raw_tlyric, language=language, asr_text=asr_text
            )
        else:
            raw_lrc = _netease_fetch_lyric(cand["id"], timeout=8)
            if not raw_lrc:
                continue
            lines, starts = parse_netease_lyric(raw_lrc, language=language, asr_text=asr_text)
            trans_list = []
        if not lines:
            continue
        detected = _detect_text_lang(" ".join(lines)) or language
        artist_str = " / ".join(cand.get("artists") or [])
        log("[网易云] 命中歌词 id=%d「%s - %s」（%d 行，评分 %.2f）"
            % (cand["id"], cand["name"], artist_str or "?", len(lines), sc))
        meta = {
            "source": f"netease/{cand['id']}/{cand['name'][:40]}",
            "language": detected,
            "artist": artist_str,
            "track": cand["name"],
            "score": sc,
        }
        if starts is not None:
            meta["lrc_starts"] = starts
        if include_translation and any(t.strip() for t in trans_list):
            meta["lrc_trans"] = trans_list
            log("[网易云] 双语副轨已配对 %d/%d 行译文"
                % (sum(1 for t in trans_list if t.strip()), len(lines)))
        return lines, meta

    return None, None


def _parse_vtt_or_srt_ts(ts: str) -> float:
    parts = ts.strip().replace(",", ".").split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60.0 + float(parts[1])
    return 0.0


def parse_cc_subtitle_cues(raw_text: str, ext: str = "vtt") -> list[tuple[float, str]]:
    """Parse creator-uploaded JSON3 / VTT / SRT subtitle payload into (start_sec, text) cues."""
    cues: list[tuple[float, str]] = []
    text = str(raw_text or "").strip()
    if not text:
        return cues

    fmt = (ext or "").lower()
    if fmt == "json3" or text.startswith("{"):
        try:
            payload = json.loads(text)
            for ev in payload.get("events") or []:
                segs = ev.get("segs") or []
                body = "".join(str(s.get("utf8") or "") for s in segs if isinstance(s, dict))
                body = re.sub(r"\s+", " ", body).strip()
                if not body or _CC_STAGE_TAG_RE.match(body):
                    continue
                t0 = float(ev.get("tStartMs") or 0) / 1000.0
                cues.append((t0, body))
        except (ValueError, TypeError):
            return []
    else:
        lines = text.splitlines()
        i = 0
        while i < len(lines):
            ln = lines[i].strip()
            if "-->" in ln:
                start_str = ln.split("-->", 1)[0].strip().split()[0]
                try:
                    t0 = _parse_vtt_or_srt_ts(start_str)
                except ValueError:
                    t0 = 0.0
                i += 1
                buf = []
                while i < len(lines) and lines[i].strip():
                    seg = re.sub(r"<[^>]+>", "", lines[i]).strip()
                    seg = re.sub(r"\{\\[^}]+\}", "", seg).strip()
                    if seg and not _CC_STAGE_TAG_RE.match(seg):
                        buf.append(seg)
                    i += 1
                joined = re.sub(r"\s+", " ", " ".join(buf)).strip()
                if joined:
                    cues.append((t0, joined))
            i += 1

    # Deduplicate consecutive identical cues and filter empty/symbol-only lines
    deduped: list[tuple[float, str]] = []
    for t0, body in cues:
        cleaned = re.sub(r"[♪♫♬♩]+", "", body).strip()
        if not cleaned or _sig_count(cleaned) == 0:
            continue
        if deduped and deduped[-1][1] == cleaned:
            continue
        deduped.append((round(t0, 3), cleaned))
    return deduped


def extract_lyrics_from_description(
    description: str,
    *,
    language: str = "",
    asr_text: str = "",
) -> list[str]:
    """Heuristically extract a clean lyric block from a video's description, filtering credits/links."""
    desc = unicodedata.normalize("NFKC", str(description or "")).strip()
    if not desc or len(desc) < 80:
        return []

    raw_lines = [ln.strip() for ln in desc.splitlines()]
    target_lang = language_code(language) if language else ""

    def _is_lyric_line(ln: str) -> bool:
        if not ln or len(ln) > 90:
            return False
        if _VIDEO_DESC_LYRICS_HEADER_RE.match(ln):
            return False
        if _VIDEO_DESC_META_RE.search(ln):
            return False
        if _CC_STAGE_TAG_RE.match(ln):
            return False
        if re.search(r"[:：]\s*\S+", ln) and len(ln) <= 40:
            # Short "Key: Value" credit lines
            return False
        sig = _sig_count(ln)
        return sig >= 2

    # 1) Prefer explicit "Lyrics / 歌詞 / 歌词" header section if present
    header_candidates: list[list[str]] = []
    for idx, ln in enumerate(raw_lines):
        if _VIDEO_DESC_LYRICS_HEADER_RE.match(ln):
            block: list[str] = []
            blanks = 0
            for sub in raw_lines[idx + 1 :]:
                if not sub:
                    blanks += 1
                    if blanks >= 3 and len(block) >= 6:
                        break
                    continue
                blanks = 0
                if _VIDEO_DESC_META_RE.search(sub):
                    if len(block) >= 6:
                        break
                    continue
                if _is_lyric_line(sub):
                    block.append(sub)
            if len(block) >= 8:
                header_candidates.append(block)

    # 2) Otherwise scan contiguous lyric-like line clusters (allowing stanza single blank lines)
    candidates: list[list[str]] = list(header_candidates)
    if not candidates:
        cur_block: list[str] = []
        blanks = 0
        for ln in raw_lines:
            if not ln:
                blanks += 1
                if blanks >= 3:
                    if len(cur_block) >= 10:
                        candidates.append(cur_block)
                    cur_block = []
                continue
            blanks = 0
            if _is_lyric_line(ln):
                cur_block.append(ln)
            else:
                if len(cur_block) >= 10:
                    candidates.append(cur_block)
                cur_block = []
        if len(cur_block) >= 10:
            candidates.append(cur_block)

    if not candidates:
        return []

    best = max(candidates, key=len)
    joined = " ".join(best)
    if target_lang and _detect_text_lang(joined) and _detect_text_lang(joined) != target_lang:
        # Don't accidentally pick an English bio or translation block for a Japanese/Chinese song
        return []
    if asr_text and _detect_text_lang(joined) == _detect_text_lang(asr_text):
        if _char_overlap_ratio(joined, asr_text) < 0.12:
            return []
    return best


def _fetch_video_metadata_json(source_url: str, proxy, cookies) -> dict | None:
    if not source_url or not re.match(r"^https?://", str(source_url).strip(), flags=re.I):
        return None
    base_cmd = ytdlp_base() + [
        "--skip-download",
        "--dump-single-json",
        "--no-playlist",
        "--no-warnings",
        "--socket-timeout", "12",
    ]
    if proxy:
        base_cmd += ["--proxy", proxy]
    base_cmd += ytdlp_runtime_args()
    try:
        with ytdlp_site_args(source_url, cookies) as site_args:
            cmd = base_cmd + site_args + [source_url]
            res = run_cmd(cmd, echo=False, check=False, timeout=25)
    except Exception:
        return None
    if res.rc != 0 or not res.stdout.strip():
        return None
    for ln in reversed(res.stdout.splitlines()):
        ln = ln.strip()
        if ln.startswith("{"):
            try:
                data = json.loads(ln)
                if isinstance(data, dict):
                    return data
            except ValueError:
                continue
    return None


def _select_cc_track(subtitles: dict, language: str = "") -> tuple[str, dict] | tuple[None, None]:
    """Select creator-uploaded soft CC subtitle track matching song language (never auto-captions)."""
    if not isinstance(subtitles, dict) or not subtitles:
        return None, None
    target = language_code(language) if language else ""
    keys = [str(k) for k in subtitles.keys() if not str(k).lower().startswith("live_chat")]
    if not keys:
        return None, None

    matched_keys: list[str] = []
    if target:
        for k in keys:
            kl = k.lower().replace("_", "-")
            if kl == target or kl.startswith(target + "-"):
                matched_keys.append(k)
        # Strict match when song language is known: never pull an English translation sub for a JA/ZH song
        if not matched_keys:
            return None, None
    elif len(keys) == 1:
        matched_keys = keys
    else:
        return None, None

    for lang_key in matched_keys:
        tracks = subtitles.get(lang_key) or []
        if not isinstance(tracks, list):
            continue
        by_ext = {str(t.get("ext") or "").lower(): t for t in tracks if isinstance(t, dict) and t.get("url")}
        for pref in ("json3", "vtt", "srt"):
            if pref in by_ext:
                return lang_key, by_ext[pref]
    return None, None


def infer_title_language_hint(song: str = "", video_title: str = "") -> str:
    """Infer an unambiguous native singing language prior from song/video titles before Whisper ASR.

    Only uses script signals that cannot be confused with other languages (Japanese Kana -> 'ja'),
    after stripping bracketed metadata tags so fan-sub labels like '(中字)' never cause false hints.
    """
    for raw in (song, video_title):
        cleaned = _strip_query_bracket_gloss(str(raw or ""))
        if cleaned and re.search(r"[\u3041-\u3096\u30a1-\u30fa\uff66-\uff9f]", cleaned):
            return "ja"
    return ""


def pick_video_lyrics(
    source_url: str,
    proxy=None,
    cookies=None,
    *,
    language: str = "",
    asr_text: str = "",
    video_desc: str = "",
    song: str = "",
    video_title: str = "",
    explicit_language: bool = False,
) -> tuple[list[str] | None, dict | None, str]:
    """Tier 3 lyrics extractor: creator CC soft subtitles first, then video description lyrics."""
    meta = _fetch_video_metadata_json(source_url, proxy, cookies) if source_url else None
    subtitles = (meta or {}).get("subtitles") or {}
    desc_text = str((meta or {}).get("description") or video_desc or "").strip()
    effective_lang = language_code(language) if language else ""

    # 防 Whisper 英文翻译漂移：未显式指定 --language 且当前猜测为 en/空 时，
    # 若原视频标题假名、视频声明语种或简介原词块明确指向 ja/zh，则优先按原唱母语选轨而非英文翻译轨。
    if not explicit_language and effective_lang in {"", "en"}:
        native_candidates: list[str] = []
        title_hint = infer_title_language_hint(song, str((meta or {}).get("title") or video_title))
        if title_hint:
            native_candidates.append(title_hint)
        meta_lang = language_code(str((meta or {}).get("language") or ""))
        if meta_lang in {"ja", "zh"} and meta_lang not in native_candidates:
            native_candidates.append(meta_lang)
        if desc_text and not native_candidates:
            probe_desc = extract_lyrics_from_description(desc_text, language="", asr_text="")
            if len(probe_desc) >= 6:
                desc_lang = _detect_text_lang(" ".join(probe_desc))
                if desc_lang in {"ja", "zh"}:
                    native_candidates.append(desc_lang)
        for cand_lang in native_candidates:
            if _select_cc_track(subtitles, language=cand_lang)[0]:
                if effective_lang and effective_lang != cand_lang:
                    log("[视频CC] 检测到原视频母语信号（%s），优先选用原唱语言软字幕而非 %s 翻译轨"
                        % (cand_lang, effective_lang))
                effective_lang = cand_lang
                break
        else:
            if native_candidates and not _select_cc_track(subtitles, language=effective_lang)[0]:
                effective_lang = native_candidates[0]

    # 3a) Creator-uploaded CC soft subtitles (never automatic_captions)
    lang_key, track = _select_cc_track(subtitles, language=effective_lang)
    if track and track.get("url"):
        try:
            req = urllib.request.Request(
                track["url"],
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
            )
            with urllib.request.urlopen(req, timeout=12) as resp:
                raw_sub = resp.read().decode("utf-8", errors="replace")
            cues = parse_cc_subtitle_cues(raw_sub, ext=str(track.get("ext") or "vtt"))
            lines = [text for _, text in cues]
            starts = [t0 for t0, _ in cues]
            if len(lines) >= 6:
                joined = " ".join(lines)
                if not asr_text or _detect_text_lang(joined) != _detect_text_lang(asr_text) or _char_overlap_ratio(joined, asr_text) >= 0.12:
                    detected = language_code(lang_key) or _detect_text_lang(joined) or effective_lang
                    log("[视频CC] 从原视频软字幕提取 %d 行歌词（轨 %s）" % (len(lines), lang_key))
                    return lines, {
                        "source": f"video_cc/{lang_key}",
                        "language": detected,
                        "lrc_starts": starts,
                    }, "video_cc"
        except Exception as exc:
            log("[视频CC] 软字幕读取跳过：%s" % exc, "提示")

    # 3b) Video description lyrics block
    if desc_text:
        desc_lang_target = effective_lang
        if not explicit_language and desc_lang_target == "en":
            probe_desc = extract_lyrics_from_description(desc_text, language="", asr_text="")
            if len(probe_desc) >= 8 and _detect_text_lang(" ".join(probe_desc)) in {"ja", "zh"}:
                desc_lang_target = _detect_text_lang(" ".join(probe_desc))
        desc_lines = extract_lyrics_from_description(desc_text, language=desc_lang_target, asr_text=asr_text)
        if len(desc_lines) >= 8:
            detected = _detect_text_lang(" ".join(desc_lines)) or desc_lang_target
            log("[视频简介] 从原视频简介提取 %d 行歌词" % len(desc_lines))
            return desc_lines, {
                "source": "video_desc",
                "language": detected,
            }, "video_desc"

    return None, None, ""


def try_qwen3_vocals_asr(
    audio_path: Path,
    *,
    language: str = "",
    device: str = "cuda",
    work_dir: Path | None = None,
) -> dict | None:
    """Tier 4 singing-voice ASR using local Qwen3-ASR-1.7B; returns None to gracefully fall back to Whisper."""
    try:
        import qwen_alt
    except Exception as exc:
        log("[Qwen3-ASR] 模块不可用，回退 Whisper：%s" % exc, "提示")
        return None
    if not qwen_alt.is_qwen3_available():
        log("[Qwen3-ASR] 未检测到本地权重目录，回退原有 Whisper 听写", "提示")
        return None
    try:
        emit("asr", "加载本地 Qwen3-ASR-1.7B 对 Demucs 干声听写…")
        res = qwen_alt.transcribe_vocals_qwen3(
            audio_path,
            language=language or None,
            device=device,
            log_fn=lambda msg: log(msg),
        )
        lines = res.get("lines") or []
        if not lines:
            log("[Qwen3-ASR] 未识别出有效歌词，回退原有 Whisper 听写", "警告")
            return None
        log(
            "[Qwen3-ASR] 听写完成：%d 行（%d 段乐句，语种 %s，峰值显存 %.0f MB，耗时 %.1fs）"
            % (len(lines), res.get("segments_count", 0), res.get("language") or "?",
               res.get("peak_vram_mb", 0.0), res.get("elapsed_sec", 0.0))
        )
        if work_dir:
            try:
                (work_dir / "lyrics_qwen3.txt").write_text(
                    "\n".join("%d|%.2f-%.2f|%s" % (i, ln["start"], ln["end"], ln["text"]) for i, ln in enumerate(lines, 1)),
                    encoding="utf-8",
                )
            except OSError:
                pass
        return res
    except Exception as exc:
        log("[Qwen3-ASR] 听写失败，优雅回退原有 Whisper：%s" % exc, "警告")
        return None


_BILI_TITLE_PREFIX = "【KTV字幕】"
_BILI_TITLE_SUFFIX_JA = "（逐字扫色·假名注音）"
_BILI_TITLE_SUFFIX_DEFAULT = "（逐字扫色）"
_BILI_TITLE_MAX_LEN = 80
_BILI_TAG_MAX_COUNT = 10
_BILI_TAG_MAX_LEN = 20


def _clean_bili_piece(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or "")).strip()
    s = re.sub(r"^\s*[【\[\(（]\s*KTV[^】\]\)）]*[】\]\)）]\s*", "", s, flags=re.I)
    s = re.sub(r"\s*[|｜]\s*(?:KTV|逐字|扫色|字幕).*$", "", s, flags=re.I)
    s = re.sub(r"\s*[（(]\s*逐字扫色[^）)]*[）)]\s*$", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip(" -–—|｜/·,，。")
    return s


def resolve_song_title_artist(
    song: str,
    *,
    video_title: str = "",
    video_channel: str = "",
    lrc_meta: dict | None = None,
) -> tuple[str, str]:
    """Resolve clean (track, artist) pair for Bilibili metadata without LLM calls."""
    exp_artist, exp_track = parse_explicit_artist_track(song)
    track = _clean_bili_piece(exp_track)
    artist = _clean_bili_piece(exp_artist)

    if not track or not artist:
        if video_title or video_channel:
            vt_artist, vt_track = parse_artist_track_from_title(video_title, song=song, channel=video_channel)
            if not artist and vt_artist:
                artist = _clean_bili_piece(vt_artist)
            if not track and vt_track:
                track = _clean_bili_piece(vt_track)

    if (not track or not artist) and isinstance(lrc_meta, dict):
        lrc_artist = _clean_bili_piece(lrc_meta.get("artist") or "")
        lrc_track = _clean_bili_piece(lrc_meta.get("track") or "")
        if not artist and lrc_artist:
            artist = lrc_artist
        if not track and lrc_track:
            track = lrc_track

    if not track:
        track = _clean_bili_piece(_strip_title_noise(song) or song)
    if artist and track and _norm_song(artist) == _norm_song(track):
        artist = ""
    return track or "KTV", artist


def format_offline_bili_title(
    track: str,
    artist: str = "",
    *,
    language: str = "",
    max_len: int = _BILI_TITLE_MAX_LEN,
) -> str:
    """Format offline Bilibili title within 80 chars, keeping prefix and suffix intact."""
    lang = language_code(language) if language else ""
    prefix = _BILI_TITLE_PREFIX
    suffix = _BILI_TITLE_SUFFIX_JA if lang == "ja" else _BILI_TITLE_SUFFIX_DEFAULT
    clean_track = _clean_bili_piece(track) or "KTV"
    clean_artist = _clean_bili_piece(artist)
    if clean_artist and _norm_song(clean_artist) == _norm_song(clean_track):
        clean_artist = ""

    budget = max(1, int(max_len) - len(prefix) - len(suffix))
    sep = " - "

    if clean_artist:
        body = f"{clean_track}{sep}{clean_artist}"
        if len(body) > budget:
            avail = max(1, budget - len(sep))
            if avail <= 2:
                body = clean_track[:budget].rstrip(" -–—/｜|·,，") or clean_track[:budget]
            else:
                if len(clean_artist) <= avail // 3:
                    t_part = clean_track[: avail - len(clean_artist)].rstrip(" -–—/｜|·,，")
                    a_part = clean_artist
                elif len(clean_track) <= (avail * 2) // 3:
                    t_part = clean_track
                    a_part = clean_artist[: avail - len(clean_track)].rstrip(" -–—/｜|·,，")
                else:
                    t_cap = max(1, (avail * 2) // 3)
                    a_cap = max(1, avail - t_cap)
                    t_part = clean_track[:t_cap].rstrip(" -–—/｜|·,，")
                    a_part = clean_artist[:a_cap].rstrip(" -–—/｜|·,，")
                body = f"{t_part}{sep}{a_part}" if (t_part and a_part) else (t_part or clean_track[:budget])
    else:
        body = clean_track
        if len(body) > budget:
            body = body[:budget].rstrip(" -–—/｜|·,，") or clean_track[:budget]

    return f"{prefix}{body}{suffix}"[:max_len]


def default_offline_tags(*, language: str = "", artist: str = "", track: str = "") -> list[str]:
    """Generate clean, deduplicated Bilibili tags conforming to count (<=10) and length (<=20) limits."""
    lang = language_code(language) if language else ""
    raw_tags = ["KTV字幕", "逐字歌词", "卡拉OK", "MV"]
    if lang == "ja":
        raw_tags += ["日文歌", "日语KTV"]
    elif lang == "zh":
        raw_tags += ["中文歌", "华语音乐"]
    elif lang == "en":
        raw_tags += ["英文歌", "欧美音乐"]
    else:
        raw_tags += ["音乐"]
    if artist:
        raw_tags.append(artist)
    if track:
        raw_tags.append(track)

    tags: list[str] = []
    seen: set[str] = set()
    for item in raw_tags:
        cleaned = re.sub(r"[,，、\r\n\t]+", " ", str(item or "")).strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        if not cleaned:
            continue
        if len(cleaned) > _BILI_TAG_MAX_LEN:
            # Prefer first artist/segment before slash if too long, else truncate cleanly
            short = re.split(r"\s*[/／&]\s*", cleaned, maxsplit=1)[0].strip()
            cleaned = (short if 0 < len(short) <= _BILI_TAG_MAX_LEN else cleaned[:_BILI_TAG_MAX_LEN]).strip()
        key = cleaned.casefold()
        if not cleaned or key in seen:
            continue
        seen.add(key)
        tags.append(cleaned)
        if len(tags) >= _BILI_TAG_MAX_COUNT:
            break
    return tags


def normalize_title(title: str, song: str = "", *, language: str = "") -> str:
    """标题里必须出现「KTV字幕」关键词（B 站搜索/分区识别都吃这个），缺失就按离线模板补齐。"""
    title = (title or song or "").strip()
    if not title:
        return "【KTV字幕】KTV（逐字扫色）"
    flat = title.replace(" ", "")
    if "KTV字幕" in flat.upper():
        return title[:_BILI_TITLE_MAX_LEN]
    track, artist = resolve_song_title_artist(title)
    return format_offline_bili_title(track, artist, language=language)


def default_meta(
    song: str,
    source_url,
    *,
    language: str = "",
    video_title: str = "",
    video_channel: str = "",
    lrc_meta: dict | None = None,
):
    track, artist = resolve_song_title_artist(
        song, video_title=video_title, video_channel=video_channel, lrc_meta=lrc_meta
    )
    title = format_offline_bili_title(track, artist, language=language)
    tags = default_offline_tags(language=language, artist=artist, track=track)
    display = f"{track} - {artist}" if artist else track
    return {
        "title": title,
        "tags": tags,
        "desc": ("%s 的 KTV 逐字扫色字幕版，字幕由本地强制对齐自动生成。" % display)[:200],
        "source": source_url or "",
    }


def parse_lyrics_reply(reply: str, lines, bilingual: bool):
    """严格解析竖线契约，任何结构性违约都抛中文错误。"""
    cleaned = reply.replace("\r\n", "\n").replace("｜", "|").strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    raw_lines = [ln for ln in cleaned.split("\n") if ln.strip()]
    if not raw_lines:
        raise fail("模型返回了空内容（歌词 API 调用失败），请重试。")

    meta_line = None
    data_lines = []
    for ln in raw_lines:
        if meta_line is None and re.match(r"^\s*\[META\]", ln, flags=re.I):
            meta_line = ln
        else:
            data_lines.append(ln)
    if meta_line is None:
        raise fail(
            "模型返回缺少 [META] 首行，不符合契约（原文前 120 字：%r）。\n"
            "请重试；或加 --offline-text 跳过模型、直接用 ASR 原文出片。" % reply[:120]
        )
    meta = parse_meta_line(meta_line, "")

    parsed = {}
    for ln in data_lines:
        m = re.match(r"^\s*[*\-#\s]*(\d+)\s*[*\-\s]*\|(.*)$", ln)
        if not m:
            raise fail("模型返回了不符合 `行号|内容` 契约的行：%r\n请重试。" % ln[:120])
        idx = int(m.group(1))
        body = m.group(2)
        if bilingual:
            if "|" in body:
                orig, trans = body.rsplit("|", 1)
            else:
                orig, trans = body, ""
        else:
            orig, trans = body, ""
        if idx in parsed:
            raise fail("模型返回了重复行号 %d，违反契约。请重试。" % idx)
        parsed[idx] = (orig.strip(), trans.strip())

    expected = set(range(1, len(lines) + 1))
    extra = set(parsed) - expected
    if extra:
        raise fail("模型返回了不存在的行号 %s（应为 1~%d），违反契约。请重试。" % (sorted(extra), len(lines)))
    missing = expected - set(parsed)
    allowed_missing = max(0, int(0.08 * len(lines))) + (1 if len(lines) >= 8 else 0)
    if len(missing) > allowed_missing:
        raise fail(
            "模型漏掉了 %d 行（%s…），超过可容忍比例，拒绝生成残缺字幕。请重试。"
            % (len(missing), sorted(missing)[:8])
        )
    if missing:
        log("[警告] 模型漏掉 %d 行（%s），这些行回退为 ASR 原文" % (len(missing), sorted(missing)), "警告")

    result = []
    for i, ln in enumerate(lines, 1):
        if i in parsed and _sig_count(parsed[i][0]) > 0:
            result.append({"text": parsed[i][0], "trans": parsed[i][1]})
        else:
            result.append({"text": ln["text"], "trans": ""})
    return meta, result


def request_lyrics_and_meta(song, lines, bilingual, budget, cache_dir):
    prompt = build_lyrics_request(song, lines, bilingual)
    reply = deepseek_chat(
        budget=budget,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_LYRICS},
            {"role": "user", "content": prompt},
        ],
        max_tokens=max(256, min(4096, 24 * len(lines) + 64)),
        tag="call2_lyrics",
        cache_dir=cache_dir,
        temperature=0.0,
        timeout=240.0,
    )
    return parse_lyrics_reply(reply, lines, bilingual)


def request_lyrics_or_fallback(song, lines, bilingual, budget, cache_dir, source_url=""):
    """Use ASR lyrics when DeepSeek is unavailable; this keeps subtitle generation usable offline."""
    if not deepseek_key_available():
        reason = "未配置有效 DEEPSEEK_API_KEY"
        log("[提示] %s，跳过模型校正/翻译，使用 ASR 原词。" % reason)
        return default_meta(song, source_url), [{"text": line["text"], "trans": ""} for line in lines], reason
    try:
        meta, fixed = request_lyrics_and_meta(song, lines, bilingual, budget, cache_dir)
        return meta, fixed, ""
    except KtvError as exc:
        reason = "DeepSeek 调用失败：%s" % exc
        log("[提示] %s，使用 ASR 原词继续生成字幕。" % reason)
        return default_meta(song, source_url), [{"text": line["text"], "trans": ""} for line in lines], reason


# ----------------------------------------------------------------------------
# 4) ASS 生成（逐字 \kf 扫色 + 双轨防重叠 + 1.2s 预显）
# ----------------------------------------------------------------------------


def voiced_spans(text, times):
    silent = ass_silent_indices(text)
    return ((i, span) for i, span in enumerate(times)
            if i < len(text) and span is not None and i not in silent)


def voiced_tail_end(text, times, start, end):
    """Trailing silent symbols may be shown, but cannot prolong the final sweep."""
    if not text.rstrip() or len(text.rstrip()) - 1 not in ass_silent_indices(text):
        return end
    last = next((span for i, span in reversed(list(voiced_spans(text, times))) if span[1] > start), None)
    return min(end, last[1]) if last is not None else end


def tighten_first_voiced_glyph(text, chars, start):
    spans = list(voiced_spans(text, chars))
    if len(spans) < 2:
        return start
    first_index, (first_start, _) = spans[0]
    next_start = spans[1][1][0]
    if next_start - first_start <= 2.0:
        return start
    neighbors = [b - a for _, (a, b) in spans[1:5] if 0 < b - a <= 0.6]
    duration = min(0.45, max(0.12, statistics.median(neighbors) if neighbors else 0.2))
    adjusted = min(next_start, max(start, next_start - duration))
    chars[first_index] = (adjusted, next_start)
    log(f"[起音]「{text[:16]}」首字提前 {next_start - first_start:.2f}s，已贴回下一字前", "提示")
    return adjusted


def repair_sweep_edges(entries, *, acoustic_repair=True):
    """Remove punctuation timing and reattach a first glyph separated by a false pickup."""
    for entry in entries:
        text = entry["text"]
        chars = entry.get("chars") or []
        if chars:
            silent = ass_silent_indices(text)
            chars = [span if i not in silent else None for i, span in enumerate(chars)]
            entry["chars"] = chars
        if acoustic_repair and not entry.get("_boundary_refined"):
            entry["start"] = tighten_first_voiced_glyph(text, chars, entry["start"])
        entry["end"] = voiced_tail_end(text, chars, entry["start"], entry["end"])
        project_char_spans(entry)
    return entries


def ass_static_text(text):
    silent = ass_silent_indices(text)
    return r"{\1c&HFFFFFF&\2c&HFFFFFF&}" + "".join(
        (r"{\k0}" if i in silent else "") + ass_escape(ch) for i, ch in enumerate(text)
    )


def karaoke_text(text: str, times, sing_start: float, sing_end: float, *, ctc: bool = False,
                 pause_after=()) -> str:
    if not text:
        return ""
    if not times:
        times = weighted_char_times(text, sing_start, sing_end)
    sing_end = voiced_tail_end(text, times, sing_start, sing_end)
    silent = ass_silent_indices(text)
    if ctc:
        # Preserve blank-filled CTC sweeps except where the acoustic decoder
        # identified a pause. Quantize absolute edges to keep the total exact.
        stop = round(sing_end * 100)
        out = []
        for i in range(len(text) - 1, -1, -1):
            ch = text[i]
            span = times[i] if i < len(times) else None
            if span is None or i in silent:
                # 非发音字符（括号/引号）：\k0 让它瞬间点亮，
                # 绝不能裸放——否则会被前面的 {\k<wait>} 拖着在预显期间提前变黄
                out.append("{\\k0}%s" % ass_escape(ch))
                continue
            begin = min(stop, round(max(sing_start, span[0]) * 100))
            finish = stop
            if i in pause_after:
                finish = min(stop, max(begin, round(span[1] * 100)))
                if stop > finish:
                    out.append("{\\k%d}" % (stop - finish))
            out.append("{\\kf%d}%s" % (finish - begin, ass_escape(ch)))
            stop = begin
        wait = stop - round(sing_start * 100)
        if wait > 0:
            out.append("{\\k%d}" % wait)
        return "".join(reversed(out))

    start_cs = round(sing_start * 100)
    total_cs = max(0, round(sing_end * 100) - start_cs)
    bounds = []
    voiced = [i for i in range(len(text)) if i not in silent]
    for i in voiced:
        item = times[i] if i < len(times) else None
        t = item[1] if item else sing_start
        bounds.append(max(0, min(total_cs, round(t * 100) - start_cs)))
    prev = 0
    for i, b in enumerate(bounds):
        if b < prev:
            bounds[i] = prev
        prev = bounds[i]
    if bounds:
        bounds[-1] = max(bounds[-1], total_cs)

    ends = dict(zip(voiced, bounds))
    out = []
    prev = 0
    for i, ch in enumerate(text):
        if i not in ends:
            out.append("{\\k0}%s" % ass_escape(ch))
            continue
        out.append("{\\kf%d}%s" % (ends[i] - prev, ass_escape(ch)))
        prev = ends[i]
    return "".join(out)


def _dialogue(layer: int, start: float, end: float, style: str, text: str) -> str:
    return "Dialogue: %d,%s,%s,%s,,0,0,0,,%s" % (layer, fmt_ass_time(start), fmt_ass_time(end), style, text)


def validate_ass_invariants(entries, ass_text):
    """Reject invalid timing or untagged punctuation before publishing an ASS."""
    values = [(float(e.get("sing_start", e["start"])),
               float(e.get("sing_end", e["end"])), e["text"]) for e in entries]
    for entry, (start, end, text) in zip(entries, values):
        if "sweep_event_start" in entry and (start != entry["start"] or end != entry["end"]):
            raise fail(f"INV-6 ASS rendering changed singing bounds: {text}")
        if not 0 <= start < end:
            raise fail(f"ASS 体检失败：无效演唱区间「{text}」{start}–{end}")
        if _is_backing_line(text.strip()):
            raise fail(f"ASS 体检失败：伴唱漏过滤「{text}」")
    for (_, end, previous), (start, _, text) in zip(values, values[1:]):
        if start < end:
            raise fail(f"ASS 体检失败：相邻句演唱重叠「{previous}」「{text}」")

    def centiseconds(timecode):
        h, m, s = timecode.split(":")
        return (int(h) * 60 + int(m)) * 6000 + round(float(s) * 100)

    play_res_x, play_res_y = PLAY_RES_X, PLAY_RES_Y
    if "[Script Info]" in ass_text:
        mx = re.search(r"(?m)^PlayResX:\s*(\d+)\s*$", ass_text)
        my = re.search(r"(?m)^PlayResY:\s*(\d+)\s*$", ass_text)
        if not mx or not my or int(mx.group(1)) <= 0 or int(my.group(1)) <= 0:
            raise fail("ASS 体检失败：缺少有效的 PlayResX / PlayResY 坐标定义")
        play_res_x, play_res_y = int(mx.group(1)), int(my.group(1))
        lx = re.search(r"(?m)^LayoutResX:\s*(\d+)\s*$", ass_text)
        ly = re.search(r"(?m)^LayoutResY:\s*(\d+)\s*$", ass_text)
        if bool(lx) != bool(ly) or (lx and (int(lx.group(1)), int(ly.group(1))) != (play_res_x, play_res_y)):
            raise fail("ASS 体检失败：LayoutResX/Y 必须与 PlayResX/Y 一致")

    count = 0
    tracks = {"KTV_UP": [], "KTV_DOWN": [], "KTV_MAIN": [], "KTV_TRANS": [], "KTV_NEXT": [], "Trans": []}
    holds = set()
    sweeps = {(e["sweep_style"], round(e["sweep_event_start"] * 100)): e
              for e in entries if "sweep_event_start" in e}
    for line in ass_text.splitlines():
        if not line.startswith("Dialogue: "):
            continue
        fields = line.split(",", 9)
        if len(fields) != 10:
            raise fail("ASS 体检失败：Dialogue 字段不完整")
        start, end, style, body = fields[1], fields[2], fields[3], fields[9]
        if style == "Trans":
            if re.search(r"\\[kK][fF]?\d+", body):
                raise fail(f"ASS 体检失败：Trans 副轨 {start} 不允许包含卡拉OK扫色标签")
            tracks["Trans"].append((centiseconds(start), centiseconds(end)))
            continue
        if not style.startswith("KTV_"):
            continue
        count += 1
        if not body.startswith("{\\"):
            raise fail(f"ASS 体检失败：{style} {start} 行首缺少覆盖标签")
        if style == "KTV_RUBY":
            pos_match = re.match(
                r"^\{\\an2\\pos\((-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)\)(?:\\[^{}]*)?\}", body
            )
            if not pos_match:
                raise fail(f"ASS 体检失败：KTV_RUBY {start} 缺少统一的 \\an2\\pos 坐标锚点")
            rx, ry = float(pos_match.group(1)), float(pos_match.group(2))
            if not (0 <= rx <= play_res_x and 0 <= ry <= play_res_y):
                raise fail(f"ASS 体检失败：KTV_RUBY {start} 注音坐标越界 ({rx:.0f},{ry:.0f})")
        spans = re.findall(r"(\{[^{}]*\})([^{}]*)", body)
        if "".join(tags + glyphs for tags, glyphs in spans) != body:
            raise fail(f"ASS 体检失败：{style} {start} 覆盖标签格式错误")
        white_preview = False
        sung = False
        silent_cs = 0
        glyph_offset = 0
        silent = ass_silent_indices("".join(glyphs for _, glyphs in spans))
        for tags, glyphs in spans:
            silent_here = [glyph_offset + i in silent for i in range(len(glyphs))]
            glyph_offset += len(glyphs)
            white_preview |= r"\1c&HFFFFFF&\2c&HFFFFFF&" in tags
            if sung:
                silent_cs += sum(int(cs) for cs in re.findall(r"\\k(\d+)(?:\\|})", tags))
                if silent_cs > 150:
                    raise fail(f"ASS 体检失败：{style} {start} 句内静默 \\k 超过 1.5 秒")
            if any(ch not in "▍❘" and not muted for ch, muted in zip(glyphs, silent_here)):
                sung = sung or bool(re.search(r"\\kf\d+(?:\\|})", tags))
                silent_cs = 0
            if glyphs and not white_preview and not re.search(r"\\kf?\d+(?:\\|})", tags):
                raise fail(f"ASS 体检失败：{style} {start} 字形缺少扫色标签：{glyphs}")
            if any(silent_here):
                sweep = re.findall(r"\\([kK][fF]?)(\d+)(?=\\|})", tags)
                if ("k", "0") not in sweep:
                    raise fail(f"ASS 体检失败：{style} {start} 标点缺少 \\k0：{glyphs}")
                if any(int(cs) for _, cs in sweep):
                    raise fail(f"ASS 体检失败：{style} {start} 标点扫色必须为零时长：{glyphs}")
        if style == "KTV_MAIN_PRE":
            tracks["KTV_MAIN"].append((centiseconds(start), centiseconds(end)))
        elif style in tracks:
            tracks[style].append((centiseconds(start), centiseconds(end)))
        key = (style, centiseconds(start))
        if fields[0] == "Dialogue: 2" and key in sweeps:
            cue = sweeps.pop(key)
            total = sum(int(cs) for cs in re.findall(r"\\kf?(\d+)(?=\\|})", body))
            finish = round(cue["sing_end"] * 100)
            hold = centiseconds(end) - finish
            if total != finish - key[1] or not 0 <= hold <= SWEEP_HOLD_CS:
                raise fail(f"ASS 体检失败：{style} {start} 扫色时长或尾字定格不合法")
            if hold:
                holds.add(key)
    for style, spans in tracks.items():
        spans.sort()
        if any(top[1] > bottom[0] for top, bottom in zip(spans, spans[1:])):
            raise fail(f"ASS 体检失败：{style} 同轨显示区间重叠")
        if any((style, top[0]) in holds and bottom[0] - top[1] < SAME_TRACK_GAP_CS
               for top, bottom in zip(spans, spans[1:])):
            raise fail(f"ASS 体检失败：{style} 尾字定格后同轨间隔不足 0.02 秒")
    if sweeps:
        raise fail("ASS 体检失败：缺少对应的扫色事件")
    if not values or not count:
        raise fail("ASS 体检失败：没有可用的演唱区间或 KTV 事件")
    log(f"[ASS 体检] 100% 通过 · {len(values)} 个演唱区间 · "
        f"{len(tracks['KTV_UP']) + len(tracks['KTV_DOWN'])} 个双轨事件 · {count} 个 KTV 事件")


_kakasi = None


def ruby_tokens(text: str):
    """把一行切成 [(字符起点, 原词, 假名)]，只保留带汉字的词，用于汉字上方注音。"""
    from ja_ctc import contextual_japanese_reading

    global _kakasi
    if _kakasi is None:
        try:
            import pykakasi

            _kakasi = pykakasi.kakasi()
        except Exception:
            _kakasi = False
    if not _kakasi:
        return []
    out = []
    pos = 0
    try:
        for item in _kakasi.convert(text):
            orig = item.get("orig") or ""
            # Keep ruby boundaries when pykakasi joins a phrase incorrectly.
            override = _kakasi_boundary_override(text, pos, orig)
            if override:
                offset = 0
                for word, reading in override:
                    if re.search(r"[\u4e00-\u9fff]", word):
                        out.append((pos + offset, word, reading, len(word)))
                    offset += len(word)
                pos += len(orig)
                continue
            hira = contextual_japanese_reading(orig, item.get("hira") or orig, text[:pos], text[pos + len(orig):])
            kpos = [j for j, ch in enumerate(orig) if "\u4e00" <= ch <= "\u9fff"]
            if orig and hira != orig and kpos:
                kana = hira
                prefix = orig[: kpos[0]]
                suffix = orig[kpos[-1] + 1:]

                def _is_kana(t):
                    return all("\u3040" <= c <= "\u30ff" for c in t) if t else False

                if _is_kana(prefix) and kana.startswith(prefix):
                    kana = kana[len(prefix):]
                if _is_kana(suffix) and kana.endswith(suffix):
                    kana = kana[: len(kana) - len(suffix)]
                out.append((pos + kpos[0], orig, kana or hira, kpos[-1] - kpos[0] + 1))
            pos += len(orig)
    except Exception:
        return []
    return out


def ruby_phrase_centers(text: str, tokens, font, font_scale: float = 1.0, play_res_x: int | None = None):
    """Return each ruby token's center using KTV_MAIN's measured glyph advances."""
    play_res_x = PLAY_RES_X if play_res_x is None else play_res_x
    prefix_widths = [_text_width(font, text[:i]) for i in range(len(text) + 1)]
    spacing = 1  # KTV_MAIN ASS style uses Spacing=1.
    line_width = (prefix_widths[-1] + spacing * max(0, len(text) - 1)) * font_scale
    line_left_x = (play_res_x - line_width) / 2.0
    centers = []
    for idx, _orig, kana, klen in tokens:
        if idx < 0 or klen <= 0 or idx + klen > len(text):
            continue
        advance = prefix_widths[idx] + spacing * idx
        phrase_width = (prefix_widths[idx + klen] - prefix_widths[idx]
                        + spacing * max(0, klen - 1))
        center_x = round(line_left_x + (advance + phrase_width / 2.0) * font_scale)
        centers.append((idx, kana, center_x))
    return centers


_WINDOWS_DIR = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
_WIN_FONTS = Path(_WINDOWS_DIR) / "Fonts" if _WINDOWS_DIR else PROJECT_ROOT / "fonts"
_FONT_FILES = {
    "microsoft yahei": str(_WIN_FONTS / "msyh.ttc"),
    "微软雅黑": str(_WIN_FONTS / "msyh.ttc"),
    "microsoft yahei ui": str(_WIN_FONTS / "msyh.ttc"),
    "simhei": str(_WIN_FONTS / "simhei.ttf"),
    "黑体": str(_WIN_FONTS / "simhei.ttf"),
    "simsun": str(_WIN_FONTS / "simsun.ttc"),
    "宋体": str(_WIN_FONTS / "simsun.ttc"),
    "arial": str(_WIN_FONTS / "arial.ttf"),
}
_pil_font_cache = {}
_pil_font_warned = set()
PLAY_RES_X, PLAY_RES_Y = 1920, 1080


_FALLBACK_SYSTEM_FONTS = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/PingFang.ttc",
)


def _pil_font(font: str, size: int):
    key = (font.lower(), size)
    if key in _pil_font_cache:
        return _pil_font_cache[key]
    path = _FONT_FILES.get(font.lower())
    f = None
    try:
        from PIL import ImageFont

        if path:
            try:
                f = ImageFont.truetype(path, size)
            except Exception:
                f = None
        if f is None:
            for cand in _FALLBACK_SYSTEM_FONTS:
                if os.path.isfile(cand):
                    try:
                        f = ImageFont.truetype(cand, size)
                        break
                    except Exception:
                        continue
        if f is None:
            try:
                f = ImageFont.load_default(size=size)
            except TypeError:
                f = None
    except Exception:
        f = None
    _pil_font_cache[key] = f
    return f


def _text_width(font_obj, text: str) -> float:
    if not font_obj:
        return 0.0
    try:
        return float(font_obj.getlength(text))
    except Exception:
        return 0.0


def lyric_line_scale(
    text: str, font: str, font_size: int, font_scale: float = 1.0, play_res_x: int | None = None,
) -> float:
    """Scale a lyric line uniformly when its measured width exceeds 90% of the canvas."""
    measured = _pil_font(font, font_size)
    if not measured:
        return 1.0
    width = (_text_width(measured, text) + max(0, len(text) - 1)) * font_scale
    safe_width = (PLAY_RES_X if play_res_x is None else play_res_x) * 0.90
    return min(1.0, safe_width / width) if width > 0 else 1.0


def ass_scale_tags(scale: float) -> str:
    percent = max(1, min(100, int(round(scale * 100))))
    return "\\fscx%d\\fscy%d" % (percent, percent) if percent < 100 else ""


def calibrate_font_scale(
    ffmpeg: str, font: str, font_size: int, cache_dir: Path,
    play_res_x: int | None = None, play_res_y: int | None = None,
) -> float:
    """用 ffmpeg 真渲一行全角字，量出 libass 实际宽度 / PIL 度量宽度 的比例。

    字体被 fontconfig 替换时两者会差 15% 以上，注音就会偏；这里一次性标定并缓存。
    """
    play_res_x = PLAY_RES_X if play_res_x is None else play_res_x
    play_res_y = PLAY_RES_Y if play_res_y is None else play_res_y
    probe = "国国国国国国国国国国"
    key = "font_scale_%s_%d_%dx%d.txt" % (
        re.sub(r"[^0-9A-Za-z]", "", font) or "font", font_size, play_res_x, play_res_y
    )
    cache = cache_dir / key
    try:
        if cache.exists():
            val = float(cache.read_text(encoding="utf-8").strip())
            if 0.5 < val < 1.5:
                return val
    except Exception:
        pass
    big = _pil_font(font, font_size)
    if not big:
        return 1.0
    pil_w = _text_width(big, probe)
    if pil_w <= 0:
        return 1.0
    ass = (
        f"[Script Info]\nScriptType: v4.00+\nPlayResX: {play_res_x}\nPlayResY: {play_res_y}\n"
        f"LayoutResX: {play_res_x}\nLayoutResY: {play_res_y}\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, "
        "Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: C,%s,%d,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,1,0,1,0,0,2,0,0,0,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:00.00,0:00:05.00,C,,0,0,0,,%s\n" % (font, font_size, probe)
    )
    tmp_ass = cache_dir / (key + ".ass")
    tmp_png = cache_dir / (key + ".png")
    try:
        tmp_ass.write_text(ass, encoding="utf-8-sig")
        res = run_cmd([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                       "-i", f"color=c=black:s={play_res_x}x{play_res_y}:d=1", "-vf", "subtitles=%s" % tmp_ass.name,
                       "-frames:v", "1", "-y", tmp_png.name], cwd=cache_dir, echo=False, check=False)
        if res.rc != 0 or not tmp_png.exists():
            return 1.0
        from PIL import Image

        im = Image.open(tmp_png).convert("L")
        w, h = im.size
        px = im.load()
        xs = [x for y in range(h) for x in range(w) if px[x, y] > 110]
        if not xs:
            return 1.0
        rendered = max(xs) - min(xs)
        scale = rendered / pil_w
        if not (0.5 < scale < 1.5):
            return 1.0
        cache.write_text("%.5f" % scale, encoding="utf-8")
        return scale
    except Exception:
        return 1.0
    finally:
        for f in (tmp_ass, tmp_png):
            try:
                f.unlink()
            except Exception:
                pass


COUNTDOWN_MIN_GAP = 10.0  # 旧规则（竖线仅段首）
COUNTDOWN_GAP = 4.0       # 相邻句间隔≥它 或 首句起唱≥3.5s → 出 3-2-1 竖线
COUNTDOWN_BEAT = 1.0      # 每根竖线 1 秒
COUNTDOWN_BARS = "▍▍▍ "  # 三根竖线 + 空格
SWEEP_HOLD_CS = 15
SAME_TRACK_GAP_CS = 2


def sweep_display_end(end, next_start=None, duration=None):
    sweep_cs = round(end * 100)
    limit = sweep_cs + SWEEP_HOLD_CS
    if next_start is not None:
        limit = min(limit, round(next_start * 100) - SAME_TRACK_GAP_CS)
    if duration is not None:
        limit = min(limit, round(duration * 100))
    return max(sweep_cs, limit) / 100


INTERLUDE_MIN = 2.0
INTERLUDE_RATIO = 0.15


def split_seized_windows(entries):
    """两行被对齐吸进同一段：本行 <0.09s/字 且紧贴下一行 → 按字数重新瓜分合并窗口。"""
    es = [e for e in entries if e.get("chars")]
    es.sort(key=lambda e: float(e["start"]))
    fixed = 0
    for i in range(len(es) - 1):
        cur, nxt = es[i], es[i + 1]
        a, b = float(cur["start"]), float(cur["end"])
        sig = max(1, sum(not ass_unvoiced(c) for c in (cur.get("text") or "")))
        if (b - a) / sig >= 0.09 or float(nxt["start"]) > b + 0.15:
            continue
        sig2 = max(1, sum(not ass_unvoiced(c) for c in (nxt.get("text") or "")))
        total = float(nxt["end"]) - a
        if total <= 0.3:
            continue
        cut = a + total * sig / float(sig + sig2)
        cur["end"] = max(a + 0.3, cut - 0.02)
        nxt["start"] = min(float(nxt["start"]), cut + 0.02)
        for e in (cur, nxt):
            e["chars"] = weighted_char_times(e["text"], float(e["start"]), float(e["end"]))
        fixed += 1
    if fixed:
        log("[信息] %d 组相邻行被对齐吸进同一段，已按字数瓜分窗口（不丢行）" % fixed)
    return entries


def detect_interlude_silences(wav_path, min_len=INTERLUDE_MIN, ratio=INTERLUDE_RATIO):
    """Use the same 20 ms human-vocal envelope as the MMS_FA timing phases."""
    import numpy as np

    try:
        activity = (wav_path if isinstance(wav_path, VocalActivityProfile)
                    else VocalActivityProfile(*read_wav_mono(wav_path)))
    except Exception as exc:
        log("[提示] 间奏检测跳过（读音频失败：%s）" % exc, "提示")
        return []
    rms, hop = activity.rms, activity.hop
    nfr = len(rms)
    active = rms[rms > 0.01]
    if active.size < 10:
        return []
    med = float(np.median(active))
    thr = med * ratio
    quiet = rms < thr
    spans = []
    i = 0
    while i < nfr:
        if quiet[i]:
            j = i
            while j + 1 < nfr and quiet[j + 1]:
                j += 1
            t0, t1 = i * hop, (j + 1) * hop
            if t1 - t0 >= min_len:
                spans.append((round(t0, 3), round(t1, 3)))
            i = j + 1
        else:
            i += 1
    return spans


def _voiced_point(rms, hop, start_idx, thr, need=0.06):
    """从 start_idx 起找第一段连续 ≥need 秒的人声，返回开口时间；找不到返回 None。"""
    need_n = max(1, int(round(need / hop)))
    run = 0
    for i in range(start_idx, len(rms)):
        if rms[i] >= thr:
            run += 1
            if run >= need_n:
                return round((i - run + 1) * hop, 3)
        else:
            run = 0
    return None


def push_out_of_interludes(entries, wav_path, interludes, min_span=1.5, hop=0.02, ratio=INTERLUDE_RATIO):
    """首字落在间奏里（或跨过 >min_span 的静音）→ 起点推到人声真正开口处。"""
    if not entries or not interludes:
        return entries
    try:
        import numpy as np

        data, sr = read_wav_mono(wav_path)
        hop_n = max(1, int(sr * hop))
        nfr = len(data) // hop_n
        if nfr <= 0:
            return entries
        rms = np.sqrt((data[: nfr * hop_n].reshape(nfr, hop_n) ** 2).mean(axis=1) + 1e-12)
        active = rms[rms > 0.01]
        if active.size < 10:
            return entries
        thr = float(np.median(active)) * ratio
    except Exception:
        return entries

    pushed = 0
    for e in entries:
        chars = e.get("chars") or []
        first = next(voiced_spans(e["text"], chars), None)
        if first is None:
            continue
        s0 = float(first[1][0])
        target = None
        for a, b in interludes:
            if a - 0.05 <= s0 < b:
                target = b
                break
            if s0 < a and b - s0 > min_span and a - s0 < min_span:
                target = b
                break
        if target is None:
            continue
        idx = int(target / hop)
        voice = _voiced_point(rms, hop, idx, thr)
        if voice is None:
            continue
        delta = voice - s0
        if delta <= 0.0:
            continue
        e["chars"] = [(float(span[0]) + delta, float(span[1]) + delta) if span is not None else None
                      for span in chars]
        e["start"] = float(e["start"]) + delta
        e["end"] = float(e["end"]) + delta
        pushed += 1
    if pushed:
        log("[信息] %d 行的首字落在纯伴奏间奏里，起点已推到真实开口处" % pushed)
    return entries


def build_ass(
    entries, *, mode: str, font: str, font_size: int, lead: float, title: str,
    font_scale: float = 1.0, play_res_x: int | None = None, play_res_y: int | None = None,
    duration: float | None = None, bilingual_track: bool = False,
) -> str:
    """entries: [{text, trans, start, end, chars:[(s,e)...]}]"""
    play_res_x = PLAY_RES_X if play_res_x is None else int(play_res_x)
    play_res_y = PLAY_RES_Y if play_res_y is None else int(play_res_y)
    if play_res_x <= 0 or play_res_y <= 0:
        raise fail("ASS 画布尺寸必须大于 0")
    margin_scale = play_res_x / 1920.0
    margin = lambda value: max(0, round(value * margin_scale))
    lines = []
    lines.append("[Script Info]")
    lines.append("; KTV Pipeline — cue timings supplied by the selected workflow.")
    lines.append("Title: %s" % (title or "KTV"))
    lines.append("ScriptType: v4.00+")
    lines.append("WrapStyle: 2")
    lines.append("ScaledBorderAndShadow: yes")
    lines.append("YCbCr Matrix: TV.709")
    lines.append(f"PlayResX: {play_res_x}")
    lines.append(f"PlayResY: {play_res_y}")
    lines.append(f"LayoutResX: {play_res_x}")
    lines.append(f"LayoutResY: {play_res_y}")
    lines.append("")
    lines.append("[V4+ Styles]")
    lines.append(
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding"
    )
    outline = 4
    shadow = 2
    roll_margins = {"KTV_UP": 300, "KTV_DOWN": 140}
    m60, m80, m120 = margin(60), margin(80), margin(120)
    ruby_px = max(20, int(font_size * 0.42)) if mode == "roll" else max(20, int(font_size * 0.42))
    ruby_outline = ruby_shadow = 2
    next_font_size = max(30, int(font_size * 0.92))
    if mode == "bilingual":
        lines.append(
            "Style: KTV_MAIN,%s,%d,%s,%s,%s,%s,-1,0,0,0,100,100,1,0,1,%d,%d,2,%d,%d,150,1"
            % (font, font_size, ASS_HIGHLIGHT, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, outline, shadow, m60, m60)
        )
        lines.append(
            "Style: KTV_TRANS,%s,%d,%s,%s,%s,%s,0,0,0,0,100,100,1,0,1,%d,%d,2,%d,%d,52,1"
            % (font, max(28, int(font_size * 0.62)), ASS_BASE, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, 2, 2, m60, m60)
        )
    elif mode == "roll":
        for _name, _mv in roll_margins.items():
            lines.append(
                "Style: %s,%s,%d,%s,%s,%s,%s,-1,0,0,0,100,100,1,0,1,%d,%d,2,%d,%d,%d,1"
                % (_name, font, font_size, ASS_HIGHLIGHT, ASS_BASE, ASS_OUTLINE, ASS_SHADOW,
                   outline, shadow, m60, m60, _mv)
            )
        for _name, _mv in roll_margins.items():
            lines.append(
                "Style: %s_PRE,%s,%d,%s,%s,%s,%s,0,0,0,0,100,100,1,0,1,3,2,2,%d,%d,%d,1"
                % (_name, font, font_size, ASS_BASE, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, m60, m60, _mv)
            )
        lines.append(
            "Style: KTV_COUNT,%s,%d,%s,%s,%s,%s,-1,0,0,0,100,100,1,0,1,6,4,5,%d,%d,0,1"
            % (font, int(font_size * 1.5), ASS_HIGHLIGHT, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, m60, m60)
        )
    elif mode == "next":
        lines.append(
            "Style: KTV_MAIN,%s,%d,%s,%s,%s,%s,-1,0,0,0,100,100,1,0,1,%d,%d,2,%d,%d,300,1"
            % (font, font_size, ASS_HIGHLIGHT, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, outline, shadow, m60, m60)
        )
        lines.append(
            "Style: KTV_MAIN_PRE,%s,%d,%s,%s,%s,%s,0,0,0,0,100,100,1,0,1,%d,%d,2,%d,%d,300,1"
            % (font, font_size, ASS_BASE, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, outline, shadow, m60, m60)
        )
        lines.append(
            "Style: KTV_NEXT,%s,%d,%s,%s,%s,%s,0,0,0,0,100,100,1,0,1,%d,%d,2,%d,%d,140,1"
            % (font, next_font_size, ASS_BASE, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, 3, 2, m60, m60)
        )
        lines.append(
            "Style: KTV_COUNT,%s,%d,%s,%s,%s,%s,-1,0,0,0,100,100,1,0,1,6,4,5,%d,%d,0,1"
            % (font, int(font_size * 1.5), ASS_HIGHLIGHT, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, m60, m60)
        )
    else:
        up_size = font_size
        lines.append(
            "Style: KTV_UP,%s,%d,%s,%s,%s,%s,-1,0,0,0,100,100,1,0,1,%d,%d,7,%d,%d,740,1"
            % (font, up_size, ASS_HIGHLIGHT, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, outline, shadow, m120, m80)
        )
        lines.append(
            "Style: KTV_DOWN,%s,%d,%s,%s,%s,%s,-1,0,0,0,100,100,1,0,1,%d,%d,9,%d,%d,930,1"
            % (font, up_size, ASS_HIGHLIGHT, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, outline, shadow, m80, m120)
        )
    if mode in ("bilingual", "roll", "next", "alternating"):
        lines.append(
            "Style: KTV_RUBY,%s,%d,%s,%s,%s,%s,0,0,0,0,100,100,1,0,1,%d,%d,2,%d,%d,0,1"
            % (font, ruby_px, ASS_BASE, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, ruby_outline, ruby_shadow, m60, m60)
        )
    emit_trans_subtrack = bool(
        bilingual_track and mode != "bilingual" and any((e.get("trans") or "").strip() for e in entries)
    )
    trans_sub_px = max(26, int(font_size * 0.56))
    trans_sub_mv = 44
    if emit_trans_subtrack:
        lines.append(
            "Style: Trans,%s,%d,%s,%s,%s,%s,0,0,0,0,100,100,1,0,1,3,2,2,%d,%d,%d,1"
            % (font, trans_sub_px, ASS_BASE, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, m60, m60, trans_sub_mv)
        )
    lines.append("")
    lines.append("[Events]")
    lines.append("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text")

    track_end = {"KTV_UP": 0.0, "KTV_DOWN": 0.0, "Trans": 0.0}
    main_mv = 300 if mode == "next" else 150
    gap_px = 10

    def _emit_ruby(
        e, text: str, start: float, end: float, *, margin_v: int = main_mv,
        main_px: int = font_size, main_outline: int = outline, char_offset: int = 0, x_shift: float = 0.0,
        line_scale: float = 1.0,
    ) -> None:
        toks = e.get("ruby_tokens") or []
        if not toks:
            return
        big = _pil_font(font, main_px)
        small = _pil_font(font, ruby_px)
        if not big or not small:
            warn_key = font.lower()
            if warn_key not in _pil_font_warned:
                _pil_font_warned.add(warn_key)
                log("[警告] 无法用 Pillow 加载字体 %r，本次已跳过汉字注音（请确认已安装 Pillow 且字体在系统字体表内）" % font, "警告")
            return
        position_tokens = [(idx + char_offset, orig, kana, klen)
                           for idx, orig, kana, klen in toks]
        canvas_center = play_res_x / 2.0
        centers = {
            idx: (kana, round(canvas_center + (x + x_shift - canvas_center) * line_scale))
            for idx, kana, x in ruby_phrase_centers(text, position_tokens, big, font_scale, play_res_x)
        }
        positioned = sorted((idx, kana, x) for idx, (kana, x) in centers.items())
        ruby_scales = {}
        for order, (idx, kana, x) in enumerate(positioned):
            neighbors = []
            if order:
                neighbors.append(x - positioned[order - 1][2])
            if order + 1 < len(positioned):
                neighbors.append(positioned[order + 1][2] - x)
            if neighbors:
                available = max(1.0, min(neighbors) - 4.0)
                ink_width = _text_width(small, kana) * font_scale * line_scale
                ruby_scales[idx] = min(100, max(1, int(100 * available / max(ink_width, 1.0))))
        # Measure ink from the bottom anchor used by ASS. Include both
        # outlines and the ruby shadow when reserving the visible gap.
        main_top = play_res_y - margin_v + big.getbbox(text, anchor="ld")[1] * line_scale - main_outline * line_scale
        for idx, _, kana, _klen in toks:
            token_idx = idx + char_offset
            if token_idx not in centers:
                continue
            kana, x = centers[token_idx]
            ruby_bottom = (small.getbbox(kana, anchor="ld")[3] + ruby_outline + ruby_shadow) * line_scale
            y = main_top - gap_px * line_scale - ruby_bottom
            scale_x = int(round(100 * line_scale * ruby_scales.get(token_idx, 100) / 100.0))
            scale_y = int(round(100 * line_scale))
            scale_tag = ("\\fscx%d\\fscy%d" % (scale_x, scale_y)
                         if scale_x < 100 or scale_y < 100 else "")
            lines.append(
                _dialogue(
                    3,
                    start,
                    end,
                    "KTV_RUBY",
                    "{\\an2\\pos(%d,%d)%s}%s" % (x, y, scale_tag, ass_static_text(kana)),
                )
            )

    ordered = sorted(entries, key=lambda e: e["start"])

    def roll_preview(i, track_release=0.0):
        start = float(ordered[i]["start"])
        previous = float(ordered[i - 1]["end"]) if i else 0.0
        same_end = float(ordered[i - 2]["end"]) if i >= 2 else 0.0
        same_release = same_end
        if i >= 2:
            intervening_start = float(ordered[i - 1]["start"])
            if intervening_start - same_end < COUNTDOWN_GAP:
                same_release = min(intervening_start, same_end + 1.0)
        if i >= 2:
            same_release = max(same_release, track_release + 0.02)
        countdown = start - previous >= (COUNTDOWN_GAP if i else 3.5)
        if countdown:
            return min(start, max(same_release, same_end + 0.1, start - 3.5)), True
        return min(start, max(same_release, same_end + 0.05, start - lead)), False

    display_metadata = []
    for i, e in enumerate(ordered):
        text = (e.get("text") or "").strip()
        if not text:
            continue
        start = max(0.0, float(e["start"]))
        ctc = bool(e.get("_ctc_timed"))
        chars = e.get("chars")
        end = float(e["end"])
        end = voiced_tail_end(text, chars or [], start, end)
        event_start = start
        pauses = e.get("_boundary_pauses", ())
        sweep = karaoke_text(text, chars, start, end, ctc=ctc, pause_after=pauses)
        next_index = i + (2 if mode in {"alternating", "roll"} else 1)
        next_start = float(ordered[next_index]["start"]) if next_index < len(ordered) else None
        if mode == "roll" and next_start is not None:
            next_start = roll_preview(next_index)[0]
        display_end = sweep_display_end(end, next_start, duration)

        if mode == "bilingual":
            style = "KTV_MAIN"
            main_scale = lyric_line_scale(text, font, font_size, font_scale, play_res_x)
            main_scale_tags = ass_scale_tags(main_scale)
            main_anchor = "{\\an2\\pos(%d,%d)%s}" % (
                play_res_x // 2, play_res_y - 150, main_scale_tags
            )
            prev_end = track_end.get("KTV_MAIN", 0.0)
            pre = max(0.0, start - lead)
            if pre < prev_end + 0.02:
                pre = prev_end + 0.02
            show_pre = start - pre >= 0.12
            if show_pre:
                lines.append(_dialogue(
                    1, pre, start, style,
                    "{\\an2\\pos(%d,%d)\\fad(180,0)%s}" % (play_res_x // 2, play_res_y - 150, main_scale_tags)
                    + ass_static_text(text),
                ))
            appear_start = pre if show_pre else start
            lines.append(_dialogue(
                2, start, display_end, style, main_anchor + sweep
            ))
            track_end["KTV_MAIN"] = display_end

            _emit_ruby(e, text, appear_start, display_end, line_scale=main_scale)

            trans = (e.get("trans") or "").strip()
            if trans:
                trans_scale = lyric_line_scale(trans, font, max(28, int(font_size * 0.62)), font_scale, play_res_x)
                trans_scale_tags = ass_scale_tags(trans_scale)
                t_start = pre if show_pre else start
                t_start = max(t_start, track_end.get("KTV_TRANS", 0.0) + 0.02)
                t_end = max(t_start + 0.3, end)
                lines.append(_dialogue(
                    2, t_start, t_end, "KTV_TRANS",
                    "{\\an2\\pos(%d,%d)%s}" % (play_res_x // 2, play_res_y - 52, trans_scale_tags)
                    + ass_static_text(trans),
                ))
                track_end["KTV_TRANS"] = t_end
        elif mode == "roll":
            style = name = "KTV_UP" if (i % 2 == 0) else "KTV_DOWN"
            mv = roll_margins[name]
            main_scale = lyric_line_scale(text, font, font_size, font_scale, play_res_x)
            main_scale_tags = ass_scale_tags(main_scale)
            appear_start, need_count = roll_preview(i, track_end[name])
            event_start = appear_start
            available_cs = round(start * 100) - round(appear_start * 100)
            if need_count:
                beat_cs = min(round(COUNTDOWN_BEAT * 100), available_cs // 3)
                wait_cs = available_cs - 3 * beat_cs
                bars = COUNTDOWN_BARS
                prefix = ""
                if wait_cs > 0:
                    prefix += "{\\k%d}" % wait_cs
                prefix += "{\\fscx85\\fscy85}%s{\\fscx100\\fscy100}" % (
                    "".join("{\\kf%d}%s" % (beat_cs, ch) for ch in bars if ch != " ")
                    + "{\\k0} "
                )
                body = prefix + ("{%s}" % main_scale_tags if main_scale_tags else "") \
                    + sweep
                big = _pil_font(font, font_size)
                x_shift = (_text_width(big, bars) * 0.85 + len(bars)) * font_scale / 2 if big else 0.0
            else:
                wait_cs = available_cs
                body = ("{%s}" % main_scale_tags if main_scale_tags else "") \
                    + sweep
                if wait_cs > 0:
                    body = "{\\k%d}" % wait_cs + body
                x_shift = 0.0

            # Anchor the track itself so libass collision handling cannot move
            # the lyric away from its separately positioned ruby events.
            if not ctc and i + 1 < len(ordered) and float(ordered[i + 1]["start"]) - end >= COUNTDOWN_GAP:
                display_end = round(end * 100) / 100  # Legacy roll clears before a fallback countdown.
            position = "{\\an2\\pos(%d,%d)}" % (play_res_x // 2, play_res_y - mv)
            lines.append(_dialogue(2, appear_start, display_end, name, position + body))
            _emit_ruby(e, text, appear_start, display_end, margin_v=mv, x_shift=x_shift, line_scale=main_scale)
            track_end[name] = display_end
        elif mode == "next":
            style = "KTV_MAIN"
            main_scale = lyric_line_scale(text, font, font_size, font_scale, play_res_x)
            main_scale_tags = ass_scale_tags(main_scale)
            main_anchor = "{\\an2\\pos(%d,%d)%s}" % (
                play_res_x // 2, play_res_y - 300, main_scale_tags
            )
            prev_end = track_end.get("KTV_MAIN", 0.0)
            pre = max(0.0, start - lead)
            if pre < prev_end + 0.02:
                pre = prev_end + 0.02
            prev_gap_pre = start - float(ordered[i - 1]["end"]) if i > 0 else start
            is_bar_start = (i == 0 and start >= COUNTDOWN_MIN_GAP) or (i > 0 and prev_gap_pre >= COUNTDOWN_MIN_GAP)
            if is_bar_start:
                # 长间奏之后的段首：三根竖线各 1 秒扫过去，扫完正好起唱（不再另发普通卡拉OK事件）
                bar_start = max(0.0, start - 3.0)
                appear_start = max(0.0, start - (3.5 if ctc else 3.0))
                event_start = appear_start
                bars = "❘❘❘"
                bar_times = [(bar_start, bar_start + 1.0), (bar_start + 1.0, bar_start + 2.0), (bar_start + 2.0, start)]
                all_chars = bar_times + list(chars or [])
                lines.append(_dialogue(2, appear_start, display_end, style,
                                       main_anchor
                                       + karaoke_text(bars + text, all_chars, appear_start, end, ctc=ctc,
                                                      pause_after={idx + len(bars) for idx in pauses})))
                _emit_ruby(e, bars + text, appear_start, display_end, margin_v=300, char_offset=3,
                           line_scale=main_scale)
            else:
                show_pre = start - pre >= 0.12
                appear_start = pre if show_pre else start
                if show_pre:
                    lines.append(_dialogue(1, pre, start, "KTV_MAIN_PRE",
                                           main_anchor
                                           + ass_static_text(text)))
                    _emit_ruby(e, text, pre, start, margin_v=300, line_scale=main_scale)
                lines.append(_dialogue(2, start, display_end, style,
                                       main_anchor
                                       + sweep))
                _emit_ruby(e, text, start, display_end, margin_v=300, line_scale=main_scale)
            track_end["KTV_MAIN"] = display_end

            nxt = ordered[i + 1] if i + 1 < len(ordered) else None
            nxt_text = ((nxt or {}).get("text") or "").strip()
            if nxt_text:
                n_next_start = float(nxt["start"])
                gap_next = n_next_start - end
                if gap_next >= COUNTDOWN_MIN_GAP:
                    # 长间奏：这一句会在自己的竖线倒计时里出现在上行，下行不再重复预告
                    n_start = n_end = 0.0
                else:
                    # 连续句：当前句一开口就把下一句放到下行（始终两行）
                    n_start = start
                    n_end = n_next_start
                if n_end > n_start + 0.05:
                    next_scale = lyric_line_scale(nxt_text, font, next_font_size, font_scale, play_res_x)
                    next_scale_tags = ass_scale_tags(next_scale)
                    lines.append(_dialogue(
                        4, n_start, n_end, "KTV_NEXT",
                        "{\\an2\\pos(%d,%d)%s}" % (play_res_x // 2, play_res_y - 140, next_scale_tags)
                        + ass_static_text(nxt_text),
                    ))
                    _emit_ruby(nxt, nxt_text, n_start, n_end, margin_v=140, main_px=next_font_size,
                               main_outline=3, line_scale=next_scale)

        else:
            style = name = "KTV_UP" if (i % 2 == 0) else "KTV_DOWN"
            mv = roll_margins[name]
            main_scale = lyric_line_scale(text, font, font_size, font_scale, play_res_x)
            main_scale_tags = ass_scale_tags(main_scale)
            prev_end = track_end.get(name, 0.0)
            pre = max(0.0, start - lead)
            if pre < prev_end + 0.02:
                pre = prev_end + 0.02
            show_pre = start - pre >= 0.12
            appear_start = pre if show_pre else start
            if show_pre:
                lines.append(_dialogue(1, pre, start, name,
                                       "{\\an2\\pos(%d,%d)\\fad(180,0)%s}"
                                       % (play_res_x // 2, play_res_y - mv, main_scale_tags)
                                       + ass_static_text(text)))
            lines.append(_dialogue(2, start, display_end, name,
                                   "{\\an2\\pos(%d,%d)%s}"
                                   % (play_res_x // 2, play_res_y - mv, main_scale_tags)
                                   + sweep))
            _emit_ruby(e, text, appear_start, display_end, margin_v=mv, line_scale=main_scale)
            track_end[name] = display_end
        if emit_trans_subtrack:
            trans = (e.get("trans") or "").strip()
            if trans:
                t_start = max(start, track_end.get("Trans", 0.0) + 0.02)
                next_trans_start = None
                for j in range(i + 1, len(ordered)):
                    if (ordered[j].get("trans") or "").strip():
                        next_trans_start = float(ordered[j]["start"])
                        break
                t_end = display_end
                if next_trans_start is not None:
                    t_end = min(t_end, next_trans_start - 0.02)
                if t_end > t_start + 0.05:
                    t_scale = lyric_line_scale(trans, font, trans_sub_px, font_scale, play_res_x)
                    t_scale_tags = ass_scale_tags(t_scale)
                    lines.append(_dialogue(
                        2, t_start, t_end, "Trans",
                        "{\\an2\\pos(%d,%d)%s}%s"
                        % (play_res_x // 2, play_res_y - trans_sub_mv, t_scale_tags, ass_escape(trans)),
                    ))
                    track_end["Trans"] = t_end
        display_metadata.append((e, appear_start, start, end, event_start, style, display_end))

    ass_lines = _enforce_ass_track_non_overlap(lines)
    ass = "\n".join(ass_lines) + "\n"
    # Publish display metadata after rendering. Alignment never reads or writes
    # these ASS-only bounds, and the original cue and glyph times stay intact.
    for e, appear, start, end, event_start, style, display_end in display_metadata:
        e.update(appear_start=appear, sing_start=start, sing_end=end,
                 sweep_event_start=event_start, sweep_style=style, display_end=display_end)
    return ass


def _parse_ass_ts(ts: str) -> float:
    h, m, s = ts.strip().split(":")
    return int(h) * 3600.0 + int(m) * 60.0 + float(s)


def _enforce_ass_track_non_overlap(lines: list[str]) -> list[str]:
    """Guarantee that no two Dialogue events on the same visual track (KTV_UP / KTV_DOWN / KTV_MAIN / etc.) overlap."""
    track_map = {
        "KTV_UP": "UP",
        "KTV_UP_PRE": "UP",
        "KTV_DOWN": "DOWN",
        "KTV_DOWN_PRE": "DOWN",
        "KTV_MAIN": "MAIN",
        "KTV_MAIN_PRE": "MAIN",
        "KTV_NEXT": "NEXT",
        "KTV_TRANS": "TRANS",
        "Trans": "TRANS_SUB",
    }
    parsed: list[tuple[int, str, float, float, list[str]]] = []
    for idx, ln in enumerate(lines):
        if not ln.startswith("Dialogue:"):
            continue
        parts = ln.split(",", 9)
        if len(parts) < 10:
            continue
        track = track_map.get(parts[3].strip())
        if not track:
            continue
        try:
            s_t = _parse_ass_ts(parts[1])
            e_t = _parse_ass_ts(parts[2])
        except ValueError:
            continue
        parsed.append((idx, track, s_t, e_t, parts))

    by_track: dict[str, list[tuple[int, float, float, list[str]]]] = {}
    for idx, track, s_t, e_t, parts in parsed:
        by_track.setdefault(track, []).append((idx, s_t, e_t, parts))

    out = list(lines)
    drop_idxs: set[int] = set()
    for _track, events in by_track.items():
        # Sort chronologically while preserving original emission order for ties
        events.sort(key=lambda item: (item[1], item[0]))
        for k in range(len(events) - 1):
            idx_a, s_a, e_a, parts_a = events[k]
            _idx_b, s_b, _e_b, parts_b = events[k + 1]
            if e_a > s_b + 1e-6:
                new_e = s_b
                if new_e <= s_a + 1e-6:
                    drop_idxs.add(idx_a)
                else:
                    parts_a[2] = parts_b[1]
                    out[idx_a] = ",".join(parts_a)
    if drop_idxs:
        out = [ln for idx, ln in enumerate(out) if idx not in drop_idxs]
    return out


# ----------------------------------------------------------------------------
# 5) 压制 / 抽封面 / 上传
# ----------------------------------------------------------------------------


def detect_nvenc(ffmpeg: str) -> bool:
    try:
        res = run_cmd([ffmpeg, "-hide_banner", "-encoders"], echo=False, check=False)
        if "h264_nvenc" not in res.stdout:
            return False
        test = run_cmd(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.1",
             "-frames:v", "1", "-c:v", "h264_nvenc", "-f", "null", "-"],
            echo=False,
            check=False,
        )
        return test.rc == 0
    except Exception:
        return False


def _encode_cmd(ffmpeg, video, out_file, vf_value, vcodec):
    """组一条字幕压制命令；输入/输出用绝对路径，字幕位置由 vf_value 决定。"""
    return [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(video),
        "-map", "0:v:0", "-map", "0:a:0?",
        "-vf", vf_value,
    ] + vcodec + [
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(out_file),
    ]


def render_video(ffmpeg: str, video: Path, ass_file: Path, out_file: Path, *, nvenc: bool, crf: int):
    out_file.parent.mkdir(parents=True, exist_ok=True)
    video_abs = Path(video).resolve()
    out_abs = Path(out_file).resolve()
    ass_abs = Path(ass_file).resolve()
    vcodec = ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(crf), "-b:v", "0"] if nvenc else \
             ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf)]

    # 方案 A：绝对路径 + filtergraph 转义；方案 B：cwd=ass 目录 + 相对文件名（最稳，任何字符都不进 filtergraph）
    plans = []
    if not filter_path_unsupported(ass_abs):
        plans.append(("绝对路径", "ass=" + ffmpeg_filter_path(ass_abs), None))
    plans.append(("相对路径", "ass=" + ffmpeg_filter_path(ass_abs.name), str(ass_abs.parent)))

    res = None
    for idx, (label, vf, cwd) in enumerate(plans):
        if idx > 0:
            log("[警告] %s压制失败，改用%s重试（规避 filtergraph 转义）：\n%s"
                % (plans[idx - 1][0], label, (res.tail if res else "")), "警告")
        res = run_cmd(_encode_cmd(ffmpeg, video_abs, out_abs, vf, vcodec), cwd=cwd, echo=False, check=False)
        if out_abs.exists() and out_abs.stat().st_size > 0:
            return
    raise fail("压制失败（ffmpeg 退出码 %s）：\n%s" % (res.rc if res else "?", res.tail if res else ""))


def extract_cover(ffmpeg: str, video: Path, out_jpg: Path, duration: float):
    seek = 30.0 if duration >= 35 else max(1.0, duration * 0.2)
    run_cmd(
        [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-ss", "%.2f" % seek, "-i", str(video),
         "-frames:v", "1", "-q:v", "2", str(out_jpg)],
        echo=False,
        check=False,
    )
    if not out_jpg.exists() or out_jpg.stat().st_size == 0:
        run_cmd(
            [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(video),
             "-frames:v", "1", "-q:v", "2", str(out_jpg)],
            echo=False,
            check=False,
        )
    return out_jpg.exists() and out_jpg.stat().st_size > 0


def default_biliup_cookie() -> str:
    _load_local_env()
    env = os.environ.get("BILIUP_COOKIE", "").strip()
    if env:
        return str(project_path(env))
    local = PROJECT_ROOT / "cookies.json"
    return str(local) if local.is_file() else ""


def find_biliup():
    return which_tool("biliup", "BILIUP_BIN")


def default_biliup_submit(requested: str = "") -> str:
    raw = str(requested or os.environ.get("KTV_BILIUP_SUBMIT") or "web").strip().lower()
    return raw if raw in ("web", "app", "client") else "web"


def upload_to_bilibili(video: Path, cover, meta, *, source_url, tid: int, dtime: int, cookie, dry_run: bool,
                       copyright: int = 0, dtime_ts: int | None = None, submit: str = ""):
    exe = find_biliup()
    tags = ",".join(meta["tags"][:10]) if meta.get("tags") else "KTV,音乐"
    submit_mode = default_biliup_submit(submit)
    cmd = [exe or "biliup"]
    if cookie:
        cmd += ["-u", cookie]
    cmd += ["upload", "--submit", submit_mode, str(video)]
    cmd += ["--title", (meta.get("title") or video.stem)[:80]]
    cmd += ["--desc", (meta.get("desc") or "")[:2000]]
    cmd += ["--tag", tags]
    cmd += ["--tid", str(tid)]
    if cover and Path(cover).exists():
        cmd += ["--cover", str(cover)]
    # copyright: 0=自动（有来源走转载，否则自制）、1=自制、2=转载
    kind = int(copyright or 0)
    if kind not in (1, 2):
        kind = 2 if source_url else 1
    if kind == 2 and not source_url:
        log("[警告] 指定了转载（copyright=2）但没有 --source 原片链接，已回退为自制", "警告")
        kind = 1
    if kind == 2:
        cmd += ["--copyright", "2", "--source", source_url]
    else:
        cmd += ["--copyright", "1"]
    scheduled_at = 0
    if (dtime_ts and int(dtime_ts) > 0) or (dtime and dtime > 0):
        # biliup-rs 的 --dtime 是「10 位 Unix 时间戳」，且要求距当前 > 4 小时
        now = time.time()
        min_ts = int(now + 4 * 3600 + 300)
        if dtime_ts and int(dtime_ts) > 0:
            ts = int(dtime_ts)
            if ts < min_ts:
                ts = min_ts
        else:
            ts = int(now + float(dtime) * 3600.0)
            if ts < min_ts:
                log("[提示] biliup 要求 --dtime 距当前 >4 小时，已把 %s 小时顺延到 4 小时 5 分" % dtime)
                ts = min_ts
        scheduled_at = ts
        cmd += ["--dtime", str(ts)]

    if dry_run:
        log("[演练] 不上传，仅打印命令：\n  %s" % " ".join(cmd))
        return {"uploaded": False, "dry_run": True, "cmd": cmd, "scheduled_at": scheduled_at}
    if not exe:
        raise fail(
            "未找到 biliup（biliup-rs）。先安装：https://github.com/biliup/biliup-rs/releases\n"
            "将 biliup.exe 放进项目 bin 目录，再按 PORTABLE_SETUP.md 扫码登录。\n"
            "本次要执行的命令是：\n  %s" % " ".join(cmd)
        )
    res = run_cmd(cmd, echo=True, check=False)
    if res.rc != 0:
        raise fail(
            "biliup 上传返回非 0 退出码 %s（不要盲目重试，先登录后台确认稿件是否已创建）：\n%s" % (res.rc, res.tail)
        )
    bv_match = re.search(r"\b(BV[0-9A-Za-z]{10})\b", (res.stdout or "") + "\n" + (res.tail or ""))
    bvid = bv_match.group(1) if bv_match else ""
    return {"uploaded": True, "cmd": cmd, "output": res.tail, "bvid": bvid, "scheduled_at": scheduled_at}


# ----------------------------------------------------------------------------
# 6) 主流程
# ----------------------------------------------------------------------------


def prepare_dirs(base: Path):
    work = base / "work"
    src = base / "source"
    work.mkdir(parents=True, exist_ok=True)
    src.mkdir(parents=True, exist_ok=True)
    return work, src


def language_code(value):
    code = (value or "").strip().lower().replace("_", "-").split("-")[0]
    return {"japanese": "ja", "chinese": "zh", "english": "en"}.get(code, code)


def resolve_subtitle_mode(requested: str, entries):
    """Resolve auto/bilingual only when at least one non-empty translation exists."""
    if requested in ("bilingual", "auto"):
        if any((entry.get("trans") or "").strip() for entry in entries):
            return "bilingual", "已取得译文"
        return "alternating", "没有可用译文，回退为 KTV_UP/KTV_DOWN 双行交替"
    return requested, "按请求模式运行"


DEFAULT_ALIGNER_CKPT = PROJECT_ROOT / "models" / "song-mms-v4.pt"


def resolve_aligner_checkpoint(requested=None, *, language=None):
    if requested is not None and str(requested).casefold() == "baseline":
        return None
    if not requested:
        candidates = [
            DEFAULT_ALIGNER_CKPT,
            DEFAULT_ALIGNER_CKPT.with_name("song-mms-v3.5.pt"),
            DEFAULT_ALIGNER_CKPT.with_name("song-mms-v3.pt"),
            DEFAULT_ALIGNER_CKPT.with_name("song-mms-v2.pt"),
        ]
        if language and str(language).strip().lower().startswith("ja"):
            candidates.insert(0, DEFAULT_ALIGNER_CKPT.with_name("song-mms-v5-ja.pt"))
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        return None
    path = Path(requested).expanduser()
    if path.is_file():
        return path.resolve()
    log(f"找不到 MMS_FA 微调权重 {path}，使用原版 MMS_FA", "警告")
    return None


@contextmanager
def cache_lock(directory):
    """进程崩溃后系统自动释放。锁文件不删除，避免并发进程锁住不同文件。"""
    with (directory / ".ktv.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise fail("下载缓存正在使用中，请稍后再试") from exc
        yield


def pipeline(args, *, budget=None) -> dict:
    # 直接用命令行指定缓存视频时也要保护，直到最后一次读取原片结束。
    video = Path(args.video or args.song or "").expanduser()
    if video.parent.parent.name == "v2" and re.fullmatch(r"[0-9a-f]{20}-\d+", video.parent.name) and video.is_file():
        with cache_lock(video.parent):
            return _pipeline(args, budget=budget)
    return _pipeline(args, budget=budget)


def _pipeline(args, *, budget=None) -> dict:
    _prepare_runtime()
    t0 = time.time()
    requested_ckpt = getattr(args, "aligner_ckpt", None)
    aligner_ckpt = resolve_aligner_checkpoint(requested_ckpt) if requested_ckpt else None
    ffmpeg = require_tool(
        "ffmpeg",
        "FFMPEG_BIN",
        "请将完整版 ffmpeg.exe 放在项目 bin 目录，或设置 FFMPEG_BIN。",
    )
    ffprobe = require_tool(
        "ffprobe",
        "FFPROBE_BIN",
        "请将 ffprobe.exe 和 ffmpeg.exe 一起放在项目 bin 目录。",
    )
    if budget is None:
        budget = ApiBudget(2)

    offline_text = bool(args.offline_text)
    bilingual = args.mode in ("bilingual", "auto")
    bilingual_track = bool(getattr(args, "bilingual", False))
    tail_extend_enabled = bool(getattr(args, "tail_extend", True))

    song = (args.song or "").strip()
    source_url = (getattr(args, "source", "") or "").strip()
    video = None

    # 拖拽文件或直接把视频路径当第一个参数时，自动识别为 --video
    if not args.video and song:
        _maybe = Path(song).expanduser()
        if _maybe.is_file() and _maybe.suffix.lower() in MEDIA_SUFFIX:
            log("[提示] 第一个参数是本地视频文件，自动按 --video 处理")
            args.video = str(_maybe)
            song = ""

    video_title_hint = ""
    video_channel_hint = ""
    video_desc_hint = ""
    if args.video:
        video = Path(args.video).expanduser()
        if not video.exists():
            raise fail("找不到本地视频文件：%s" % video)
        song = song or video.stem
        side = video.with_name(video.name + ".source.json")
        if side.exists():
            try:
                side_data = json.loads(side.read_text(encoding="utf-8"))
                video_title_hint = str(side_data.get("title") or "").strip()
                video_channel_hint = str(side_data.get("channel") or "").strip()
                video_desc_hint = str(side_data.get("description") or "").strip()
            except (OSError, ValueError, TypeError):
                pass
        emit("video", "使用本地视频：%s（跳过搜索与下载）" % video.name)
    else:
        if not song:
            raise fail("请给一个歌名，或用 --video 指定本地视频文件。")
        emit("search", "搜索候选 MV：%s" % song)
        cands = filter_candidates(search_candidates(song, args.search_count, args.proxy, args.cookies_from_browser),
                                  args.min_duration, args.max_duration)
        if offline_text:
            chosen, idx = pick_offline_mv(song, cands)
            log("[离线] 跳过挑片模型，按规则选第 %d 条：%s" % (idx, chosen["title"]))
        else:
            chosen, idx = pick_official_mv(song, cands, budget, args.cache_dir)
            emit("pick", "模型选中第 %d 条：%s（%s）" % (idx, chosen["title"], chosen["channel"]))
        source_url = source_url or chosen["url"]
        video_title_hint = str(chosen.get("title") or "").strip()
        video_channel_hint = str(chosen.get("channel") or "").strip()
        video_desc_hint = str(chosen.get("description") or "").strip()
        video = download_mv(chosen, Path(args.outdir) / "source", args.proxy, args.cookies_from_browser,
                             getattr(args, "max_height", 1080))
        emit("download", "已下载：%s" % video.name)

    base = Path(args.outdir)
    if not base.is_absolute():
        base = (Path.cwd() / base).resolve()
    work, _ = prepare_dirs(base)

    duration = probe_duration(ffprobe, video)
    if not math.isfinite(duration) or duration <= 0:
        raise fail("无法读取视频时长，文件可能损坏：%s" % video)
    if args.max_duration and duration > args.max_duration:
        raise fail("视频实际时长 %.3f 秒，超过 %g 分钟上限，已中止" % (duration, args.max_duration / 60))
    video_w, video_h = probe_video_resolution(ffprobe, video)
    play_res_x, play_res_y = ass_canvas_for_video(video_w, video_h)
    log("[画布] 视频 %dx%d → ASS PlayRes %dx%d" % (video_w, video_h, play_res_x, play_res_y))
    log("视频时长 %s" % fmt_mmss(duration))

    wav = work / "audio.wav"
    emit("audio", "抽取 16k 单声道 WAV")
    extract_wav(ffmpeg, video, wav)

    device = "cpu" if args.asr_device == "cpu" else ("cuda" if _cuda_available() else "cpu")
    vocals = None
    separation_attempted = False
    if args.separate_vocals:
        separation_attempted = True
        emit("demucs", "Demucs 人声分离")
        try:
            vocals = separate_vocals(wav, work / "demucs", device, song=song)
        except (KtvError, OSError) as exc:
            log("人声分离失败，ASR 将使用原音频：%s" % exc, "警告")
    asr_audio = vocals or wav
    lyrics_path = getattr(args, "lyrics", None)
    use_lrc = not lyrics_path and args.lyrics_source in ("lrc", "auto")
    lyrics_cache = work / "lyrics_source.json"
    if lyrics_path:
        lrc_lines, lrc_meta = read_manual_lyrics(lyrics_path), {"source": str(lyrics_path)}
    else:
        lrc_lines, lrc_meta = cached_lyrics(lyrics_cache, song) if use_lrc else (None, None)
    if use_lrc and lyrics_cache.exists() and not lrc_lines:
        log("歌词缓存的歌名、歌词或评分版本校验未通过，重新获取歌词", "提示")
    lang_code = language_code(args.language or (lrc_meta or {}).get("language"))
    if lrc_lines and not lang_code:
        if re.search(r"[\u3041-\u30fa\uff66-\uff9f]", "".join(lrc_lines)):
            lang_code = "ja"
        elif re.search(r"[\u3400-\u9fff]", "".join(lrc_lines)):
            lang_code = "zh"
    if not lang_code:
        title_lang_hint = infer_title_language_hint(song, video_title_hint)
        if title_lang_hint:
            lang_code = title_lang_hint
            log("[语言先验] 从歌名/视频标题识别到日语假名，锁定 ASR 语言=%s（防英文翻译漂移）" % lang_code)
    model = result = None
    rough = []
    globals()["STRICT_VAD"] = bool(getattr(args, "strict_vad", False))
    if not lrc_lines or not lang_code:
        emit("asr", "加载 ASR 模型 %s（device=%s）" % (args.asr_model, device))
        model = load_asr(args.asr_model, device)
        emit("asr", "第一遍转写（VAD + 词级时间戳）…")
        result = transcribe_audio(model, asr_audio, lang_code)
        lang_code = lang_code or language_code(getattr(result, "language", None))
        log("检测语言：%s" % lang_code)
        rough = merge_segments_into_lines(result.segments)
        if not rough and not lrc_lines:
            raise fail("ASR 没有识别出任何有效歌词，无法生成字幕。换 --asr-model medium，或加 --separate-vocals。")
        log("合并成 %d 行歌词" % len(rough))
        (work / "lyrics_raw.txt").write_text(
            "\n".join("%d|%s" % (i, ln["text"]) for i, ln in enumerate(rough, 1)), encoding="utf-8"
        )
        if use_lrc and not lrc_lines:
            asr_text = "".join(r["text"] for r in rough)
            lrc_lines, lrc_meta = pick_lrc_text(
                song, duration, asr_text, lyrics_cache,
                min_score=0.0 if args.lyrics_source == "lrc" else 0.45,
                language=lang_code, asr_words=asr_anchor_words(result),
                video_title=video_title_hint or video.stem,
                video_channel=video_channel_hint,
            )

    warnings = []
    # 歌词 5 顺位漏斗：1) 显式 --lyrics → 2a) LRCLIB → 2b) 网易云公开歌词 → 3) 原视频 CC/简介 → 4) Qwen3-ASR → 5) Whisper
    lyrics_source_used = "manual" if lyrics_path else ("lrclib" if lrc_lines else "")
    asr_ref_text = "".join(r["text"] for r in rough)
    if not lyrics_source_used and use_lrc:
        ne_lines, ne_meta = pick_netease_lyrics(
            song, duration,
            language=lang_code, asr_text=asr_ref_text,
            video_title=video_title_hint or video.stem,
            video_channel=video_channel_hint,
            include_translation=bilingual_track,
        )
        if ne_lines:
            lrc_lines, lrc_meta = ne_lines, ne_meta
            lyrics_source_used = "netease"
            if not args.language and (ne_meta or {}).get("language"):
                lang_code = language_code(ne_meta["language"]) or lang_code

    if not lyrics_source_used and use_lrc:
        vid_lines, vid_meta, vid_kind = pick_video_lyrics(
            source_url, args.proxy, args.cookies_from_browser,
            language=lang_code, asr_text=asr_ref_text, video_desc=video_desc_hint,
            song=song, video_title=video_title_hint or video.stem,
            explicit_language=bool(args.language),
        )
        if vid_lines:
            lrc_lines, lrc_meta = vid_lines, vid_meta
            lyrics_source_used = vid_kind
            if not args.language and (vid_meta or {}).get("language"):
                lang_code = language_code(vid_meta["language"]) or lang_code

    if not lyrics_source_used:
        # 顺位 4：先释放 Whisper 显存，再调用 Qwen3-ASR-1.7B 对 Demucs 干声听写；不可用时优雅回退 Whisper
        model = None
        release_cuda_memory()
        qwen_lang_hint = args.language or _infer_qwen3_language_hint(rough, fallback_lang=lang_code)
        qwen_res = try_qwen3_vocals_asr(
            asr_audio,
            language=qwen_lang_hint,
            device=device,
            work_dir=work,
        )
        if qwen_res and qwen_res.get("lines"):
            rough = qwen_res["lines"]
            lyrics_source_used = "qwen3_asr"
            if not args.language and qwen_res.get("language"):
                lang_code = language_code(qwen_res["language"]) or lang_code
        else:
            lyrics_source_used = "asr"

    if use_lrc and lyrics_source_used in {"asr", "qwen3_asr"}:
        warnings.append(ASR_LYRICS_WARNING)
        log(ASR_LYRICS_WARNING, "警告")
    lyrics_fallback_reason = ""
    if lrc_lines:
        if not args.language and lang_code == "en":
            text = "".join(lrc_lines)
            if (not re.search(r"[\u3041-\u30fa\uff66-\uff9f]", text)
                    and len(re.findall(r"[\u3400-\u9fff]", text)) > sum(ch.isalpha() for ch in text) / 2):
                lang_code = "zh"
        if use_lrc and lyrics_source_used == "lrclib":
            lrc_meta = hydrate_lrc_starts(lyrics_cache, song, lrc_lines, lrc_meta)
        # 统一覆盖 lrclib / netease / video_cc / video_desc 的双语翻译行清洗（同时间戳双语去重 + 交替/整段翻译过滤）
        lrc_trans: list[str] | None = None
        if bilingual_track and isinstance(lrc_meta, dict) and isinstance(lrc_meta.get("lrc_trans"), list):
            if len(lrc_meta["lrc_trans"]) == len(lrc_lines):
                lrc_trans = [str(x or "").strip() for x in lrc_meta["lrc_trans"]]
        if lyrics_source_used in {"lrclib", "netease", "video_cc", "video_desc"}:
            if bilingual_track:
                if lrc_trans is None:
                    clean_lrc, clean_starts, extracted_trans, dropped_bi = extract_bilingual_translations(
                        lrc_lines,
                        starts=(lrc_meta or {}).get("lrc_starts"),
                        language=lang_code,
                    )
                    if dropped_bi > 0 and clean_lrc:
                        log("[双语副轨] 从 %s 提取 %d 行并行译文（主唱原词 %d 行，不送入对齐器）"
                            % (lyrics_source_used, sum(1 for t in extracted_trans if t.strip()), len(clean_lrc)), "提示")
                        lrc_lines = clean_lrc
                        lrc_trans = extracted_trans
                        if isinstance(lrc_meta, dict) and clean_starts is not None:
                            lrc_meta = dict(lrc_meta)
                            lrc_meta["lrc_starts"] = clean_starts
            else:
                clean_lrc, clean_starts, dropped_bi = filter_bilingual_translation_lines(
                    lrc_lines,
                    starts=(lrc_meta or {}).get("lrc_starts"),
                    language=lang_code,
                )
                if dropped_bi > 0 and clean_lrc:
                    log("[双语清洗] 从 %s 剔除 %d 行异语种翻译（保留 %d 行主唱原词）"
                        % (lyrics_source_used, dropped_bi, len(clean_lrc)), "提示")
                    lrc_lines = clean_lrc
                    if isinstance(lrc_meta, dict) and clean_starts is not None:
                        lrc_meta = dict(lrc_meta)
                        lrc_meta["lrc_starts"] = clean_starts
        log("[信息] 使用歌词文本：%s" % (lrc_meta or {}).get("source", "?"))
        fixed = [
            {"text": t, "trans": (lrc_trans[i] if (bilingual_track and lrc_trans and i < len(lrc_trans)) else "")}
            for i, t in enumerate(lrc_lines)
        ]
        starts = (lrc_meta or {}).get("lrc_starts")
        if isinstance(starts, list) and len(starts) == len(fixed):
            for line, stamp in zip(fixed, starts):
                if isinstance(stamp, (int, float)) and not isinstance(stamp, bool):
                    line["lrc_start"] = stamp
        if use_lrc and lyrics_source_used in {"lrclib", "netease"}:
            fixed = drop_lrc_title_credit(fixed, song)
        meta = default_meta(
            song, source_url, language=lang_code,
            video_title=video_title_hint, video_channel=video_channel_hint, lrc_meta=lrc_meta,
        )
        log("采用现成歌词文本 %d 行（跳过模型校正）" % len(fixed))
    elif offline_text:
        meta = default_meta(
            song, source_url, language=lang_code,
            video_title=video_title_hint, video_channel=video_channel_hint, lrc_meta=lrc_meta,
        )
        fixed = [{"text": ln["text"], "trans": ""} for ln in rough]
        log("[离线] 跳过歌词模型调用，直接使用 %s 原文" % ("Qwen3-ASR" if lyrics_source_used == "qwen3_asr" else "ASR"))
    else:
        if deepseek_key_available():
            emit("api", "第 %d 次模型调用：校正歌词 + 生成投稿元数据" % (budget.calls + 1))
        meta, fixed, lyrics_fallback_reason = request_lyrics_or_fallback(
            song, rough, bilingual, budget, args.cache_dir, source_url
        )
        empty = sum(1 for f in fixed if _sig_count(f["text"]) == 0)
        if empty:
            raise fail("模型返回的歌词里有 %d 行是空的（原文不是这样的），拒绝生成空字幕。请重试。" % empty)

    fallback_meta = default_meta(
        song, source_url, language=lang_code,
        video_title=video_title_hint, video_channel=video_channel_hint, lrc_meta=lrc_meta,
    )
    if not meta.get("title"):
        meta.update(fallback_meta)
    meta["title"] = normalize_title(meta.get("title"), song, language=lang_code)
    if not meta.get("tags"):
        meta["tags"] = fallback_meta["tags"]
    if not meta.get("desc"):
        meta["desc"] = fallback_meta["desc"]
    meta["source"] = source_url

    (work / "lyrics_fixed.txt").write_text(
        "\n".join(
            "%d|%s|%s" % (i, f["text"], f["trans"]) if f["trans"] else "%d|%s" % (i, f["text"])
            for i, f in enumerate(fixed, 1)
        ),
        encoding="utf-8",
    )

    fixed = drop_backing_lines(fixed, "歌词")
    if not fixed:
        raise fail("过滤伴唱后没有可对齐的歌词")
    if lyrics_source_used in {"asr", "qwen3_asr"}:
        gibberish_reason = detect_asr_gibberish([f["text"] for f in fixed], duration, lang_code)
        if gibberish_reason:
            log("[歌词熔断] %s" % gibberish_reason, "警告")
            abort_warning = f"【听写熔断】{gibberish_reason}"
            abort_meta = {
                "ok": False,
                "aborted": True,
                "abort_stage": "asr_gibberish_breaker",
                "abort_reason": gibberish_reason,
                "song": song,
                "source": source_url,
                "video": str(video),
                "language": lang_code,
                "lyrics_source": lyrics_source_used,
                "lines": len(fixed),
                "warnings": [*warnings, abort_warning],
                "api_calls": budget.calls,
                "prompt_tokens": budget.prompt_tokens,
                "completion_tokens": budget.completion_tokens,
                "prompt_cache_hit_tokens": budget.cache_hit_tokens,
                "bilibili": meta,
            }
            try:
                (work / "meta.json").write_text(
                    json.dumps(abort_meta, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except OSError:
                pass
            raise fail(
                "未命中歌词库且 AI 听写结果疑似乱码（%s），已中止渲染以避免生成错误字幕。"
                "请补充歌词文件（--lyrics）、更换音源或补充完整歌手和歌名重试（如 /ktv 歌手 - 歌名）" % gibberish_reason
            )

    entries = None
    alignment = "stable_ts"
    fallback_reasons = []
    interludes = []
    activity = None
    if lang_code in {"ja", "zh", "en"}:
        from ja_ctc import AlignerCheckpointError
        if not requested_ckpt:
            aligner_ckpt = resolve_aligner_checkpoint(language=lang_code)
        if not aligner_ckpt:
            log("MMS_FA 使用原版基线权重")

        emit("align", f"{lang_code} 强制对齐：本地 ASR 锚点 + 分段 MMS_FA CTC")
        try:
            from ja_ctc import TARGET_WINDOW_MAX, align_lyrics, missing_english_refrain_anchors

            if vocals is None and not separation_attempted:
                emit("demucs", "MMS_FA 对齐使用 Demucs 人声")
                vocals = separate_vocals(wav, work / "demucs", device, song=song)
            if vocals is None:
                raise fail("缺少可用的 Demucs 人声")
            has_vocal_transcript = (
                asr_audio == vocals
                and result is not None
                and (not lang_code or language_code(getattr(result, "language", None)) == lang_code)
            )
            asr_audio = vocals
            activity = VocalActivityProfile(*read_wav_mono(vocals))
            interludes = detect_interlude_silences(activity)
            anchors = []
            if duration > TARGET_WINDOW_MAX:
                try:
                    if not has_vocal_transcript:
                        emit("asr", "从 Demucs 人声提取分段锚点")
                        if model is None:
                            model = load_asr(args.asr_model, device)
                        result = transcribe_audio(model, vocals, lang_code)
                        rough = merge_segments_into_lines(result.segments)
                    anchors = asr_anchor_words(result)
                except Exception as exc:
                    log(f"本地 ASR 粗锚点不可用：{exc}", "警告")
            # Pure musical-note markers have no phonemes and make MMS_FA reject
            # the entire Japanese batch. They are not sung captions, so leave them
            # out of CTC rather than forcing every real lyric line to stable-ts.
            ctc_fixed = [line for line in fixed
                         if not re.fullmatch(r"[♪♫\s]+", (line.get("text") or "").strip())]
            skipped_markers = len(fixed) - len(ctc_fixed)
            if skipped_markers:
                log("[对齐] MMS_FA 跳过 %d 行纯音乐符号（无可对齐音素）" % skipped_markers)
            if lyrics_source_used in {"lrclib", "netease"}:
                split = split_merged_lrc(ctc_fixed, duration, lang_code, activity=activity, words=anchors)
                if len(split) != len(ctc_fixed):
                    log(f"[LRC 拆句] {len(ctc_fixed)} 行 → {len(split)} 句")
                    ctc_fixed = split
                    (work / "lyrics_fixed.txt").write_text(
                        "\n".join(f"{i}|{line['text']}" for i, line in enumerate(split, 1)), encoding="utf-8")
            texts = [line["text"] for line in ctc_fixed]
            missing = (missing_english_refrain_anchors(texts, anchors)
                       if lang_code == "en" and anchors and args.asr_model in {"tiny", "base", "small"} else 0)
            if missing:
                log("英文重复句缺少足够词锚，使用本地 medium 复核人声")
                model = None
                release_cuda_memory()
                try:
                    review_model = load_asr("medium", device)
                    reviewed = asr_anchor_words(transcribe_audio(review_model, vocals, lang_code))
                    if reviewed and missing_english_refrain_anchors(texts, reviewed) < missing:
                        anchors = reviewed
                except Exception as exc:
                    log(f"英文重复句复核失败，使用已有词锚：{exc}", "警告")
                finally:
                    review_model = None
                    release_cuda_memory()
            # Release Whisper weights before putting the acoustic model on GPU.
            model = None
            release_cuda_memory()
            seams = detect_interlude_silences(activity, min_len=0.10 if lang_code == "en" else 0.18)
            saved_trans = {}
            align_input = []
            for idx_line, line in enumerate(ctc_fixed):
                tr_val = (line.get("trans") or "").strip()
                if tr_val:
                    saved_trans[idx_line] = tr_val
                clean_line = {k: v for k, v in line.items() if k != "trans"}
                clean_line["_bilingual_idx"] = idx_line
                align_input.append(clean_line)
            entries = align_lyrics(align_input, vocals, interludes, read_wav=read_wav_mono,
                                   device=device, log=log, language=lang_code, asr_words=anchors,
                                   seam_silences=seams, collect_metrics=True, activity=activity,
                                   **({"echo_gate_db": args.echo_gate_db}
                                      if getattr(args, "echo_gate_db", None) is not None else {}),
                                   **({"checkpoint": aligner_ckpt} if aligner_ckpt else {}))
            if not entries:
                raise ValueError("MMS_FA 未返回可用歌词行")
            for entry in entries:
                b_idx = entry.pop("_bilingual_idx", None)
                entry["trans"] = saved_trans.get(b_idx, "")
                reason = entry.get("_alignment_fallback")
                if reason and reason not in fallback_reasons:
                    fallback_reasons.append(reason)
            alignment = "mms_fa"
            log("MMS_FA 对齐完成：%d 行" % len(entries))
        except AlignerCheckpointError as exc:
            raise fail(str(exc)) from exc
        except Exception as exc:
            fallback_reasons.append({"type": type(exc).__name__, "line": 1, "last_line": len(fixed),
                                     "start": 0.0, "end": duration, "message": str(exc)[:240]})
            log(f"MMS_FA 对齐失败，回退 stable-ts（{type(exc).__name__}）：{exc}", "警告")
    else:
        fallback_reasons.append({"type": "UnsupportedLanguage", "line": 1, "last_line": len(fixed),
                                 "start": 0.0, "end": duration, "message": lang_code or "unknown"})
        log(f"MMS_FA 词表转换暂不支持 {lang_code or '未识别语种'}，使用 stable-ts", "提示")
    if vocals and not interludes and alignment == "stable_ts":
        interludes = detect_interlude_silences(vocals)
    if interludes:
        log("[间奏] 人声静默区间：" + "、".join("%.2f–%.2f" % pair for pair in interludes))

    if alignment == "stable_ts":
        if model is None:
            model = load_asr(args.asr_model, device)
        emit("align", "强制对齐：model.align() 按歌词行取词级时间")
        entries = entries_from_align(model, asr_audio, fixed, lang_code or None)
        if not entries:
            alignment = "asr"
            fallback_reasons.append({"type": "StableTsEmpty", "line": 1, "last_line": len(fixed),
                                     "start": 0.0, "end": duration, "message": "stable-ts 未返回可用歌词行"})
            log("[警告] 强制对齐失败，回退 ASR 段匹配", "警告")
            if result is None:
                result = transcribe_audio(model, asr_audio, lang_code)
                rough = merge_segments_into_lines(result.segments)
            asr_words = [(w.word, w.start, w.end) for seg in result.segments
                         for w in (getattr(seg, "words", None) or [])]
            entries = entries_from_segments(fixed, rough, asr_words) if asr_words else None
            if not entries and asr_words:
                entries = timing_from_words(fixed, asr_words)
        if not entries:
            raise fail("歌词时间轴构建失败（本地对齐与 ASR 均无结果），请换 --asr-model 或加 --separate-vocals")
        model = None
        release_cuda_memory()

    offset = getattr(args, "offset", 0.0)
    tail_stats = None
    vocal_tail_stats = {
        "enabled": tail_extend_enabled,
        "extended_lines": 0,
        "avg_extend_sec": 0.0,
        "max_extend_sec": 0.0,
        "total_extend_sec": 0.0,
    }
    if alignment == "mms_fa":
        smoothed = smooth_low_confidence_sweeps(entries, activity, language=lang_code)
        if smoothed:
            log(f"[扫色] {smoothed} 句按发音单位平滑")
        smooth_short_char_spans(entries, minimum=0.05)
        if tail_extend_enabled and vocals:
            vocal_tail_stats = extend_sustained_vocal_tails(entries, vocals)
            if vocal_tail_stats["extended_lines"]:
                log(
                    "[拖音延展] 延展 %d 句（平均 +%.3fs，最大 +%.3fs）"
                    % (
                        vocal_tail_stats["extended_lines"],
                        vocal_tail_stats["avg_extend_sec"],
                        vocal_tail_stats["max_extend_sec"],
                    )
                )
        repair_sweep_edges(entries, acoustic_repair=False)
        entries = shift_ctc_timeline(entries, offset, duration)
        issues = audit_timeline(entries, duration, activity, lang_code, offset=offset)
    else:
        vocal_timing_audio = vocals or asr_audio
        entries = trim_to_vocal_activity(entries, vocal_timing_audio)
        entries = smooth_short_char_spans(entries)
        entries = trim_tail_silence(entries, vocal_timing_audio)
        entries = push_out_of_interludes(entries, asr_audio, interludes)
        entries = split_seized_windows(entries)
        if vocals:
            tail_stats = extend_tail_by_vocals(entries, vocals)
            log("[尾字] 顺延 %d 句，时长中位数 %.3fs → %.3fs" % (
                tail_stats["extended"], tail_stats["median_before"], tail_stats["median_after"],
            ))
        entries, issues = postprocess_entries(entries, offset)
        entries = repair_sweep_edges(entries)
        entries = enforce_no_overlap([e for e in entries if e["end"] > e["start"]])
        issues.extend(audit_timeline(entries, duration, activity, lang_code, offset=offset))
    if not entries:
        raise fail("应用 --offset 后没有可显示的歌词。")
    report_timeline_health(issues)

    if args.furigana != "off" and lang_code != "zh" and (args.furigana == "on" or lang_code == "ja"):
        got = 0
        for e in entries:
            if lang_code != "ja" and not re.search(r"[\u3041-\u30fa]", e["text"]):
                continue
            toks = ruby_tokens(e["text"])
            if toks:
                e["ruby_tokens"] = toks
                e["ruby"] = "".join(t[2] for t in toks)
                got += 1
        if got:
            log("[信息] 已生成日语注音 %d 行（本地 pykakasi，不消耗 API）" % got)
        elif args.furigana == "on":
            log("[提示] 未生成注音：pykakasi 缺失或文本无汉字", "提示")

    want = args.mode
    mode_effective, mode_reason = resolve_subtitle_mode(want, entries)
    if lyrics_fallback_reason and want in ("bilingual", "auto"):
        mode_reason = lyrics_fallback_reason
    log("[字幕模式] 最终生效：%s（%s）" % (mode_effective, mode_reason))

    font_scale = 1.0
    if any(e.get("ruby_tokens") for e in entries):
        font_scale = calibrate_font_scale(
            ffmpeg, args.font, args.font_size, work, play_res_x=play_res_x, play_res_y=play_res_y
        )
        if abs(font_scale - 1.0) > 0.02:
            log("[信息] 字体度量校准系数 %.3f（libass 渲染与 PIL 度量不一致，已校正注音位置）" % font_scale)

    ass_text = build_ass(
        entries,
        mode=mode_effective,
        font=args.font,
        font_size=args.font_size,
        lead=args.lead,
        title=meta.get("title") or song,
        font_scale=font_scale,
        play_res_x=play_res_x,
        play_res_y=play_res_y,
        duration=duration,
        bilingual_track=bilingual_track,
    )
    validate_ass_invariants(entries, ass_text)
    ass_file = work / "ktv.ass"
    ass_file.write_text(ass_text, encoding="utf-8-sig")
    (work / "entries_debug.json").write_text(
        json.dumps([
            {
                "text": e["text"],
                "start": round(e["start"], 3),
                "end": round(e["end"], 3),
                "appear_start": round(e["appear_start"], 3),
                "sing_start": round(e["sing_start"], 3),
                "sing_end": round(e["sing_end"], 3),
                "display_end": e["display_end"],
                "word_timed": bool(e.get("_word_timed")),
                "timing_fallback": bool(e.get("_timing_fallback")),
                "ctc_window": e.get("_ctc_window"),
                "ctc_repair_window": e.get("_ctc_repair_window"),
                **({"ctc_order_repair_window": e["_ctc_order_repair_window"]}
                   if e.get("_ctc_order_repair_window") else {}),
                "lrc_start": e.get("lrc_start"),
                "lrc_repair_window": e.get("_lrc_repair_window"),
                "lrc_before_repair": e.get("_lrc_before_repair"),
                "ctc_raw_chars": e.get("_ctc_raw_chars"),
                "ctc_confidence": e.get("_ctc_confidence"),
                "ctc_frame_confidence": e.get("_ctc_frame_confidence"),
                "sweep_smoothed": bool(e.get("_sweep_smoothed")),
                "timeline_reallocated": bool(e.get("_timeline_reallocated")),
                "lrc_reference": e.get("_lrc_reference"),
                "sweep_before_smoothing": e.get("_sweep_before_smoothing"),
                "ctc_tear_repair_window": e.get("_ctc_tear_repair_window"),
                "ctc_before_tear_repair": e.get("_ctc_before_tear_repair"),
                "ctc_onset_repair_window": e.get("_ctc_onset_repair_window"),
                "ctc_before_onset_repair": e.get("_ctc_before_onset_repair"),
                "ctc_tear_fallback": bool(e.get("_ctc_tear_fallback")),
                **({"boundary_refined": True} if e.get("_boundary_refined") else {}),
                **({"boundary_pauses_after": sorted(e["_boundary_pauses"])} if e.get("_boundary_pauses") else {}),
                "chars": [[round(span[0], 3), round(span[1], 3)] if span is not None else None
                          for span in e.get("chars") or []],
            }
            for e in entries if "appear_start" in e
        ], ensure_ascii=False, indent=1), encoding="utf-8",
    )
    log("字幕写入：%s（%d 行）" % (ass_file, ass_text.count("Dialogue:")))

    bilingual_lines_count = (
        sum(1 for e in entries if (e.get("trans") or "").strip())
        if (bilingual_track or mode_effective == "bilingual") else 0
    )
    result_fields = {
        "lyrics_source": lyrics_source_used,
        "warnings": warnings,
        "timeline_warnings": issues,
        "alignment_fallback_reason": fallback_reasons,
        "aligner_checkpoint": str(aligner_ckpt) if aligner_ckpt and alignment == "mms_fa" else None,
        "vocal_tail_extend": vocal_tail_stats,
        "bilingual_enabled": bilingual_track,
        "bilingual_lines_count": bilingual_lines_count,
    }
    (work / "meta.json").write_text(
        json.dumps(
            {
                "song": song,
                "source": source_url,
                "video": str(video),
                "video_resolution": [video_w, video_h],
                "ass_resolution": [play_res_x, play_res_y],
                "mode": mode_effective,
                "interludes": interludes,
                "alignment": alignment,
                **result_fields,
                "language": lang_code,
                "tail_stats": tail_stats,
                "font": args.font,
                "lines": len(entries),
                "api_calls": budget.calls,
                "prompt_tokens": budget.prompt_tokens,
                "completion_tokens": budget.completion_tokens,
                "prompt_cache_hit_tokens": budget.cache_hit_tokens,
                "bilibili": meta,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if args.ass_only:
        return {
            "ok": True, "song": song, "source": source_url, "video": str(video), "ass": str(ass_file),
            "alignment": alignment, "tail_stats": tail_stats, "lines": len(entries),
            "api_calls": budget.calls, "elapsed_sec": round(time.time() - t0, 1),
            **result_fields,
        }

    nvenc = detect_nvenc(ffmpeg) if args.video_encoder == "auto" else args.video_encoder == "nvenc"
    if args.video_encoder == "auto":
        log("编码器：%s" % ("h264_nvenc（GPU 硬编）" if nvenc else "libx264（CPU 软编，自动回退）"))

    out_mp4 = base / ("%s_KTV.mp4" % slugify(meta.get("title") or song))
    emit("render", "压制成品（ass 滤镜 + %s）" % ("nvenc" if nvenc else "libx264"))
    render_video(ffmpeg, video, ass_file, out_mp4, nvenc=nvenc, crf=args.crf)
    log("成品：%s（%.1f MB）" % (out_mp4, out_mp4.stat().st_size / 1048576))

    cover = base / ("%s_cover.jpg" % slugify(meta.get("title") or song))
    emit("cover", "抽取封面帧")
    if not extract_cover(ffmpeg, video, cover, duration):
        log("[警告] 封面抽取失败，上传时不带封面", "警告")
        cover = None

    upload_result = {"uploaded": False, "reason": "未加 --upload，默认不上传"}
    if args.upload or args.dry_run_upload:
        dry_run = bool(args.dry_run_upload or not args.upload)
        if dry_run:
            emit("upload", "上传演练（仅打印 biliup 命令，不真正上传）")
        else:
            emit("upload", "上传 B 站（转载/自制按是否有原 MV 链接自动判断，定时 %d 小时后发布）" % max(0, args.dtime))
        upload_result = upload_to_bilibili(
            out_mp4,
            cover,
            meta,
            source_url=source_url,
            tid=args.tid,
            dtime=args.dtime,
            cookie=args.biliup_cookie,
            dry_run=dry_run,
            copyright=getattr(args, "copyright", 0),
        )

    elapsed = time.time() - t0
    summary = {
        "ok": True,
        "song": song,
        "source": source_url,
        "video": str(video),
        "ass": str(ass_file),
        "output": str(out_mp4),
        "cover": str(cover) if cover else "",
        "mode": mode_effective,
        "lines": len(entries),
        "alignment": alignment,
        **result_fields,
        "tail_stats": tail_stats,
        "elapsed_sec": round(elapsed, 1),
        "api_calls": budget.calls,
        "prompt_tokens": budget.prompt_tokens,
        "completion_tokens": budget.completion_tokens,
        "prompt_cache_hit_tokens": budget.cache_hit_tokens,
        "bilibili_meta": meta,
        "upload": upload_result,
    }
    log(
        "[统计] 用时 %.1fs | API 调用 %d 次 | prompt_tokens=%d completion_tokens=%d cache_hit=%d"
        % (elapsed, budget.calls, budget.prompt_tokens, budget.completion_tokens, budget.cache_hit_tokens)
    )
    return summary


# ----------------------------------------------------------------------------
# 7) 自检（不联网、不耗 token，验证 ASS + ffmpeg 滤镜链路）
# ----------------------------------------------------------------------------


def self_test(outdir: Path) -> dict:
    ffmpeg = require_tool("ffmpeg", "FFMPEG_BIN", "需要 ffmpeg 才能跑自检。")
    outdir.mkdir(parents=True, exist_ok=True)
    test_video = outdir / "selftest_src.mp4"
    if not test_video.exists():
        log("[自检] 生成 8 秒 1080p 测试视频…")
        run_cmd(
            [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
             "-f", "lavfi", "-i", "testsrc2=s=1920x1080:d=8:r=30",
             "-f", "lavfi", "-i", "sine=frequency=440:duration=8",
             "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-shortest", str(test_video)],
            echo=False,
        )

    demo_lines = [
        ("窓のそばで 小さな文字がひかる", "窗边的小字亮起来"),
        ("A tiny caption follows the clock", "小字幕跟随时间"),
        ("这是独立的原创字幕测试", "这是独立的原创字幕测试"),
    ]
    entries = []
    cursor = 1.0
    for text, trans in demo_lines:
        end = cursor + max(1.4, len(text) * 0.09)
        entries.append({"text": text, "trans": trans, "start": cursor, "end": end,
                        "chars": uniform_char_times(text, cursor, end)})
        cursor = end + 0.4

    summaries = {}
    for mode in ("bilingual", "alternating"):
        ass_file = outdir / ("selftest_%s.ass" % mode)
        ass_text = build_ass(entries, mode=mode, font="Microsoft YaHei", font_size=68, lead=1.2, title="自检")
        ass_file.write_text(ass_text, encoding="utf-8-sig")
        out_mp4 = outdir / ("selftest_%s.mp4" % mode)
        nvenc = False  # self-test is intentionally CPU-only
        log("[自检] %s 模式压制（%s）…" % (mode, "nvenc" if nvenc else "libx264"))
        render_video(ffmpeg, test_video, ass_file, out_mp4, nvenc=nvenc, crf=20)
        summaries[mode] = {"ass": str(ass_file), "mp4": str(out_mp4), "size": out_mp4.stat().st_size}

    frame = outdir / "selftest_frame.png"
    run_cmd(
        [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-ss", "2.0",
         "-i", summaries["bilingual"]["mp4"], "-frames:v", "1", str(frame)],
        echo=False,
        check=False,
    )
    summaries["frame"] = str(frame) if frame.exists() else ""
    log("[自检] 全部通过：%s" % json.dumps(summaries, ensure_ascii=False))
    return summaries


# ---------------------------------------------------------------------------
# 8) CLI
# ----------------------------------------------------------------------------


def nonnegative_int(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("需要非负整数")
    return value


def echo_gate_db_arg(value):
    db = float(value)
    if not -float("inf") < db <= 0:
        raise argparse.ArgumentTypeError("expected a finite, nonpositive relative RMS threshold (dB)")
    return db


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ktv_pipeline.py",
        description="全本地 KTV 逐字扫色字幕流水线：搜 MV → ASR → 强制对齐 → ASS 扫色 → 压制 → 抽封面 → 上传 B 站。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("song", nargs="?", default="", help="歌名（留空则必须给 --video）")
    p.add_argument("--video", default="", help="本地视频文件：给了就跳过搜索与下载")
    p.add_argument("--timings", type=Path, help="Local supplied timing JSON; no ASR, retrieval, API, or upload")
    p.add_argument("--ass-only", action="store_true", help="生成并校验 ASS，跳过视频压制与上传")
    p.add_argument("--outdir", default=str(PROJECT_ROOT / "output"), help="输出目录")
    p.add_argument("--mode", choices=["roll", "next", "bilingual", "alternating", "auto"], default="alternating",
                   help="alternating=KTV_UP/KTV_DOWN 双行交替（默认）；roll=含倒计时的双轨交替；"
                        "next=上行当前句、下行预览；bilingual=上行原词、下行译文（无译文时回退）；"
                        "auto=有译文就双语，否则双行交替")
    p.add_argument("--furigana", choices=["auto", "off", "on"], default="auto",
                   help="日语汉字注音：auto=检测到日语就加（默认）；off=不加；on=强制加")
    p.add_argument("--font", default="SimHei",
                   help="ASS 字体名（默认 SimHei：libass/fontconfig 能直接命中，度量与 PIL 一致；写 Microsoft YaHei 会被替换成别的字体，注音位置要靠标定兜底）")
    p.add_argument("--font-size", type=int, default=68, help="原文字号（1080p 画布）")
    p.add_argument("--lead", type=float, default=1.2, help="每行提前显示秒数")
    p.add_argument("--crf", type=int, default=18, help="画质（libx264 的 CRF / nvenc 的 CQ，越小越好）")
    p.add_argument("--video-encoder", choices=["auto", "nvenc", "x264"], default="auto",
                   help="auto=有 NVENC 就用，否则回退 libx264")
    p.add_argument("--separate-vocals", action="store_true", help="先用 Demucs 分离人声再识别（MMS_FA 始终使用分离后的人声）")
    p.add_argument("--no-separate-vocals", dest="separate_vocals", action="store_false",
                   help="跳过 ASR 前的 Demucs 人声分离")
    p.add_argument("--asr-model", default="medium", help="Whisper 模型：tiny/base/small/medium/large-v3")
    p.add_argument("--aligner-ckpt", type=Path,
                   help="微调 .pt 权重（未指定时 ja 优先 song-mms-v5-ja.pt，其余依次尝试 v4、v3.5、v3、v2；baseline 使用原版）")
    p.add_argument("--echo-gate-db", type=echo_gate_db_arg, help="双头模型尾音 RMS 相对门限（默认 -12 dB）")
    p.add_argument("--tail-extend", dest="tail_extend", action="store_true", default=True,
                   help="开启长拖音句尾 F0/谐波安全延展（默认开启）")
    p.add_argument("--no-tail-extend", dest="tail_extend", action="store_false",
                   help="关闭长拖音句尾 F0/谐波安全延展")
    p.add_argument("--bilingual", action="store_true", default=False,
                   help="开启双语字幕副轨（默认关闭）：从网易云 tlyric / LRCLIB / 视频 CC 提取并行译文并在主词下方独立渲染 Trans 副轨")
    p.add_argument("--asr-device", choices=["auto", "cpu"], default="auto", help="auto=有 CUDA 用 GPU")
    p.add_argument("--language", default="", help="歌词语言（如 ja/zh/en），留空自动检测")
    p.add_argument("--max-height", type=nonnegative_int, default=1080,
                   help="yt-dlp 视频最大高度（默认 1080；要 4K 传 2160，0=不限制）")
    p.add_argument("--search-count", type=int, default=5, help="搜索候选条数（会先播给模型看）")
    p.add_argument("--min-duration", type=float, default=60.0, help="候选最短时长（秒）")
    p.add_argument("--max-duration", type=duration_limit, default=900.0, help="候选及实际时长上限（秒），0 不限")
    p.add_argument("--proxy", default="", help="yt-dlp 代理，如 http://127.0.0.1:7890")
    p.add_argument("--cookies-from-browser", default="", help="yt-dlp 读取浏览器 Cookie，如 chrome/edge/firefox")
    p.add_argument("--lyrics-source", choices=["auto", "lrc", "asr"], default="auto",
                   help="歌词文本来源：lrc=lrclib 纯文本；asr=语音识别；auto=优先 lrclib，失败退回 ASR。时间轴来自本地对齐")
    p.add_argument("--lyrics", type=Path, help="UTF-8 纯文本或 LRC 歌词文件，优先于自动检索；时间轴仍由本地对齐")
    p.add_argument("--strict-vad", action="store_true",
                   help="收紧人声过滤（vad_threshold=0.5 / only_voice_freq / suppress_silence / min_word_dur=0.08）；默认关闭以保持旧时间轴")
    p.add_argument("--offset", type=float, default=0.0,
                   help="全局时间偏移（秒），负数=字幕整体提前；默认 0 不做补偿，需要治慢半拍时再显式给负值")
    p.add_argument("--offline-text", action="store_true", help="完全不调用模型：歌词=ASR原文、元数据=本地生成")
    p.add_argument("--cache-dir", default=str(PROJECT_ROOT / ".ktv_cache"),
                   help="模型响应缓存目录（命中则不重复消耗 token）")
    p.add_argument("--upload", action="store_true", help="压制完成后调用 biliup 上传（默认不上传）")
    p.add_argument("--dry-run-upload", action="store_true", help="只打印上传命令，不真的上传")
    p.add_argument("--source", default="", help="转载来源链接（给了它，--copyright 默认按转载处理）")
    p.add_argument("--copyright", type=int, default=0, choices=[0, 1, 2],
                   help="0=自动（有来源→转载2，否则自制1）、1=自制、2=转载")
    p.add_argument("--tid", type=int, default=130, help="B 站分区 id（130=音乐）")
    p.add_argument("--dtime", type=nonnegative_int, default=3, help="定时发布（小时，0=立即）")
    p.add_argument("--biliup-cookie", default=default_biliup_cookie(),
                   help="biliup 的 cookie 文件（默认取 BILIUP_COOKIE 环境变量或项目根目录 cookies.json）")
    p.add_argument("--self-test", action="store_true", help="不联网自检：生成测试视频并压制两种模式")
    p.add_argument("--version", action="version", version="ktv_pipeline %s" % VERSION)
    return p




def render_supplied_timings(args):
    """Render explicitly provided local cue times, without loading or using an aligner."""
    from supplied_timing import load_supplied_timings, write_lrc
    if args.upload or args.dry_run_upload or args.cookies_from_browser or args.source:
        raise fail("--timings is local-only; upload and remote options are not allowed")
    try:
        data, entries = load_supplied_timings(args.timings)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise fail("Invalid local timing JSON; check the cue schema and interval bounds.") from exc
    folder = Path(args.outdir).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "supplied.ass"
    lrc = folder / "supplied.lrc"
    ass = build_ass(entries, mode=args.mode, font=args.font, font_size=args.font_size,
                    lead=args.lead, title=data.get("title", "KTV supplied cues"),
                    duration=data["duration_s"], bilingual_track=args.bilingual)
    validate_ass_invariants(entries, ass)
    target.write_text(ass, encoding="utf-8-sig")
    write_lrc(entries, lrc)
    summary = {"alignment": "supplied_timing", "timing_source": data.get("timing_source", "user-provided"),
               "duration_s": data["duration_s"], "entries": entries,
               "ass": target.name, "lrc": lrc.name,
               "input_sha256": hashlib.sha256(Path(args.timings).read_bytes()).hexdigest(),
               "no_asr_or_network": True}
    if args.video and not args.ass_only:
        video = Path(args.video).resolve()
        if not video.is_file():
            raise fail("--timings requires an existing local --video file")
        ffmpeg = require_tool("ffmpeg", "FFMPEG_BIN", "ffmpeg required")
        mp4 = folder / "supplied_KTV.mp4"
        render_video(ffmpeg, video, target, mp4, nvenc=False, crf=args.crf)
        summary["mp4"] = mp4.name
    (folder / "supplied_timeline.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary

def main(argv=None) -> int:
    _fix_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.timings:
            print(json.dumps(render_supplied_timings(args), ensure_ascii=False, indent=2))
            return 0
        if args.self_test:
            self_test(Path(args.outdir) / "self_test")
            return 0
        summary = pipeline(args)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except KtvError as exc:
        log(str(exc), "错误")
        return 2
    except KeyboardInterrupt:
        log("已中断（已生成的文件保留在原处）", "错误")
        return 130


if __name__ == "__main__":
    sys.exit(main())
