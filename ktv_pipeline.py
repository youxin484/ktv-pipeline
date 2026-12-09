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
    python ktv_pipeline.py --video "F:/music/某首歌.mp4"
    python ktv_pipeline.py "某首歌" --upload
    python ktv_pipeline.py --self-test
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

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


VERSION = "1.1.0"

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"

def _load_local_env() -> None:
    """环境变量没设时，从项目目录的 .env / key.txt 读 DEEPSEEK_API_KEY（环境变量优先）。"""
    if os.environ.get("DEEPSEEK_API_KEY", "").strip():
        return
    base = Path(__file__).resolve().parent
    for name in (".env", "key.txt"):
        f = base / name
        if not f.exists():
            continue
        try:
            text = f.read_text(encoding="utf-8-sig", errors="ignore")
        except OSError:
            continue
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower().startswith("deepseek_api_key") or "=" in line:
                val = line.partition("=")[2].strip().strip('"').strip("'")
            elif line.startswith("sk-"):
                val = line
            else:
                continue
            if val:
                os.environ["DEEPSEEK_API_KEY"] = val
                return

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
        )
    except FileNotFoundError as exc:
        raise fail("找不到可执行文件：%s（%s）。请先安装并加入 PATH。" % (cmd[0], exc))
    except OSError as exc:
        raise fail("启动命令失败：%s（%s）" % (" ".join(cmd), exc))

    lines = []
    tail = []
    assert proc.stdout is not None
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
    rc = proc.wait(timeout=timeout)

    class Result:
        pass

    res = Result()
    res.rc = rc
    res.stdout = "\n".join(lines)
    res.tail = "\n".join(tail[-30:])
    if rc != 0 and check:
        raise fail("命令执行失败（退出码 %s）：\n%s\n%s" % (rc, " ".join(cmd[:6]), res.tail))
    return res


def which_tool(name: str, env_key=None):
    if env_key:
        val = os.environ.get(env_key)
        if val and Path(val).exists():
            return str(Path(val))
    found = shutil.which(name)
    if found:
        return found
    if name == "ffmpeg":
        local = Path(__file__).with_name("ffmpeg.exe")
        if local.exists():
            return str(local)
    if name == "ffprobe":
        ffm = which_tool("ffmpeg")
        if ffm:
            cand = Path(ffm).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
            if cand.exists():
                return str(cand)
    return None


def require_tool(name: str, env_key, hint: str) -> str:
    path = which_tool(name, env_key)
    if not path:
        raise fail("未找到 %s。%s" % (name, hint))
    return path


def probe_duration(ffprobe: str, media: Path) -> float:
    res = run_cmd(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(media)],
        echo=False,
        check=False,
    )
    try:
        return float(res.stdout.strip().splitlines()[-1])
    except Exception:
        return 0.0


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


# ----------------------------------------------------------------------------
# 1) 搜索候选 + 让模型挑官方 MV
# ----------------------------------------------------------------------------


def ytdlp_base():
    if os.environ.get("YTDLP_BIN"):
        return [os.environ["YTDLP_BIN"]]
    exe = shutil.which("yt-dlp")
    if exe:
        return [exe]
    try:
        import yt_dlp  # noqa: F401

        return [sys.executable, "-m", "yt_dlp"]
    except Exception:
        raise fail(
            "未找到 yt-dlp。请执行：%s -m pip install -U yt-dlp\n"
            "或下载单文件版 yt-dlp.exe 放到 PATH / 设置环境变量 YTDLP_BIN。" % sys.executable
        )


def search_candidates(song: str, count: int, proxy, cookies):
    cmd = ytdlp_base() + [
        "--flat-playlist",
        "--dump-json",
        "--skip-download",
        "--no-warnings",
        "ytsearch%d:%s" % (count, song),
    ]
    if proxy:
        cmd += ["--proxy", proxy]
    if cookies:
        cmd += ["--cookies-from-browser", cookies]
    res = run_cmd(cmd, echo=False, check=False)
    entries = []
    for line in res.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        entries.append(obj)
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
            }
        )
    return cands


def filter_candidates(cands, min_dur: float, max_dur: float):
    kept = [c for c in cands if isinstance(c.get("duration"), (int, float)) and min_dur <= float(c["duration"]) <= max_dur]
    dropped = len(cands) - len(kept)
    if dropped:
        log("[过滤] 剔除了 %d 条时长不在 %.0f~%.0f 秒的候选（切片/合集/短版/超长直播）" % (dropped, min_dur, max_dur))
    if not kept:
        log("[警告] 全部候选都被时长过滤掉了，放宽条件后用原始候选继续（请人工核对是否官方 MV）", "警告")
        return list(cands)
    return kept


def pick_official_mv(song, cands, budget, cache_dir):
    rows = []
    for i, c in enumerate(cands, 1):
        rows.append(
            "%d|%s|%s|%s"
            % (i, fmt_mmss(c.get("duration") or 0), c["channel"][:30], c["title"][:80])
        )
    prompt = "歌曲：%s\n候选（编号|时长|频道|标题）：\n%s\n只回复最像官方原版MV的编号（一个整数）：" % (song, "\n".join(rows))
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
    height_filter = f"[height<={max_height}]" if max_height else ""
    cmd = ytdlp_base() + [
        "--no-playlist",
        "--no-warnings",
        "--no-progress",
        "-f",
        f"bv*{height_filter}+ba/b{height_filter}",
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
    if cookies:
        cmd += ["--cookies-from-browser", cookies]
    cmd.append(cand["url"])
    res = run_cmd(cmd, echo=True, check=False)
    for line in reversed(res.stdout.splitlines()) if res.rc == 0 else ():
        line = line.strip().strip('"')
        if not line:
            continue
        p = Path(line)
        if p.suffix.lower() in MEDIA_SUFFIX and p.exists():
            return p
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
                echo=False, check=False,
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
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass
            model = load_asr("small", "cpu")
            return model.transcribe(str(audio), **kwargs)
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


def entries_from_rough(fixed, rough, words):
    """以 ASR 段落时间为主轴：文本用模型修正版，切分与时间全部对齐 ASR 段。"""
    flat = "".join(re.sub(r"\s+", "", (f.get("text") or "")) for f in fixed)
    if not flat or not rough:
        return None
    weights = [max(1, len(re.sub(r"\s+", "", r["text"]))) for r in rough]
    pieces = split_text_to_weights(flat, weights)
    entries = []
    for i, r in enumerate(rough):
        text = (pieces[i] or "").strip()
        if not text:
            continue
        start, end = float(r["start"]), float(r["end"])
        if end < start + 0.3:
            end = start + 0.3
        # 该时间窗内的 ASR 词用来做逐字时间，没有就按字均分
        span_words = [w for w in words if w[1] >= start - 0.15 and w[2] <= end + 0.15]
        chars = []
        used = 0
        for w in span_words:
            cnt = len(re.sub(r"\s+", "", w[0] or ""))
            if used >= len(text):
                break
            take = min(cnt, len(text) - used)
            step = (float(w[2]) - float(w[1])) / max(1, take)
            for k in range(take):
                chars.append((float(w[1]) + step * k, float(w[1]) + step * (k + 1)))
            used += take
        if len(chars) < len(text):
            fill = uniform_char_times(text[used:], start, end)
            chars.extend(fill)
        entries.append({"text": text, "trans": "", "start": start, "end": end, "chars": chars[: len(text)]})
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
            e["chars"] = [
                (max(a, pair[0] + offset), max(a, pair[1] + offset)) if pair is not None else None
                for pair in e["chars"]
            ]
            continue
        if b < a + 0.05:
            b = a + 0.05
        out = []
        cur = a
        for item in e.get("chars") or []:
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
        if out:
            e["chars"] = out
            b = max(b, out[-1][1])
            if b > out[-1][1] + 0.3:
                b = out[-1][1]
            sig = [c for c in text if c not in PUNCT and not c.isspace()]
            if sig:
                avg = (out[-1][1] - out[0][0]) / len(sig)
                if avg < FAST_WARN:
                    issues.append("「%s」平均 %.2fs/字，偏快" % (text[:14], avg))
                elif avg > SLOW_WARN:
                    issues.append("「%s」平均 %.2fs/字，偏慢" % (text[:14], avg))
        e["start"], e["end"] = a, b
    return entries, issues


def enforce_no_overlap(entries):
    """铁律1：相邻演唱不得重叠。

    前一段尾部截到 next.start-0.02（截后仍 ≥0.05s 才截），否则把下一段整体往后推。
    """
    es = [e for e in entries if e.get("start") is not None and e.get("end") is not None]
    es.sort(key=lambda e: float(e["start"]))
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
            chars = cur.get("chars") or []
            if chars:
                fixed = []
                for span in chars:
                    if span is None:
                        fixed.append(None)
                        continue
                    s, t = span
                    s2, t2 = float(s), float(t)
                    if s2 >= new_b:
                        s2 = max(a, new_b - 0.02)
                    fixed.append((s2, min(t2, new_b)))
                cur["chars"] = fixed
        else:
            shift = b + 0.02 - c
            nxt["start"] = c + shift
            nxt["end"] = float(nxt["end"]) + shift
            nxt["chars"] = [None if span is None else (float(span[0]) + shift, float(span[1]) + shift)
                            for span in (nxt.get("chars") or [])]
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


def chars_from_words_by_time(text: str, start: float, end: float, words):
    """按时间窗把 ASR 词块映射到句内字符：词块间保留原始起止，词块内按拍数细分。"""
    if not words:
        return None
    inside = [w for w in words if float(w[1]) >= start - 0.25 and float(w[2]) <= end + 0.25]
    if len(inside) < 2:
        return None
    cover = sum(max(0.05, float(w[2]) - float(w[1])) for w in inside)
    if cover < (end - start) * 0.5:
        return None
    total_chars = sum(len(re.sub(r"\s+", "", w[0] or "")) for w in inside)
    if total_chars <= 0:
        return None
    chars = []
    used = 0
    for w in inside:
        cnt = len(re.sub(r"\s+", "", w[0] or ""))
        if cnt <= 0:
            continue
        take = max(1, int(round(len(text) * cnt / total_chars)))
        take = min(take, len(text) - used)
        if take <= 0:
            break
        block = text[used: used + take]
        wts = char_mora_weights(block)
        tot = sum(wts) or 1.0
        t = float(w[1])
        dur = max(0.08, float(w[2]) - float(w[1]))
        for wi in wts:
            d = dur * wi / tot
            chars.append((t, t + d))
            t += d
        used += take
    if used < len(text):
        t0 = chars[-1][1] if chars else start
        chars.extend(weighted_char_times(text[used:], t0, end))
    return chars[: len(text)]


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
        target = re.sub(r"\s+", "", (f.get("text") or ""))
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
        entries.append(
            {
                "text": f["text"],
                "trans": f.get("trans", ""),
                "start": start,
                "end": end,
                "chars": [(a, b) for a, b in ctimes],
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
    sig = [i for i, ch in enumerate(text) if ch not in PUNCT and not ch.isspace()]
    if not sig:
        return [(line_start, max(line_end, line_start + 0.05))] * len(text)
    if not slots:
        return uniform_char_times(text, line_start, line_end) or [(line_start, line_end)] * len(text)
    w = char_mora_weights(text) if japanese else [1] * len(text)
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
    _fill_punct(chars)
    for i in range(1, len(chars)):
        if chars[i] is None or chars[i - 1] is None:
            continue
        a, b = chars[i]
        if a < chars[i - 1][1]:
            chars[i] = (chars[i - 1][1], max(b, chars[i - 1][1] + 0.02))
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
        new_chars = []
        for item in chars:
            if item is None:
                new_chars.append(None)
                continue
            s0, t0 = float(item[0]), float(item[1])
            if e.get("_ctc_timed"):
                new_chars.append((min(s0, new_end), min(t0, new_end)))
                continue
            if s0 >= new_end:
                new_chars.append((max(a, new_end - 0.02), new_end))
            else:
                new_chars.append((s0, min(t0, new_end)))
        if new_chars:
            e["chars"] = new_chars
        e["end"] = new_end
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
        chars = entry.get("chars") or []
        idx = next((j for j in range(len(chars) - 1, -1, -1)
                    if chars[j] is not None and not ass_unvoiced(entry["text"][j])), None)
        if idx is None:
            continue
        start, old_end = chars[idx]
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
        sig = max(1, len([c for c in lines[i]["text"] if c not in PUNCT and not c.isspace()]))
        nxt_st, nxt_en = spans[i + 1]
        if (en - st) / sig >= 0.09 or nxt_st > en + 0.1:
            continue
        sig2 = max(1, len([c for c in lines[i + 1]["text"] if c not in PUNCT and not c.isspace()]))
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
        sig_n = len([c for c in ln["text"] if c not in PUNCT and not c.isspace()])
        if slots and len(slots) < 0.5 * max(1, sig_n):
            slots = []  # 词太少（对齐只给了 1~2 个词）→ 按拍数加权，别把整行挤到最后一个字上
        chars = _chars_from_slots(ln["text"], slots, start, end, japanese=japanese)
        # 守卫：ASS 的 \kf 取「下一个字起点 − 这个字起点」，所以真正的冻结点是**起始间隔**。
        # 任何相邻起点间隔或单字时长超过上限（对齐把整段静音塞进了一个字）→ 整行按拍数重排。
        if chars:
            starts = [float(a) for a, _ in chars]
            max_gap = max((starts[i + 1] - starts[i] for i in range(len(starts) - 1)), default=0.0)
            max_dur = max(float(b) - float(a) for a, b in chars)
            if max(max_gap, max_dur) > MAX_WORD_DUR:
                log("[提示] 「%s」有字冻结 %.1fs，已按拍数重排本行" % (ln["text"][:12], max(max_gap, max_dur)), "提示")
                chars = (weighted_char_times if japanese else uniform_char_times)(ln["text"], start, end)
        entries.append(
            {
                "text": ln["text"],
                "trans": ln["trans"],
                "start": start,
                "end": end,
                "chars": chars,
                "_word_timed": True,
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
PUNCT = "、。，．！？!?…・「」『』（）()【】 　~〜ー-"


def kana_mora(hira: str) -> int:
    """数日语拍数：普通假名 1 拍；っ/ー 各 1 拍；小假名（拗音）不单独计拍。"""
    n = 0
    for ch in hira or "":
        if ch in PUNCT:
            continue
        if ch in SMALL_KANA:
            continue
        n += 1
    return max(1, n) if hira.strip() else 0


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
        return [(it.get("orig") or "", it.get("hira") or it.get("orig") or "") for it in _kakasi.convert(text)]
    except Exception:
        return []


def char_mora_weights(text: str):
    """每个字符的拍数权重（汉字按整词读音拍数摊到字数，假名 1 拍）。"""
    weights = [1] * len(text)
    pos = 0
    for orig, hira in ja_tokens(text):
        if not orig:
            continue
        total = kana_mora(hira)
        if pos + len(orig) > len(text):
            break
        kana_cnt = sum(1 for ch in orig if "\u3040" <= ch <= "\u30ff")
        kanji_cnt = len(orig) - kana_cnt
        if kanji_cnt:
            per = max(1.0, (total - kana_cnt) / kanji_cnt)
            k = 0
            for i, ch in enumerate(orig):
                is_kana = "\u3040" <= ch <= "\u30ff"
                weights[pos + i] = 1.0 if is_kana else per
        pos += len(orig)
    return weights


def weighted_char_times(text: str, start: float, end: float):
    """按拍数权重把 [start,end] 分给每个字符（日语用，替代平均分配）。"""
    if not text:
        return []
    w = char_mora_weights(text)
    total = sum(w) or 1.0
    out = []
    t = start
    span = max(0.2, end - start)
    for wi in w:
        d = span * wi / total
        out.append((t, min(end, t + d)))
        t += d
    return out


def uniform_char_times(text: str, start: float, end: float):
    """整行均匀分配每个字符的 [起, 止]。"""
    chars = list(text)
    sig = [i for i, ch in enumerate(chars) if ch.isalnum()]
    if not sig:
        return None
    span = max(0.05, end - start)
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
            times[i] = nxt if nxt else (0.0, 0.0)
        else:
            nxt = times[i]
    for i in range(len(times)):
        if times[i] is None:
            times[i] = (0.0, 0.0)


def char_times_for_line(text: str, words, line_start: float, line_end: float):
    """优先用逐词时间在词内均分字符；词数对不上就整行均分。"""
    chars = list(text)
    sig_pos = [i for i, ch in enumerate(chars) if ch.isalnum()]
    if not sig_pos:
        return None

    if words and sum(_sig_count(w[0]) for w in words) == len(sig_pos):
        times = [None] * len(chars)
        p = 0
        for word_text, w_start, w_end in words:
            k = _sig_count(word_text)
            if k <= 0:
                continue
            dur = max(0.0, w_end - w_start)
            for j in range(k):
                if p >= len(sig_pos):
                    break
                times[sig_pos[p]] = (w_start + dur * j / k, w_start + dur * (j + 1) / k)
                p += 1
        if p == len(sig_pos):
            _fill_punct(times)
            return times
    return uniform_char_times(text, line_start, line_end)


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


def _lrc_candidates(song: str, timeout: int = 20):
    """拉取 lrclib 候选（只取纯文本与元信息，时间戳后续一律不用）。"""
    try:
        import urllib.parse
        import urllib.request

        q = urllib.parse.quote(song)
        req = urllib.request.Request(
            "https://lrclib.net/api/search?q=%s" % q, headers={"User-Agent": "ktv-pipeline/1.1"}
        )
        data = json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", "replace"))
    except Exception:
        return []
    out = []
    for item in data or []:
        lrc = item.get("plainLyrics") or item.get("syncedLyrics") or ""
        rows = []
        for line in lrc.splitlines():
            text = re.sub(r"^(?:\[\d+:\d+(?:\.\d+)?\]\s*)+", "", line).strip()
            if text:
                rows.append((0.0, text))
        if len(rows) >= 8:
            out.append({"id": item.get("id"), "duration": item.get("duration"), "trackName": item.get("trackName"),
                        "artistName": item.get("artistName"), "rows": rows})
    return out


def _norm_song(text) -> str:
    """歌名归一：去掉空格标点并转小写，用于判断缓存是否属于同一首歌。"""
    normalized = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return "".join(ch for ch in normalized if unicodedata.category(ch)[0] in "LMN")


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


def pick_lrc_text(song, duration, asr_text, cache_path, min_score=0.45, *, language="", asr_words=()):
    """Rank lyrics by ordered text, local vocal coverage and singable line lengths."""
    cached, data = cached_lyrics(cache_path, song)
    if cached:
        return cached, data
    items = _lrc_candidates(song)
    if not items:
        return None, None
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
    best = None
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
        catalog_duration = float(it.get("duration") or 0)
        duration_bonus = 0.025 / (1 + abs(catalog_duration - duration) / 12) if catalog_duration and duration else 0
        score = (0.45 * overlap + 0.25 * coverage + 0.30 * time_coverage
                 - 0.45 * long_lines - 0.65 * unsupported + duration_bonus)
        stats = {
            "overlap": round(overlap, 3), "effective_chars": len(flat), "matched_chars": len(matches),
            "text_coverage": round(coverage, 3), "vocal_coverage": round(time_coverage, 3),
            "matched_vocal_seconds": round(covered_seconds, 2), "long_line_penalty": round(long_lines, 3),
        }
        if best is None or score > best[0]:
            best = (score, it, lines, stats)
    if best is None:
        return None, None
    score, it, lines, stats = best
    if score < min_score or (min_score and stats["overlap"] < min_score * 0.8):
        log("LRCLIB 最佳候选综合 %.2f、文本重合 %.2f，证据不足，退回 ASR 歌词"
            % (score, stats["overlap"]))
        return None, None
    data = {"song": song, "language": language, "source": "%s/%s" % (it.get("id"), (it.get("trackName") or "")[:40]),
            "score": round(score, 3), "lines": lines, "selection_version": LYRIC_SELECTION_VERSION,
            "selection": stats}
    try:
        write_song_cache(cache_path, song, data)
    except (OSError, ValueError) as exc:
        log("歌词缓存写入失败：%s" % exc, "警告")
    log("选定歌词 %s，%d 行，有效字词 %d，文本覆盖 %.1f%%，人声覆盖 %.1f%%，综合 %.3f"
        % (data["source"], len(lines), stats["effective_chars"], 100 * stats["text_coverage"],
           100 * stats["vocal_coverage"], score))
    return lines, data


def entries_from_lrc(rows, offset: float = 0.0, char_pad: float = 0.0, duration: float = 0.0):
    """把 LRC 行转成 entries：文本用歌词原文，时间用 LRC 时间轴，逐字均分。"""
    out = []
    rows = sorted(rows)
    if duration and duration > 5:
        rows = [r for r in rows if r[0] < duration - 0.5]
    # 同一秒里重复的行（LRC 常见：原文+译文成对）只保留第一条，避免两句挤在同一时刻
    dedup = []
    for t, text in rows:
        if dedup and abs(t - dedup[-1][0]) < 0.05:
            continue
        dedup.append((t, text))
    rows = dedup
    for i, (t, text) in enumerate(rows):
        start = max(0.0, t + offset)
        nxt = rows[i + 1][0] + offset if i + 1 < len(rows) else start + max(2.0, len(text) * 0.35)
        # 一行最长按每字 0.55s 估，避免 LRC 行跨到下一段造成"一小时一句"
        end = max(start + 0.6, min(nxt, start + max(1.2, len(text) * 0.55)))
        out.append(
            {
                "text": text,
                "trans": "",
                "start": start,
                "end": end,
                "chars": uniform_char_times(text, start, end),
            }
        )
    return out


def normalize_title(title: str, song: str = "") -> str:
    """标题里必须出现「KTV字幕」关键词（B 站搜索/分区识别都吃这个），缺失就补在末尾。"""
    title = (title or song or "").strip()
    if not title:
        return "KTV字幕"
    flat = title.replace(" ", "")
    if "KTV字幕" in flat.upper():
        return title
    return "%s｜KTV字幕（逐字扫色·汉字注音）" % title


def default_meta(song: str, source_url):
    base = song.strip() or "KTV"
    return {
        "title": ("%s｜KTV逐字扫色字幕" % base)[:80],
        "tags": ["KTV", "逐字歌词", "MV", "音乐"],
        "desc": ("%s 的 KTV 逐字扫色字幕版，字幕由本地 ASR + 强制对齐自动生成。" % base)[:200],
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


# ----------------------------------------------------------------------------
# 4) ASS 生成（逐字 \kf 扫色 + 双轨防重叠 + 1.2s 预显）
# ----------------------------------------------------------------------------


def ass_unvoiced(ch):
    return ch not in "▍❘" and unicodedata.category(ch)[0] in "CPSZ"


def ass_static_text(text):
    return r"{\1c&HFFFFFF&\2c&HFFFFFF&}" + "".join(
        (r"{\k0}" if ass_unvoiced(ch) else "") + ass_escape(ch) for ch in text
    )


def karaoke_text(text: str, times, sing_start: float, sing_end: float, *, ctc: bool = False) -> str:
    if not text:
        return ""
    if not times:
        times = weighted_char_times(text, sing_start, sing_end)
    if ctc:
        # Assign CTC blank frames between glyphs to the preceding sweep. The
        # following glyph still starts on its own first aligned token.
        stop = round(sing_end * 100)
        out = []
        for i in range(len(text) - 1, -1, -1):
            ch = text[i]
            span = times[i] if i < len(times) else None
            if span is None or ass_unvoiced(ch):
                # 非发音字符（括号/引号）：\k0 让它瞬间点亮，
                # 绝不能裸放——否则会被前面的 {\k<wait>} 拖着在预显期间提前变黄
                out.append("{\\k0}%s" % ass_escape(ch))
                continue
            begin = min(stop, round(max(sing_start, span[0]) * 100))
            out.append("{\\kf%d}%s" % (stop - begin, ass_escape(ch)))
            stop = begin
        wait = stop - round(sing_start * 100)
        if wait > 0:
            out.append("{\\k%d}" % wait)
        return "".join(reversed(out))

    start_cs = round(sing_start * 100)
    total_cs = max(0, round(sing_end * 100) - start_cs)
    bounds = []
    voiced = [i for i, ch in enumerate(text) if not ass_unvoiced(ch)]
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
    values = sorted((float(e.get("sing_start", e["start"])),
                     float(e.get("sing_end", e["end"])), e["text"]) for e in entries)
    for start, end, text in values:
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

    count = 0
    tracks = {"KTV_UP": [], "KTV_DOWN": []}
    for line in ass_text.splitlines():
        if not line.startswith("Dialogue: "):
            continue
        fields = line.split(",", 9)
        if len(fields) != 10:
            raise fail("ASS 体检失败：Dialogue 字段不完整")
        start, end, style, body = fields[1], fields[2], fields[3], fields[9]
        if not style.startswith("KTV_"):
            continue
        count += 1
        if not body.startswith("{\\"):
            raise fail(f"ASS 体检失败：{style} {start} 行首缺少覆盖标签")
        spans = re.findall(r"(\{[^{}]*\})([^{}]*)", body)
        if "".join(tags + glyphs for tags, glyphs in spans) != body:
            raise fail(f"ASS 体检失败：{style} {start} 覆盖标签格式错误")
        white_preview = False
        sung = False
        silent_cs = 0
        for tags, glyphs in spans:
            white_preview |= r"\1c&HFFFFFF&\2c&HFFFFFF&" in tags
            if sung:
                silent_cs += sum(int(cs) for cs in re.findall(r"\\k(\d+)(?:\\|})", tags))
                if silent_cs > 150:
                    raise fail(f"ASS 体检失败：{style} {start} 句内静默 \\k 超过 1.5 秒")
            if any(ch not in "▍❘" and not ass_unvoiced(ch) for ch in glyphs):
                sung = sung or bool(re.search(r"\\kf[1-9]\d*(?:\\|})", tags))
                silent_cs = 0
            if glyphs and not white_preview and not re.search(r"\\kf?\d+(?:\\|})", tags):
                raise fail(f"ASS 体检失败：{style} {start} 字形缺少扫色标签：{glyphs}")
            if any(ass_unvoiced(ch) for ch in glyphs) and not re.search(r"\\k0(?:\\|})", tags):
                raise fail(f"ASS 体检失败：{style} {start} 标点缺少 \\k0：{glyphs}")
        if style in tracks:
            tracks[style].append((centiseconds(start), centiseconds(end)))
    for style, spans in tracks.items():
        spans.sort()
        if any(top[1] > bottom[0] for top, bottom in zip(spans, spans[1:])):
            raise fail(f"ASS 体检失败：{style} 同轨显示区间重叠")
    if not values or not count:
        raise fail("ASS 体检失败：没有可用的演唱区间或 KTV 事件")
    log(f"[ASS 体检] 100% 通过 · {len(values)} 个演唱区间 · "
        f"{len(tracks['KTV_UP']) + len(tracks['KTV_DOWN'])} 个双轨事件 · {count} 个 KTV 事件")


_kakasi = None


def furigana_reading(text: str) -> str:
    """把一行日文转成平假名读音（本地 pykakasi，不花 API）。不可用时返回空串。"""
    global _kakasi
    if _kakasi is None:
        try:
            import pykakasi

            _kakasi = pykakasi.kakasi()
        except Exception:
            _kakasi = False
    if not _kakasi:
        return ""
    try:
        return "".join(item.get("hira") or item.get("orig") or "" for item in _kakasi.convert(text)).strip()
    except Exception:
        return ""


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


_FONT_FILES = {
    "microsoft yahei": r"C:\Windows\Fonts\msyh.ttc",
    "微软雅黑": r"C:\Windows\Fonts\msyh.ttc",
    "microsoft yahei ui": r"C:\Windows\Fonts\msyh.ttc",
    "simhei": r"C:\Windows\Fonts\simhei.ttf",
    "黑体": r"C:\Windows\Fonts\simhei.ttf",
    "simsun": r"C:\Windows\Fonts\simsun.ttc",
    "宋体": r"C:\Windows\Fonts\simsun.ttc",
    "arial": r"C:\Windows\Fonts\arial.ttf",
}
_pil_font_cache = {}
PLAY_RES_X, PLAY_RES_Y = 1920, 1080


def _pil_font(font: str, size: int):
    key = (font.lower(), size)
    if key in _pil_font_cache:
        return _pil_font_cache[key]
    path = _FONT_FILES.get(font.lower())
    f = None
    if path:
        try:
            from PIL import ImageFont

            f = ImageFont.truetype(path, size)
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


def calibrate_font_scale(ffmpeg: str, font: str, font_size: int, cache_dir: Path) -> float:
    """用 ffmpeg 真渲一行全角字，量出 libass 实际宽度 / PIL 度量宽度 的比例。

    字体被 fontconfig 替换时两者会差 15% 以上，注音就会偏；这里一次性标定并缓存。
    """
    probe = "国国国国国国国国国国"
    key = "font_scale_%s_%d.txt" % (re.sub(r"[^0-9A-Za-z]", "", font) or "font", font_size)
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
        f"[Script Info]\nScriptType: v4.00+\nPlayResX: {PLAY_RES_X}\nPlayResY: {PLAY_RES_Y}\n\n"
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
                       "-i", f"color=c=black:s={PLAY_RES_X}x{PLAY_RES_Y}:d=1", "-vf", "subtitles=%s" % tmp_ass.name,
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


PREVIEW_LEAD = 10.0  # 下一段开唱前多少秒出现预读歌词
COUNTDOWN_MIN_GAP = 10.0  # 旧规则（竖线仅段首）
COUNTDOWN_GAP = 4.0       # 相邻句间隔≥它 或 首句起唱≥3.5s → 出 3-2-1 竖线
COUNTDOWN_BEAT = 1.0      # 每根竖线 1 秒
COUNTDOWN_BARS = "▍▍▍ "  # 三根竖线 + 空格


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
        sig = max(1, len([c for c in (cur.get("text") or "") if c not in PUNCT and not c.isspace()]))
        if (b - a) / sig >= 0.09 or float(nxt["start"]) > b + 0.15:
            continue
        sig2 = max(1, len([c for c in (nxt.get("text") or "") if c not in PUNCT and not c.isspace()]))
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


def detect_interlude_silences(wav_path, min_len=INTERLUDE_MIN, ratio=INTERLUDE_RATIO, hop=0.02):
    """用纯人声 RMS 包络找 ≥min_len 的纯伴奏间奏段（20ms 一帧）。

    阈值 = 全曲「人声活跃帧」中位数 × ratio；返回 [(start, end), ...]。
    """
    try:
        import numpy as np

        data, sr = read_wav_mono(wav_path)
    except Exception as exc:
        log("[提示] 间奏检测跳过（读音频失败：%s）" % exc, "提示")
        return []
    hop_n = max(1, int(sr * hop))
    nfr = len(data) // hop_n
    if nfr <= 0:
        return []
    frames = data[: nfr * hop_n].reshape(nfr, hop_n)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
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
        if not chars:
            continue
        s0 = float(chars[0][0])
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
        e["chars"] = [(float(a) + delta, float(b) + delta) for a, b in chars]
        e["start"] = float(e["start"]) + delta
        e["end"] = float(e["end"]) + delta
        pushed += 1
    if pushed:
        log("[信息] %d 行的首字落在纯伴奏间奏里，起点已推到真实开口处" % pushed)
    return entries


def build_ass(entries, *, mode: str, font: str, font_size: int, lead: float, title: str, font_scale: float = 1.0) -> str:
    """entries: [{text, trans, start, end, chars:[(s,e)...]}]"""
    lines = []
    lines.append("[Script Info]")
    lines.append("; 由 ktv_pipeline.py 自动生成（时间戳全部来自本地 forcible alignment）")
    lines.append("Title: %s" % (title or "KTV"))
    lines.append("ScriptType: v4.00+")
    lines.append("WrapStyle: 2")
    lines.append("ScaledBorderAndShadow: yes")
    lines.append("YCbCr Matrix: TV.709")
    lines.append(f"PlayResX: {PLAY_RES_X}")
    lines.append(f"PlayResY: {PLAY_RES_Y}")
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
    ruby_px = max(20, int(font_size * 0.42)) if mode == "roll" else max(22, int(font_size * 0.44))
    ruby_outline = ruby_shadow = 2
    next_font_size = max(30, int(font_size * 0.92))
    if mode == "bilingual":
        lines.append(
            "Style: KTV_MAIN,%s,%d,%s,%s,%s,%s,-1,0,0,0,100,100,1,0,1,%d,%d,2,60,60,150,1"
            % (font, font_size, ASS_HIGHLIGHT, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, outline, shadow)
        )
        lines.append(
            "Style: KTV_TRANS,%s,%d,%s,%s,%s,%s,0,0,0,0,100,100,1,0,1,%d,%d,2,60,60,52,1"
            % (font, max(28, int(font_size * 0.62)), ASS_BASE, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, 2, 2)
        )
    elif mode == "roll":
        for _name, _mv in roll_margins.items():
            lines.append(
                "Style: %s,%s,%d,%s,%s,%s,%s,-1,0,0,0,100,100,1,0,1,%d,%d,2,60,60,%d,1"
                % (_name, font, font_size, ASS_HIGHLIGHT, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, outline, shadow, _mv)
            )
        for _name, _mv in roll_margins.items():
            lines.append(
                "Style: %s_PRE,%s,%d,%s,%s,%s,%s,0,0,0,0,100,100,1,0,1,3,2,2,60,60,%d,1"
                % (_name, font, font_size, ASS_BASE, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, _mv)
            )
        lines.append(
            "Style: KTV_COUNT,%s,%d,%s,%s,%s,%s,-1,0,0,0,100,100,1,0,1,6,4,5,60,60,0,1"
            % (font, int(font_size * 1.5), ASS_HIGHLIGHT, ASS_BASE, ASS_OUTLINE, ASS_SHADOW)
        )
    elif mode == "next":
        lines.append(
            "Style: KTV_MAIN,%s,%d,%s,%s,%s,%s,-1,0,0,0,100,100,1,0,1,%d,%d,2,60,60,300,1"
            % (font, font_size, ASS_HIGHLIGHT, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, outline, shadow)
        )
        lines.append(
            "Style: KTV_MAIN_PRE,%s,%d,%s,%s,%s,%s,0,0,0,0,100,100,1,0,1,%d,%d,2,60,60,300,1"
            % (font, font_size, ASS_BASE, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, outline, shadow)
        )
        lines.append(
            "Style: KTV_NEXT,%s,%d,%s,%s,%s,%s,0,0,0,0,100,100,1,0,1,%d,%d,2,60,60,140,1"
            % (font, next_font_size, ASS_BASE, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, 3, 2)
        )
        lines.append(
            "Style: KTV_COUNT,%s,%d,%s,%s,%s,%s,-1,0,0,0,100,100,1,0,1,6,4,5,60,60,0,1"
            % (font, int(font_size * 1.5), ASS_HIGHLIGHT, ASS_BASE, ASS_OUTLINE, ASS_SHADOW)
        )
    else:
        up_size = font_size
        lines.append(
            "Style: KTV_UP,%s,%d,%s,%s,%s,%s,-1,0,0,0,100,100,1,0,1,%d,%d,7,120,80,740,1"
            % (font, up_size, ASS_HIGHLIGHT, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, outline, shadow)
        )
        lines.append(
            "Style: KTV_DOWN,%s,%d,%s,%s,%s,%s,-1,0,0,0,100,100,1,0,1,%d,%d,9,80,120,930,1"
            % (font, up_size, ASS_HIGHLIGHT, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, outline, shadow)
        )
    if mode in ("bilingual", "roll", "next"):
        lines.append(
            "Style: KTV_RUBY,%s,%d,%s,%s,%s,%s,0,0,0,0,100,100,1,0,1,%d,%d,2,60,60,0,1"
            % (font, ruby_px, ASS_BASE, ASS_BASE, ASS_OUTLINE, ASS_SHADOW, ruby_outline, ruby_shadow)
        )
    lines.append("")
    lines.append("[Events]")
    lines.append("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text")

    track_end = {"KTV_UP": 0.0, "KTV_DOWN": 0.0}
    main_mv = 300 if mode == "next" else 150
    gap_px = 10

    def _emit_ruby(
        e, text: str, start: float, end: float, *, margin_v: int = main_mv,
        main_px: int = font_size, main_outline: int = outline, char_offset: int = 0, x_shift: float = 0.0,
    ) -> None:
        toks = e.get("ruby_tokens") or []
        if not toks:
            return
        big = _pil_font(font, main_px)
        small = _pil_font(font, ruby_px)
        if not big or not small:
            return
        char_w = [_text_width(big, ch) for ch in text]
        total_w = (sum(char_w) + max(0, len(text) - 1)) * font_scale
        x0 = (PLAY_RES_X - total_w) / 2.0 + x_shift
        # Measure ink from the bottom anchor used by ASS. Include both
        # outlines and the ruby shadow when reserving the visible gap.
        main_top = PLAY_RES_Y - margin_v + big.getbbox(text, anchor="ld")[1] - main_outline
        for idx, _, kana, klen in toks:
            idx = idx + char_offset
            advance = sum(char_w[:idx]) + idx
            kanji_w = sum(char_w[idx:idx + klen]) + klen - 1
            x = round(x0 + (advance + kanji_w / 2) * font_scale)
            ruby_bottom = small.getbbox(kana, anchor="ld")[3] + ruby_outline + ruby_shadow
            y = main_top - gap_px - ruby_bottom
            lines.append(
                _dialogue(
                    3,
                    start,
                    end,
                    "KTV_RUBY",
                    "{\\an2\\pos(%d,%d)}%s" % (x, y, ass_static_text(kana)),
                )
            )

    ordered = sorted(entries, key=lambda e: e["start"])
    for i, e in enumerate(ordered):
        text = (e.get("text") or "").strip()
        if not text:
            continue
        start = max(0.0, float(e["start"]))
        ctc = bool(e.get("_ctc_timed"))
        end = float(e["end"])
        chars = e.get("chars")

        if mode == "bilingual":
            style = "KTV_MAIN"
            prev_end = track_end.get("KTV_MAIN", 0.0)
            pre = max(0.0, start - lead)
            if pre < prev_end + 0.02:
                pre = prev_end + 0.02
            show_pre = start - pre >= 0.12
            if show_pre:
                lines.append(_dialogue(1, pre, start, style, "{\\fad(180,0)}" + ass_static_text(text)))
            appear_start = pre if show_pre else start
            lines.append(_dialogue(2, start, end, style, karaoke_text(text, chars, start, end, ctc=ctc)))
            track_end["KTV_MAIN"] = end

            _emit_ruby(e, text, start, end)

            trans = (e.get("trans") or "").strip()
            if trans:
                t_start = pre if show_pre else start
                t_start = max(t_start, track_end.get("KTV_TRANS", 0.0) + 0.02)
                t_end = max(t_start + 0.3, end)
                lines.append(_dialogue(2, t_start, t_end, "KTV_TRANS", ass_static_text(trans)))
                track_end["KTV_TRANS"] = t_end
        elif mode == "roll":
            name = "KTV_UP" if (i % 2 == 0) else "KTV_DOWN"
            mv = roll_margins[name]
            prev_end_same = float(ordered[i - 2]["end"]) if i >= 2 else 0.0
            prev_gap = start - float(ordered[i - 1]["end"]) if i > 0 else start

            need_count = (i == 0 and start >= 3.5) or (i > 0 and prev_gap >= COUNTDOWN_GAP)
            beat = COUNTDOWN_BEAT
            if need_count:
                avail = start - (prev_end_same if i >= 2 else 0.0)
                if avail < 3 * beat + 0.4:
                    beat = max(0.5, (avail - 0.4) / 3.0)

            if need_count:
                # 长间奏后：先清屏放 BGM，开唱前 3.5s 才出现并走竖线倒计时
                appear_start = max(track_end[name], prev_end_same + 0.1, start - 3.5)
                appear_start = min(appear_start, start)
                beat_cs = max(50, int(round(beat * 100)))
                wait_cs = max(0, round(start * 100) - round(appear_start * 100) - 3 * beat_cs)
                bars = COUNTDOWN_BARS
                prefix = ""
                if wait_cs > 0:
                    prefix += "{\\k%d}" % wait_cs
                prefix += "{\\fscx85\\fscy85}%s{\\fscx100\\fscy100}" % (
                    "".join("{\\kf%d}%s" % (beat_cs, ch) for ch in bars if ch != " ")
                    + "{\\k0} "
                )
                body = prefix + karaoke_text(text, chars, start, end, ctc=ctc)
                big = _pil_font(font, font_size)
                x_shift = (_text_width(big, bars) * 0.85 + len(bars)) * font_scale / 2 if big else 0.0
            else:
                # 普通连续句：最多提前 1.2s 出现，绝不把十几秒后的歌词挂在屏幕上干等
                appear_start = max(track_end[name], prev_end_same + 0.05, start - lead)
                appear_start = min(appear_start, start)
                wait_cs = max(0, round(start * 100) - round(appear_start * 100))
                body = karaoke_text(text, chars, start, end, ctc=ctc)
                if wait_cs > 0:
                    body = "{\\k%d}" % wait_cs + body
                x_shift = 0.0

            # Anchor the track itself so libass collision handling cannot move
            # the lyric away from its separately positioned ruby events.
            nxt_start = float(ordered[i + 1]["start"]) if i + 1 < len(ordered) else end
            disp_end = end if nxt_start - end >= COUNTDOWN_GAP else max(end, min(nxt_start, end + 1.0))
            position = "{\\an2\\pos(%d,%d)}" % (PLAY_RES_X // 2, PLAY_RES_Y - mv)
            lines.append(_dialogue(2, appear_start, disp_end, name, position + body))
            _emit_ruby(e, text, appear_start, disp_end, margin_v=mv, x_shift=x_shift)
            track_end[name] = disp_end
        elif mode == "next":
            style = "KTV_MAIN"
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
                bars = "❘❘❘"
                bar_times = [(bar_start, bar_start + 1.0), (bar_start + 1.0, bar_start + 2.0), (bar_start + 2.0, start)]
                all_chars = bar_times + list(chars or [])
                lines.append(_dialogue(2, appear_start, end, style,
                                       karaoke_text(bars + text, all_chars, appear_start, end, ctc=ctc)))
                _emit_ruby(e, bars + text, appear_start, end, margin_v=300, char_offset=3)
            else:
                show_pre = start - pre >= 0.12
                appear_start = pre if show_pre else start
                if show_pre:
                    lines.append(_dialogue(1, pre, start, "KTV_MAIN_PRE", ass_static_text(text)))
                    _emit_ruby(e, text, pre, start, margin_v=300)
                lines.append(_dialogue(2, start, end, style, karaoke_text(text, chars, start, end, ctc=ctc)))
                _emit_ruby(e, text, start, end, margin_v=300)
            track_end["KTV_MAIN"] = end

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
                    lines.append(_dialogue(4, n_start, n_end, "KTV_NEXT", ass_static_text(nxt_text)))
                    _emit_ruby(nxt, nxt_text, n_start, n_end, margin_v=140, main_px=next_font_size, main_outline=3)

        else:
            name = "KTV_UP" if (i % 2 == 0) else "KTV_DOWN"
            prev_end = track_end.get(name, 0.0)
            pre = max(0.0, start - lead)
            if pre < prev_end + 0.02:
                pre = prev_end + 0.02
            show_pre = start - pre >= 0.12
            appear_start = pre if show_pre else start
            if show_pre:
                lines.append(_dialogue(1, pre, start, name, "{\\fad(180,0)}" + ass_static_text(text)))
            lines.append(_dialogue(2, start, end, name, karaoke_text(text, chars, start, end, ctc=ctc)))
            track_end[name] = end
        e["appear_start"], e["sing_start"], e["sing_end"] = appear_start, start, end

    return "\n".join(lines) + "\n"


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


def find_biliup():
    for name in ("biliup", "biliup.exe"):
        p = shutil.which(name)
        if p:
            return p
    env = os.environ.get("BILIUP_BIN")
    if env and Path(env).exists():
        return env
    local = Path(__file__).resolve().parent / "bin" / "biliup.exe"
    if local.exists():
        return str(local)
    return None


def upload_to_bilibili(video: Path, cover, meta, *, source_url, tid: int, dtime: int, cookie, dry_run: bool,
                       copyright: int = 0):
    exe = find_biliup()
    tags = ",".join(meta["tags"][:10]) if meta.get("tags") else "KTV,音乐"
    cmd = [exe or "biliup"]
    if cookie:
        cmd += ["-u", cookie]
    cmd += ["upload", str(video)]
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
    if dtime and dtime > 0:
        # biliup-rs 的 --dtime 是「10 位 Unix 时间戳」，且要求距当前 > 4 小时
        now = time.time()
        ts = int(now + float(dtime) * 3600.0)
        min_ts = int(now + 4 * 3600 + 300)
        if ts < min_ts:
            log("[提示] biliup 要求 --dtime 距当前 >4 小时，已把 %s 小时顺延到 4 小时 5 分" % dtime)
            ts = min_ts
        cmd += ["--dtime", str(ts)]

    if dry_run:
        log("[演练] 不上传，仅打印命令：\n  %s" % " ".join(cmd))
        return {"uploaded": False, "dry_run": True, "cmd": cmd}
    if not exe:
        raise fail(
            "未找到 biliup（biliup-rs）。先安装：https://github.com/biliup/biliup-rs/releases\n"
            "下载 biliup.exe 放进 PATH，然后执行 `biliup login` 扫码登录。\n"
            "本次要执行的命令是：\n  %s" % " ".join(cmd)
        )
    res = run_cmd(cmd, echo=True, check=False)
    if res.rc != 0:
        raise fail(
            "biliup 上传返回非 0 退出码 %s（不要盲目重试，先登录后台确认稿件是否已创建）：\n%s" % (res.rc, res.tail)
        )
    return {"uploaded": True, "cmd": cmd, "output": res.tail}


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


def pipeline(args, *, budget=None) -> dict:
    t0 = time.time()
    ffmpeg = require_tool(
        "ffmpeg",
        "FFMPEG_BIN",
        "先安装 ffmpeg 并加入 PATH（Windows 推荐 winget install Gyan.FFmpeg），或设置环境变量 FFMPEG_BIN。",
    )
    ffprobe = require_tool(
        "ffprobe",
        "FFPROBE_BIN",
        "ffprobe 通常随 ffmpeg 一起安装，请确认 ffprobe 也在 PATH 里。",
    )
    if budget is None:
        budget = ApiBudget(2)

    offline_text = bool(args.offline_text)
    bilingual = args.mode in ("bilingual", "auto")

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

    if args.video:
        video = Path(args.video).expanduser()
        if not video.exists():
            raise fail("找不到本地视频文件：%s" % video)
        song = song or video.stem
        emit("video", "使用本地视频：%s（跳过搜索与下载）" % video.name)
    else:
        if not song:
            raise fail("请给一个歌名，或用 --video 指定本地视频文件。")
        emit("search", "搜索候选 MV：%s" % song)
        cands = filter_candidates(search_candidates(song, args.search_count, args.proxy, args.cookies_from_browser),
                                  args.min_duration, args.max_duration)
        if offline_text:
            chosen = cands[0]
            log("[离线] 跳过挑片模型，直接取第一条候选：%s" % chosen["title"])
        else:
            chosen, idx = pick_official_mv(song, cands, budget, args.cache_dir)
            emit("pick", "模型选中第 %d 条：%s（%s）" % (idx, chosen["title"], chosen["channel"]))
        source_url = source_url or chosen["url"]
        video = download_mv(chosen, Path(args.outdir) / "source", args.proxy, args.cookies_from_browser,
                             getattr(args, "max_height", 1080))
        emit("download", "已下载：%s" % video.name)

    base = Path(args.outdir)
    if not base.is_absolute():
        base = (Path.cwd() / base).resolve()
    work, _ = prepare_dirs(base)

    duration = probe_duration(ffprobe, video)
    if duration <= 0:
        raise fail("无法读取视频时长，文件可能损坏：%s" % video)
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
    use_lrc = args.lyrics_source in ("lrc", "auto")
    lyrics_cache = work / "lyrics_source.json"
    lrc_lines, lrc_meta = cached_lyrics(lyrics_cache, song) if use_lrc else (None, None)
    if use_lrc and lyrics_cache.exists() and not lrc_lines:
        log("歌词缓存的歌名、歌词或评分版本校验未通过，重新获取歌词", "提示")
    lang_code = language_code(args.language or (lrc_meta or {}).get("language"))
    if lrc_lines and not lang_code:
        if re.search(r"[\u3041-\u30fa\uff66-\uff9f]", "".join(lrc_lines)):
            lang_code = "ja"
        elif re.search(r"[\u3400-\u9fff]", "".join(lrc_lines)):
            lang_code = "zh"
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
            )

    if lrc_lines:
        log("[信息] 使用歌词文本：%s" % lrc_meta.get("source", "?"))
        fixed = [{"text": t, "trans": ""} for t in lrc_lines]
        meta = default_meta(song, source_url)
        log("采用现成歌词文本 %d 行（跳过模型校正）" % len(fixed))
    elif offline_text:
        meta = default_meta(song, source_url)
        fixed = [{"text": ln["text"], "trans": ""} for ln in rough]
        log("[离线] 跳过歌词模型调用，直接用 ASR 原文")
    else:
        emit("api", "第 %d 次模型调用：校正歌词 + 生成投稿元数据" % (budget.calls + 1))
        meta, fixed = request_lyrics_and_meta(song, rough, bilingual, budget, args.cache_dir)
        empty = sum(1 for f in fixed if _sig_count(f["text"]) == 0)
        if empty:
            raise fail("模型返回的歌词里有 %d 行是空的（原文不是这样的），拒绝生成空字幕。请重试。" % empty)

    if not meta.get("title"):
        meta.update(default_meta(song, source_url))
    meta["title"] = normalize_title(meta.get("title"), song)
    if not meta.get("tags"):
        meta["tags"] = default_meta(song, source_url)["tags"]
    if not meta.get("desc"):
        meta["desc"] = default_meta(song, source_url)["desc"]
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

    entries = None
    alignment = "stable_ts"
    interludes = []
    if lang_code in {"ja", "zh", "en"}:
        emit("align", f"{lang_code} 强制对齐：本地 ASR 锚点 + 分段 MMS_FA CTC")
        try:
            from ja_ctc import TARGET_WINDOW_MAX, align_lyrics, missing_english_refrain_anchors

            if vocals is None and not separation_attempted:
                emit("demucs", "MMS_FA 对齐使用 Demucs 人声")
                vocals = separate_vocals(wav, work / "demucs", device, song=song)
            if vocals is None:
                raise fail("缺少可用的 Demucs 人声")
            has_vocal_transcript = asr_audio == vocals and result is not None
            asr_audio = vocals
            interludes = detect_interlude_silences(vocals)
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
            texts = [line["text"] for line in fixed]
            missing = (missing_english_refrain_anchors(texts, anchors)
                       if lang_code == "en" and anchors and args.asr_model in {"tiny", "base", "small"} else 0)
            if missing:
                log("英文重复句缺少足够词锚，使用本地 medium 复核人声")
                model = None
                try:
                    review_model = load_asr("medium", device)
                    reviewed = asr_anchor_words(transcribe_audio(review_model, vocals, lang_code))
                    if reviewed and missing_english_refrain_anchors(texts, reviewed) < missing:
                        anchors = reviewed
                except Exception as exc:
                    log(f"英文重复句复核失败，使用已有词锚：{exc}", "警告")
                finally:
                    review_model = None
            # Release Whisper weights before putting the acoustic model on GPU.
            model = None
            seams = detect_interlude_silences(vocals, min_len=0.10 if lang_code == "en" else 0.18)
            entries = align_lyrics(fixed, vocals, interludes, read_wav=read_wav_mono,
                                   device=device, log=log, language=lang_code, asr_words=anchors,
                                   seam_silences=seams)
            if entries:
                alignment = "mms_fa"
                log("MMS_FA 对齐完成：%d 行" % len(entries))
        except Exception as exc:
            log(f"MMS_FA 对齐失败，回退 stable-ts（{type(exc).__name__}）：{exc}", "警告")
    else:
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

    entries = trim_tail_silence(entries, asr_audio)
    tail_stats = None
    if alignment == "stable_ts":
        entries = push_out_of_interludes(entries, asr_audio, interludes)
        entries = split_seized_windows(entries)
    if vocals:
        tail_stats = extend_tail_by_vocals(entries, vocals)
        log("[尾字] 顺延 %d 句，时长中位数 %.3fs → %.3fs" % (
            tail_stats["extended"], tail_stats["median_before"], tail_stats["median_after"],
        ))
    entries, issues = postprocess_entries(entries, getattr(args, "offset", 0.0))
    entries = [e for e in entries if e["end"] > e["start"]]
    if not entries:
        raise fail("应用 --offset 后没有可显示的歌词。")
    entries = enforce_no_overlap(entries)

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
    if want in ("next", "roll"):
        mode_effective = want
    elif want in ("bilingual", "auto"):
        bilingual = True
        mode_effective = "bilingual" if any(e["trans"] for e in entries) else "alternating"
    else:
        mode_effective = "alternating"
    if want in ("bilingual", "auto") and mode_effective == "alternating":
        log("[提示] 模型没给出翻译，自动落到交错单语模式", "提示")

    font_scale = 1.0
    if any(e.get("ruby_tokens") for e in entries):
        font_scale = calibrate_font_scale(ffmpeg, args.font, args.font_size, work)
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
                "word_timed": bool(e.get("_word_timed")),
                "ctc_window": e.get("_ctc_window"),
                "ctc_repair_window": e.get("_ctc_repair_window"),
                "ctc_raw_chars": e.get("_ctc_raw_chars"),
                "chars": [[round(span[0], 3), round(span[1], 3)] if span is not None else None
                          for span in e.get("chars") or []],
            }
            for e in entries if "appear_start" in e
        ], ensure_ascii=False, indent=1), encoding="utf-8",
    )
    log("字幕写入：%s（%d 行）" % (ass_file, ass_text.count("Dialogue:")))
    report_timeline_health(issues)

    (work / "meta.json").write_text(
        json.dumps(
            {
                "song": song,
                "source": source_url,
                "video": str(video),
                "mode": mode_effective,
                "interludes": interludes,
                "alignment": alignment,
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
        }

    nvenc = detect_nvenc(ffmpeg) if args.video_encoder == "auto" else args.video_encoder == "nvenc"
    if args.video_encoder == "auto":
        log("编码器：%s" % ("h264_nvenc（GPU 硬编）" if nvenc else "libx264（CPU 软编，自动回退）"))
    if args.video_encoder == "nvenc":
        nvenc = True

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
    if args.upload:
        emit("upload", "上传 B 站（转载/自制按是否有原 MV 链接自动判断，定时 %d 小时后发布）" % max(0, args.dtime))
        upload_result = upload_to_bilibili(
            out_mp4,
            cover,
            meta,
            source_url=source_url,
            tid=args.tid,
            dtime=args.dtime,
            cookie=args.biliup_cookie,
            dry_run=args.dry_run_upload,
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
        ("夜に駆ける 君の声が聞こえた", "向着黑夜奔跑 听见了你的声音"),
        ("Never gonna give you up", "永远不会放弃你"),
        ("逐字扫色字幕自检通过", "逐字扫色字幕自检通过"),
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
        nvenc = detect_nvenc(ffmpeg)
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ktv_pipeline.py",
        description="全本地 KTV 逐字扫色字幕流水线：搜 MV → ASR → 强制对齐 → ASS 扫色 → 压制 → 抽封面 → 上传 B 站。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("song", nargs="?", default="", help="歌名（留空则必须给 --video）")
    p.add_argument("--video", default="", help="本地视频文件：给了就跳过搜索与下载")
    p.add_argument("--ass-only", action="store_true", help="生成并校验 ASS，跳过视频压制与上传")
    p.add_argument("--outdir", default="output", help="输出目录")
    p.add_argument("--mode", choices=["roll", "next", "bilingual", "alternating", "auto"], default="roll",
                   help="roll=双轨轮流扫色（默认）；next=上行当前句扫色、下行预览下一句；"
                        "bilingual=上行原词、下行译文；alternating=奇偶交错单轨；auto=有译文就双语")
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
    p.add_argument("--asr-model", default="medium", help="Whisper 模型：tiny/base/small/medium/large-v3")
    p.add_argument("--asr-device", choices=["auto", "cpu"], default="auto", help="auto=有 CUDA 用 GPU")
    p.add_argument("--language", default="", help="歌词语言（如 ja/zh/en），留空自动检测")
    p.add_argument("--max-height", type=nonnegative_int, default=1080,
                   help="yt-dlp 视频最大高度（默认 1080；要 4K 传 2160，0=不限制）")
    p.add_argument("--search-count", type=int, default=5, help="搜索候选条数（会先播给模型看）")
    p.add_argument("--min-duration", type=float, default=60.0, help="候选最短时长（秒）")
    p.add_argument("--max-duration", type=float, default=600.0, help="候选最长时长（秒）")
    p.add_argument("--proxy", default="", help="yt-dlp 代理，如 http://127.0.0.1:7890")
    p.add_argument("--cookies-from-browser", default="", help="yt-dlp 读取浏览器 Cookie，如 chrome/edge/firefox")
    p.add_argument("--lyrics-source", choices=["auto", "lrc", "asr"], default="auto",
                   help="歌词文本来源：lrc=lrclib 纯文本；asr=语音识别；auto=优先 lrclib，失败退回 ASR。时间轴来自本地对齐")
    p.add_argument("--energy-align", action="store_true",
                   help="用音量包络把每句起收吸到人声（实验性；未做人声分离时容易吸到伴奏，默认关）")
    p.add_argument("--strict-vad", action="store_true",
                   help="收紧人声过滤（vad_threshold=0.5 / only_voice_freq / suppress_silence / min_word_dur=0.08）；默认关闭以保持旧时间轴")
    p.add_argument("--offset", type=float, default=0.0,
                   help="全局时间偏移（秒），负数=字幕整体提前；默认 0 不做补偿，需要治慢半拍时再显式给负值")
    p.add_argument("--lrc-offset", type=float, default=0.0,
                   help="LRC 时间整体偏移（秒，正数=歌词往后推）。MV 前奏比录音室版长时用它校准")
    p.add_argument("--offline-text", action="store_true", help="完全不调用模型：歌词=ASR原文、元数据=本地生成")
    p.add_argument("--cache-dir", default=str(Path(__file__).with_name(".ktv_cache")),
                   help="模型响应缓存目录（命中则不重复消耗 token）")
    p.add_argument("--upload", action="store_true", help="压制完成后调用 biliup 上传（默认不上传）")
    p.add_argument("--dry-run-upload", action="store_true", help="只打印上传命令，不真的上传")
    p.add_argument("--source", default="", help="转载来源链接（给了它，--copyright 默认按转载处理）")
    p.add_argument("--copyright", type=int, default=0, choices=[0, 1, 2],
                   help="0=自动（有来源→转载2，否则自制1）、1=自制、2=转载")
    p.add_argument("--tid", type=int, default=130, help="B 站分区 id（130=音乐）")
    p.add_argument("--dtime", type=nonnegative_int, default=3, help="定时发布（小时，0=立即）")
    p.add_argument("--biliup-cookie", default=os.environ.get("BILIUP_COOKIE", ""),
                   help="biliup 的 cookie 文件（默认取环境变量 BILIUP_COOKIE）")
    p.add_argument("--self-test", action="store_true", help="不联网自检：生成测试视频并压制两种模式")
    p.add_argument("--version", action="version", version="ktv_pipeline %s" % VERSION)
    return p


def main(argv=None) -> int:
    _fix_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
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
