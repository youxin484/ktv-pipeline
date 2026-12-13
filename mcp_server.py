#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mcp_server.py —— 把 ktv_pipeline 包成一个最小 MCP 服务（stdio，换行分隔 JSON-RPC）。

只暴露一个工具：run_ktv_workflow（兼容旧别名 make_ktv_and_upload）。

为什么是换行分隔 JSON-RPC：MCP 的 stdio 传输就是「一行一个 JSON 对象」，
不是 LSP 那种 Content-Length 头。流行的 MCP 客户端（Claude Desktop / Cursor /
Cherry Studio / Cline 等）都按这个规格。

关键纪律：本进程的 stdout 只允许出现协议 JSON。所有日志一律走 stderr，
否则客户端解析会直接崩（这是自研 MCP server 最常见的坑）。

启动（在 MCP 客户端的配置里）：
    {
      "mcpServers": {
        "ktv": {
          "command": "<项目目录>/.venv/Scripts/python.exe",
          "args": ["<项目目录>/mcp_server.py"],
          "env": { "DEEPSEEK_API_KEY": "sk-xxxx" }
        }
      }
    }

手动调试（终端里直接敲一行 JSON 回车即可）：
    python mcp_server.py
    {"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"x","version":"0"}}}
    {"jsonrpc":"2.0","id":2,"method":"tools/list"}
    {"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"run_ktv_workflow","arguments":{"song_query":"夜に駆ける"}}}
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

SERVER_NAME = "ktv-pipeline"
SERVER_VERSION = "1.1.0"

TOOL_NAME = "run_ktv_workflow"
ALIASES = ("run_ktv_workflow", "make_ktv_and_upload")

TOOL_DEFINITION = {
    "name": TOOL_NAME,
    "description": (
        "全自动 KTV 逐字扫色字幕流水线：输入歌名（自动搜索并下载官方 MV），或直接给本地视频路径，"
        "产出双轨逐字扫色字幕成品 MP4 与封面 JPG；支持仅生成 ASS 或上传 B 站。"
        "字幕时间戳全部由本地 ASR + 强制对齐生成，模型只负责校对歌词文本与生成投稿元数据，"
        "整首歌最多 2 次 deepseek-chat 调用。"
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "song_query": {
                "type": "string",
                "description": "歌名（走全自动工作流）：自动缓存/搜索/选片/下载 → 出片 → 封面 → 可选投稿。给这个参数时其余参数都是可选项。",
            },
            "title_hint": {
                "type": "string",
                "description": "用于输出文件名与标题清洗的歌名提示，例如「残酷な天使のテーゼ 高橋洋子」。",
            },
            "source": {
                "type": "string",
                "description": "转载来源链接（原视频 URL）；给了它且未显式指定 copyright 时默认按转载投稿。",
            },
            "copyright": {
                "type": "integer",
                "enum": [0, 1, 2],
                "description": "0=自动（有 source→转载2，否则自制1）、1=自制、2=转载。默认 0。",
            },
            "max_height": {
                "type": "integer",
                "description": "下载视频的最大高度，默认 1080（避免 4K 大文件）；要 4K 传 2160。",
            },
            "delay_hours": {
                "type": "integer",
                "description": "定时发布小时数（仅 song_query 工作流使用），默认 3。",
            },
            "song": {
                "type": "string",
                "description": "歌名，例如「夜に駆ける YOASOBI」。与 video 至少给一个；两个都给时 video 优先。",
            },
            "video": {
                "type": "string",
                "description": "本地视频文件绝对路径，给了就跳过搜索与下载。",
            },
            "mode": {
                "type": "string",
                "enum": ["roll", "next", "alternating", "bilingual", "auto"],
                "description": "默认 alternating（KTV_UP/KTV_DOWN 双行交替）。next 固定下一句预览；bilingual 无译文时回退 alternating。",
            },
            "separate_vocals": {
                "type": "boolean",
                "description": "是否先用 demucs 分离人声再识别（更准；MMS_FA 始终使用分离人声）。song_query 工作流默认 true，直连模式默认 false。",
            },
            "upload": {
                "type": "boolean",
                "description": "是否压制完成后上传 B 站（需要本机已装 biliup 并登录）。默认 false。",
            },
            "proxy": {
                "type": "string",
                "description": "yt-dlp 代理，例如 http://127.0.0.1:7890。",
            },
            "cookies_from_browser": {
                "type": "string",
                "description": "yt-dlp 从浏览器读取 Cookie，例如 chrome / edge / firefox。",
            },
            "font": {
                "type": "string",
                "description": "ASS 字幕字体名，默认 SimHei。",
            },
            "asr_model": {
                "type": "string",
                "description": "Whisper 模型：tiny/base/small/medium/large-v3。默认 medium。",
            },
            "language": {
                "type": "string",
                "description": "歌词语言代码，如 ja / zh / en；留空自动检测。",
            },
            "outdir": {
                "type": "string",
                "description": "输出目录，默认 output。",
            },
            "tid": {
                "type": "integer",
                "description": "B 站分区 id，默认 130（音乐）。",
            },
            "dtime": {
                "type": "integer",
                "description": "定时发布小时数，0=立即，默认 3（留人工复核窗口）。",
            },
            "offline_text": {
                "type": "boolean",
                "description": "完全不调用模型：歌词用 ASR 原文、元数据本地生成（0 Token）。默认 false。",
            },
            "ass_only": {
                "type": "boolean",
                "description": "只生成并校验 ASS，跳过压制和上传。",
            },
            "lyrics_source": {
                "type": "string",
                "enum": ["auto", "lrc", "asr"],
                "description": "歌词文本来源，默认 auto。",
            },
            "lyrics": {
                "type": "string",
                "description": "本地 UTF-8 纯文本或 LRC 歌词文件路径，优先于自动检索。",
            },
            "aligner_ckpt": {
                "type": "string",
                "description": "本地 .pt 权重路径。未指定时 ja 自动优先 models/song-mms-v5-ja.pt，其余语种默认优先 models/song-mms-v4.pt（缺失依次尝试 v3.5、v3、v2）。填 baseline 使用原版 MMS_FA。",
            },
        },
        "additionalProperties": False,
    },
}


def _log(msg: str) -> None:
    print("[mcp] " + msg, file=sys.stderr, flush=True)


def _send(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _ok(req_id, result) -> None:
    _send({"jsonrpc": "2.0", "id": req_id, "result": result})


def _err(req_id, code, message, data=None) -> None:
    err = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    _send({"jsonrpc": "2.0", "id": req_id, "error": err})


def build_argv(arguments: dict):
    import ktv_pipeline as ktv

    argv = []
    song = (arguments.get("song") or "").strip()
    video = (arguments.get("video") or "").strip()
    if not song and not video:
        raise ktv.KtvError("song 与 video 至少要给一个（video 是本地视频绝对路径，song 是歌名）。")
    if video:
        argv += ["--video", video]

    mode = arguments.get("mode") or "alternating"
    argv += ["--mode", str(mode)]

    mapping = {
        "font": "--font",
        "asr_model": "--asr-model",
        "language": "--language",
        "outdir": "--outdir",
        "proxy": "--proxy",
        "cookies_from_browser": "--cookies-from-browser",
        "source": "--source",
        "copyright": "--copyright",
        "max_height": "--max-height",
        "lyrics_source": "--lyrics-source",
        "lyrics": "--lyrics",
        "aligner_ckpt": "--aligner-ckpt",
    }
    for key, flag in mapping.items():
        val = arguments.get(key)
        if val not in (None, "", []):
            argv += [flag, str(val)]
    if arguments.get("tid") is not None:
        argv += ["--tid", str(int(arguments["tid"]))]
    delay = arguments.get("dtime", arguments.get("delay_hours"))
    if delay is not None:
        argv += ["--dtime", str(delay)]
    if arguments.get("separate_vocals") is True:
        argv.append("--separate-vocals")
    elif arguments.get("separate_vocals") is False:
        argv.append("--no-separate-vocals")
    if arguments.get("upload"):
        argv.append("--upload")
    if arguments.get("offline_text"):
        argv.append("--offline-text")
    if arguments.get("ass_only"):
        argv.append("--ass-only")
    if song:
        argv += ["--", song]
    return argv, ktv


def call_tool(arguments: dict) -> dict:
    import ktv_pipeline as ktv

    args_in = dict(arguments or {})
    if args_in.get("song_query"):
        return call_workflow(args_in)

    argv = []
    try:
        argv, _ = build_argv(arguments or {})

        # 关键：pipeline 的 print() 会写 stdout，必须重定向到 stderr，否则污染协议流
        real_stdout = sys.stdout
        sys.stdout = sys.stderr  # type: ignore[assignment]
        try:
            parser = ktv.build_parser()
            args = parser.parse_args(argv)
            return ktv.pipeline(args)
        finally:
            sys.stdout = real_stdout  # type: ignore[assignment]
            ktv.release_cuda_memory()
    except SystemExit as exc:  # argparse 报错
        return {"ok": False, "error": "参数错误（argparse 退出码 %s）" % exc.code, "argv": argv}
    except Exception as exc:  # noqa: BLE001
        if isinstance(exc, ktv.KtvError):
            return {"ok": False, "error": str(exc), "argv": argv}
        return {
            "ok": False,
            "error": "%s: %s" % (type(exc).__name__, exc),
            "traceback": traceback.format_exc()[-2000:],
            "argv": argv,
        }


def call_workflow(arguments: dict) -> dict:
    """对话式单工具：一次调用跑完整条流水线（≤2 次 DeepSeek 调用）。"""
    import auto_ktv
    import ktv_pipeline as ktv

    real_stdout = sys.stdout
    sys.stdout = sys.stderr  # pipeline 的 print 不能污染协议流
    try:
        argv = []
        for key in ("video", "title_hint", "max_height", "source", "copyright", "proxy",
                    "cookies_from_browser", "mode", "asr_model", "language", "outdir",
                    "tid", "lyrics_source", "lyrics", "aligner_ckpt", "font"):
            if arguments.get(key) not in (None, ""):
                argv += ["--" + key.replace("_", "-"), str(arguments[key])]
        delay = arguments.get("delay_hours", arguments.get("dtime"))
        if delay is not None:
            argv += ["--dtime", str(delay)]
        for key in ("upload", "offline_text", "ass_only"):
            if arguments.get(key):
                argv.append("--" + key.replace("_", "-"))
        if arguments.get("separate_vocals") is True:
            argv.append("--separate-vocals")
        elif arguments.get("separate_vocals") is False:
            argv.append("--no-separate-vocals")
        argv += ["--", str(arguments["song_query"]).strip()]
        args = auto_ktv.build_parser().parse_args(argv)
        result = auto_ktv.run_song(args.song, args)
        return result
    except SystemExit as exc:
        return {"ok": False, "error": f"参数错误（argparse 退出码 {exc.code}）"}
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "error": "%s: %s" % (type(exc).__name__, exc),
            "traceback": traceback.format_exc()[-2000:],
        }
    finally:
        sys.stdout = real_stdout  # type: ignore[assignment]
        ktv.release_cuda_memory()


def handle(msg: dict) -> None:
    method = msg.get("method")
    req_id = msg.get("id")
    is_notification = "id" not in msg or req_id is None

    try:
        if method == "initialize":
            params = msg.get("params") or {}
            _ok(
                req_id,
                {
                    "protocolVersion": params.get("protocolVersion") or "2024-11-05",
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            )
            return
        if method == "notifications/initialized":
            return
        if method == "ping":
            _ok(req_id, {})
            return
        if method == "tools/list":
            _ok(req_id, {"tools": [TOOL_DEFINITION]})
            return
        if method == "tools/call":
            params = msg.get("params") or {}
            name = params.get("name")
            if name not in ALIASES:
                _err(req_id, -32602, "未知工具：%s（本服务只提供 %s）" % (name, TOOL_NAME))
                return
            _log("开始执行 %s，参数：%s" % (name, json.dumps(params.get("arguments") or {}, ensure_ascii=False)))
            result = call_tool(params.get("arguments") or {})
            ok = bool(result.get("ok"))
            text = json.dumps(result, ensure_ascii=False, indent=2)
            _ok(
                req_id,
                {
                    "content": [{"type": "text", "text": text}],
                    "isError": not ok,
                },
            )
            _log("执行结束：%s" % ("成功" if ok else "失败"))
            return
        if method and method.startswith("notifications/"):
            return
        if method in ("resources/list", "prompts/list"):
            _ok(req_id, {"resources": [], "prompts": []})
            return
        if not is_notification:
            _err(req_id, -32601, "未实现的方法：%s" % method)
    except Exception as exc:  # noqa: BLE001
        _log("处理请求失败：%s\n%s" % (exc, traceback.format_exc()[-1000:]))
        if not is_notification:
            _err(req_id, -32603, "内部错误：%s" % exc)


def main() -> int:
    # MCP 客户端可能用任何编码，统一按 UTF-8 读写
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass

    from ktv_pipeline import deepseek_key_available

    if not deepseek_key_available():
        _log("提示：未设置 DEEPSEEK_API_KEY，模型调用会失败（可用 offline_text=true 走 0 Token 模式）")

    _log("MCP 服务已启动（stdio）。只提供一个工具：%s" % TOOL_NAME)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            _log("收到非 JSON 行，已忽略：%s" % line[:200])
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            continue
        if isinstance(msg, list):  # 批量请求
            for item in msg:
                if isinstance(item, dict):
                    handle(item)
            continue
        if isinstance(msg, dict):
            handle(msg)
    _log("stdin 结束，服务退出")
    return 0


if __name__ == "__main__":
    sys.exit(main())
