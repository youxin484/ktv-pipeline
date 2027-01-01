#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""auto_ktv.py —— 全自动端到端 KTV 流水线（歌名 → 下载 MV → 出片 → 封面 → 投稿）。

单首：  python auto_ktv.py "YOASOBI アイドル" --upload
批量：  python auto_ktv.py --batch songs.txt --upload
本地：  python auto_ktv.py --video cache/x.mp4 --title-hint "残酷な天使のテーゼ 高橋洋子"

纪律：整首歌最多 2 次 deepseek-chat（选片 1 次 + 歌词/文案 1 次），给 --video 就走 1 次。
不加 --upload 时一律 dry-run：只打印完整 biliup 命令，不发请求。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bili_dedup  # noqa: E402
import ktv_pipeline as kp  # noqa: E402

DEFAULT_CACHE = HERE / ".ktv_cache" / "downloads"
OFFLINE_PICK_CACHE_VERSION = "v2"
MAX_API_CALLS = 2


# ---------------------------------------------------------------- 命名与清理


def sanitize_title(text: str, limit: int = 80) -> str:
    """清掉重复/残缺的 KTV 后缀、半截括号、多余分隔符。"""
    t = re.sub(r"\s+", " ", text or "").strip()
    # 开头的【KTV】/（KTV）之类整体去掉
    t = re.sub(r"^\s*[【\[\(（]\s*KTV[^】\]\)）]*[】\]\)）]\s*", "", t, flags=re.I)
    # 从第一个「KTV」起整段砍掉（标题里 KTV 一律是后缀噪音）
    m = re.search(r"\s*[（(\[【]?\s*KTV", t, flags=re.I)
    if m and m.start() > 0:
        t = t[: m.start()]
    # 半截括号/引号
    t = re.sub(r"[（(\[【「『][^）)\]】」』]*$", "", t)
    t = re.sub(r"[）)\]】]+\s*$", "", t)
    t = re.sub(r"\s*([,，、·｜|\-—/])\s*$", "", t)
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip(" ｜|-—,，。·")[:limit] or "KTV"


def safe_name(text: str, limit: int = 60) -> str:
    s = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", text or "").strip(" ._")
    s = re.sub(r"_{2,}", "_", s)
    s = s or "ktv"
    return s[:limit] if limit and limit > 0 else s


def safe_dir_name(text: str, limit: int = 40) -> str:
    """生成安全的单首子目录名；超过 limit 截断时附加 6 位短哈希防同前缀碰撞。"""
    full = safe_name(text, limit=0)
    if len(full) <= limit:
        return full
    digest = hashlib.sha1((text or "").encode("utf-8")).hexdigest()[:6]
    prefix = full[: max(1, limit - 7)].rstrip(" ._") or "ktv"
    return f"{prefix}_{digest}"


def find_cached_video(cache_dir: Path, hint: str, max_height: int = 0, pick_version: str = ""):
    """Match the persisted song identity, picker cache version, and resolution cap."""
    for video in sorted(cache_dir.rglob("*.mp4"), key=lambda p: -p.stat().st_size):
        side = video.with_name(video.name + ".source.json")
        try:
            data = json.loads(side.read_text(encoding="utf-8"))
            if not kp.cache_matches_song(data, hint):
                continue
            if pick_version and data.get("pick_version") != pick_version:
                continue
            if max_height and not 0 < int(data.get("height") or 0) <= max_height:
                continue
            title = data.get("title") or video.stem
            channel = data.get("channel") or ""
            if kp.has_strong_mv_penalty(title, channel, hint):
                continue
            if not kp.mv_candidate_relevance({"title": title, "channel": channel}, hint)["relevant"]:
                continue
        except (OSError, ValueError, TypeError, AttributeError):
            continue
        return video
    return None


# ---------------------------------------------------------------- 选片 + 下载


def _song_label_from_candidate(cand: dict) -> str:
    title = str(cand.get("title") or "").strip()
    channel = str(cand.get("channel") or "").strip()
    artist, track = kp.parse_artist_track_from_title(title, "", channel)
    if artist and track:
        return f"{artist} - {track}"
    return kp._strip_title_noise(title) or title or str(cand.get("id") or "video")


def resolve_video(song: str, args, budget: kp.ApiBudget):
    """返回 (video_path, source_url, 是否用了选片调用)。"""
    if args.video:
        v = Path(args.video).expanduser()
        if not v.exists():
            raise kp.fail("--video 指定的文件不存在：%s" % v)
        return v, args.source or "", False

    if re.match(r"^https?://", str(song or "").strip(), flags=re.I):
        import identify_song

        parsed = identify_song.identify_url(song)
        if not parsed.get("ok") or parsed.get("kind") != "video_url":
            raise kp.fail(parsed.get("reason") or "仅支持白名单 YouTube / B站 视频链接")
        direct_url = parsed["url"]
        kp.emit("search", "解析直链视频元数据")
        best = kp.probe_url_candidate(direct_url, args.proxy, args.cookies_from_browser)
        best = kp.filter_candidates([best], args.min_duration, args.max_duration)[0]
        resolved_song = _song_label_from_candidate(best)
        kp.log("[直链] %s（%s｜%s）" % (best["title"][:60], best["channel"][:20], kp.fmt_mmss(best.get("duration") or 0)))
        dest = Path(args.cache_downloads) / OFFLINE_PICK_CACHE_VERSION
        dest.mkdir(parents=True, exist_ok=True)
        video = kp.download_mv(best, dest, args.proxy, args.cookies_from_browser,
                               getattr(args, "max_height", 1080))
        os.utime(video, None)
        try:
            ffprobe = kp.require_tool("ffprobe", "FFPROBE_BIN", "请安装 ffprobe")
            height = kp.run_cmd([ffprobe, "-v", "error", "-select_streams", "v:0",
                                 "-show_entries", "stream=height", "-of", "csv=p=0", str(video)],
                                echo=False, timeout=30).stdout.strip()
            kp.write_song_cache(Path(str(video) + ".source.json"), resolved_song, {
                "url": best["url"], "title": best.get("title") or "",
                "channel": best.get("channel") or "", "id": best.get("id") or "",
                "height": int(height), "pick_version": OFFLINE_PICK_CACHE_VERSION,
            })
        except (kp.KtvError, OSError, ValueError) as exc:
            kp.log("视频缓存身份写入失败：%s" % exc, "警告")
        return video, args.source or best.get("url") or direct_url, False

    hit = find_cached_video(
        Path(args.cache_downloads), song, args.max_height, pick_version=OFFLINE_PICK_CACHE_VERSION,
    )
    if hit:
        os.utime(hit, None)  # Windows 的 atime 更新不可靠，显式刷新 LRU 时间。
        kp.log("[缓存] 命中本地视频，跳过搜索与下载：%s" % hit.name)
        side = hit.with_name(hit.name + ".source.json")
        url = ""
        if side.exists():
            try:
                url = json.loads(side.read_text(encoding="utf-8")).get("url") or ""
            except Exception:
                url = ""
        if url:
            kp.log("[缓存] 从 sidecar 还原原片链接：%s" % url)
        return hit, args.source or url, False

    kp.emit("search", "yt-dlp 搜索候选（%d 条）" % args.search_count)
    cands = kp.search_candidates(song, args.search_count, args.proxy, args.cookies_from_browser)
    cands = kp.filter_candidates(cands, args.min_duration, args.max_duration)
    if len(cands) > 1 and not args.offline_text:
        best, _pick_idx = kp.pick_official_mv(song, cands, budget, args.cache_dir)
        used_pick = True
    else:
        best, _pick_idx = kp.pick_offline_mv(song, cands)
        used_pick = False
    kp.log("[选片] %s（%s｜%s）" % (best["title"][:60], best["channel"][:20], kp.fmt_mmss(best.get("duration") or 0)))
    dest = Path(args.cache_downloads) / OFFLINE_PICK_CACHE_VERSION
    dest.mkdir(parents=True, exist_ok=True)
    video = kp.download_mv(best, dest, args.proxy, args.cookies_from_browser,
                           getattr(args, "max_height", 1080))
    os.utime(video, None)
    try:
        ffprobe = kp.require_tool("ffprobe", "FFPROBE_BIN", "请安装 ffprobe")
        height = kp.run_cmd([ffprobe, "-v", "error", "-select_streams", "v:0",
                             "-show_entries", "stream=height", "-of", "csv=p=0", str(video)],
                            echo=False, timeout=30).stdout.strip()
        kp.write_song_cache(Path(str(video) + ".source.json"), song, {
            "url": best["url"], "title": best.get("title") or "",
            "channel": best.get("channel") or "", "id": best.get("id") or "",
            "height": int(height), "pick_version": OFFLINE_PICK_CACHE_VERSION,
        })
    except (kp.KtvError, OSError, ValueError) as exc:
        kp.log("视频缓存身份写入失败：%s" % exc, "警告")
    return video, args.source or best.get("url") or "", used_pick


# ---------------------------------------------------------------- 单首


META_SYSTEM = (
    "你是 B 站 UP 主，为 KTV 逐字扫色字幕视频写投稿元数据。"
    "严格只输出一行：[META] 标题 | 标签1,标签2,标签3,标签4,标签5 | 简介。"
    "标题不超过 40 字，不能包含 KTV/KTV字幕/KTV版 等重复后缀，不能有残缺括号；"
    "标签 10 个以内、逗号分隔、以内容与作品名为主；简介三句话：内容一句、制作工具与素材出处一句、AI 声明一句。"
    "工具只能写：自制逐字扫色字幕工具（Python + ffmpeg），"
    "严禁编造 Aegisub、Premiere 等没有实际使用的软件名。"
)


def compose_meta(song: str, source_title: str, budget, cache_dir):
    """第 2 次 DeepSeek 调用：生成干净的 B 站标题/标签/简介。失败返回 {}。"""
    if budget.calls >= MAX_API_CALLS:
        return {}
    user = "歌曲：%s\n原视频标题：%s" % (song, (source_title or "")[:120])
    try:
        text = kp.deepseek_chat(
            budget=budget,
            messages=[{"role": "system", "content": META_SYSTEM}, {"role": "user", "content": user}],
            max_tokens=320,
            tag="auto_meta",
            cache_dir=cache_dir,
            temperature=0.0,
        )
    except Exception as exc:  # 模型挂了不阻塞出片
        kp.log("[警告] 文案生成失败（%s），回退本地模板" % exc, "警告")
        return {}
    line = text.strip().splitlines()[0] if text.strip() else ""
    line = re.sub(r"^\[META\]\s*", "", line, flags=re.I)
    parts = [x.strip() for x in line.split("|")]
    if len(parts) < 2:
        return {}
    title = sanitize_title(parts[0], 60)
    tags = [t.strip() for t in re.split(r"[,，、]", parts[1]) if t.strip()][:10]
    desc = parts[2] if len(parts) > 2 else ""
    return {"title": title, "tags": tags, "desc": desc}


DEFAULT_CACHE_TTL_DAYS = 14.0
DEFAULT_CACHE_MAX_GB = 20.0
DOWNLOAD_LIMIT = int(DEFAULT_CACHE_MAX_GB * (1024**3))

_PROTECTED_CACHE_FILENAMES = frozenset({
    "meta.json",
    "bilibili_uploaded.json",
    "cookies.json",
    ".env",
    "yt_token.json",
    "yt_client_secret.json",
    "youtube_cookies.txt",
    "www.youtube.com_cookies.txt",
    "bilibili_cookies.txt",
    "www.bilibili.com_cookies.txt",
})
_PROTECTED_CACHE_SUFFIXES = frozenset({
    ".ass",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".bin",
})
_TEMP_FILE_PATTERNS = (
    re.compile(r"^ktv-(?:id|bili-ck|shazam)-", re.I),
    re.compile(r"\.(?:tmp|part)$", re.I),
)
_HEX_CACHE_JSON_RE = re.compile(r"^[0-9a-f]{16,40}\.json$", re.I)


def cache_ttl_days_from_env(default: float = DEFAULT_CACHE_TTL_DAYS) -> float:
    raw = str(os.environ.get("KTV_CACHE_TTL_DAYS", "") or "").strip()
    if not raw:
        return float(default)
    try:
        val = float(raw)
        if not kp.math.isfinite(val) or val < 0:
            return float(default)
        return val
    except ValueError:
        return float(default)


def cache_max_bytes_from_env(default_gb: float = DEFAULT_CACHE_MAX_GB) -> int:
    raw = str(os.environ.get("KTV_CACHE_MAX_GB", "") or "").strip()
    if not raw:
        return int(float(default_gb) * (1024**3))
    try:
        val = float(raw)
        if not kp.math.isfinite(val) or val < 0:
            return int(float(default_gb) * (1024**3))
        return int(val * (1024**3))
    except ValueError:
        return int(float(default_gb) * (1024**3))


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _is_protected_cache_path(path: Path, *, protected_roots: tuple[Path, ...] = ()) -> bool:
    """Hard safety guard: never delete rendered KTV outputs, ASS/meta files, credentials, or model weights."""
    if path.is_symlink():
        return True
    name_low = path.name.lower()
    if name_low in _PROTECTED_CACHE_FILENAMES:
        return True
    if name_low.endswith("_ktv.mp4") or name_low.endswith("_cover.jpg"):
        return True
    if path.suffix.lower() in _PROTECTED_CACHE_SUFFIXES:
        return True
    for root in protected_roots:
        if root and _path_is_within(path, root):
            return True
    return False


def trim_downloads(
    root: Path,
    limit=DOWNLOAD_LIMIT,
    active=None,
    *,
    ttl_days: float | None = None,
    now: float | None = None,
    protected_roots: tuple[Path, ...] = (),
) -> dict:
    """仅管理 v2/下载键 下的视频与对应 sidecar，按 TTL 与 LRU 淘汰，绝不触碰成品、配置或模型目录。"""
    stats = {
        "removed_files": 0,
        "expired_files": 0,
        "lru_evicted_files": 0,
        "reclaimed_bytes": 0,
        "remaining_bytes": 0,
    }
    if any(r and _path_is_within(root, r) for r in protected_roots):
        return stats
    base = (root / OFFLINE_PICK_CACHE_VERSION).resolve()
    if not base.is_dir() or base.parent != root.resolve():
        return stats
    active_resolved = active.resolve() if active is not None else None
    now_ts = time.time() if now is None else float(now)
    ttl_sec = (float(ttl_days) * 86400.0) if (ttl_days is not None and float(ttl_days) > 0) else None

    entries = []
    for folder in base.iterdir():
        if not re.fullmatch(r"[0-9a-f]{20}-\d+", folder.name) or not folder.is_dir() or folder.resolve() != folder:
            continue
        for video in folder.iterdir():
            # 超时中断的 yt-dlp 分片也占空间，按相同的 TTL / LRU 规则处理。
            suffix = video.suffix.lower()
            partial = suffix == ".part" and video.with_suffix("").suffix.lower() in kp.MEDIA_SUFFIX
            if (suffix not in kp.MEDIA_SUFFIX and not partial) or not video.is_file():
                continue
            if _is_protected_cache_path(video, protected_roots=protected_roots):
                continue
            info = video.stat()
            entries.append((info.st_mtime_ns, info.st_size, video))

    kept = []
    # Phase A: TTL 过期清理
    for mtime_ns, size, video in sorted(entries):
        is_active = active_resolved is not None and video.resolve() == active_resolved
        if ttl_sec is not None and not is_active and (now_ts - (mtime_ns / 1e9)) > ttl_sec:
            try:
                with kp.cache_lock(video.parent):
                    video.unlink()
                    Path(str(video) + ".source.json").unlink(missing_ok=True)
                    stats["removed_files"] += 1
                    stats["expired_files"] += 1
                    stats["reclaimed_bytes"] += size
                continue
            except (OSError, kp.KtvError) as exc:
                kp.log("过期缓存暂不能淘汰：%s" % exc, "警告")
        kept.append((mtime_ns, size, video))

    # Phase B: LRU 容量上限清理
    total = sum(size for _, size, _ in kept)
    cap = None if (limit is None or int(limit) <= 0) else int(limit)
    if cap is not None:
        for _, size, video in kept:
            if total <= cap:
                break
            if active_resolved is not None and video.resolve() == active_resolved:
                continue
            try:
                with kp.cache_lock(video.parent):
                    video.unlink()
                    total -= size
                    Path(str(video) + ".source.json").unlink(missing_ok=True)
                    stats["removed_files"] += 1
                    stats["lru_evicted_files"] += 1
                    stats["reclaimed_bytes"] += size
            except (OSError, kp.KtvError) as exc:
                kp.log("缓存暂不能淘汰：%s" % exc, "警告")
        if total > cap:
            kp.log("使用中的下载缓存暂时超出容量限制，下次释放后重试", "警告")

    stats["remaining_bytes"] = max(0, total)
    return stats


def prune_temp_cache(
    cache_dir: Path,
    *,
    ttl_days: float = DEFAULT_CACHE_TTL_DAYS,
    now: float | None = None,
    protected_roots: tuple[Path, ...] = (),
) -> dict:
    """安全清理缓存目录内的过期临时文件（tmp/temp 子目录、*.tmp/*.part、过期文本哈希缓存），绝不触碰模型/台账/成品。"""
    stats = {"temp_removed_files": 0, "reclaimed_bytes": 0}
    if not cache_dir or not cache_dir.is_dir():
        return stats
    if any(r and _path_is_within(cache_dir, r) for r in protected_roots):
        return stats
    if ttl_days is None or float(ttl_days) <= 0:
        return stats

    now_ts = time.time() if now is None else float(now)
    ttl_sec = float(ttl_days) * 86400.0

    def _try_unlink(path: Path) -> None:
        if not path.is_file() or _is_protected_cache_path(path, protected_roots=protected_roots):
            return
        try:
            info = path.stat()
            if (now_ts - info.st_mtime) <= ttl_sec:
                return
            size = info.st_size
            path.unlink()
            stats["temp_removed_files"] += 1
            stats["reclaimed_bytes"] += size
        except OSError:
            pass

    # 1) cache_dir/tmp 与 cache_dir/temp 下的过期文件
    for sub_name in ("tmp", "temp"):
        sub = cache_dir / sub_name
        if not sub.is_dir() or sub.is_symlink():
            continue
        for item in list(sub.rglob("*")):
            if item.is_file():
                _try_unlink(item)
        # 清理空子目录（保留顶层 tmp/temp 目录自身无妨或一并清理空目录）
        for item in sorted((p for p in sub.rglob("*") if p.is_dir() and not p.is_symlink()), reverse=True):
            try:
                if not any(item.iterdir()):
                    item.rmdir()
            except OSError:
                pass

    # 2) cache_dir 根目录下的明确临时文件与过期哈希 JSON 缓存
    for item in list(cache_dir.iterdir()):
        if not item.is_file() or item.is_symlink():
            continue
        name = item.name
        if any(pat.search(name) for pat in _TEMP_FILE_PATTERNS) or _HEX_CACHE_JSON_RE.fullmatch(name):
            _try_unlink(item)

    return stats


def prune_cache(
    downloads_root: Path,
    cache_dir: Path | None = None,
    *,
    ttl_days: float | None = None,
    max_bytes: int | None = None,
    active: Path | None = None,
    outdir: Path | None = None,
    now: float | None = None,
) -> dict:
    """统一执行下载缓存（TTL + LRU）与中间临时目录的安全回收，严禁触碰任何成品或模型权重。"""
    eff_ttl = cache_ttl_days_from_env() if ttl_days is None else float(ttl_days)
    eff_max = cache_max_bytes_from_env() if max_bytes is None else int(max_bytes)
    protected = [HERE / "models", HERE / "output"]
    if outdir is not None:
        protected.append(Path(outdir))
    protected_roots = tuple(protected)

    dl_stats = trim_downloads(
        Path(downloads_root),
        limit=eff_max,
        active=active,
        ttl_days=eff_ttl,
        now=now,
        protected_roots=protected_roots,
    ) or {
        "removed_files": 0,
        "expired_files": 0,
        "lru_evicted_files": 0,
        "reclaimed_bytes": 0,
        "remaining_bytes": 0,
    }
    tmp_stats = prune_temp_cache(
        Path(cache_dir),
        ttl_days=eff_ttl,
        now=now,
        protected_roots=protected_roots,
    ) if cache_dir is not None else {"temp_removed_files": 0, "reclaimed_bytes": 0}

    return {
        "removed_files": int(dl_stats["removed_files"]) + int(tmp_stats["temp_removed_files"]),
        "expired_files": int(dl_stats["expired_files"]),
        "lru_evicted_files": int(dl_stats["lru_evicted_files"]),
        "temp_removed_files": int(tmp_stats["temp_removed_files"]),
        "reclaimed_bytes": int(dl_stats["reclaimed_bytes"]) + int(tmp_stats["reclaimed_bytes"]),
        "remaining_bytes": int(dl_stats["remaining_bytes"]),
        "ttl_days": eff_ttl,
        "max_bytes": eff_max,
    }


def run_song(song: str, args) -> dict:
    if args.video:
        return _run_song(song, args)
    root = Path(args.cache_downloads)
    root.mkdir(parents=True, exist_ok=True)
    # 从查缓存到渲染完毕持有下载目录锁；即使失败，也清理本次下载的超额/过期缓存。
    with kp.cache_lock(root):
        try:
            return _run_song(song, args)
        finally:
            try:
                prune_cache(
                    root,
                    cache_dir=Path(args.cache_dir) if getattr(args, "cache_dir", "") else None,
                    outdir=Path(args.outdir) if getattr(args, "outdir", "") else None,
                )
            except OSError as exc:
                kp.log("整理下载缓存失败：%s" % exc, "警告")


_UPLOAD_SECRET_RE = re.compile(
    r'("?(?:SESSDATA|bili_jct|DedeUserID(?:__ckMd5)?|access_token|refresh_token|api[_-]?key|authorization|cookie)"?\s*[:=]\s*"?)([^"\'\s,&;\r\n}]+)("?)',
    re.I,
)


def _sanitize_upload_error(exc: BaseException, limit: int = 180) -> str:
    """提取单行脱敏后的 B 站投稿报错摘要，绝不泄露 Cookie/Token。"""
    raw = _UPLOAD_SECRET_RE.sub(r"\1[REDACTED]\3", str(exc or ""))
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if any(k in ln for k in ("ResponseData", "Error:", "error:", "code:", "失败", "cookie", "Cookie")):
            return re.sub(r"\s+", " ", ln)[:limit]
    return re.sub(r"\s+", " ", lines[-1] if lines else raw)[:limit]


def _run_song(song: str, args) -> dict:
    t0 = time.time()
    args = argparse.Namespace(**vars(args))
    args.song = song
    budget = kp.ApiBudget(limit=MAX_API_CALLS)

    video, source_url, _ = resolve_video(song, args, budget)
    if re.match(r"^https?://", str(song or "").strip(), flags=re.I):
        side = Path(str(video) + ".source.json")
        if side.is_file():
            try:
                side_data = json.loads(side.read_text(encoding="utf-8"))
                song = str(side_data.get("song") or "").strip() or sanitize_title(video.stem, 60)
            except Exception:
                song = sanitize_title(video.stem, 60)
        else:
            song = sanitize_title(video.stem, 60)
        args.song = song
    if not args.video:
        trim_downloads(
            Path(args.cache_downloads),
            limit=cache_max_bytes_from_env(),
            active=video,
            ttl_days=cache_ttl_days_from_env(),
            protected_roots=(HERE / "models", HERE / "output", Path(args.outdir)),
        )

    # 每首歌独立子目录：work/source/lyrics 缓存互不干扰（同 outdir 连跑多首不会串歌）
    outdir = Path(args.outdir).expanduser() / safe_dir_name(song, 40)
    outdir.mkdir(parents=True, exist_ok=True)

    argv = ["--video", str(video), "--outdir", str(outdir)]
    argv += ["--mode", args.mode, "--asr-model", args.asr_model]
    if args.language:
        argv += ["--language", args.language]
    if args.ass_only:
        argv.append("--ass-only")
    if args.separate_vocals:
        argv.append("--separate-vocals")
    else:
        argv.append("--no-separate-vocals")
    if args.cache_dir:
        argv += ["--cache-dir", str(args.cache_dir)]
    if getattr(args, "aligner_ckpt", None):
        argv += ["--aligner-ckpt", str(args.aligner_ckpt)]
    if getattr(args, "lyrics", None):
        argv += ["--lyrics", str(args.lyrics)]
    if args.proxy:
        argv += ["--proxy", args.proxy]
    if args.cookies_from_browser:
        argv += ["--cookies-from-browser", args.cookies_from_browser]
    if args.lyrics_source != "auto":
        argv += ["--lyrics-source", args.lyrics_source]
    if args.offline_text:
        argv += ["--offline-text"]
    if getattr(args, "bilingual", False):
        argv += ["--bilingual"]
    if not getattr(args, "tail_extend", True):
        argv += ["--no-tail-extend"]
    if args.font:
        argv += ["--font", args.font]
    if args.crf is not None:
        argv += ["--crf", str(args.crf)]
    if getattr(args, "max_height", 1080) != 1080:
        argv += ["--max-height", str(args.max_height)]
    if source_url:
        argv += ["--source", source_url]
    if getattr(args, "copyright", 0):
        argv += ["--copyright", str(args.copyright)]
    argv += ["--dtime", str(args.delay_hours)]
    argv += ["--max-duration", str(args.max_duration)]
    argv += ["--", song]

    ns = kp.build_parser().parse_args(argv)

    summary = kp.pipeline(ns, budget=budget)

    if args.ass_only:
        return summary
    base_meta = dict(summary.get("bilibili_meta") or {})
    gen = None if args.offline_text else compose_meta(song, base_meta.get("title") or song, budget, args.cache_dir)
    if gen:
        base_meta["title"] = gen.get("title") or base_meta.get("title")
        if gen.get("tags"):
            base_meta["tags"] = gen["tags"]
        if gen.get("desc"):
            base_meta["desc"] = gen["desc"]

    tokens = {
        "prompt": budget.prompt_tokens,
        "completion": budget.completion_tokens,
        "cache_hit": budget.cache_hit_tokens,
        "calls": budget.calls,
    }

    # ---- 统一命名：{安全歌名}_KTV.mp4 / {安全歌名}_cover.jpg
    raw_bili_title = str(base_meta.get("title") or "").strip()
    if gen and gen.get("title"):
        title = kp.normalize_title(sanitize_title(gen["title"], 60), song, language=args.language or "")
    elif raw_bili_title:
        title = raw_bili_title[:80]
    else:
        title = kp.default_meta(song, source_url or summary.get("source") or "", language=args.language or "")["title"]
    display = args.title_hint or song
    stem = safe_name(sanitize_title(display) or song, 60)
    final_mp4 = Path(summary["output"]).with_name("%s_KTV.mp4" % stem)
    src_mp4 = Path(summary["output"])
    if src_mp4 != final_mp4:
        if final_mp4.exists():
            final_mp4.unlink()
        src_mp4.replace(final_mp4)
    cover_src = Path(summary.get("cover") or "") if summary.get("cover") else None
    final_cover = final_mp4.with_name("%s_cover.jpg" % stem)
    if cover_src and cover_src.exists():
        if final_cover.exists():
            final_cover.unlink()
        cover_src.replace(final_cover)
    else:
        final_cover = None

    meta = dict(base_meta)
    meta["title"] = title or song

    upload_result = {"uploaded": False, "upload_status": "dry_run", "reason": "dry-run（未加 --upload）"}
    resolved_source = source_url or summary.get("source") or ""
    effective_kind = args.copyright if args.copyright in (1, 2) else (2 if resolved_source else 1)
    if effective_kind == 2 and not resolved_source:
        effective_kind = 1
    ledger_path = Path(args.bili_ledger) if getattr(args, "bili_ledger", "") else bili_dedup.default_ledger_path()
    auto_upload_bili = bool(getattr(args, "auto_upload_bili", False)) and not bool(args.upload)

    if auto_upload_bili:
        skip_status, skip_reason = bili_dedup.check_auto_upload_eligibility(
            lyrics_source=summary.get("lyrics_source") or "",
            alignment=summary.get("alignment") or "",
            timeline_warnings=len(summary.get("timeline_warnings") or []),
            source_url=resolved_source,
        )
        if skip_status:
            kp.log("[自动投稿] %s" % skip_reason, "提示")
            upload_result = {"uploaded": False, "upload_status": skip_status, "reason": skip_reason}
        else:
            ledger, sync_warn = bili_dedup.sync_channel_ledger(args.biliup_cookie, ledger_path)
            if sync_warn:
                kp.log("[防重] %s" % sync_warn, "警告")
            dup = bili_dedup.find_duplicate(ledger, song=song, title=meta["title"], source_url=resolved_source)
            if dup:
                dup_label = " ".join(x for x in (dup.get("bvid"), dup.get("title")) if x)
                kp.log("[防重] 命中 B 站已有稿件（%s）：%s" % (dup.get("matched_by"), dup_label), "提示")
                upload_result = {
                    "uploaded": False,
                    "upload_status": "skipped_duplicate",
                    "reason": "跳过重复投稿（已有：%s）" % (dup_label or "频道已有同曲"),
                    "duplicate_bvid": dup.get("bvid") or "",
                    "duplicate_title": dup.get("title") or "",
                    "matched_by": dup.get("matched_by") or "",
                }
            else:
                max_daily = bili_dedup.max_daily_uploads_from_env()
                today_count = bili_dedup.count_daily_auto_uploads(ledger)
                if today_count >= max_daily:
                    reason = "今日自动投稿已达上限（%d/%d）" % (today_count, max_daily)
                    kp.log("[限流] %s，仅保留本地 MP4" % reason, "提示")
                    upload_result = {"uploaded": False, "upload_status": "skipped_daily_limit", "reason": reason}
                else:
                    scheduled_ts = bili_dedup.compute_staggered_schedule_ts(ledger, delay_hours=args.delay_hours)
                    kp.emit(
                        "upload",
                        "自动投稿 B 站（%s，定时排期 %s）"
                        % ("转载" if effective_kind == 2 else "自制",
                           time.strftime("%m-%d %H:%M", time.localtime(scheduled_ts))),
                    )
                    try:
                        res = kp.upload_to_bilibili(
                            final_mp4,
                            final_cover,
                            meta,
                            source_url=resolved_source,
                            tid=args.tid,
                            dtime=0,
                            dtime_ts=scheduled_ts,
                            cookie=args.biliup_cookie,
                            dry_run=False,
                            copyright=args.copyright,
                        )
                        actual_ts = int(res.get("scheduled_at") or scheduled_ts)
                        bvid = str(res.get("bvid") or "")
                        bili_dedup.record_local_upload(
                            ledger_path,
                            song=song,
                            title=meta["title"],
                            source_url=resolved_source,
                            bvid=bvid,
                            scheduled_at=actual_ts,
                            auto=True,
                        )
                        upload_result = {
                            **res,
                            "uploaded": True,
                            "upload_status": "uploaded",
                            "bvid": bvid,
                            "scheduled_at": actual_ts,
                        }
                    except (Exception, SystemExit) as exc:
                        detail = _sanitize_upload_error(exc)
                        kp.log("[自动投稿] B 站投稿失败（已保留本地 MP4）：%s" % detail, "警告")
                        upload_result = {
                            "uploaded": False,
                            "upload_status": "upload_failed",
                            "reason": "B 站自动投稿失败（已保留本地 MP4）",
                            "error_detail": detail,
                        }
    elif args.upload:
        ledger, sync_warn = bili_dedup.sync_channel_ledger(args.biliup_cookie, ledger_path)
        if sync_warn:
            kp.log("[防重] %s" % sync_warn, "警告")
        dup = bili_dedup.find_duplicate(ledger, song=song, title=meta["title"], source_url=resolved_source)
        if dup:
            dup_label = " ".join(x for x in (dup.get("bvid"), dup.get("title")) if x)
            kp.log("[防重] 命中 B 站已有稿件（%s）：%s" % (dup.get("matched_by"), dup_label), "提示")
            upload_result = {
                "uploaded": False,
                "upload_status": "skipped_duplicate",
                "reason": "跳过重复投稿（已有：%s）" % (dup_label or "频道已有同曲"),
                "duplicate_bvid": dup.get("bvid") or "",
                "duplicate_title": dup.get("title") or "",
                "matched_by": dup.get("matched_by") or "",
            }
        else:
            scheduled_ts = (
                bili_dedup.compute_staggered_schedule_ts(ledger, delay_hours=args.delay_hours)
                if (args.delay_hours and args.delay_hours > 0) else 0
            )
            kp.emit("upload", "biliup 投稿（%s，延时 %d 小时）" % ("转载" if effective_kind == 2 else "自制", args.delay_hours))
            res = kp.upload_to_bilibili(
                final_mp4,
                final_cover,
                meta,
                source_url=resolved_source,
                tid=args.tid,
                dtime=args.delay_hours,
                dtime_ts=scheduled_ts or None,
                cookie=args.biliup_cookie,
                dry_run=False,
                copyright=args.copyright,
            )
            actual_ts = int(res.get("scheduled_at") or scheduled_ts or 0)
            bvid = str(res.get("bvid") or "")
            bili_dedup.record_local_upload(
                ledger_path,
                song=song,
                title=meta["title"],
                source_url=resolved_source,
                bvid=bvid,
                scheduled_at=actual_ts,
                auto=False,
            )
            upload_result = {
                **res,
                "uploaded": True,
                "upload_status": "uploaded",
                "bvid": bvid,
                "scheduled_at": actual_ts,
            }
    else:
        res = kp.upload_to_bilibili(
            final_mp4,
            final_cover,
            meta,
            source_url=resolved_source,
            tid=args.tid,
            dtime=args.delay_hours,
            cookie=args.biliup_cookie,
            dry_run=True,
            copyright=args.copyright,
        )
        upload_result = {**res, "upload_status": "dry_run"}

    return {
        "ok": True,
        "song": song,
        "video_src": str(video),
        "output": str(final_mp4),
        "ass": summary.get("ass"),
        "cover": str(final_cover) if final_cover else "",
        "title": meta["title"],
        "tags": meta.get("tags") or [],
        "desc": meta.get("desc") or "",
        "source": source_url or summary.get("source") or "",
        "lines": summary.get("lines"),
        "alignment": summary.get("alignment"),
        "aligner_checkpoint": summary.get("aligner_checkpoint"),
        "lyrics_source": summary.get("lyrics_source"),
        "warnings": summary.get("warnings", []),
        "timeline_warnings": summary.get("timeline_warnings", []),
        "alignment_fallback_reason": summary.get("alignment_fallback_reason", []),
        "tail_stats": summary.get("tail_stats"),
        "elapsed_sec": round(time.time() - t0, 1),
        "api": tokens,
        "upload": upload_result,
    }


def _resolve_existing_output(target: str | Path) -> tuple[Path | None, Path | None, Path | None, Path | None, str]:
    """Locate (output_dir, mp4_path, meta_path, cover_path, error_msg) for --upload-existing without rendering."""
    raw = str(target or "").strip()
    if not raw:
        return None, None, None, None, "未提供成品目录或 MP4 路径"
    path = Path(raw).expanduser()
    if not path.exists():
        return None, None, None, None, "未找到指定的成品目录或 MP4 文件"

    mp4_path: Path | None = None
    if path.is_file():
        if not path.name.lower().endswith("_ktv.mp4") or path.stat().st_size <= 0:
            return None, None, None, None, "目标文件不是有效的非空 *_KTV.mp4 成品"
        output_dir = path.parent
        mp4_path = path
    elif path.is_dir():
        output_dir = path
        cands = [
            p for p in output_dir.iterdir()
            if p.is_file() and not p.is_symlink() and p.name.lower().endswith("_ktv.mp4") and p.stat().st_size > 0
        ]
        if not cands:
            return None, None, None, None, "目标目录中未找到有效的 *_KTV.mp4 成品"
        cands.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
        mp4_path = cands[0]
    else:
        return None, None, None, None, "目标路径无效"

    meta_path = output_dir / "work" / "meta.json"
    if not meta_path.is_file():
        alt_meta = output_dir / "meta.json"
        meta_path = alt_meta if alt_meta.is_file() else None
    if meta_path is None:
        return None, None, None, None, "目标目录缺少 work/meta.json，无法复用投稿"

    stem_base = re.sub(r"_ktv$", "", mp4_path.stem, flags=re.I)
    cover_cand = mp4_path.with_name(f"{stem_base}_cover.jpg")
    cover_path: Path | None = cover_cand if cover_cand.is_file() and cover_cand.stat().st_size > 0 else None
    if cover_path is None:
        covers = [
            p for p in output_dir.iterdir()
            if p.is_file() and not p.is_symlink() and p.name.lower().endswith("_cover.jpg") and p.stat().st_size > 0
        ]
        if covers:
            covers.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
            cover_path = covers[0]

    return output_dir, mp4_path, meta_path, cover_path, ""


def upload_existing_output(target: str | Path, args, *, now: float | None = None) -> dict:
    """Reuse an already-rendered *_KTV.mp4 + meta.json to upload directly to Bilibili (0-Token, zero re-render).

    Returns a structured dict with keys: ok, status, bvid, schedule_time, song, title, reason.
    status is one of: uploaded | scheduled | duplicate | cap_reached | missing | error.
    """
    now_ts = int(time.time() if now is None else now)
    output_dir, mp4_path, meta_path, cover_path, err = _resolve_existing_output(target)
    if err or mp4_path is None or meta_path is None:
        return {
            "ok": False,
            "status": "missing",
            "bvid": "",
            "schedule_time": 0,
            "song": "",
            "title": "",
            "reason": err or "缺少有效的 *_KTV.mp4 或 meta.json",
        }

    try:
        meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta_data, dict):
            raise ValueError("meta.json 格式无效")
    except (OSError, ValueError) as exc:
        return {
            "ok": False,
            "status": "missing",
            "bvid": "",
            "schedule_time": 0,
            "song": "",
            "title": "",
            "reason": f"读取 meta.json 失败：{exc}",
        }

    stem_base = re.sub(r"_ktv$", "", mp4_path.stem, flags=re.I)
    song = str(meta_data.get("song") or stem_base or (output_dir.name if output_dir else "")).strip()
    source_url = str(getattr(args, "source", "") or meta_data.get("source") or "").strip()
    lang = str(meta_data.get("language") or getattr(args, "language", "") or "").strip()

    if meta_data.get("aborted"):
        return {
            "ok": False,
            "status": "error",
            "bvid": "",
            "schedule_time": 0,
            "song": song,
            "title": song,
            "reason": str(meta_data.get("abort_reason") or "该成品已被熔断中止，不可投稿"),
        }

    default_bili = kp.default_meta(song, source_url, language=lang)
    bili_meta = dict(meta_data.get("bilibili") or {})
    if not str(bili_meta.get("title") or "").strip():
        bili_meta["title"] = default_bili["title"]
    bili_meta["title"] = str(bili_meta["title"]).strip()[:80]
    if not bili_meta.get("tags"):
        bili_meta["tags"] = default_bili["tags"]
    if not str(bili_meta.get("desc") or "").strip():
        bili_meta["desc"] = default_bili["desc"]

    human_approved = bool(getattr(args, "human_approved", False))
    if not human_approved:
        raw_tw = meta_data.get("timeline_warnings") or []
        tw_count = len(raw_tw) if isinstance(raw_tw, list) else int(raw_tw or 0)
        skip_status, skip_reason = bili_dedup.check_auto_upload_eligibility(
            lyrics_source=str(meta_data.get("lyrics_source") or ""),
            alignment=str(meta_data.get("alignment") or ""),
            timeline_warnings=tw_count,
            source_url=source_url,
        )
        if skip_status:
            return {
                "ok": False,
                "status": "error",
                "bvid": "",
                "schedule_time": 0,
                "song": song,
                "title": bili_meta["title"],
                "reason": f"{skip_reason}（人工验收通过后可加 --human-approved 放行）",
            }

    ledger_path = Path(args.bili_ledger) if getattr(args, "bili_ledger", "") else bili_dedup.default_ledger_path()
    ledger, sync_warn = bili_dedup.sync_channel_ledger(args.biliup_cookie, ledger_path, now=now_ts)
    if sync_warn:
        kp.log("[防重] %s" % sync_warn, "警告")

    dup = bili_dedup.find_duplicate(ledger, song=song, title=bili_meta["title"], source_url=source_url)
    if dup:
        dup_bvid = str(dup.get("bvid") or "").strip()
        dup_sched = int(dup.get("scheduled_at") or 0)
        dup_label = " ".join(x for x in (dup_bvid, dup.get("title")) if x)
        kp.log("[防重] 复用投稿命中已有稿件（%s）：%s" % (dup.get("matched_by"), dup_label), "提示")
        return {
            "ok": True,
            "status": "duplicate",
            "bvid": dup_bvid,
            "schedule_time": dup_sched,
            "song": song,
            "title": bili_meta["title"],
            "reason": "频道已收录该曲（%s），跳过重复投稿" % (dup_label or "重复稿件"),
        }

    max_daily = bili_dedup.max_daily_uploads_from_env()
    today_count = bili_dedup.count_daily_auto_uploads(ledger, now=now_ts)
    if today_count >= max_daily:
        reason = "今日投稿已达上限（%d/%d）" % (today_count, max_daily)
        kp.log("[限流] %s" % reason, "提示")
        return {
            "ok": False,
            "status": "cap_reached",
            "bvid": "",
            "schedule_time": 0,
            "song": song,
            "title": bili_meta["title"],
            "reason": reason,
        }

    scheduled_ts = bili_dedup.compute_staggered_schedule_ts(
        ledger,
        delay_hours=getattr(args, "delay_hours", 3),
        now=now_ts,
    )
    effective_kind = args.copyright if getattr(args, "copyright", 0) in (1, 2) else (2 if source_url else 1)
    if effective_kind == 2 and not source_url:
        effective_kind = 1
    kp.emit(
        "upload",
        "复用本地成品投稿 B 站（%s，排期 %s）"
        % ("转载" if effective_kind == 2 else "自制", time.strftime("%m-%d %H:%M", time.localtime(scheduled_ts))),
    )
    try:
        res = kp.upload_to_bilibili(
            mp4_path,
            cover_path,
            bili_meta,
            source_url=source_url,
            tid=getattr(args, "tid", 130),
            dtime=0,
            dtime_ts=scheduled_ts,
            cookie=args.biliup_cookie,
            dry_run=False,
            copyright=getattr(args, "copyright", 0),
        )
    except (Exception, SystemExit) as exc:
        detail = _sanitize_upload_error(exc)
        kp.log("[复用投稿] B 站投稿失败：%s" % detail, "警告")
        return {
            "ok": False,
            "status": "error",
            "bvid": "",
            "schedule_time": 0,
            "song": song,
            "title": bili_meta["title"],
            "reason": "B 站投稿失败，请稍后重试或联系管理员",
            "error_detail": detail,
        }

    actual_ts = int(res.get("scheduled_at") or scheduled_ts or 0)
    bvid = str(res.get("bvid") or "").strip()
    if not re.fullmatch(r"BV[0-9A-Za-z]{10}", bvid):
        bvid = ""
    status = "scheduled" if actual_ts > now_ts else "uploaded"

    bili_dedup.record_local_upload(
        ledger_path,
        song=song,
        title=bili_meta["title"],
        source_url=source_url,
        bvid=bvid,
        scheduled_at=actual_ts,
        uploaded_at=now_ts,
        auto=True,
    )

    meta_data["upload"] = {
        "status": status,
        "bvid": bvid,
        "scheduled_at": actual_ts,
        "uploaded_at": now_ts,
        "human_approved": human_approved,
        "reused_existing": True,
    }
    try:
        tmp_meta = meta_path.with_suffix(meta_path.suffix + f".{os.getpid()}.tmp")
        tmp_meta.write_text(json.dumps(meta_data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_meta, meta_path)
    except OSError:
        pass

    sched_text = time.strftime("%m-%d %H:%M", time.localtime(actual_ts)) if actual_ts > now_ts else ""
    reason = f"已复用成品排期投稿（{sched_text}）" if status == "scheduled" else "已复用成品投稿成功"
    return {
        "ok": True,
        "status": status,
        "bvid": bvid,
        "schedule_time": actual_ts,
        "song": song,
        "title": bili_meta["title"],
        "reason": reason,
    }


# ---------------------------------------------------------------- 入口


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="全自动 KTV 流水线：歌名 → 出片 → 封面 → 投稿")
    p.add_argument("song", nargs="?", default="", help="歌名（批量模式可省略）")
    input_type = p.add_mutually_exclusive_group()
    input_type.add_argument("--batch", default="", help="歌单文件：每行一首歌名（# 开头为注释）")
    input_type.add_argument("--video", default="", help="本地视频：给了就跳过搜索、下载与选片调用")
    input_type.add_argument("--upload-existing", default="",
                            help="复用已生成的 KTV 成品目录或 *_KTV.mp4 直接投稿 B 站（零重新生成，保留防重/限流/错峰排期）")
    p.add_argument("--human-approved", action="store_true", default=False,
                   help="配合 --upload-existing 使用：已人工验收通过，放行纯听写源与非致命时间轴告警拦截")
    p.add_argument("--ass-only", action="store_true", help="只生成并校验 ASS")
    p.add_argument("--source", default="", help="转载来源链接（默认取选中的 MV url）")
    p.add_argument("--title-hint", default="", help="用于输出文件名与标题的歌名提示")
    p.add_argument("--outdir", default=str(HERE / "output"))
    p.add_argument("--cache-dir", default=str(HERE / ".ktv_cache"))
    p.add_argument("--cache-downloads", default=str(DEFAULT_CACHE))
    p.add_argument("--prune-cache", action="store_true",
                   help="清理过期或超限的下载缓存与中间临时文件（由 KTV_CACHE_TTL_DAYS / KTV_CACHE_MAX_GB 控制，严禁删成品与模型权重）")
    p.add_argument("--proxy", default="")
    p.add_argument("--cookies-from-browser", default="")
    p.add_argument("--max-height", type=kp.nonnegative_int, default=1080,
                   help="yt-dlp 最大分辨率高度（默认 1080；4K 传 2160，0=不限）")
    p.add_argument("--search-count", type=int, default=5)
    p.add_argument("--min-duration", type=float, default=60.0)
    p.add_argument("--max-duration", type=kp.duration_limit, default=900.0, help="候选及实际时长上限（秒），0 不限")
    p.add_argument("--mode", default="alternating")
    p.add_argument("--asr-model", default="medium")
    p.add_argument("--aligner-ckpt", type=Path,
                   help="微调 .pt 权重（未指定时 ja 优先 song-mms-v5-ja.pt，其余依次尝试 v4、v3.5、v3、v2；baseline 使用原版）")
    p.add_argument("--language", default="", help="歌词语言，如 ja / zh / en；默认自动识别")
    p.add_argument("--separate-vocals", action="store_true", default=True)
    p.add_argument("--no-separate-vocals", dest="separate_vocals", action="store_false")
    p.add_argument("--lyrics-source", default="auto", choices=["auto", "lrc", "asr"])
    p.add_argument("--lyrics", type=Path, help="UTF-8 纯文本或 LRC 歌词文件")
    p.add_argument("--offline-text", action="store_true")
    p.add_argument("--bilingual", action="store_true", default=False,
                   help="开启双语字幕副轨（默认关闭，不把译文送入声学对齐）")
    p.add_argument("--tail-extend", dest="tail_extend", action="store_true", default=True,
                   help="开启长拖音句尾 F0/谐波安全延展（默认开启）")
    p.add_argument("--no-tail-extend", dest="tail_extend", action="store_false",
                   help="关闭长拖音句尾 F0/谐波安全延展")
    p.add_argument("--font", default="SimHei")
    p.add_argument("--crf", type=int, default=None)
    p.add_argument("--upload", action="store_true", help="真的投稿（不加就是 dry-run）")
    p.add_argument("--auto-upload-bili", action="store_true",
                   help="全员点歌自动投稿 B 站（含频道防重、质量门禁、每日上限与错峰定时；失败不阻断 MP4 输出）")
    p.add_argument("--bili-ledger", default="",
                   help="B 站防重缓存/台账路径（默认 .ktv_cache/bilibili_uploaded.json，可用 KTV_BILI_LEDGER_PATH 覆盖）")
    p.add_argument("--delay-hours", "--dtime", type=kp.nonnegative_int, default=3)
    p.add_argument("--tid", type=int, default=130)
    p.add_argument("--copyright", type=int, default=0, choices=[0, 1, 2],
                   help="0=自动（有 --source → 转载2，否则自制1）、1=自制、2=转载")
    p.add_argument("--biliup-cookie", default=kp.default_biliup_cookie(),
                   help="biliup 的 cookie 文件（默认取 BILIUP_COOKIE 环境变量或项目根目录 cookies.json）")
    return p


def alignment_summary(summary):
    backend = summary.get("alignment") or "unknown"
    path = summary.get("aligner_checkpoint") if backend == "mms_fa" else None
    return {
        "backend": backend,
        "checkpoint": re.split(r"[\\/]", str(path))[-1] if path else None,
        "lyrics_source": summary.get("lyrics_source") or "unknown",
        "timeline_warnings": len(summary.get("timeline_warnings") or []),
        "local_fallbacks": len(summary.get("alignment_fallback_reason") or []) if backend == "mms_fa" else 0,
    }


def upload_summary(up: dict) -> dict:
    """Strictly whitelisted, sanitized upload status object for downstream consumers (e.g. QQ bridge)."""
    status = str(up.get("upload_status") or ("uploaded" if up.get("uploaded") else ("dry_run" if up.get("dry_run") else "unknown")))
    bvid = str(up.get("bvid") or "").strip()
    if not re.fullmatch(r"BV[0-9A-Za-z]{10}", bvid):
        bvid = ""
    dup_bvid = str(up.get("duplicate_bvid") or "").strip()
    if not re.fullmatch(r"BV[0-9A-Za-z]{10}", dup_bvid):
        dup_bvid = ""
    dup_title = re.sub(r"[\r\n]+", " ", str(up.get("duplicate_title") or "")).strip()[:80]
    scheduled_at = int(up.get("scheduled_at") or 0) if str(up.get("scheduled_at") or "").isdigit() else 0
    return {
        "status": status,
        "bvid": bvid,
        "scheduled_at": scheduled_at,
        "duplicate_bvid": dup_bvid,
        "duplicate_title": dup_title,
    }


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    kp._fix_console()

    if getattr(args, "upload_existing", ""):
        res = upload_existing_output(args.upload_existing, args)
        print(json.dumps(res, ensure_ascii=False))
        return 0 if res.get("status") in {"uploaded", "scheduled", "duplicate"} else 1

    songs = []
    if args.batch:
        for line in Path(args.batch).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                songs.append(line)
    elif args.song:
        songs.append(args.song)
    elif args.video:
        songs.append(args.title_hint or Path(args.video).stem)
    elif args.prune_cache:
        stats = prune_cache(
            Path(args.cache_downloads),
            cache_dir=Path(args.cache_dir),
            outdir=Path(args.outdir),
        )
        print(
            "【缓存清理】删除 %d 个文件（过期 %d / 超限 %d / 临时 %d），释放 %.2f MB，剩余下载缓存 %.2f MB（TTL=%g天，上限=%.2fGB）"
            % (
                stats["removed_files"],
                stats["expired_files"],
                stats["lru_evicted_files"],
                stats["temp_removed_files"],
                stats["reclaimed_bytes"] / 1048576.0,
                stats["remaining_bytes"] / 1048576.0,
                stats["ttl_days"],
                stats["max_bytes"] / float(1024**3),
            )
        )
        return 0
    else:
        print("用法：python auto_ktv.py \"歌名\" [--upload]  或  --batch songs.txt  或  --video x.mp4  或  --prune-cache")
        return 2

    if args.batch:
        if args.title_hint or args.source:
            kp.log("[提示] 批量模式已忽略全局 --title-hint / --source，避免多首歌复用同一标题或来源", "提示")
            args.title_hint = ""
            args.source = ""

    failures = []
    results = []
    log_path = Path(args.outdir) / "failures.log"
    for idx, song in enumerate(songs, 1):
        kp.log("======== [%d/%d] %s ========" % (idx, len(songs), song))
        try:
            summary = run_song(song, args)
            results.append(summary)
            print("【对齐】" + json.dumps(alignment_summary(summary), ensure_ascii=False))
            for warning in summary.get("warnings", []):
                print(warning)
            if args.ass_only:
                print("【ASS】%s" % summary["ass"])
                continue
            print("\n【成品】%s" % summary["output"])
            print("【封面】%s" % summary["cover"])
            print("【标题】%s" % summary["title"])
            print("【标签】%s" % "、".join(summary["tags"]))
            print("【简介】%s" % summary["desc"])
            api = summary["api"]
            print("【API】调用 %d 次 | prompt=%d completion=%d cache_hit=%d"
                  % (api["calls"], api["prompt"], api["completion"], api["cache_hit"]))
            up = summary["upload"]
            if up.get("cmd"):
                print("【命令】%s" % " ".join(up["cmd"]))
            print("【投稿】" + json.dumps(upload_summary(up), ensure_ascii=False))
            if up.get("error_detail"):
                print("【投稿错误】%s" % up["error_detail"])
            print("【状态】%s" % ("已投稿" if up.get("uploaded") else ("dry-run（未真正投稿）" if up.get("dry_run") else up.get("reason", ""))))
        except KeyboardInterrupt:
            raise
        except (Exception, SystemExit) as exc:  # 单首失败不中断队列
            err_msg = f"SystemExit({exc.code})" if isinstance(exc, SystemExit) else str(exc)
            kp.log("[失败] %s：%s" % (song, err_msg), "错误")
            traceback.print_exc()
            failures.append({"song": song, "error": err_msg})
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write("%s\t%s\t%s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), song, err_msg))
            except OSError:
                pass
        finally:
            kp.release_cuda_memory()

    if args.prune_cache:
        stats = prune_cache(
            Path(args.cache_downloads),
            cache_dir=Path(args.cache_dir),
            outdir=Path(args.outdir),
        )
        kp.log(
            "[缓存清理] 删除 %d 个文件，释放 %.2f MB，剩余下载缓存 %.2f MB"
            % (stats["removed_files"], stats["reclaimed_bytes"] / 1048576.0, stats["remaining_bytes"] / 1048576.0)
        )
    if failures:
        kp.log("[汇总] %d 首成功，%d 首失败（详见 %s）" % (len(results), len(failures), log_path), "警告")
        return 1
    kp.log("[汇总] 全部 %d 首完成" % len(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
