#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bili_dedup.py —— B 站频道防重复投稿、质量门禁、每日上限与错峰定时排期。

设计约束：
1. 只读读取 cookies.json（绝不打印、回显或落盘 Cookie / Token / Access Key）。
2. 优先拉取创作中心接口（含已发布、定时中、审核中稿件），接口受限时自动回退公开空间列表；
   拉取结果与本地投稿台账统一缓存在 .ktv_cache/bilibili_uploaded.json（可用 KTV_BILI_LEDGER_PATH 覆盖）。
3. 所有判定规则均为通用规则，无单曲特判，0 Token 消耗。
"""

from __future__ import annotations

import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
DEFAULT_CACHE_TTL_SEC = 1800
DEFAULT_MAX_DAILY_UPLOADS = 10
MIN_SCHEDULE_LEAD_SEC = 4 * 3600 + 300   # B 站 biliup 定时最低 4 小时 5 分
STAGGER_GAP_SEC = 30 * 60                # 相邻自动排期至少错峰 30 分钟
MAX_FETCH_PAGES = 20

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

_YT_ID_RE = re.compile(
    r"(?:youtube\.com/(?:watch\?(?:[^#]*&)?v=|shorts/|embed/|live/)|youtu\.be/)([A-Za-z0-9_-]{11})",
    re.I,
)
_BILI_BV_RE = re.compile(r"\b(BV[0-9A-Za-z]{10})\b")
_BILI_AV_RE = re.compile(r"bilibili\.com/video/(av\d+)", re.I)

_KTV_LEADING_TAG_RE = re.compile(
    r"^\s*[【\[\(（]\s*(?:KTV\s*字幕|KTV|逐字扫色|卡拉OK)[^】\]\)）]*[】\]\)）]\s*",
    re.I,
)
_KTV_SEP_SUFFIX_RE = re.compile(
    r"\s*[|｜\-—/]\s*(?:KTV|逐字|扫色|字幕|歌词|卡拉OK).*$",
    re.I,
)
_KTV_INLINE_SUFFIX_RE = re.compile(
    r"\s*(?:[【\[\(（]\s*)?(?:KTV\s*)?(?:逐字扫色|扫色\s*KTV|KTV\s*逐字|KTV\s*字幕|KTV\s*版|卡拉OK\s*字幕).*$",
    re.I,
)
_TRAILING_NOTE_RE = re.compile(
    r"\s*[【\[\(（]\s*(?:逐字扫色(?:[·・/、\s]*(?:假名注音|汉字注音|罗马音|双语字幕))?|汉字注音|假名注音|罗马音|双语字幕|中文字幕|KTV\s*字幕|官方\s*MV|Official\s*(?:Music\s*)?Video|Official\s*Audio|Lyrics?|MV)\s*[】\]\)）]\s*$",
    re.I,
)


def _env_or_dotenv(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    env_file = HERE / ".env"
    if env_file.is_file():
        try:
            for line in env_file.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                if k.strip() == name:
                    return v.strip().strip('"').strip("'")
        except OSError:
            pass
    return ""


def default_ledger_path() -> Path:
    env_path = _env_or_dotenv("KTV_BILI_LEDGER_PATH")
    if env_path:
        return Path(env_path)
    return HERE / ".ktv_cache" / "bilibili_uploaded.json"


def default_status_summary_path(ledger_path: str | Path | None = None) -> Path:
    env_path = _env_or_dotenv("KTV_BILI_STATUS_SUMMARY_PATH")
    if env_path:
        return Path(env_path)
    base = Path(ledger_path) if ledger_path else default_ledger_path()
    return base.parent / "bilibili_status_summary.json"


def max_daily_uploads_from_env(default: int = DEFAULT_MAX_DAILY_UPLOADS) -> int:
    raw = os.environ.get("KTV_BILI_MAX_DAILY_UPLOADS", "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return max(0, val)
    except ValueError:
        return default


def cache_ttl_from_env(default: int = DEFAULT_CACHE_TTL_SEC) -> int:
    raw = os.environ.get("KTV_BILI_CACHE_TTL_SEC", "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return max(0, val)
    except ValueError:
        return default


def extract_video_id(url: str) -> str:
    """Extract canonical video ID from YouTube or Bilibili URLs."""
    text = str(url or "").strip()
    if not text:
        return ""
    m = _YT_ID_RE.search(text)
    if m:
        return f"yt:{m.group(1)}"
    m = _BILI_BV_RE.search(text)
    if m:
        return f"bili:{m.group(1)}"
    m = _BILI_AV_RE.search(text)
    if m:
        return f"bili:{m.group(1).lower()}"
    return ""


def is_bilibili_source_url(url: str) -> bool:
    """Return True if the source URL points to bilibili.com or b23.tv."""
    text = str(url or "").strip()
    if not text:
        return False
    try:
        parsed = urllib.parse.urlparse(text)
        host = (parsed.hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    return (
        host == "bilibili.com"
        or host.endswith(".bilibili.com")
        or host == "b23.tv"
        or host.endswith(".b23.tv")
    )


def strip_ktv_title_suffixes(text: str) -> str:
    """Strip fixed KTV subtitle suffixes and trailing annotations from a title."""
    s = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not s:
        return ""
    s = _KTV_LEADING_TAG_RE.sub("", s)
    s = _KTV_SEP_SUFFIX_RE.sub("", s)
    s = _KTV_INLINE_SUFFIX_RE.sub("", s)
    prev = None
    while prev != s:
        prev = s
        s = _TRAILING_NOTE_RE.sub("", s).strip()
    s = re.sub(r"\s*([|｜\-—/,，、·])\s*$", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" |｜-—,，。·")


def normalize_song_key(text: str) -> str:
    """Normalize a song query or Bilibili title into a punctuation/case-insensitive key."""
    base = strip_ktv_title_suffixes(text).casefold()
    if not base:
        return ""
    return re.sub(r"[^a-z0-9\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+", "", base)


def _song_token_set(text: str) -> frozenset[str]:
    base = strip_ktv_title_suffixes(text).casefold()
    if not base:
        return frozenset()
    tokens = re.findall(r"[a-z0-9]+|[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+", base)
    return frozenset(t for t in tokens if t)


def extract_bvid_from_output(text: str) -> str:
    m = _BILI_BV_RE.search(str(text or ""))
    return m.group(1) if m else ""


def _load_bili_auth(cookie_path: str | Path | None) -> tuple[str, int]:
    """Read-only extraction of Cookie header and mid from biliup cookies.json."""
    if not cookie_path:
        return "", 0
    path = Path(cookie_path)
    if not path.is_file():
        return "", 0
    data = json.loads(path.read_text(encoding="utf-8"))
    cookies = {}
    for item in (data.get("cookie_info") or {}).get("cookies") or []:
        if isinstance(item, dict) and item.get("name") and item.get("value") is not None:
            cookies[str(item["name"])] = str(item["value"])
    cookie_header = "; ".join(f"{k}={v}" for k, v in cookies.items())
    raw_mid = (data.get("token_info") or {}).get("mid") or cookies.get("DedeUserID") or 0
    try:
        mid = int(raw_mid)
    except (TypeError, ValueError):
        mid = 0
    return cookie_header, mid


def _http_get_json(url: str, *, cookie_header: str = "", referer: str = "https://www.bilibili.com/", timeout: int = 15) -> dict:
    headers = {
        "User-Agent": _USER_AGENT,
        "Referer": referer,
        "Accept": "application/json, text/plain, */*",
    }
    if cookie_header:
        headers["Cookie"] = cookie_header
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_member_archives(cookie_header: str, *, timeout: int = 15) -> list[dict]:
    """Fetch published, scheduled, and reviewing archives from Bilibili Creative Center."""
    items: list[dict] = []
    seen_bvids: set[str] = set()
    ps = 50
    for pn in range(1, MAX_FETCH_PAGES + 1):
        url = (
            "https://member.bilibili.com/x/web/archives"
            f"?status=is_pubing,pubed,not_pubed&pn={pn}&ps={ps}"
        )
        payload = _http_get_json(url, cookie_header=cookie_header, referer="https://member.bilibili.com/", timeout=timeout)
        if int(payload.get("code", -1)) != 0:
            raise RuntimeError(f"member archives API code={payload.get('code')}")
        data = payload.get("data") or {}
        audits = data.get("arc_audits") or []
        for entry in audits:
            arc = entry.get("Archive") or {}
            bvid = str(arc.get("bvid") or "").strip()
            title = str(arc.get("title") or "").strip()
            if not title and not bvid:
                continue
            if bvid and bvid in seen_bvids:
                continue
            if bvid:
                seen_bvids.add(bvid)
            source_url = str(arc.get("source") or "").strip()
            items.append({
                "bvid": bvid,
                "title": title,
                "song_key": normalize_song_key(title),
                "source_url": source_url,
                "video_id": extract_video_id(source_url),
                "state": int(arc.get("state") or 0),
                "state_desc": str(arc.get("state_desc") or "").strip(),
                "reject_reason": str(arc.get("reject_reason") or "").strip(),
                "scheduled_at": int(arc.get("dtime") or 0),
                "uploaded_at": int(arc.get("ptime") or arc.get("ctime") or 0),
                "origin": "channel_member",
            })
        page = data.get("page") or {}
        total = int(page.get("count") or 0)
        if not audits or len(items) >= total or len(audits) < ps:
            break
    return items


def _fetch_public_space_archives(mid: int, cookie_header: str = "", *, timeout: int = 15) -> list[dict]:
    """Fallback: fetch public channel video list by mid."""
    if not mid:
        raise RuntimeError("missing mid for public space fallback")
    items: list[dict] = []
    seen_bvids: set[str] = set()
    ps = 50
    for pn in range(1, MAX_FETCH_PAGES + 1):
        url = f"https://api.bilibili.com/x/space/arc/search?mid={mid}&pn={pn}&ps={ps}&order=pubdate"
        payload = _http_get_json(url, cookie_header=cookie_header, referer=f"https://space.bilibili.com/{mid}/video", timeout=timeout)
        if int(payload.get("code", -1)) != 0:
            raise RuntimeError(f"public space API code={payload.get('code')}")
        data = payload.get("data") or {}
        vlist = ((data.get("list") or {}).get("vlist")) or []
        for v in vlist:
            bvid = str(v.get("bvid") or "").strip()
            title = str(v.get("title") or "").strip()
            if not title and not bvid:
                continue
            if bvid and bvid in seen_bvids:
                continue
            if bvid:
                seen_bvids.add(bvid)
            items.append({
                "bvid": bvid,
                "title": title,
                "song_key": normalize_song_key(title),
                "source_url": "",
                "video_id": "",
                "state": 0,
                "state_desc": "开放浏览",
                "reject_reason": "",
                "scheduled_at": 0,
                "uploaded_at": int(v.get("created") or 0),
                "origin": "channel_public",
            })
        total = int(((data.get("page") or {}).get("count")) or 0)
        if not vlist or len(items) >= total or len(vlist) < ps:
            break
    return items


def fetch_channel_archives(cookie_path: str | Path | None, *, timeout: int = 15) -> dict:
    """Fetch existing Bilibili channel archives (member center first, public space fallback)."""
    cookie_header, mid = _load_bili_auth(cookie_path)
    if not cookie_header and not mid:
        raise RuntimeError("cookies.json 未找到有效登录态")
    member_err = None
    if cookie_header:
        try:
            items = _fetch_member_archives(cookie_header, timeout=timeout)
            return {"mid": mid, "sync_source": "channel_member", "items": items}
        except Exception as exc:
            member_err = str(exc)
    try:
        items = _fetch_public_space_archives(mid, cookie_header=cookie_header, timeout=timeout)
        return {"mid": mid, "sync_source": "channel_public", "items": items}
    except Exception as exc:
        raise RuntimeError(f"频道列表拉取失败（member={member_err}; public={exc}）")


def _empty_ledger() -> dict:
    return {
        "version": 1,
        "mid": 0,
        "synced_at": 0,
        "sync_source": "",
        "channel_items": [],
        "local_uploads": [],
    }


def load_ledger(ledger_path: str | Path | None = None) -> dict:
    path = Path(ledger_path) if ledger_path else default_ledger_path()
    if not path.is_file():
        return _empty_ledger()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return _empty_ledger()
        out = _empty_ledger()
        out["mid"] = int(raw.get("mid") or 0)
        out["synced_at"] = int(raw.get("synced_at") or 0)
        out["sync_source"] = str(raw.get("sync_source") or "")
        out["channel_items"] = list(raw.get("channel_items") or [])
        out["local_uploads"] = list(raw.get("local_uploads") or [])
        return out
    except (OSError, ValueError, TypeError):
        return _empty_ledger()


def save_ledger(ledger: dict, ledger_path: str | Path | None = None) -> Path:
    path = Path(ledger_path) if ledger_path else default_ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def sync_channel_ledger(
    cookie_path: str | Path | None,
    ledger_path: str | Path | None = None,
    *,
    ttl_sec: int | None = None,
    force: bool = False,
    now: float | None = None,
    fetcher: Callable | None = None,
) -> tuple[dict, str]:
    """Load ledger and refresh remote Bilibili channel list when cache is stale."""
    now_ts = int(time.time() if now is None else now)
    ttl = cache_ttl_from_env() if ttl_sec is None else max(0, int(ttl_sec))
    ledger = load_ledger(ledger_path)

    fresh = bool(ledger["synced_at"]) and (now_ts - int(ledger["synced_at"]) < ttl) and not force
    if fresh:
        return ledger, ""

    if not cookie_path and fetcher is None:
        return ledger, "未配置 cookies.json，仅使用本地台账"

    fetch_fn = fetcher or fetch_channel_archives
    try:
        fetched = fetch_fn(cookie_path)
        ledger["mid"] = int(fetched.get("mid") or ledger.get("mid") or 0)
        ledger["synced_at"] = now_ts
        ledger["sync_source"] = str(fetched.get("sync_source") or "channel_member")
        ledger["channel_items"] = list(fetched.get("items") or [])
        save_ledger(ledger, ledger_path)
        return ledger, ""
    except Exception as exc:
        # 远端拉取失败时不丢弃本地缓存与台账
        return ledger, f"频道同步失败（保留本地缓存）：{exc}"


def _all_ledger_entries(ledger: dict) -> list[dict]:
    return list(ledger.get("channel_items") or []) + list(ledger.get("local_uploads") or [])


def find_duplicate(
    ledger: dict,
    *,
    song: str = "",
    title: str = "",
    source_url: str = "",
) -> dict | None:
    """Check if the song or source video_id already exists in channel items or local ledger."""
    cand_vid = extract_video_id(source_url)
    cand_keys = {k for k in (normalize_song_key(song), normalize_song_key(title)) if k}
    cand_token_sets = [ts for ts in (_song_token_set(song), _song_token_set(title)) if len(ts) >= 2]

    for entry in _all_ledger_entries(ledger):
        if not isinstance(entry, dict):
            continue
        entry_bvid = str(entry.get("bvid") or "").strip()
        entry_vids = {
            v for v in (
                str(entry.get("video_id") or "").strip(),
                extract_video_id(entry.get("source_url") or ""),
                f"bili:{entry_bvid}" if entry_bvid else "",
            )
            if v
        }
        if cand_vid and cand_vid in entry_vids:
            return {
                "matched_by": "video_id",
                "title": str(entry.get("title") or entry.get("song") or ""),
                "bvid": entry_bvid,
                "source_url": str(entry.get("source_url") or ""),
                "scheduled_at": int(entry.get("scheduled_at") or 0),
            }

        entry_keys = {
            k for k in (
                str(entry.get("song_key") or "").strip(),
                normalize_song_key(entry.get("title") or ""),
                normalize_song_key(entry.get("song") or ""),
            )
            if k
        }
        if cand_keys and entry_keys and (cand_keys & entry_keys):
            return {
                "matched_by": "song_key",
                "title": str(entry.get("title") or entry.get("song") or ""),
                "bvid": str(entry.get("bvid") or ""),
                "source_url": str(entry.get("source_url") or ""),
                "scheduled_at": int(entry.get("scheduled_at") or 0),
            }

        if cand_token_sets:
            entry_token_sets = [
                ts for ts in (_song_token_set(entry.get("title") or ""), _song_token_set(entry.get("song") or ""))
                if len(ts) >= 2
            ]
            if any(cts == ets for cts in cand_token_sets for ets in entry_token_sets):
                return {
                    "matched_by": "token_set",
                    "title": str(entry.get("title") or entry.get("song") or ""),
                    "bvid": str(entry.get("bvid") or ""),
                    "source_url": str(entry.get("source_url") or ""),
                    "scheduled_at": int(entry.get("scheduled_at") or 0),
                }
    return None


def check_auto_upload_eligibility(
    *,
    lyrics_source: str,
    alignment: str,
    timeline_warnings: int,
    source_url: str = "",
) -> tuple[str | None, str]:
    """Quality gate for automatic Bilibili uploads (allows bilibili.com/b23.tv sources; blocks pure ASR)."""
    _ = source_url  # 保留参数兼容旧调用，站内视频允许加完 KTV 字幕后参与自动投稿（仍受频道防重保护）
    src_norm = str(lyrics_source or "").strip().lower()
    if src_norm in {"asr", "qwen3_asr"}:
        return "skipped_quality", f"未命中歌词库（纯听写 {src_norm}），跳过自动投稿"
    if str(alignment or "").strip().lower() != "mms_fa":
        return "skipped_quality", "未使用 MMS_FA 强制对齐，跳过自动投稿"
    if int(timeline_warnings or 0) > 0:
        return "skipped_quality", f"存在时间轴告警（{int(timeline_warnings)} 处），跳过自动投稿"
    return None, ""


def count_daily_auto_uploads(ledger: dict, *, now: float | None = None) -> int:
    """Count automatic uploads made today (local calendar day)."""
    now_ts = time.time() if now is None else float(now)
    today = time.localtime(now_ts)[:3]
    count = 0
    for entry in ledger.get("local_uploads") or []:
        if not isinstance(entry, dict) or not entry.get("auto"):
            continue
        ts = int(entry.get("uploaded_at") or 0)
        if ts > 0 and time.localtime(ts)[:3] == today:
            count += 1
    return count


def compute_staggered_schedule_ts(
    ledger: dict,
    *,
    delay_hours: float = 0.0,
    now: float | None = None,
    min_lead_sec: int = MIN_SCHEDULE_LEAD_SEC,
    stagger_sec: int = STAGGER_GAP_SEC,
) -> int:
    """Compute next scheduled publish Unix timestamp (>= 4h05m from now, >= 30m after latest future slot)."""
    now_ts = int(time.time() if now is None else now)
    base_ts = max(now_ts + int(max(0.0, float(delay_hours)) * 3600.0), now_ts + int(min_lead_sec))
    future_slots = []
    for entry in _all_ledger_entries(ledger):
        if not isinstance(entry, dict):
            continue
        ts = int(entry.get("scheduled_at") or 0)
        if ts > now_ts:
            future_slots.append(ts)
    if not future_slots:
        return base_ts
    latest = max(future_slots)
    if base_ts < latest + int(stagger_sec):
        return latest + int(stagger_sec)
    return base_ts


def record_local_upload(
    ledger_path: str | Path | None,
    *,
    song: str,
    title: str,
    source_url: str = "",
    bvid: str = "",
    scheduled_at: int = 0,
    uploaded_at: int | None = None,
    auto: bool = False,
) -> dict:
    """Append a successful upload entry to the persistent local ledger."""
    ledger = load_ledger(ledger_path)
    now_ts = int(time.time() if uploaded_at is None else uploaded_at)
    entry = {
        "song": str(song or "").strip(),
        "song_key": normalize_song_key(title or song),
        "title": str(title or song or "").strip(),
        "source_url": str(source_url or "").strip(),
        "video_id": extract_video_id(source_url),
        "bvid": str(bvid or "").strip(),
        "scheduled_at": int(scheduled_at or 0),
        "uploaded_at": now_ts,
        "auto": bool(auto),
    }
    ledger["local_uploads"].append(entry)
    save_ledger(ledger, ledger_path)
    return ledger


_ABNORMAL_STATE_CODES = frozenset({-2, -3, -4, -5, -7, -8, -11, -12, -14, -16, -20, -50, -100})
_REVIEWING_STATE_CODES = frozenset({-1, -6, -9, -10, -13, -15, -30})
_ABNORMAL_DESC_KEYWORDS = (
    "退回", "锁定", "未通过", "打回", "驳回", "失败", "仅自见", "仅自己可见", "删除", "违规", "下架", "回收",
)
_REVIEWING_DESC_KEYWORDS = ("审核", "待审", "转码", "分发", "处理中")


def _clean_text_field(value: str, limit: int = 120) -> str:
    s = re.sub(r"[\x00-\x1f\x7f\r\n]+", " ", str(value or "")).strip()
    return s[:limit]


def classify_archive_status(item: dict, *, now: float | None = None) -> tuple[str, str]:
    """Classify a Bilibili archive record into published / scheduled / reviewing / abnormal + readable reason."""
    now_ts = int(time.time() if now is None else now)
    try:
        state = int(item.get("state") or 0)
    except (TypeError, ValueError):
        state = 0
    try:
        scheduled_at = int(item.get("scheduled_at") or 0)
    except (TypeError, ValueError):
        scheduled_at = 0
    state_desc = _clean_text_field(item.get("state_desc") or "", 60)
    reject_reason = _clean_text_field(item.get("reject_reason") or "", 100)

    def _combine_reason(default_label: str) -> str:
        if state_desc and reject_reason and reject_reason not in state_desc:
            return _clean_text_field(f"{state_desc}：{reject_reason}", 120)
        return _clean_text_field(reject_reason or state_desc or default_label, 120)

    if reject_reason or state in _ABNORMAL_STATE_CODES or any(k in state_desc for k in _ABNORMAL_DESC_KEYWORDS):
        return "abnormal", _combine_reason(f"状态异常(state={state})")
    if scheduled_at > now_ts or state == -40 or "定时" in state_desc:
        return "scheduled", state_desc or "定时发布"
    if state in _REVIEWING_STATE_CODES or any(k in state_desc for k in _REVIEWING_DESC_KEYWORDS):
        return "reviewing", state_desc or "审核中"
    if state == 0 or any(k in state_desc for k in ("开放浏览", "已发布", "已通过")):
        return "published", state_desc or "开放浏览"
    if state < 0:
        return "abnormal", _combine_reason(f"状态异常(state={state})")
    return "published", state_desc or "已发布"


def build_status_summary(ledger: dict, *, now: float | None = None, warning: str = "") -> dict:
    """Build a sanitized, credential-free status summary from synced channel archives."""
    now_ts = int(time.time() if now is None else now)
    counts = {"published": 0, "scheduled": 0, "reviewing": 0, "abnormal": 0}
    abnormal_items: list[dict] = []
    scheduled_items: list[dict] = []
    reviewing_items: list[dict] = []

    seen_bvids: set[str] = set()
    for entry in ledger.get("channel_items") or []:
        if not isinstance(entry, dict):
            continue
        bvid = str(entry.get("bvid") or "").strip()
        if bvid and bvid in seen_bvids:
            continue
        if bvid:
            seen_bvids.add(bvid)
        title = _clean_text_field(entry.get("title") or entry.get("song") or "", 80)
        song = _clean_text_field(strip_ktv_title_suffixes(title) or title, 60)
        bucket, reason = classify_archive_status(entry, now=now_ts)
        counts[bucket] += 1
        if bucket == "abnormal":
            abnormal_items.append({
                "bvid": bvid,
                "title": title,
                "song": song,
                "state": int(entry.get("state") or 0),
                "state_desc": _clean_text_field(entry.get("state_desc") or "", 60),
                "reject_reason": _clean_text_field(entry.get("reject_reason") or "", 100),
                "reason": reason,
                "uploaded_at": int(entry.get("uploaded_at") or 0),
            })
        elif bucket == "scheduled":
            scheduled_items.append({
                "bvid": bvid,
                "title": title,
                "song": song,
                "scheduled_at": int(entry.get("scheduled_at") or 0),
            })
        elif bucket == "reviewing":
            reviewing_items.append({
                "bvid": bvid,
                "title": title,
                "song": song,
                "state_desc": _clean_text_field(entry.get("state_desc") or reason, 60),
            })

    total = sum(counts.values())
    return {
        "version": 1,
        "synced_at": int(ledger.get("synced_at") or 0),
        "generated_at": now_ts,
        "sync_source": str(ledger.get("sync_source") or ""),
        "warning": _clean_text_field(warning, 160),
        "total": total,
        "counts": counts,
        "abnormal_items": abnormal_items,
        "scheduled_items": scheduled_items,
        "reviewing_items": reviewing_items,
    }


def save_status_summary(
    summary: dict,
    summary_path: str | Path | None = None,
    *,
    ledger_path: str | Path | None = None,
) -> Path:
    """Persist sanitized Bilibili status snapshot atomically (zero credentials/cookies)."""
    path = Path(summary_path) if summary_path else default_status_summary_path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def audit_channel_status(
    cookie_path: str | Path | None,
    ledger_path: str | Path | None = None,
    summary_path: str | Path | None = None,
    *,
    ttl_sec: int | None = None,
    force: bool = False,
    now: float | None = None,
    fetcher: Callable | None = None,
) -> dict:
    """Read-only Bilibili archive status audit reusing TTL ledger cache and writing sanitized snapshot."""
    ledger, warn = sync_channel_ledger(
        cookie_path,
        ledger_path,
        ttl_sec=ttl_sec,
        force=force,
        now=now,
        fetcher=fetcher,
    )
    summary = build_status_summary(ledger, now=now, warning=warn)
    try:
        save_status_summary(summary, summary_path, ledger_path=ledger_path)
    except OSError:
        pass
    return summary


def format_status_summary_text(summary: dict, *, max_abnormal: int = 8) -> str:
    """Format a compact, sanitized human-readable status summary."""
    counts = summary.get("counts") or {}
    total = int(summary.get("total") or 0)
    pub = int(counts.get("published") or 0)
    sch = int(counts.get("scheduled") or 0)
    rev = int(counts.get("reviewing") or 0)
    abn = int(counts.get("abnormal") or 0)
    lines = [
        f"【B站投稿状态摘要】总计 {total}（已发布 {pub} / 定时 {sch} / 审核中 {rev} / 异常 {abn}）"
    ]
    abnormal = summary.get("abnormal_items") or []
    for item in abnormal[:max_abnormal]:
        name = item.get("song") or item.get("title") or "未知稿件"
        bvid = item.get("bvid") or ""
        reason = item.get("reason") or "状态异常"
        tag = f"({bvid}) " if bvid else ""
        lines.append(f"  - ⚠ {tag}《{name}》：{reason}")
    if len(abnormal) > max_abnormal:
        lines.append(f"  … 其余 {len(abnormal) - max_abnormal} 条异常稿件已省略")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI utility for read-only syncing and inspecting the Bilibili channel dedup cache."""
    import argparse

    p = argparse.ArgumentParser(description="同步 B 站频道已投稿清单与只读状态审计（绝不投稿或删改）")
    p.add_argument("--cookie", default=str(HERE / "cookies.json"))
    p.add_argument("--ledger", default=str(default_ledger_path()))
    p.add_argument("--summary-out", default="", help="脱敏状态摘要快照输出路径（默认与台账同目录 bilibili_status_summary.json）")
    p.add_argument("--force", action="store_true", help="忽略缓存 TTL 强制重新拉取")
    p.add_argument("--status-summary", action="store_true", help="输出按已发布/定时/审核中/异常分类的只读状态摘要并写入快照")
    p.add_argument("--json", action="store_true", dest="as_json", help="以纯 JSON 格式输出（便于脚本解析）")
    p.add_argument("--check", default="", help="测试某首歌名是否命中重复")
    p.add_argument("--source", default="", help="配合 --check 测试某个原视频 URL 是否命中重复")
    args = p.parse_args(argv)

    if args.status_summary:
        summary = audit_channel_status(
            args.cookie,
            args.ledger,
            args.summary_out or None,
            force=args.force,
        )
        if args.as_json:
            print(json.dumps(summary, ensure_ascii=False))
        else:
            if summary.get("warning"):
                print(f"[警告] {summary['warning']}")
            print(format_status_summary_text(summary))
        return 0

    ledger, warn = sync_channel_ledger(args.cookie, args.ledger, force=args.force)
    if warn and not args.as_json:
        print(f"[警告] {warn}")
    print(json.dumps({
        "ledger": str(Path(args.ledger)),
        "sync_source": ledger.get("sync_source"),
        "channel_count": len(ledger.get("channel_items") or []),
        "local_uploads": len(ledger.get("local_uploads") or []),
        "synced_at": ledger.get("synced_at"),
    }, ensure_ascii=False))
    if args.check or args.source:
        dup = find_duplicate(ledger, song=args.check, title=args.check, source_url=args.source)
        print(json.dumps({"duplicate": dup}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
