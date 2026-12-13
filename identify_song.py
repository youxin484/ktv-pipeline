#!/usr/bin/env python3
"""Zero-token song identification helper (ShazamIO audio, LRCLIB lyrics, whitelisted URLs)."""

import argparse
import asyncio
import difflib
import html
import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, urlunparse

import requests

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

VIDEO_DOMAINS = {
    "youtube.com": "youtube",
    "youtu.be": "youtube",
    "bilibili.com": "bilibili",
    "b23.tv": "bilibili",
}

MUSIC_DOMAINS = {
    "music.163.com": "netease",
    "y.music.163.com": "netease",
    "y.qq.com": "qqmusic",
    "c.y.qq.com": "qqmusic",
    "i.y.qq.com": "qqmusic",
}

ALL_ALLOWED_DOMAINS = {**VIDEO_DOMAINS, **MUSIC_DOMAINS}
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
TRACKING_QUERY_KEYS = {
    "spm_id_from", "vd_source", "share_source", "share_medium", "share_plat",
    "share_session_id", "share_tag", "share_times", "bbid", "ts", "buvid",
    "from_spmid", "is_story_h5", "mid", "plat_id", "unique_k", "up_id",
    "si", "feature", "pp", "utm_source", "utm_medium", "utm_campaign",
}


def _match_allowed_domain(hostname: str) -> tuple[str, str] | tuple[None, None]:
    host = (hostname or "").strip().lower().rstrip(".")
    if not host or host == "localhost" or host.endswith(".local") or host.endswith(".internal"):
        return None, None
    try:
        ipaddress.ip_address(host.strip("[]"))
        return None, None
    except ValueError:
        pass
    for domain, source in VIDEO_DOMAINS.items():
        if host == domain or host.endswith("." + domain):
            return "video_url", source
    for domain, source in MUSIC_DOMAINS.items():
        if host == domain or host.endswith("." + domain):
            return "music_url", source
    return None, None


def _host_resolves_public(hostname: str) -> bool:
    """Reject hostnames resolving to loopback, private, link-local, or reserved IPs."""
    try:
        infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    except OSError:
        # DNS lookup failure will be surfaced cleanly by requests if offline.
        return True
    for info in infos:
        raw_ip = info[4][0].split("%", 1)[0]
        try:
            addr = ipaddress.ip_address(raw_ip)
        except ValueError:
            return False
        if (addr.is_private or addr.is_loopback or addr.is_link_local
                or addr.is_multicast or addr.is_reserved or addr.is_unspecified):
            return False
    return True


def validate_url(url: str, *, check_dns: bool = False) -> tuple[str, str, str]:
    """Validate URL against strict domain whitelist; returns (normalized_url, kind, source)."""
    raw = str(url or "").strip()
    if not raw or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw) or len(raw) > 2048:
        raise ValueError("链接格式不合法")
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError("仅支持 http/https 链接")
    if parsed.username or parsed.password:
        raise ValueError("链接包含不支持的认证信息")
    if not parsed.hostname:
        raise ValueError("链接缺少有效域名")
    kind, source = _match_allowed_domain(parsed.hostname)
    if not kind:
        raise ValueError("仅支持 YouTube / B站 / 网易云音乐 / QQ音乐 链接")
    if check_dns and not _host_resolves_public(parsed.hostname):
        raise ValueError("目标地址解析到受限内网 IP，已拒绝")
    return raw, kind, source


def is_video_url(text: str) -> bool:
    try:
        _, kind, _ = validate_url(text)
        return kind == "video_url"
    except ValueError:
        return False


def _clean_tracking_params(url: str) -> str:
    parsed = urlparse(url)
    if not parsed.query:
        return url
    pairs = [(k, v) for k, vals in parse_qs(parsed.query, keep_blank_values=False).items()
             if k.lower() not in TRACKING_QUERY_KEYS for v in vals]
    return urlunparse(parsed._replace(query=urlencode(pairs)))


def _safe_http_get(url: str, *, timeout: float = 10.0, max_hops: int = 5) -> tuple[str, requests.Response]:
    """Perform GET while re-validating every redirect hop against the domain whitelist."""
    current = url
    headers = {"User-Agent": USER_AGENT, "Accept-Language": "zh-CN,zh;q=0.9,ja;q=0.8,en;q=0.7"}
    for _ in range(max_hops + 1):
        validate_url(current, check_dns=True)
        resp = requests.get(current, headers=headers, timeout=timeout, allow_redirects=False)
        if resp.status_code in {301, 302, 303, 307, 308} and resp.headers.get("location"):
            nxt = urljoin(current, resp.headers["location"].strip())
            resp.close()
            current = nxt
            continue
        return current, resp
    raise ValueError("重定向次数过多")


def _format_query(artist: str, title: str) -> str:
    a = " ".join(str(artist or "").split()).strip(" -–—/｜|")
    t = " ".join(str(title or "").split()).strip(" -–—/｜|")
    if a and t and a.casefold() != t.casefold():
        return f"{a} - {t}"
    return t or a


def _ffmpeg_bin() -> str:
    local = HERE / "bin" / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if local.is_file():
        return str(local)
    return os.environ.get("FFMPEG_BIN") or "ffmpeg"


def _ffprobe_bin() -> str:
    local = HERE / "bin" / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
    if local.is_file():
        return str(local)
    return os.environ.get("FFPROBE_BIN") or "ffprobe"


def _probe_duration(path: Path) -> float:
    try:
        proc = subprocess.run(
            [_ffprobe_bin(), "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=8, check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            val = float(proc.stdout.strip())
            if val > 0:
                return val
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return 0.0


def extract_middle_clip(audio_path: Path, *, clip_seconds: float = 12.0) -> Path:
    """Slice ~12s from the middle of an audio/video file to a temp WAV using bundled ffmpeg."""
    duration = _probe_duration(audio_path)
    if duration > clip_seconds + 4.0:
        start = max(0.0, (duration / 2.0) - (clip_seconds / 2.0))
    else:
        start = 0.0
    fd, tmp_name = tempfile.mkstemp(prefix="ktv-shazam-", suffix=".wav")
    os.close(fd)
    tmp_path = Path(tmp_name)
    cmd = [
        _ffmpeg_bin(), "-y", "-nostdin", "-v", "error",
        "-ss", f"{start:.3f}", "-i", str(audio_path),
        "-t", f"{clip_seconds:.3f}", "-vn", "-ac", "1", "-ar", "44100",
        "-f", "wav", str(tmp_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        if proc.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            err = (proc.stderr or "").strip()[:160]
            raise RuntimeError(f"截取音频片段失败：{err or '无音频轨'}")
        return tmp_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


async def _shazam_recognize(clip_path: Path, timeout: float = 15.0) -> dict:
    from shazamio import Shazam

    shazam = Shazam()
    try:
        return await asyncio.wait_for(shazam.recognize(str(clip_path)), timeout=timeout)
    finally:
        close_fn = getattr(shazam, "close", None)
        if callable(close_fn):
            await close_fn()
        else:
            owned = getattr(shazam, "_owned_http_client", None)
            if owned is not None and callable(getattr(owned, "close", None)):
                await owned.close()
            elif owned is not None and getattr(owned, "session", None) is not None:
                await owned.session.close()


def identify_audio(path: str | Path, *, timeout: float = 15.0) -> dict:
    audio_path = Path(path).expanduser()
    if not audio_path.is_file() or audio_path.stat().st_size == 0:
        return {"ok": False, "reason": "音频或视频文件不存在"}
    try:
        import shazamio  # noqa: F401
    except ImportError:
        return {"ok": False, "reason": "未安装 shazamio，无法听歌识曲"}

    tmp_clip = None
    try:
        tmp_clip = extract_middle_clip(audio_path, clip_seconds=12.0)
        result = asyncio.run(_shazam_recognize(tmp_clip, timeout=timeout))
    except asyncio.TimeoutError:
        return {"ok": False, "reason": "听歌识曲超时（15 秒）"}
    except Exception as exc:
        return {"ok": False, "reason": f"听歌识曲失败：{str(exc)[:120]}"}
    finally:
        if tmp_clip is not None:
            tmp_clip.unlink(missing_ok=True)

    track = result.get("track") if isinstance(result, dict) else None
    if not isinstance(track, dict):
        return {"ok": False, "reason": "未识别出原曲"}
    title = str(track.get("title") or "").strip()
    artist = str(track.get("subtitle") or "").strip()
    query = _format_query(artist, title)
    if not query:
        return {"ok": False, "reason": "未识别出原曲"}
    return {
        "ok": True,
        "kind": "song",
        "artist": artist,
        "title": title,
        "query": query,
        "source": "shazam",
    }


def _norm_lyrics_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or "")).casefold()
    s = re.sub(r"\[\d{1,2}:\d{2}(?:\.\d{1,3})?\]", " ", s)
    return "".join(ch for ch in s if ch.isalnum())


def _lyrics_match_score(snippet_norm: str, item: dict) -> float:
    if not snippet_norm:
        return 0.0
    plain = str(item.get("plainLyrics") or "")
    synced = str(item.get("syncedLyrics") or "")
    hay = _norm_lyrics_text(plain or synced)
    if not hay:
        return 0.0
    if snippet_norm in hay:
        score = 100.0
    else:
        best_ratio = 0.0
        for line in (plain or synced).splitlines():
            ln = _norm_lyrics_text(line)
            if not ln:
                continue
            r = difflib.SequenceMatcher(None, snippet_norm, ln).ratio()
            if r > best_ratio:
                best_ratio = r
        # Also evaluate sliding window similarity against joined lyrics
        win = len(snippet_norm)
        if len(hay) >= win and best_ratio < 0.85:
            matcher = difflib.SequenceMatcher(None, snippet_norm, hay)
            longest = matcher.find_longest_match(0, len(snippet_norm), 0, len(hay)).size
            best_ratio = max(best_ratio, longest / max(1, win))
        score = best_ratio * 80.0
    if item.get("instrumental"):
        score -= 40.0
    artist_s = str(item.get("artistName") or "").strip()
    track_s = str(item.get("trackName") or item.get("name") or "").strip()
    if artist_s and track_s and artist_s.casefold() == track_s.casefold():
        score -= 10.0
    if re.search(r"\b(?:mv|official|karaoke|cover)\b|「|」|【|】", artist_s, re.I):
        score -= 8.0
    dur = item.get("duration")
    if isinstance(dur, (int, float)) and 60 <= dur <= 480:
        score += 3.0
    if synced:
        score += 2.0
    return score


_COVER_TITLE_NOISE_RE = re.compile(
    r"[\(\[（【][^)\]）】]*(?:cover|翻唱|翻自|女声版|男声版|remix|dj|live|纯音乐|伴奏|吉他|钢琴)[^)\]）】]*[\)\]）】]+",
    re.I,
)


def _strip_cover_noise(title: str) -> str:
    cleaned = _COVER_TITLE_NOISE_RE.sub("", str(title or "")).strip()
    return re.sub(r"[\)\]）】]+$", "", cleaned).strip()


def _lrclib_search(query: str, *, timeout: float = 10.0) -> list[dict]:
    resp = requests.get(
        "https://lrclib.net/api/search",
        params={"q": query[:200]},
        headers={"User-Agent": "ktv-pipeline/5.0 (identify_song)"},
        timeout=timeout,
    )
    resp.raise_for_status()
    items = resp.json()
    return items if isinstance(items, list) else []


def _best_lrclib_lyric_match(snippet_norm: str, items: list[dict]) -> tuple[float, str, str] | None:
    scored = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        title = str(item.get("trackName") or item.get("name") or "").strip()
        artist = str(item.get("artistName") or "").strip()
        if not title:
            continue
        sc = _lyrics_match_score(snippet_norm, item)
        scored.append((sc, -idx, artist, title))
    if not scored:
        return None
    scored.sort(reverse=True)
    best_score, _, artist, title = scored[0]
    return best_score, artist, title


def _netease_lyrics_candidates(snippet: str, *, timeout: float = 5.0) -> list[tuple[str, str, bool]]:
    """Fallback full-text lyrics search (NetEase cloudsearch type=1006) returning (artist, clean_title, is_cover)."""
    try:
        resp = requests.post(
            "https://music.163.com/api/cloudsearch/pc",
            data={"s": snippet[:120], "type": "1006", "limit": "8", "offset": "0"},
            headers={"User-Agent": USER_AGENT, "Referer": "https://music.163.com/"},
            timeout=timeout,
        )
        resp.raise_for_status()
        songs = ((resp.json().get("result") or {}).get("songs")) or []
    except Exception:
        return []
    out = []
    for s in songs:
        if not isinstance(s, dict):
            continue
        raw_title = str(s.get("name") or "").strip()
        artists = [str(a.get("name") or "").strip() for a in (s.get("ar") or []) if isinstance(a, dict)]
        artist = " / ".join(a for a in artists if a)
        if not raw_title:
            continue
        is_cover = bool(_COVER_TITLE_NOISE_RE.search(raw_title) or re.search(r"\b(?:dj|cover|remix)\b", f"{artist} {raw_title}", re.I))
        clean_title = _strip_cover_noise(raw_title) or raw_title
        out.append((artist, clean_title, is_cover))
    return out


def identify_lyrics(snippet: str, *, timeout: float = 10.0) -> dict:
    raw = " ".join(str(snippet or "").split()).strip()
    snippet_norm = _norm_lyrics_text(raw)
    if len(snippet_norm) < 2:
        return {"ok": False, "reason": "歌词片段过短，请多提供几个字"}

    # 1) Direct LRCLIB search (fast path when snippet matches title/chorus)
    try:
        items = _lrclib_search(raw, timeout=min(timeout, 6.0))
    except requests.Timeout:
        return {"ok": False, "reason": "歌词搜索超时（10 秒）"}
    except Exception as exc:
        return {"ok": False, "reason": f"歌词搜索失败：{str(exc)[:120]}"}

    best = _best_lrclib_lyric_match(snippet_norm, items)
    if best and best[0] >= 60.0:
        _, artist, title = best
        return {
            "ok": True,
            "kind": "song",
            "artist": artist,
            "title": title,
            "query": _format_query(artist, title),
            "source": "lrclib",
        }

    # 2) Full-text lyrics discovery -> cross-verify canonical Artist - Title in LRCLIB
    candidates = _netease_lyrics_candidates(raw, timeout=min(timeout, 4.0))
    tried_titles = set()
    best_verified = best
    for _cand_artist, clean_title, _is_cover in candidates:
        key = clean_title.casefold()
        if not key or key in tried_titles:
            continue
        tried_titles.add(key)
        if len(tried_titles) > 2:
            break
        try:
            lrc_items = _lrclib_search(clean_title, timeout=min(timeout, 4.0))
        except Exception:
            continue
        hit = _best_lrclib_lyric_match(snippet_norm, lrc_items)
        if hit and (best_verified is None or hit[0] > best_verified[0]):
            best_verified = hit
        if best_verified and best_verified[0] >= 95.0:
            break

    if best_verified and best_verified[0] >= 36.0:
        _, artist, title = best_verified
        return {
            "ok": True,
            "kind": "song",
            "artist": artist,
            "title": title,
            "query": _format_query(artist, title),
            "source": "lrclib",
        }

    # 3) Fallback to cleanest non-cover NetEase candidate if LRCLIB had no lyrics body
    for artist, clean_title, is_cover in candidates:
        if not is_cover and clean_title:
            return {
                "ok": True,
                "kind": "song",
                "artist": artist,
                "title": clean_title,
                "query": _format_query(artist, clean_title),
                "source": "netease_lyrics",
            }
    return {"ok": False, "reason": "未在歌词库匹配到原曲"}


def _extract_meta_content(page_html: str, prop: str) -> str:
    m = re.search(
        rf'<meta[^>]+(?:property|name)\s*=\s*["\']{re.escape(prop)}["\'][^>]+content\s*=\s*["\']([^"\']+)["\']',
        page_html, flags=re.I,
    )
    if not m:
        m = re.search(
            rf'<meta[^>]+content\s*=\s*["\']([^"\']+)["\'][^>]+(?:property|name)\s*=\s*["\']{re.escape(prop)}["\']',
            page_html, flags=re.I,
        )
    return html.unescape(m.group(1)).strip() if m else ""


def _extract_html_title(page_html: str) -> str:
    m = re.search(r"<title[^>]*>(.*?)</title>", page_html, flags=re.I | re.S)
    return html.unescape(" ".join(m.group(1).split())).strip() if m else ""


def parse_music_page_metadata(page_html: str, source: str) -> tuple[str, str]:
    """Extract (artist, title) from NetEase Cloud Music or QQ Music HTML."""
    og_title = _extract_meta_content(page_html, "og:title")
    og_artist = (
        _extract_meta_content(page_html, "og:music:artist")
        or _extract_meta_content(page_html, "og:music:musician")
    )
    page_title = _extract_html_title(page_html)

    if source == "netease":
        # Typical <title>: "晴天 - 周杰伦 - 单曲 - 网易云音乐"
        m = re.match(r"^(?P<title>.+?)\s*[-–—]\s*(?P<artist>.+?)\s*[-–—]\s*(?:单曲|單曲|专辑|專輯|网易云音乐|網易雲音樂)", page_title)
        if m:
            return m.group("artist").strip(), m.group("title").strip()
        if og_title and og_artist:
            return og_artist, og_title
        # Fallback: "歌名 - 歌手 - 网易云音乐"
        cleaned = re.sub(r"\s*[-–—]\s*(?:单曲|單曲)?\s*[-–—]?\s*(?:网易云音乐|網易雲音樂).*$", "", page_title).strip()
        parts = re.split(r"\s+[-–—]\s+", cleaned, maxsplit=1)
        if len(parts) == 2:
            return parts[1].strip(), parts[0].strip()
        if og_title:
            return "", og_title
        return "", cleaned

    if source == "qqmusic":
        # Embedded JSON often contains songname & singer list
        m_name = re.search(r'"songname"\s*:\s*"([^"]+)"', page_html)
        if m_name:
            song_title = html.unescape(m_name.group(1)).strip()
            m_singers = re.search(r'"singer"\s*:\s*\[([^\]]+)\]', page_html)
            singers = re.findall(r'"name"\s*:\s*"([^"]+)"', m_singers.group(1)) if m_singers else []
            artist = " / ".join(dict.fromkeys(html.unescape(s).strip() for s in singers if s.strip()))
            if song_title:
                return artist, song_title
        # Typical <title>: "晴天 - 周杰伦 - QQ音乐-千万正版音乐海量无损曲库..."
        cleaned = re.sub(r"\s*[-–—]\s*QQ音乐.*$", "", page_title, flags=re.I).strip()
        parts = re.split(r"\s*[-–—]\s*", cleaned, maxsplit=1)
        if len(parts) == 2 and parts[0] and parts[1]:
            return parts[1].strip(), parts[0].strip()
        if og_title:
            parts2 = re.split(r"\s*[-–—]\s*", og_title, maxsplit=1)
            if len(parts2) == 2:
                return parts2[1].strip(), parts2[0].strip()
            return "", og_title
        return "", cleaned

    return "", ""


def _normalize_music_url(url: str, source: str) -> str:
    if source == "netease":
        # Convert hashbang URLs like https://music.163.com/#/song?id=186016 -> https://music.163.com/song?id=186016
        parsed = urlparse(url)
        if parsed.fragment.startswith("/song"):
            return urljoin("https://music.163.com", parsed.fragment)
        if parsed.hostname and parsed.hostname.lower().endswith("y.music.163.com"):
            m = re.search(r"id=(\d+)", parsed.query or parsed.fragment)
            if m:
                return f"https://music.163.com/song?id={m.group(1)}"
    return url


def identify_url(url: str, *, timeout: float = 10.0) -> dict:
    try:
        raw, kind, source = validate_url(url)
    except ValueError as exc:
        return {"ok": False, "reason": str(exc)}

    if kind == "video_url":
        final_url = raw
        parsed = urlparse(raw)
        if parsed.hostname and parsed.hostname.lower().rstrip(".") == "b23.tv":
            try:
                resolved, resp = _safe_http_get(raw, timeout=timeout)
                resp.close()
                final_url, kind, source = validate_url(resolved)
                if kind != "video_url":
                    return {"ok": False, "reason": "短链接跳转到了不支持的页面"}
            except Exception as exc:
                return {"ok": False, "reason": f"短链接解析失败：{str(exc)[:100]}"}
        final_url = _clean_tracking_params(final_url)
        return {
            "ok": True,
            "kind": "video_url",
            "url": final_url,
            "artist": "",
            "title": "",
            "query": final_url,
            "source": source,
        }

    # Music platform URL -> fetch metadata and extract Artist - Title
    fetch_url = _normalize_music_url(raw, source)
    try:
        final_url, resp = _safe_http_get(fetch_url, timeout=timeout)
        try:
            resp.raise_for_status()
            resp.encoding = resp.encoding or "utf-8"
            page_html = resp.text[:512_000]
        finally:
            resp.close()
        _, _, final_source = validate_url(final_url)
    except requests.Timeout:
        return {"ok": False, "reason": "音乐链接解析超时（10 秒）"}
    except Exception as exc:
        return {"ok": False, "reason": f"音乐链接解析失败：{str(exc)[:120]}"}

    artist, title = parse_music_page_metadata(page_html, final_source)
    query = _format_query(artist, title)
    if not query or query.lower() in {"网易云音乐", "qq音乐", "qq music"}:
        return {"ok": False, "reason": "未能从该音乐链接提取出歌名"}
    return {
        "ok": True,
        "kind": "music_url",
        "artist": artist,
        "title": title,
        "query": query,
        "source": final_source,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="零 Token 识曲与链接解析工具（单行 JSON 输出）")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--audio", help="本地音频或视频文件路径（截取中段 12 秒做 Shazam 识曲）")
    group.add_argument("--lyrics", help="歌词片段（免费 LRCLIB 反查原曲）")
    group.add_argument("--url", help="白名单视频/音乐链接（YouTube / B站 / 网易云 / QQ音乐）")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.audio:
        res = identify_audio(args.audio)
    elif args.lyrics:
        res = identify_lyrics(args.lyrics)
    else:
        res = identify_url(args.url)
    sys.stdout.write(json.dumps(res, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
