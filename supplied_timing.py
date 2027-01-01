"""Model-free, explicit local cue interchange. This module does not infer audio timing."""
from __future__ import annotations
import json, math
from pathlib import Path


def load_supplied_timings(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError("expected an object with duration_s and entries")
    dur = float(data["duration_s"])
    if not math.isfinite(dur) or dur <= 0:
        raise ValueError("duration_s must be finite and positive")
    entries=[]; last=0.0
    for row in data["entries"]:
        if not isinstance(row, dict): raise ValueError("each cue must be an object")
        text=str(row["text"]); trans=str(row.get("trans", "")); start=float(row["start"]); end=float(row["end"])
        if not text.strip() or any(ch in text+trans for ch in "\r\n{}\\"):
            raise ValueError("empty cue or unsafe ASS control characters")
        if not all(math.isfinite(v) for v in (start,end)) or not 0 <= last <= start < end <= dur:
            raise ValueError("invalid, overlapping or out-of-range cue")
        chars=[(float(a),float(b)) for a,b in row["chars"]]
        if len(chars)!=len(text): raise ValueError("one interval per character is required")
        x=start
        for a,b in chars:
            if not all(math.isfinite(v) for v in (a,b)) or not x <= a <= b <= end:
                raise ValueError("non-monotonic or out-of-range character interval")
            x=b
        entries.append({"text":text,"trans":trans,"start":start,"end":end,"chars":chars}); last=end
    if not entries: raise ValueError("at least one cue required")
    data["duration_s"]=dur
    return data,entries


def write_lrc(entries, path):
    def stamp(t):
        cs=round(t*100); m,rem=divmod(cs,6000);s,c=divmod(rem,100)
        return f"[{m:02d}:{s:02d}.{c:02d}]"
    Path(path).write_text("\n".join(stamp(e["start"])+e["text"] for e in entries)+"\n",encoding="utf-8")
