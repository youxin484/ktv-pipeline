"""Acoustic evidence and pacing rules shared by alignment and rendering."""

import math
import re
import unicodedata
from functools import lru_cache

import numpy as np


SMALL_KANA = "ゃゅょぁぃぅぇぉゎャュョァィゥェォヮ"
WEAK_EN_WORDS = frozenset("a an the to of in on at for and or as by from with is was be it that".split())
EN_WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")


class VocalActivityProfile:
    hop = 0.02

    def __init__(self, samples, sample_rate):
        size = max(1, round(self.hop * sample_rate))
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        padded = np.pad(samples, (0, -len(samples) % size))
        self.rms = np.sqrt(np.mean(np.square(padded.reshape(-1, size)), axis=1))
        self.hop = size / sample_rate
        self.duration = len(samples) / sample_rate

    def bounds(self, t0, t1):
        size = len(self.rms)
        lo = min(size, max(0, round(t0 / self.hop)))
        hi = min(size, max(lo, round(t1 / self.hop)))
        return lo, hi

    def p90(self, t0, t1):
        lo, hi = self.bounds(t0, t1)
        return float(np.percentile(self.rms[lo:hi], 90)) if hi > lo else 0.0

    def local_floor(self, t0, t1, ratio):
        return max(0.003, self.p90(t0, t1) * ratio)

    def silence_runs(self, t0, t1, ratio=0.14, min_dur=0.25, *, ref_p90=None):
        lo, hi = self.bounds(t0, t1)
        floor = self.local_floor(t0, t1, ratio) if ref_p90 is None else max(0.003, ref_p90 * ratio)
        quiet = self.rms[lo:hi] < floor
        edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
        return [(max(t0, (lo + a) * self.hop), min(t1, (lo + b) * self.hop))
                for a, b in zip(edges[::2], edges[1::2]) if (b - a) * self.hop >= min_dur - 1e-8]

    def active_fraction(self, t0, t1, ref_p90=None, ratio=0.15):
        lo, hi = self.bounds(t0, t1)
        floor = self.local_floor(t0, t1, ratio) if ref_p90 is None else max(0.003, ref_p90 * ratio)
        return float(np.mean(self.rms[lo:hi] >= floor)) if hi > lo else 0.0

    def voiced_bounds(self, t0, t1, ratio=0.18, *, ref_p90=None, edge_window=0.04):
        lo, hi = self.bounds(t0, t1)
        floor = self.local_floor(t0, t1, ratio) if ref_p90 is None else max(0.003, ref_p90 * ratio)
        active = self.rms[lo:hi] >= floor
        window = max(2, min(len(active), round(edge_window / self.hop)))
        if len(active) < window:
            return None
        count = np.convolve(active.astype(int), np.ones(window, dtype=int), mode="valid")
        stable = np.flatnonzero(count >= max(2, math.ceil(0.65 * window)))
        if not len(stable):
            return None
        # A short burst in the reverb suffix must not move the acoustic edge.
        begin = stable[0] + np.flatnonzero(active[stable[0]:stable[0] + window])[0]
        stop = stable[-1] + np.flatnonzero(active[stable[-1]:stable[-1] + window])[-1] + 1
        return max(t0, (lo + begin) * self.hop), min(t1, (lo + stop) * self.hop)

    def first_attack(self, lo, hi, ref_p90, silence_before=0.08, attack_dur=0.06, ratio=0.20):
        first, last = self.bounds(lo, hi)
        quiet = math.ceil(silence_before / self.hop - 1e-8)
        attack = math.ceil(attack_dur / self.hop - 1e-8)
        active = self.rms >= max(0.003, ref_p90 * ratio)
        for i in range(max(first, quiet), min(last + 1, len(active) - attack + 1)):
            if not active[i - quiet:i].any() and active[i:i + attack].all():
                return max(lo, i * self.hop)
        return None

    def centers(self, offset, hop, count):
        if not len(self.rms):
            return np.zeros(count)
        times = offset + (np.arange(count) + 0.5) * hop
        return self.rms[np.minimum(len(self.rms) - 1, (times / self.hop).astype(int))]

    def valley(self, lo, hi, target):
        first, stop = self.bounds(lo, hi)
        if first >= stop:
            return min(hi, max(lo, target))
        frame = min(range(first, stop), key=lambda i: (self.rms[i], abs(i * self.hop - target)))
        return min(hi, max(lo, frame * self.hop))


def ass_unvoiced(ch):
    return ch not in "▍❘" and unicodedata.category(ch)[0] in "CPSZ"


def ass_silent_indices(text):
    from ja_ctc import decoration_indices

    return decoration_indices(text) | {i for i, ch in enumerate(text) if ass_unvoiced(ch)}


def estimate_en_syllables(word):
    groups = len(re.findall(r"[aeiouy]+", word))
    if re.search(r"[^aeiouy]le$", word):
        return max(1, groups)
    if (word.endswith("e") or re.search(r"[^tdaeiouy]ed$", word)
            or (word.endswith("es") and not re.search(r"(?:[sxz]|ch|sh)es$", word))):
        groups -= 1
    return max(1, groups)


@lru_cache(maxsize=1)
def japanese_converter():
    try:
        import pykakasi
    except ImportError:
        return None
    return pykakasi.kakasi().convert


@lru_cache(maxsize=8192)
def phonetic_unit_weights(text, language=""):
    from ja_ctc import KANA, KANJI_RUN, alignment_text, mapped_readings, morae

    silent = ass_silent_indices(text)
    japanese = language == "ja" or (language != "zh" and KANA.search(text))
    weights = [0.0 if i in silent else (1.35 if not japanese and KANJI_RUN.fullmatch(ch) else 1.0)
               for i, ch in enumerate(text)]
    if japanese and (convert := japanese_converter()) is not None:
        cleaned, indexes = alignment_text(text)
        for reading in mapped_readings(cleaned, convert):
            glyphs = indexes[reading.start:reading.end]
            kanji = [i for i in glyphs if KANJI_RUN.fullmatch(text[i])]
            if kanji:
                literal = "".join(text[i] for i in glyphs if KANA.search(text[i]) or text[i] == "ー")
                net = len(reading.morae) - (len(morae(literal)) if literal else 0)
                for i in kanji:
                    weights[i] = max(1.0, net / len(kanji))
    for i, ch in enumerate(text):
        if ch == "ー":
            weights[i] = 0.85
        elif (i and ch in SMALL_KANA and KANA.fullmatch(text[i - 1])
              and text[i - 1] not in SMALL_KANA + "っッんン"):
            weights[i - 1], weights[i] = 0.75, 0.25
    for match in EN_WORD.finditer(text):
        word = match.group().lower().replace("'", "").replace("’", "")
        letters = [i for i in range(*match.span()) if i not in silent]
        if letters:
            budget = 0.60 if word in WEAK_EN_WORDS else 1.15 + 0.75 * (estimate_en_syllables(word) - 1)
            for i in letters:
                weights[i] = budget / len(letters)
    return tuple(weights)


def cue_units(entry, language=""):
    return max(1.0, sum(phonetic_unit_weights(entry.get("text", ""), language)))


def minimum_cue_duration(entry, language=""):
    return max(0.28, 0.085 * cue_units(entry, language))


def below_minimum(entry, language=""):
    return entry["end"] - entry["start"] < minimum_cue_duration(entry, language) - 1e-7


def collapsed(entry, language=""):
    return cue_units(entry, language) >= 3.5 and below_minimum(entry, language)


def project_char_spans(entry, *, offset=0.0):
    """Clip to the accepted cue without filling pauses or moving a clipped tail backwards."""
    if not entry.get("chars"):
        return
    cursor, end = entry["start"], entry["end"]
    chars = list(entry["chars"])
    for i, span in enumerate(chars):
        if span is None or not all(map(math.isfinite, span)):
            continue  # Preserve silent slots and leave invalid numbers visible to INV-1.
        a, b = span
        a = min(end, max(cursor, a + offset))
        cursor = min(end, max(a, b + offset))
        chars[i] = (a, cursor)
    entry["chars"] = chars


def weighted_glyph_times(text, start, end, language=""):
    weights = phonetic_unit_weights(text, language)
    total = sum(weights) or 1.0
    cursor = 0.0
    spans = []
    for weight in weights:
        a = start + (end - start) * cursor / total
        cursor += weight
        spans.append((a, min(end, start + (end - start) * cursor / total)))
    return spans


def reallocate_collapsed_runs(entries, duration, activity, references, language=""):
    """Allocate a voiced gap jointly, preserving every cue's minimum duration."""
    changed = 0
    units = [cue_units(row, language) for row in entries]
    minimum = [max(0.28, 0.085 * value) for value in units]

    def eligible(i):
        row = entries[i]
        return (row["end"] - row["start"] < 0.12 * units[i]
                or (row.get("_ctc_confidence") is not None and row["_ctc_confidence"] < 0.20))

    first = 0
    while first < len(entries):
        last = first
        if eligible(first):
            while (last + 1 < len(entries) and eligible(last + 1)
                   and entries[last + 1]["start"] - entries[last]["end"] <= 0.25):
                last += 1
        batch = entries[first:last + 1]
        if any(below_minimum(row, language) for row in batch):
            need, mass = minimum[first:last + 1], units[first:last + 1]
            left_guard = entries[first - 1]["end"] + 0.02 if first else 0.0
            right_guard = entries[last + 1]["start"] - 0.02 if last + 1 < len(entries) else duration
            left = max(left_guard, batch[0]["start"])
            if first in references:
                probe = max(left_guard, references[first] - 0.30)
                if probe < left:
                    voiced = activity.voiced_bounds(probe, left)
                    if voiced:
                        left = voiced[0]
            right = min(right_guard, left + 0.45 * sum(mass))
            # Do not reach through a separate instrumental break to pad the group.
            gaps = activity.silence_runs(batch[-1]["end"], right, min_dur=1.0)
            if gaps:
                right = min(right, gaps[0][0])
            voiced = activity.voiced_bounds(left, right)
            if voiced:
                right = voiced[1]
                silence = 0.04
                budget = right - left - silence * (last - first)
                original = sum(row["end"] - row["start"] for row in batch)
                if right - left > original + 0.35 and budget >= sum(need) - 1e-8:
                    cursor = left
                    extra = budget - sum(need)
                    for j, row in enumerate(batch):
                        if j == len(batch) - 1:
                            end = right
                        else:
                            lo = cursor + need[j]
                            hi = right - sum(need[j + 1:]) - silence * (last - first - j)
                            ref = references.get(first + j + 1)
                            target = (ref - silence if ref is not None
                                      else lo + extra * mass[j] / sum(mass[j:]))
                            target = min(hi, max(lo, target))
                            end = activity.valley(max(lo, target - 0.15), min(hi, target + 0.15), target)
                            extra = max(0, extra - (end - lo))
                        row.update(start=cursor, end=end, _timeline_reallocated=True)
                        project_char_spans(row)
                        cursor = end + silence
                        changed += 1
        first = last + 1
    return changed
