"""Multilingual MMS_FA alignment with independent acoustic windows."""

import difflib
import gc
import math
import re
import statistics
import unicodedata
from collections.abc import Mapping
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ktv_timing import (VocalActivityProfile, ass_silent_indices, below_minimum, cue_units,
                        minimum_cue_duration, reallocate_collapsed_runs, weighted_glyph_times)


KANJI_RUN = re.compile(r"[\u3400-\u9fff々〆]+")
KANA = re.compile(r"[\u3041-\u30fa\uff66-\uff9f]")
SMALL_KANA = "ぁぃぅぇぉゃゅょゎゕゖ"
NUMERALS = str.maketrans("0123456789０１２３４５６７８９", "零一二三四五六七八九" * 2)
TARGET_WINDOW_MAX = 60
STALL_SECONDS = 1.5
JA_LETTER_NAMES = dict(zip(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "ee bii shii dii ii efu jii eichi ai jee kee eru emu en oo pii kyuu aaru esu tii yuu bui daburyuu ekkusu wai zetto".split(),
))
EN_DIGIT_WORDS = dict(zip(
    "0123456789",
    "zero one two three four five six seven eight nine".split(),
))


@dataclass
class Reading:
    start: int
    end: int
    morae: list[str]
    glyphs: tuple[int, ...] | None = None


EMOTICON = re.compile(
    r"(?<![A-Za-z0-9])[:;=8][-^']?(?:[DPdpoOxX](?![A-Za-z0-9])|[()/\\])"
    r"|(?<![A-Za-z0-9])[:;=8][-^](?=[DPdpoO][A-Za-z])"
)
DECORATIONS = "$★☆♡♥※"


@lru_cache(maxsize=2048)
def decoration_indices(text):
    """Index silent decoration in the displayed string, including standalone ASCII faces."""
    folded = "".join(ch if len(norm := unicodedata.normalize("NFKC", ch)) != 1 else norm for ch in text)
    indices = {i for i, ch in enumerate(folded) if ch in DECORATIONS}
    for match in EMOTICON.finditer(folded):
        indices.update(range(*match.span()))
    return frozenset(indices)


def alignment_text(text):
    silent = decoration_indices(text)
    origins = tuple(i for i in range(len(text)) if i not in silent)
    return "".join(text[i] for i in origins), origins


def remap_reading(reading, origins):
    glyphs = origins[reading.start:reading.end]
    start, end = glyphs[0], glyphs[-1] + 1
    return Reading(start, end, reading.morae, glyphs if end - start != len(glyphs) else None)


def reading_glyphs(reading):
    return reading.glyphs or range(reading.start, reading.end)


def hiragana(text):
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c
                   for c in unicodedata.normalize("NFKC", text))


def morae(text):
    return re.findall(r"[^" + SMALL_KANA + r"][" + SMALL_KANA + r"]*|[" + SMALL_KANA + r"]+", text)


def normalize_roman(text):
    return "".join(re.findall(r"[a-z']", unicodedata.normalize(
        "NFKD", text.lower().replace("’", "'").replace("ü", "v"),
    )))


def contextual_japanese_reading(surface, reading, before, after):
    if surface == "お陰":
        return "おかげ"
    if surface == "陰" and before.endswith("お"):
        return "かげ"
    if surface == "君" and re.match(r"じゃ|が|は|を|に|の|と|も|だけ|なら", after):
        return "きみ"
    return reading


def mapped_readings(text, convert):
    """Separate literal kana from kanji readings while retaining original glyph offsets."""
    normalized = text.translate(NUMERALS)
    readings = []
    cursor = 0
    for token in convert(normalized):
        surface = token["orig"]
        if not surface:
            continue
        start = normalized.find(surface, cursor)
        if start < 0:
            continue
        # pykakasi can echo the previous token at an unsupported ASR glyph.
        # Don't let that echo steal a later occurrence across sung text.
        if (start > cursor and normalized.endswith(surface, 0, cursor)
                and any(ch.isalnum() for ch in normalized[cursor:start])):
            continue
        cursor = start + len(surface)
        reading = contextual_japanese_reading(surface, hiragana(token["hira"]),
                                               normalized[:start], normalized[cursor:])
        parts = re.findall(r"[\u3400-\u9fff々〆]+|[^\u3400-\u9fff々〆]+", surface)
        pattern = "".join("(.+?)" if KANJI_RUN.fullmatch(part) else f"({re.escape(hiragana(part))})"
                          for part in parts)
        match = re.fullmatch(pattern, reading)
        if match is None:
            readings.append(Reading(start, cursor, morae(reading)))
            continue
        for part, kana in zip(parts, match.groups()):
            if KANJI_RUN.fullmatch(part):
                readings.append(Reading(start, start + len(part), morae(kana)))
            else:
                # Keep combining marks and contracted kana with the glyph they modify.
                units = re.findall(r".[\u3099\u309a\uff9e\uff9f]?", part)
                offset = start
                for unit in units:
                    hira = hiragana(unit)
                    if (hira in SMALL_KANA and readings and readings[-1].morae
                            and readings[-1].end == offset
                            and re.fullmatch(r"[\u3041-\u3096]+", readings[-1].morae[-1])):
                        readings[-1].morae[-1] += hira
                        readings[-1].end += len(unit)
                    else:
                        readings.append(Reading(offset, offset + len(unit), [hira]))
                    offset += len(unit)
            start += len(part)
    return readings


def reading_tokens(readings, convert, vocab, surface=""):
    """Assign normalized MMS token IDs to each mora, including across dictionary boundaries."""
    units = [(index, kana) for index, reading in enumerate(readings) for kana in reading.morae]
    tokens = [[] for _ in readings]
    previous = ""

    @lru_cache(maxsize=None)
    def romanize(kana):
        return "".join(item["hepburn"] for item in convert(kana)).lower()

    def latin_neighbor(index, direction):
        if not 0 <= index < len(surface):
            return False
        c = unicodedata.normalize("NFKC", surface[index])
        if c in "'’" and 0 <= index + direction < len(surface):
            c = unicodedata.normalize("NFKC", surface[index + direction])
        return bool(re.fullmatch(r"[A-Za-z]", c))

    for i, (index, kana) in enumerate(units):
        next_kana = units[i + 1][1] if i + 1 < len(units) else ""
        reading = readings[index]
        glyph = unicodedata.normalize("NFKC", surface[reading.start:reading.end])
        letter = JA_LETTER_NAMES.get(glyph)
        if (letter and len(reading.morae) == 1
                and not latin_neighbor(reading.start - 1, -1)
                and not latin_neighbor(reading.end, 1)):
            roman = letter
        elif re.fullmatch(r"[A-Za-z]", glyph):
            roman = glyph.lower()
        elif kana == "っ" and next_kana:
            following = romanize(next_kana)
            combined = romanize(kana + next_kana)
            roman = combined[:-len(following)] if following and combined.endswith(following) else romanize(kana)
        elif kana == "ー":
            roman = previous[-1:] if previous[-1:] in {"a", "e", "i", "o", "u"} else ""
        elif kana == "ん" and romanize(next_kana)[:1] in {"a", "e", "i", "o", "u", "y"}:
            roman = "n'"
        else:
            roman = romanize(kana)
        roman = normalize_roman(roman)
        ids = [vocab[c] for c in roman if c in vocab and vocab[c] != 0]
        tokens[index].append(ids)
        if ids:
            previous = roman
    return tokens


def tokenize_line(text, language, vocab, convert=None):
    """Keep original glyph indexes even when a glyph emits several CTC tokens."""
    text, origins = alignment_text(text)
    translated = text.translate(NUMERALS)
    if KANA.search(text) or (language == "ja" and (
            KANJI_RUN.search(translated) or unicodedata.normalize("NFKC", text.strip()) in JA_LETTER_NAMES)):
        if convert is None:
            import pykakasi

            convert = pykakasi.kakasi().convert
        readings = mapped_readings(text, convert)
        return ([remap_reading(reading, origins) for reading in readings],
                reading_tokens(readings, convert, vocab, text), convert)

    if KANJI_RUN.search(text) or (language == "zh" and KANJI_RUN.search(translated)):
        from pypinyin import Style, lazy_pinyin

        sounds = lazy_pinyin(translated, style=Style.NORMAL, errors=list)
        if len(sounds) != len(text):
            raise ValueError(f"拼音无法逐字回映：{text}")
    else:
        sounds = [EN_DIGIT_WORDS.get(unicodedata.normalize("NFKC", ch), ch) for ch in text]
    readings = []
    tokens = []
    for i, (glyph, sound) in enumerate(zip(text, sounds)):
        roman = normalize_roman(sound)
        if roman == "'" and not (0 < i < len(text) - 1
                                 and normalize_roman(text[i - 1]).isalpha()
                                 and normalize_roman(text[i + 1]).isalpha()):
            roman = ""
        if not roman and glyph.isalpha():
            raise ValueError(f"MMS_FA 缺少字符的罗马化：{glyph}")
        readings.append(Reading(i, i + 1, [roman]))
        tokens.append([[vocab[c] for c in roman if c in vocab]])
    return [remap_reading(reading, origins) for reading in readings], tokens, None


def project_reading(chars, reading, mora_spans, convert, surface):
    """Only split inside a dictionary block, preferring actual mora boundaries."""
    glyphs = reading_glyphs(reading)
    width = len(glyphs)
    voiced = [(kana, span) for kana, span in zip(reading.morae, mora_spans) if span is not None]
    if not voiced:
        return
    if width == 1:
        chars[reading.start] = (voiced[0][1][0], voiced[-1][1][1])
        return

    if len(voiced) >= width:
        cursor = 0
        for index in range(width):
            remaining = width - index
            glyph = surface[glyphs[index]]
            known = morae("".join(item["hira"] for item in convert(glyph.translate(NUMERALS))))
            count = (len(voiced) - cursor) // remaining
            if (remaining > 1 and 0 < len(known) <= len(voiced) - cursor - remaining + 1
                    and [kana for kana, _ in voiced[cursor:cursor + len(known)]] == known):
                count = len(known)
            chars[glyphs[index]] = (voiced[cursor][1][0], voiced[cursor + count - 1][1][1])
            cursor += count
    elif KANJI_RUN.fullmatch("".join(surface[i] for i in glyphs).translate(NUMERALS)):
        # A fused kanji word may have fewer morae than glyphs (e.g. a one-mora reading).
        start, end = voiced[0][1][0], voiced[-1][1][1]
        for index in range(width):
            chars[glyphs[index]] = (start + (end - start) * index / width,
                                            start + (end - start) * (index + 1) / width)
    else:
        # A contracted kana pair or combining mark shares the preceding glyph's sweep.
        chars[reading.start] = (voiced[0][1][0], voiced[-1][1][1])


@dataclass(frozen=True)
class AlignmentWindow:
    first_line: int
    stop_line: int
    start: float
    end: float


ANCHOR_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)*|[^\W_a-z0-9]")
EN_LEADING_INTERJECTION = re.compile(r"^\s*(?:oh|ooh|ah|uh)[,\s]+", re.I)


def anchor_tokens(text):
    clean, mapping = alignment_text(text)
    parts = [hiragana(ch).casefold().replace("’", "'") for ch in clean]
    origins = [i for i, part in zip(mapping, parts) for _ in part]
    return [(match.group(), origins[match.start()], origins[match.end() - 1] + 1)
            for match in ANCHOR_TOKEN.finditer("".join(parts))]


def match_anchor_tokens(lyrics, transcript):
    """Match ordered words, preferring the same occurrence of a repeated verse."""
    if not lyrics or not transcript:
        return []
    width = len(transcript) + 1
    previous = [0.0] * width
    trace = []
    begin, end = transcript[0][1], transcript[-1][2]
    progress = [0.65 * j / max(1, len(transcript) - 1)
                + 0.35 * (start - begin) / max(1.0, end - begin)
                for j, (_, start, _, _) in enumerate(transcript)]
    for i, token in enumerate(lyrics):
        current = [0.0] * width
        direction = bytearray(width)
        lyric_progress = i / max(1, len(lyrics) - 1)
        for j, (heard, _, _, confidence) in enumerate(transcript, 1):
            if previous[j] >= current[j - 1]:
                current[j] = previous[j]
            else:
                current[j], direction[j] = current[j - 1], 2
            distance = abs(lyric_progress - progress[j - 1])
            if token == heard and distance <= 0.28:
                score = previous[j - 1] + 1.0 + 0.15 * confidence - 1.65 * distance
                if score > current[j]:
                    current[j], direction[j] = score, 1
        previous = current
        trace.append(direction)
    pairs = []
    i, j = len(lyrics), len(transcript)
    while i and j:
        step = trace[i - 1][j]
        if step == 1:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif step == 2:
            j -= 1
        else:
            i -= 1
    return pairs[::-1]


def match_word_anchors(texts, words, glyph_guides):
    lyrics, line_tokens = [], []
    for text in texts:
        tokens = anchor_tokens(text)
        line_tokens.append(tokens)
        lyrics.extend(word for word, _, _ in tokens)
    transcript = []
    for word_index, (text, start, end, confidence) in enumerate(words):
        tokens = anchor_tokens(text)
        if end <= start or not tokens:
            continue
        # Whisper can fold an untranscribed chant into the following short word.
        if (len(tokens) == 1 and len(tokens[0][0]) <= 4 and end - start > 1.2
                and word_index + 1 < len(words) and 0 <= words[word_index + 1][1] - end < 0.12):
            start = end - 0.30
        step = (end - start) / len(tokens)
        for i, (word, _, _) in enumerate(tokens):
            a = start + i * step
            if not transcript or a > transcript[-1][1]:
                transcript.append((word, a, a + step, confidence))
    positions = dict(match_anchor_tokens(lyrics, transcript))
    starts, ends = {}, {}
    offset = 0
    for line, tokens in enumerate(line_tokens):
        matches = [(i, transcript[positions[offset + i]]) for i in range(len(tokens)) if offset + i in positions]
        offset += len(tokens)
        if len(matches) < max(2, 0.60 * len(tokens)):
            continue
        if any(b[1] - a[2] > max(1.0, (j - i) * 0.35) for (i, a), (j, b) in zip(matches, matches[1:])):
            continue
        score = len(matches) / len(tokens)
        first, first_word = matches[0]
        last, last_word = matches[-1]
        if first == 0 and first_word[3] >= 0.55:
            starts[line] = (first_word[1], score)
        if last == len(tokens) - 1 and last_word[3] >= 0.55:
            ends[line] = (last_word[2], score)
        if glyph_guides is not None:
            guide = {glyph: (a, b) for i, (_, a, b, prob) in matches if prob >= 0.40
                     for glyph in range(tokens[i][1], tokens[i][2])}
            if guide:
                glyph_guides[line] = guide
    return starts, ends


def missing_english_refrain_anchors(texts, words):
    """Detect repeated lead-vocal lines the rough transcript mostly omitted."""
    lines = [tuple(word for word, _, _ in anchor_tokens(text)) for text in texts]
    repeated = {line: count for line, count in Counter(lines).items()
                if count >= 3 and len(line) >= 3 and len(set(line)) >= 2}
    if not repeated:
        return 0
    guides = {}
    match_word_anchors(texts, words, guides)
    missing = Counter(line for i, line in enumerate(lines) if i not in guides and line in repeated)
    return sum(count for line, count in missing.items() if count >= 2 and 2 * count >= repeated[line])


def match_asr_boundaries(texts, words, convert=None, *, glyph_guides=None, language="", line_scores=None):
    """Find reliable line starts and ends in a monotonic transcript match."""
    if not words:
        return {}, {}
    if language == "en":
        return match_word_anchors(texts, words, glyph_guides)
    starts, ends, guide_scores = {}, {}, {}

    def key(text, phonetic):
        text, _ = alignment_text(text)
        text = hiragana(text).casefold()
        if phonetic:
            text = "".join(token["hira"] for token in convert(text))
        return "".join(ch for ch in text if ch.isalnum())

    for phonetic in ((False, True) if convert else (False,)):
        lyrics, owners = [], []
        for text in texts:
            clean, mapping = alignment_text(text)
            units = (mapped_readings(clean, convert) if phonetic
                     else [Reading(i, i + 1, [ch]) for i, ch in enumerate(clean)])
            letters, origins = [], []
            for unit in units:
                normalized = key("".join(unit.morae), False)
                letters.append(normalized)
                origins.extend(mapping[unit.start + i * (unit.end - unit.start) // len(normalized)]
                               for i in range(len(normalized)))
            lyrics.append("".join(letters))
            owners.append(origins)
        transcript, timings = [], []
        for text, start, end, probability in words:
            normalized = key(text, phonetic)
            if not normalized:
                continue
            transcript.append(normalized)
            step = (end - start) / len(normalized)
            for i in range(len(normalized)):
                timings.append((start + i * step, start + (i + 1) * step, probability))
        matcher = difflib.SequenceMatcher(None, "".join(lyrics), "".join(transcript), autojunk=False)
        positions = {a + i: b + i for a, b, size in matcher.get_matching_blocks()
                     for i in range(size)}
        offset = 0
        for index, line in enumerate(lyrics):
            width = len(line)
            matches = [positions.get(i) for i in range(offset, offset + width)]
            offset += width
            if width < 3:
                continue
            matched = [match for match in matches if match is not None]
            score = len(matched) / width
            if score < 0.65:
                continue
            if timings[matched[-1]][1] - timings[matched[0]][0] > max(12, width * 0.45 + 2):
                continue
            if line_scores is not None:
                line_scores[index] = max(line_scores.get(index, 0), score)
            if glyph_guides is not None and score > guide_scores.get(index, -1):
                guide = {}
                for glyph, match in zip(owners[index], matches):
                    if match is None or timings[match][2] < 0.45:
                        continue
                    begin, end, _ = timings[match]
                    guide[glyph] = (guide.get(glyph, (begin, end))[0], end)
                if guide:
                    glyph_guides[index], guide_scores[index] = guide, score
            # A repeated word alone must not become a boundary.
            for edge, output, end_index in ((matches[:3], starts, 0),
                                            (matches[-3:], ends, 1)):
                if None in edge or edge[-1] - edge[0] != 2:
                    continue
                stamp = timings[edge[-1] if end_index else edge[0]]
                if stamp[2] >= 0.55 and score > output.get(index, (None, -1))[1]:
                    output[index] = (stamp[end_index], score)
    return starts, ends


def plan_windows(line_count, starts, ends, duration, interludes):
    """Only split matched lyric boundaries in an audible vocal break."""
    candidates = []
    for i in range(1, line_count):
        if i not in starts or i - 1 not in ends:
            continue
        next_start, start_score = starts[i]
        prev_end, end_score = ends[i - 1]
        if prev_end > next_start + 0.15:
            continue
        quiet = [(a, b) for a, b in interludes
                 if (b - a >= 0.14 and
                     prev_end - 0.25 <= (a + b) / 2 <= next_start + 0.25)]
        if not quiet:
            continue
        a, b = max(quiet, key=lambda interval: interval[1] - interval[0])
        cut = (a + b) / 2
        if 0 < cut < duration:
            candidates.append((i, cut, min(start_score, end_score)))

    return split_windows(line_count, duration, candidates)


def split_windows(line_count, duration, candidates):
    windows = []
    first, start = 0, 0.0
    while duration - start > TARGET_WINDOW_MAX:
        eligible = [c for c in candidates
                    if c[0] > first and start + 30 <= c[1] <= duration - 15]
        if not eligible:
            break
        nearby = [c for c in eligible if c[1] <= start + TARGET_WINDOW_MAX]
        if nearby:
            target = start + min(45, (duration - start) / 2)
            i, cut, _ = min(nearby, key=lambda c: abs(c[1] - target) - 3 * c[2])
        else:
            i, cut, _ = min(eligible, key=lambda c: c[1])
        windows.append(AlignmentWindow(first, i, start, cut))
        first, start = i, cut
    windows.append(AlignmentWindow(first, line_count, start, duration))
    return windows


def plan_synced_windows(line_count, references, duration, quiet_spans):
    """Choose seams near the verified cue, even when ASR matched a later chorus."""
    candidates = []
    for i, stamp in references.items():
        if i == 0 or not 0 < stamp < duration:
            continue
        quiet = [(a, b) for a, b in quiet_spans if a <= stamp + 0.15 and b >= stamp - 1.5]
        if quiet:
            a, b = min(quiet, key=lambda span: abs(min(span[1], max(span[0], stamp - 0.2)) - stamp))
            seam = min(b, max(a, stamp - 0.2))
        else:
            seam = max(0, stamp - 0.35)
        if 0 < seam < duration:
            candidates.append((i, seam, 2.0 if quiet else 0.0))
    return split_windows(line_count, duration, candidates)


def load_backend():
    try:
        import torch
        import torchaudio
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "请安装同一 CPU/CUDA 源的 torch 和 torchaudio；已验证版本为 2.8.0。"
        ) from exc
    if (not hasattr(torchaudio.pipelines, "MMS_FA")
            or not all(hasattr(torchaudio.functional, name) for name in ("forced_align", "merge_tokens"))):
        raise RuntimeError(
            f"torchaudio {torchaudio.__version__} 缺少 MMS_FA 或 forced_align。"
            "请安装同一 CPU/CUDA 源的 torch==2.8.0 和 torchaudio==2.8.0。"
        )
    return torch, torchaudio, torchaudio.pipelines.MMS_FA


class AlignerCheckpointError(ValueError):
    """An explicitly selected checkpoint could not be used."""


def load_aligner_model(torch, bundle, checkpoint=None, log=print, *, enable_boundary_head=False):
    model = bundle.get_model(with_star=False)
    if checkpoint is None:
        if enable_boundary_head:
            from training.model_v3 import DualHeadMMSFA

            return DualHeadMMSFA(model)
        return model
    path = Path(checkpoint).expanduser().resolve()
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, Mapping):
            raise ValueError("checkpoint must be a state dictionary")
        if "vocab" in payload and payload["vocab"] != bundle.get_dict(star=None):
            raise ValueError("checkpoint vocabulary does not match MMS_FA")
        state = payload.get("model_state_dict", payload)
        if not isinstance(state, Mapping) or not state:
            raise ValueError("missing model_state_dict")
        meta = payload.get("meta") or {}
        version = payload.get("model_version", meta.get("model_version"))
        has_head = any(key.startswith("boundary_head.") for key in state)
        if version == "v3_dual_head":
            from training.model_v3 import DualHeadMMSFA

            if not has_head or "aux.weight" in state:
                raise ValueError("v3 checkpoint must include the MMS_FA wrapper and boundary_head weights")
            model = DualHeadMMSFA(model)
        elif has_head:
            raise ValueError("boundary_head requires model_version=v3_dual_head")
        # Also accept the bare torchaudio Wav2Vec2Model state dictionary.
        if hasattr(model, "model") and "aux.weight" in state:
            model.model.load_state_dict(state, strict=True)
        else:
            model.load_state_dict(state, strict=True)
        if enable_boundary_head and not has_head:
            from training.model_v3 import DualHeadMMSFA

            model = DualHeadMMSFA(model)
    except Exception as exc:
        raise AlignerCheckpointError(f"MMS_FA checkpoint {path}: {exc}") from exc
    log(f"MMS_FA 使用微调权重：{path}")
    if version == "v3_dual_head":
        log("MMS_FA 双头模型已启用帧级发声与词边界精修")
    return model


def emission_predictor(torch, bundle, device, log, *, checkpoint=None):
    model = load_aligner_model(torch, bundle, checkpoint, log).eval()
    dual_head = hasattr(model, "boundary_head")

    def infer(waveform, on_device):
        use_bf16 = on_device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        with torch.no_grad(), torch.autocast(on_device, dtype=torch.bfloat16, enabled=use_bf16):
            output = model.to(on_device)(waveform.to(on_device))
        ctc = output[0].float().contiguous()
        if dual_head:
            return ctc, output[2][0].float().sigmoid()
        return ctc

    def predict(waveform):
        nonlocal device
        if device == "cuda":
            try:
                return infer(waveform, "cuda")
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() and "alloc_failed" not in str(exc).lower():
                    raise
            model.cpu()
            torch.cuda.empty_cache()
            device = "cpu"
            log("MMS_FA 显存不足，回退 CPU 推理")
        return infer(waveform, "cpu")
    def close():
        nonlocal model
        if model is not None:
            try:
                model.cpu()
            except Exception:
                pass
            model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    predict.close = close
    return predict


def alignment_emissions(output):
    """Move a prediction to the CPU trellis and keep optional frame probabilities."""
    emissions, boundary = output if isinstance(output, tuple) else (output, None)
    return emissions.cpu().log_softmax(-1), boundary.cpu().tolist() if boundary is not None else None


def boundary_peaks(probabilities, channel, threshold):
    for i, frame in enumerate(probabilities):
        value = frame[channel]
        if (value >= threshold and (i == 0 or value > probabilities[i - 1][channel])
                and (i + 1 == len(probabilities) or value >= probabilities[i + 1][channel])):
            yield i


DEFAULT_ECHO_GATE_DB = -12.0
MIN_SWEEP_PAUSE = 0.06
MAX_SWEEP_PAUSE = 1.5  # The ASS timeline's limit for an internal wait.


def frame_rms(waveform, frames):
    """Measure mono PCM on the same evenly spaced frame grid as the CTC trellis."""
    import numpy as np

    samples = np.asarray(waveform).reshape(-1)
    edges = np.rint(np.linspace(0, len(samples), frames + 1)).astype(np.int64)
    energy = np.empty(len(samples) + 1, dtype=np.float64)
    energy[0] = 0
    np.cumsum(np.square(samples), dtype=np.float64, out=energy[1:])
    return np.sqrt(np.maximum(0, np.diff(energy[edges])) / np.maximum(1, np.diff(edges)))


def vocal_rms_floor(rms, start, end, offset, hop, ratio):
    if rms is None:
        return 0.0
    import numpy as np

    first = max(0, round((start - offset) / hop))
    stop = min(len(rms), max(first + 1, round((end - offset) / hop)))
    return float(np.percentile(rms[first:stop], 90)) * ratio if stop > first else 0.0


def refine_spans_with_boundary_head(spans, probabilities, seconds_per_frame, *, offset=0.0,
                                    limits=None, latest_onsets=None, active_threshold=0.5,
                                    onset_radius=0.1, rms=None, echo_gate_db=DEFAULT_ECHO_GATE_DB,
                                    max_tail_extension=4.0):
    """Adjust CTC word edges on the frame grid without crossing adjacent words."""
    if not spans or not len(probabilities):
        return list(spans)
    hop = seconds_per_frame
    frame_count = len(probabilities)
    if rms is not None and len(rms) != frame_count:
        raise ValueError("RMS and boundary probabilities must use the same frame grid")
    lo, hi = limits or (offset, offset + frame_count * hop)
    eps = 1e-8
    onset_peaks = set(boundary_peaks(probabilities, 1, 0.50))
    offset_peaks = set(boundary_peaks(probabilities, 2, 0.60))
    onsets = []
    for j, (start, end) in enumerate(spans):
        floor = max(lo, start - onset_radius, spans[j - 1][1] if j else lo)
        ceiling = min(start + onset_radius, end - 0.001,
                      latest_onsets[j] if latest_onsets is not None else hi)
        first = max(0, math.ceil((floor - offset) / hop - 0.5 - eps))
        stop = min(frame_count, math.floor((ceiling - offset) / hop - 0.5 + eps) + 1)
        best, selected = 0.0, start
        for i in range(first, stop):
            active, onset, _ = probabilities[i]
            rise = active - (probabilities[i - 1][0] if i else 0.0)
            stamp = offset + hop * (i + 0.5)
            if active >= active_threshold and (i in onset_peaks or rise >= 0.30):
                score = (onset if i in onset_peaks else 0.0) + max(0, rise) - 0.35 * abs(stamp - start) / onset_radius
                if score > best:
                    best, selected = score, stamp
        onsets.append(selected)

    refined = []
    ratio = 10 ** (echo_gate_db / 20)
    echo_frames = max(2, math.ceil(0.12 / hop - eps))
    dry_frames = max(2, math.ceil(0.06 / hop - eps))
    for j, (start, end) in enumerate(spans):
        limit = min(hi, end + max_tail_extension, onsets[j + 1] if j + 1 < len(spans) else hi)
        reference_start = max(lo, end - max(end - start, 0.12))
        floor = vocal_rms_floor(rms, reference_start, end, offset, hop, ratio)
        finish = end
        first = max(0, math.floor((end - offset) / hop + eps))
        stop = min(frame_count, math.ceil((limit - offset) / hop - eps))
        for i in range(first, stop):
            active, _, _ = probabilities[i]
            center = offset + hop * (i + 0.5)
            if active < active_threshold:
                # A transient one-frame VAD dip inside a vowel is not an end.
                if i == first or i + 1 >= stop or probabilities[i + 1][0] < active_threshold:
                    break
                continue
            if i in offset_peaks and end <= center <= limit:
                finish = center
                break
            finish = max(finish, min(limit, offset + hop * (i + 1)))
        if floor > 0 and finish > end:
            # Confirm the low-energy *suffix* before cutting back to its first
            # frame. A quiet consonant followed by more singing is not a tail.
            last = min(frame_count, math.ceil((finish - offset) / hop - eps))
            echo = last
            while echo > first and rms[echo - 1] < floor:
                echo -= 1
            if (echo >= dry_frames and echo + echo_frames <= last
                    and statistics.median(rms[echo - dry_frames:echo]) >= 2 * floor
                    and all(probabilities[i][0] > active_threshold for i in range(echo, echo + echo_frames))):
                finish = max(end, offset + echo * hop)
        refined.append((onsets[j], finish))
    return refined


def mark_sweep_pauses(entry, probabilities, rms, offset, hop, ratio):
    """Keep acoustically quiet gaps out of the preceding ASS syllable."""
    floor = vocal_rms_floor(rms, entry["start"], entry["end"], offset, hop, ratio)
    voiced = [(i, span) for i, span in enumerate(entry["chars"]) if span is not None]
    for (i, (_, end)), (_, (next_start, _)) in zip(voiced, voiced[1:]):
        if not MIN_SWEEP_PAUSE - 1e-8 <= next_start - end <= MAX_SWEEP_PAUSE:
            continue
        first = max(0, math.ceil((end - offset) / hop - 0.5 - 1e-8))
        stop = min(len(probabilities), math.ceil((next_start - offset) / hop - 0.5 - 1e-8))
        quiet = [probabilities[frame][0] < 0.5 or (floor > 0 and rms[frame] < floor)
                 for frame in range(first, stop)]
        if quiet and sum(quiet) >= 0.75 * len(quiet):
            run = 0
            for frame in quiet:
                run = run + 1 if frame else 0
                if run * hop >= MIN_SWEEP_PAUSE - 1e-8:
                    entry.setdefault("_boundary_pauses", set()).add(i)
                    break


def preserve_dry_sustain(glyph, end, limit, rms, offset, hop, echo_ratio):
    """Keep a continuous dry vowel when the boundary head peaks inside it."""
    start, ctc_end = glyph
    if rms is None or ctc_end - start < 1.20 or limit - end < 0.18:
        return end
    first = max(0, round((start - offset) / hop))
    reference_stop = min(len(rms), round((ctc_end - offset) / hop))
    if reference_stop <= first:
        return end
    floor = max(0.003, vocal_rms_floor(rms, start, ctc_end, offset, hop, max(0.35, echo_ratio)))
    if sum(rms[i] >= floor for i in range(first, reference_stop)) < 0.80 * (reference_stop - first):
        return end
    begin = max(0, math.ceil((end - offset) / hop - 1e-8))
    stop = min(len(rms), math.ceil((limit - offset) / hop - 1e-8))
    if begin >= stop or rms[begin] < floor:
        return end
    quiet = 0
    last = end
    for i in range(begin, stop):
        if rms[i] >= floor:
            quiet = 0
            last = min(limit, offset + (i + 1) * hop)
        else:
            quiet += 1
            if quiet * hop >= 0.08 - 1e-8:
                break
    return last if last - end >= 0.18 else end


def refine_entry_word_boundaries(entries, probabilities, offset, hop, limits, *, rms=None,
                                 echo_gate_db=DEFAULT_ECHO_GATE_DB, max_tail_extension=4.0):
    # Latin runs have explicit word edges. In unspaced CJK text, assign each
    # confident onset peak to at most one nearby CTC glyph edge.
    peaks = [offset + (i + 0.5) * hop for i in boundary_peaks(probabilities, 1, 0.65)]
    cjk_starts = {}
    for line, entry in enumerate(entries):
        text, chars = entry["text"], entry["chars"]
        for i in range(1, len(chars)):
            if (chars[i] is not None and chars[i - 1] is not None
                    and (KANJI_RUN.fullmatch(text[i]) or KANA.fullmatch(text[i]))
                    and (KANJI_RUN.fullmatch(text[i - 1]) or KANA.fullmatch(text[i - 1]))):
                cjk_starts[line, i] = chars[i][0]
    edges = sorted((stamp, key) for key, stamp in cjk_starts.items())
    splits = set()
    edge = 0
    for stamp in peaks:
        while edge + 1 < len(edges) and abs(edges[edge + 1][0] - stamp) < abs(edges[edge][0] - stamp):
            edge += 1
        if edges and abs(edges[edge][0] - stamp) <= 0.085:
            splits.add(edges[edge][1])

    groups = []
    for line, entry in enumerate(entries):
        text, chars = entry["text"], entry["chars"]
        silent = decoration_indices(text)
        prev = None
        for i, span in enumerate(chars):
            if span is None or i in silent or unicodedata.category(text[i]).startswith("P"):
                chars[i] = None
                continue
            if prev is None or (line, i) in splits:
                new_word = True
            else:
                between = "".join(text[k] for k in range(prev + 1, i) if k not in silent)
                latin = re.fullmatch(r"[A-Za-z0-9]", text[prev]) is not None
                new_word = (bool(between and between not in {"'", "’"})
                            or latin != bool(re.fullmatch(r"[A-Za-z0-9]", text[i])))
            if new_word:
                groups.append([entry, i, i])
            else:
                groups[-1][2] = i
            prev = i
    spans = [(entry["chars"][first][0], entry["chars"][last][1]) for entry, first, last in groups]
    refined = refine_spans_with_boundary_head(
        spans, probabilities, hop, offset=offset, limits=limits,
        latest_onsets=[entry["chars"][first][1] - 0.001 for entry, first, _ in groups],
        rms=rms, echo_gate_db=echo_gate_db, max_tail_extension=max_tail_extension,
    )
    window_end = limits[1] if limits is not None else offset + len(probabilities) * hop
    for j, ((entry, first, last), (start, end)) in enumerate(zip(groups, refined, strict=True)):
        chars = entry["chars"]
        next_onset = refined[j + 1][0] if j + 1 < len(groups) else window_end
        if max_tail_extension > 0.35 and (j + 1 == len(groups) or groups[j + 1][0] is not entry):
            limit = min(next_onset, window_end, chars[last][1] + max_tail_extension)
            end = preserve_dry_sustain(chars[last], end, limit, rms, offset, hop, 10 ** (echo_gate_db / 20))
        chars[first] = (start, chars[first][1])
        chars[last] = (chars[last][0], end)
        entry.setdefault("_boundary_word_starts", set()).add(first)
        if not entry.get("_boundary_refined"):
            entry["start"] = start
            entry["_boundary_refined"] = True
        entry["end"] = end
    for entry in entries:
        entry["_boundary_pauses"] = set()
        mark_sweep_pauses(entry, probabilities, rms, offset, hop, 10 ** (echo_gate_db / 20))


def token_time_guides(block, guides):
    token_guides = {}
    pos = 0
    for (_, readings, by_mora, _, _), guide in zip(block, guides):
        for reading, groups in zip(readings, by_mora):
            bounds = [guide[j] for j in reading_glyphs(reading) if j in guide]
            size = sum(map(len, groups))
            if bounds:
                token_guides.update((k, (bounds[0][0], bounds[-1][1])) for k in range(pos, pos + size))
            pos += size
    return token_guides


def calibrated_lrc_starts(entries, onsets=None):
    """Validate the catalog clock against the whole song or an intact opening."""
    stamps = {i: stamp for i, entry in enumerate(entries) if
              isinstance(stamp := entry.get("lrc_start"), (int, float)) and not isinstance(stamp, bool)
              and math.isfinite(stamp) and stamp >= 0}
    if len(stamps) < max(4, math.ceil(0.55 * len(entries))):
        return {}
    times = list(stamps.values())
    if any(b <= a for a, b in zip(times, times[1:])):
        return {}
    if onsets is None:
        onsets = {i: entry["start"] for i, entry in enumerate(entries)}
    evidence = [(i, onsets[i] - stamp) for i, stamp in stamps.items() if i in onsets]
    if len(evidence) < 4:
        return {}
    offset = statistics.median(residual for _, residual in evidence)
    agreed = [stamps[i] for i, residual in evidence if abs(residual - offset) <= 1.0]
    if (len(agreed) < max(4, math.ceil(0.65 * len(evidence)))
            or agreed[-1] - agreed[0] < 0.55 * (times[-1] - times[0])):
        # A wrong chorus can corrupt most of the later matches. Require
        # agreement near the opening on distinct cues spread over real time.
        opening = [(i, residual) for i, residual in evidence if i < 12]
        if len(opening) < 4:
            return {}
        offset = statistics.median(residual for _, residual in opening)
        agreed = [i for i, residual in opening if abs(residual - offset) <= 0.8]
        if (abs(offset) > 8.0 or len(agreed) < max(4, math.ceil(0.65 * len(opening))) or agreed[0] > 3
                or stamps[agreed[-1]] - stamps[agreed[0]] < 12.0):
            return {}
    return {i: stamp + offset for i, stamp in stamps.items()}


def synced_search_limits(references, duration):
    cues = list(references.items())
    limits = {}
    for k, (i, stamp) in enumerate(cues):
        if k + 1 < len(cues):
            finish = cues[k + 1][1] + 1.5
        else:
            recent = cues[max(0, k - 3):k + 1]
            gaps = [b[1] - a[1] for a, b in zip(recent, recent[1:])]
            finish = stamp + max(4, statistics.median(gaps) + 1.5) if gaps else stamp + 4
        # A long instrumental gap before the next cue must not make this
        # line eligible for a later repetition.
        limits[i] = (max(0.0, stamp - 1.5), min(duration, finish, stamp + 25.0))
    return limits


def repair_lrc_drift(entries, lyrics, duration, decode_interval, log, *, references=None,
                     activity=None, language=""):
    """Re-decode drifted runs acoustically in calibrated, neighbor-bounded windows."""
    references = calibrated_lrc_starts(entries) if references is None else references
    if not references and activity is None:
        if any(entry.get("lrc_start") is not None for entry in entries):
            log("[LRC 护栏] 多数 CTC 起音与参考时间未达成一致，保留声学时间轴")
        return
    def residual(row, stamp):
        start = row["start"]
        if activity is not None and (row.get("_ctc_confidence") or 0) < 0.15:
            voiced = activity.voiced_bounds(start, row["end"], edge_window=0.20)
            if voiced and row["end"] - voiced[0] >= minimum_cue_duration(row, language):
                start = voiced[0]
        return abs(start - stamp)

    residuals = {i: residual(entries[i], stamp) for i, stamp in references.items()}
    drifted = {i for i, residual in residuals.items()
               if residual > (1.5 if activity is not None else 2.0)
               or (activity is not None and (entries[i].get("_ctc_confidence") or 0) < 0.15
                   and residual > 0.85)}
    cramped = {i for i, row in enumerate(entries) if activity is not None and below_minimum(row, language)}
    if not (drifted or cramped):
        return
    affected = drifted | cramped
    for i in sorted(drifted):
        # A line can start on time and still spill into the following drifted line.
        j = i
        while j - 1 in references and entries[j - 1]["end"] > references[j] + 0.40:
            j -= 1
            affected.add(j)
        if i + 1 in references and 1.0 < residuals[i + 1] <= 2.0:
            if entries[i]["end"] > references[i + 1] + 0.40 or entries[i + 1]["start"] < references[i + 1]:
                affected.add(i + 1)
    if activity is not None:
        for i in sorted(affected):
            j = i
            while j > 0:
                prior = j - 1
                previous = entries[prior]
                next_is_early = j in references and entries[j]["start"] < references[j] - 0.65
                compressed_at_join = (next_is_early and entries[j]["start"] - previous["end"] <= 0.05
                                      and previous["end"] - previous["start"] < 0.12 * cue_units(previous, language))
                if (prior in cramped or compressed_at_join
                        or (j in references and entries[prior]["end"] > references[j] + 0.35)
                        or (prior in references and entries[prior]["start"] < references[prior] - 0.85)):
                    affected.add(prior)
                    j = prior
                else:
                    break
            j = i
            while j + 1 < len(entries):
                following = j + 1
                gap = entries[following]["start"] - entries[j]["end"]
                stranded = (j in cramped and j not in references and gap > 0.8
                            and activity.active_fraction(entries[j]["end"], entries[following]["start"]) >= 0.35)
                if (following in cramped or residuals.get(following, 0) > 0.65 or gap < 0 or stranded):
                    affected.add(following)
                    j = following
                else:
                    break

    groups = []
    for i in sorted(affected):
        if groups and groups[-1][-1] == i - 1:
            groups[-1].append(i)
        else:
            groups.append([i])

    counts = Counter(entry["text"] for entry in entries)
    for group in groups:
        first, last = group[0], group[-1]
        previous_rows = entries[first:last + 1]
        begin = max(0.0, references.get(first, entries[first]["start"]) - 1.5,
                    entries[first - 1]["end"] if first else 0.0)
        next_ref = next((stamp for i, stamp in references.items() if i > last), None)
        if next_ref is not None:
            finish = next_ref + 1.5
        else:
            recent = [references[i] - references[i - 1] for i in range(max(1, last - 2), last + 1)
                      if i in references and i - 1 in references]
            tail = statistics.median(recent) if recent else 2.0
            finish = (references[last] + max(tail + 1.5, entries[last]["end"] - entries[last]["start"])
                      if last in references else duration)
        finish = min(finish, duration, entries[last + 1]["start"] if last + 1 < len(entries) else duration)
        lower_bound = (sum(minimum_cue_duration(row, language) for row in previous_rows)
                       if activity is not None else 0.15)
        if finish - begin < lower_bound:
            continue
        try:
            windows = [(begin, finish)] * len(group)
            repaired = []
            # In a loop of identical phrases, one group-wide trellis can still
            # assign a whole repetition's audio to its neighbor. Give each line
            # its own slice, with slack for the calibrated lyric clock.
            if activity is None:
                repeated = any(entries[i - 2]["text"] == entries[i - 1]["text"] == entries[i]["text"]
                               for i in group[2:])
            else:
                repeated = any(counts[row["text"]] > 1 for row in previous_rows)
            if repeated and all(i in references for i in group):
                windows = []
                left = begin
                try:
                    for i in group:
                        lo = max(left, references[i] - 0.65)
                        hi = min(finish, references[i + 1] + (0.35 if activity is not None else 0.55)) if i < last else finish
                        if activity is not None and i + 1 in references:
                            hi = min(hi, references[i + 1] + 0.35)
                            center = references[i + 1]
                            attack = activity.first_attack(center - 0.35, center + 0.24,
                                                           activity.p90(center - 0.15, center + 0.45))
                            if attack is not None:
                                hi = min(hi, attack - 0.05)
                        if hi - lo < 0.15:
                            raise ValueError("refrain has no remaining acoustic search interval")
                        lower_duration = minimum_cue_duration(entries[i], language) if activity is not None else 0.30
                        row, = decode_interval(lyrics[i:i + 1], lo, hi)
                        if not accept_candidate([entries[i]], [row], lo, hi, activity, language):
                            # An isolated last few glyphs can land in the next
                            # phrase even inside an otherwise valid LRC window.
                            shortened = isolated_tail_end(row)
                            if activity is not None:
                                tear = torn_cue_end(row, activity, None)
                                if tear is not None:
                                    shortened = tear[0]
                            if shortened is not None and lo + lower_duration <= shortened < hi:
                                hi = shortened
                                row, = decode_interval(lyrics[i:i + 1], lo, hi)
                            if not accept_candidate([entries[i]], [row], lo, hi, activity, language):
                                raise ValueError("refrain candidate crosses a cue edge or adds a sweep stall")
                        if (activity is not None and row.get("_ctc_confidence") is not None
                                and row["_ctc_confidence"] < 0.20):
                            # A low-confidence repetition must not trespass past the
                            # next calibrated cue or drag silent tail bleed into it.
                            hi_tight = hi
                            if i + 1 in references and row["end"] > references[i + 1] - 0.02:
                                hi_tight = min(hi_tight, references[i + 1] - 0.02)
                            voiced = activity.voiced_bounds(row["start"], min(row["end"], hi_tight), edge_window=0.20)
                            if voiced and voiced[1] < hi_tight - 0.05:
                                hi_tight = voiced[1]
                            lo_tight = lo
                            if (i + 1 in references and row["start"] < references[i] - 0.35
                                    and row["end"] - row["start"] > (references[i + 1] - references[i]) * 1.15):
                                lo_tight = max(lo, references[i] - 0.25)
                            if (lo_tight > lo or hi_tight < hi - 0.02) and hi_tight - lo_tight >= lower_duration:
                                try:
                                    tight, = decode_interval(lyrics[i:i + 1], lo_tight, hi_tight)
                                except (ValueError, RuntimeError):
                                    tight = None
                                if tight is not None and accept_candidate(
                                    [entries[i]], [tight], lo_tight, hi_tight, activity, language
                                ):
                                    row, lo, hi = tight, lo_tight, hi_tight
                        repaired.append(row)
                        windows.append((lo, hi))
                        left = row["end"]
                except (ValueError, RuntimeError) as exc:
                    log(f"[LRC 护栏] 第 {first + 1}–{last + 1} 句逐句重对齐被拒绝：{exc}")
                    repaired = []
                if repaired and not accept_candidate(previous_rows, repaired, begin, finish, activity, language):
                    log(f"[LRC 护栏] 第 {first + 1}–{last + 1} 句逐句结果加剧断层，改用整组 CTC")
                    repaired = []
            if not repaired:
                repaired = decode_interval(lyrics[first:last + 1], begin, finish)
                windows = [(begin, finish)] * len(group)
            if not accept_candidate(previous_rows, repaired, begin, finish, activity, language):
                log(f"[LRC 护栏] 第 {first + 1}–{last + 1} 句结果越界或加剧断层，保留原对齐")
                continue
            errors = {i: residual({**entries[i], **row}, references[i])
                      for i, row in zip(group, repaired) if i in references}
            if activity is None:
                worse = any(error >= residuals[i] - 0.10 if i in drifted else error > max(2.0, residuals[i] + 0.5)
                            for i, error in errors.items())
            else:
                moved = [i for i in errors if i in drifted and i not in cramped]
                worse = (any(error > max(0.65, residuals[i] + 0.15) for i, error in errors.items())
                         or (moved and sum(residuals[i] - errors[i] for i in moved) < 0.10))
            if worse:
                log(f"[LRC 护栏] 第 {first + 1}–{last + 1} 句局部声学结果未改善，保留原对齐")
                continue
            for i, row, window in zip(group, repaired, windows):
                previous = entries[i]
                if "_ctc_raw_chars" not in row:
                    row["_ctc_raw_chars"] = row["chars"].copy()
                entries[i] = {**previous, **row,
                              "_lrc_before_repair": (previous["start"], previous["end"]),
                              "_lrc_repair_window": window}
                if activity is not None:
                    entries[i]["_timeline_group_repaired"] = True
            log(f"[LRC 护栏] 第 {first + 1}–{last + 1} 句已在 {begin:.2f}–{finish:.2f}s 重新做 CTC")
        except (ValueError, RuntimeError) as exc:
            log(f"[LRC 护栏] 第 {first + 1}–{last + 1} 句未找到局部声学路径：{exc}")


def ordered_cues(entries, start, end):
    return (all(start <= row["start"] < row["end"] <= end for row in entries)
            and all(a["end"] <= b["start"] for a, b in zip(entries, entries[1:])))


def sweep_stalls(entry):
    """Measure the overlong glyph sweeps and silent waits in ASS centiseconds."""
    chars = [(i, span) for i, span in enumerate(entry.get("chars") or []) if span is not None]
    pauses = entry.get("_boundary_pauses", ())
    stalls = {"glyph": [], "wait": []}
    limit_cs = round(STALL_SECONDS * 100)
    for j, (i, (a, b)) in enumerate(chars):
        following = round((chars[j + 1][1][0] if j + 1 < len(chars) else entry.get("end", b)) * 100)
        start = round(a * 100)
        end = min(following, max(start, round(b * 100))) if i in pauses else following
        if end - start > limit_cs:
            stalls["glyph"].append((start, end))
        if following - end > limit_cs:
            stalls["wait"].append((end, following))
    return stalls


def safe_local_cues(original, corrected, start, end):
    """Commit only an ordered candidate inside its neighbors' acoustic bounds."""
    if len(original) != len(corrected) or not ordered_cues(corrected, start, end):
        return False
    for before, after in zip(original, corrected):
        old = sweep_stalls(before)
        for kind, spans in sweep_stalls(after).items():
            longest = max((b - a for a, b in old[kind]), default=0)
            if len(spans) > len(old[kind]) or any(b - a > longest for a, b in spans):
                return False
    return True


def silent_sweep_stalls(entry, activity, *, audit=False):
    """Return measured dead stretches within a rendered glyph or silent wait."""
    text = entry.get("text", "")
    silent = ass_silent_indices(text)
    chars = [(i, span) for i, span in enumerate(entry.get("chars") or []) if span and i not in silent]
    pauses = entry.get("_boundary_pauses", ())
    peak = activity.p90(entry["start"], entry["end"])
    blocks = []
    for j, (i, (a, b)) in enumerate(chars):
        last = j + 1 == len(chars)
        next_i, next_span = chars[j + 1] if not last else (i, (entry["end"], 0))
        following = next_span[0]
        word = (not last and next_i == i + 1 and text[i:i + 2].isascii()
                and text[i:i + 2].isalpha())
        sung_end = b if i in pauses else following
        if not last and i in pauses and following - b > 1.5:
            blocks.append(("wait", b, following))
        span = sung_end - a
        cutoff = (0.60 if word else 1.20) if audit else (0.55 if word else (1.20 if last else 0.85))
        if span < cutoff:
            continue
        fraction = activity.active_fraction(a, sung_end, peak, ratio=0.12)
        if fraction >= 0.80 or (span <= 1.5 and fraction >= 0.45):
            continue
        noise = activity.silence_runs(a, sung_end, ratio=0.12,
                                      min_dur=1.0 if span > 1.5 else 0.45, ref_p90=peak)
        if noise:
            start, end = noise[0]
            blocks.append(("glyph", start, end))
    # A few 20 ms spikes can split one silent word into several ASS waits.
    # Measure over the word as well so this cannot bypass the acoustic check.
    timed = dict(chars)
    for word in re.finditer(r"[A-Za-z]+(?:['’][A-Za-z]+)*", text):
        spans = [timed[i] for i in range(*word.span()) if i in timed]
        if len(spans) < 2:
            continue
        a, b = spans[0][0], spans[-1][1]
        if b - a < (0.60 if audit else 0.55) or activity.active_fraction(a, b, peak, ratio=0.12) >= 0.45:
            continue
        quiet = activity.silence_runs(a, b, ratio=0.12, min_dur=0.45, ref_p90=peak)
        if quiet and not any(max(a, start) < min(b, end) for _, start, end in blocks):
            blocks.append(("glyph", *quiet[0]))
    return blocks


def accept_candidate(before, after, lo, hi, activity=None, language=""):
    if activity is None:
        return safe_local_cues(before, after, lo, hi)
    if len(before) != len(after) or not ordered_cues(after, lo, hi):
        return False
    for old, new in zip(before, after, strict=True):
        if new["end"] - new["start"] < minimum_cue_duration(old, language) - 1e-8:
            return False
        old_stalls = silent_sweep_stalls(old, activity)
        new_stalls = silent_sweep_stalls({**old, **new}, activity)
        for kind in ("wait", "glyph"):
            prior = [b - a for name, a, b in old_stalls if name == kind]
            revised = [b - a for name, a, b in new_stalls if name == kind]
            if len(revised) > len(prior) or max(revised, default=0) > max(prior, default=0) + 0.02:
                return False
        score, previous = new.get("_ctc_confidence"), old.get("_ctc_confidence")
        stamp = old.get("_lrc_reference")
        drift_improved = (stamp is not None and abs(old["start"] - stamp) - abs(new["start"] - stamp) >= 0.5)
        if (score is not None and previous is not None and score < 0.05 and score < previous * 0.40
                and not drift_improved and len(new_stalls) >= len(old_stalls)):
            return False
    return True


def local_reason(exc, first, stop, start, end):
    return {"type": type(exc).__name__, "line": first + 1, "last_line": stop,
            "start": round(start, 3), "end": round(end, 3), "message": str(exc)[:240]}


def estimated_cues(rows, begin, end, language, activity, reason):
    """Only the failed interval gets approximate timing. Never move its neighbors."""
    weights = [cue_units(row, language) for row in rows]
    span, mass = end - begin, sum(weights)
    out = []
    for i, (row, weight) in enumerate(zip(rows, weights)):
        left = begin + span * sum(weights[:i]) / mass
        right = end if i == len(rows) - 1 else begin + span * sum(weights[:i+1]) / mass
        voiced = activity.voiced_bounds(left, right) if activity is not None else None
        if voiced and voiced[1] - voiced[0] >= minimum_cue_duration(row, language):
            left, right = voiced
        text = row["text"]
        silent = ass_silent_indices(text)
        chars = weighted_glyph_times(text, left, right, language)
        clean = {k: v for k, v in row.items() if not k.startswith(("_ctc_", "_boundary_"))}
        out.append({**clean, "start": left, "end": right, "_word_timed": False,
                    "chars": [None if j in silent else pair for j, pair in enumerate(chars)],
                    "_timing_fallback": True, "_alignment_fallback": reason})
    return out


def repair_cue_order(entries, lyrics, duration, decode_interval, log, *, references, activity=None, language="", prior=None):
    """Re-decode a conflicting run between neighboring cues in lyric order."""
    bad = {i for i, row in enumerate(entries) if not 0 <= row["start"] < row["end"] <= duration}
    for i, (a, b) in enumerate(zip(entries, entries[1:])):
        if a["end"] > b["start"]:
            bad.update((i, i + 1))
    while bad:
        first = last = min(bad)
        while last + 1 in bad:
            last += 1
        while True:
            begin = entries[first - 1]["end"] if first else 0.0
            end = entries[last + 1]["start"] if last + 1 < len(entries) else duration
            if first in references:
                begin = max(begin, references[first] - 1.5)
            if last + 1 in references:
                end = min(end, references[last + 1] + 1.5)
            if 0 <= begin < end <= duration and end - begin >= 0.15:
                break
            if first == 0 and last == len(entries) - 1:
                begin, end = 0.0, duration
                break
            # The lines immediately outside a reversal can also belong to
            # the displaced run. Find a usable bracket before re-decoding.
            first = max(0, first - 1)
            last = min(len(entries) - 1, last + 1)
        block = slice(first, last + 1)
        try:
            corrected = decode_interval(lyrics[block], begin, end)
            if not accept_candidate(entries[block], corrected, begin, end, activity, language):
                raise CtcPathError("局部 CTC 越界或产生更大断层")
        except (ValueError, IndexError, RuntimeError) as exc:
            reason = local_reason(exc, first, last + 1, begin, end)
            if prior and ordered_cues(prior[block], begin, end):
                entries[block] = [{**row, "_alignment_fallback": reason} for row in prior[block]]
            else:
                entries[block] = estimated_cues(entries[block], begin, end, language, activity, reason)
            log(f"[时间轴护栏] 第 {first + 1}–{last + 1} 句局部恢复：{exc}")
        else:
            for i, row in enumerate(corrected, first):
                entries[i] = {**entries[i], **row, "_ctc_order_repair_window": (begin, end)}
            log(f"[时间轴护栏] 第 {first + 1}–{last + 1} 句已在 {begin:.2f}–{end:.2f}s 局部重对齐")
        bad.difference_update(range(first, last + 1))


def torn_cue_end(entry, waveform, rate):
    """Find the vocal break swallowed by a long glyph, blank, or false tail."""
    if isinstance(waveform, VocalActivityProfile):
        stalls = silent_sweep_stalls(entry, waveform)
        quiet = [(a, b) for kind, a, b in stalls if kind == "glyph"]
        for kind, begin, end in stalls:
            if kind == "wait":
                quiet.extend(waveform.silence_runs(begin, end, ratio=0.12, min_dur=1.0,
                                                   ref_p90=waveform.p90(entry["start"], entry["end"])))
        confirmed = [(a, b) for a, b in sorted(quiet) if a - entry["start"] >= 0.12]
        if confirmed:
            return confirmed[0][0], True
        return None
    spans = [span for span in entry["chars"] if span is not None]
    if not spans:
        return None
    long = [(a / 100, b / 100) for intervals in sweep_stalls(entry).values() for a, b in intervals]
    if not long:
        return None
    import numpy as np

    offset = max(0, round(entry["start"] * rate))
    sample_stop = min(waveform.shape[-1], round(entry["end"] * rate))
    n = max(0, (sample_stop - offset) // round(0.02 * rate))
    if not n:
        return None
    stop = offset + n * round(0.02 * rate)
    rms = frame_rms(waveform[..., offset:stop], n)
    floor = max(0.003, float(np.percentile(rms, 90)) * 0.12)
    quiet = rms < floor
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    breaks = []
    for first, last in zip(edges[::2], edges[1::2]):
        a, b = offset / rate + first * 0.02, offset / rate + last * 0.02
        if (a - entry["start"] >= 0.35 and b - a > STALL_SECONDS
                and any(min(b, hi) - max(a, lo) >= 1.0 for lo, hi in long)):
            breaks.append((a, b))
    if breaks:
        return max(breaks, key=lambda span: span[1] - span[0])[0], True

    tail = isolated_tail_end(entry)
    return (tail, False) if tail is not None else None


def isolated_tail_end(entry):
    """Bound the retry of a few trailing glyphs separated by a long CTC blank."""
    spans = [span for span in entry["chars"] if span is not None]
    for i in range(max(1, len(spans) - max(3, len(spans) // 4)), len(spans)):
        previous_end, following = spans[i - 1][1], spans[i][0]
        if following - previous_end > STALL_SECONDS:
            return min(following - 0.02, previous_end + 0.33 * (len(spans) - i))
    return None


def repair_torn_cues(entries, lyrics, waveform, rate, decode_interval, log, *, language=""):
    activity = waveform if isinstance(waveform, VocalActivityProfile) else None
    for i, entry in enumerate(entries):
        tear = torn_cue_end(entry, waveform, rate)
        if tear is None:
            continue
        finish, confirmed_silence = tear
        lower = max(entries[i - 1]["end"] if i else 0, entry["start"] - 0.12)
        upper = min(finish, entries[i + 1]["start"] if i + 1 < len(entries) else finish)
        minimum = minimum_cue_duration(entry, language) if activity is not None else 0.30
        if upper - lower < minimum:
            continue
        try:
            repaired, = decode_interval(lyrics[i:i + 1], lower, upper)
            remaining = torn_cue_end(repaired, waveform, rate)
            if remaining is not None and remaining[1] and remaining[0] - lower >= minimum:
                upper = remaining[0]
                repaired, = decode_interval(lyrics[i:i + 1], lower, upper)
        except (RuntimeError, ValueError) as exc:
            log(f"[断层护栏] 第 {i + 1} 句局部 CTC 未找到合法路径：{exc}")
            if confirmed_silence and upper - entry["start"] >= minimum:
                chars = weighted_glyph_times(entry["text"], entry["start"], upper, language)
                silent = ass_silent_indices(entry["text"])
                chars = [None if j in silent else span for j, span in enumerate(chars)]
                fallback = {**entry, "end": upper, "chars": chars, "_boundary_pauses": set(),
                            "_ctc_tear_repair_window": (lower, upper), "_ctc_tear_fallback": True,
                            "_ctc_before_tear_repair": (entry["start"], entry["end"])}
                if accept_candidate([entry], [fallback], lower, upper, activity, language):
                    entries[i] = fallback
            continue
        if not accept_candidate([entry], [repaired], lower, upper, activity, language):
            log(f"[断层护栏] 第 {i + 1} 句结果越界或产生更大断层，保留原对齐")
            continue
        entries[i] = {**entry, **repaired, "_ctc_tear_repair_window": (lower, upper),
                      "_ctc_before_tear_repair": (entry["start"], entry["end"])}
        log(f"[断层护栏] 第 {i + 1} 句在 {lower:.2f}–{upper:.2f}s 重新做 CTC")


def early_vocal_attack(waveform, rate, lower, start, anchor, end):
    """Find a sustained attack after silence in the small gap around an onset anchor."""
    if isinstance(waveform, VocalActivityProfile):
        peak = waveform.p90(max(lower, start - 0.95), min(end, start + 0.30))
        return waveform.first_attack(max(lower, start - 1.12, anchor - 0.55),
                                     min(start - 0.16, anchor + 0.55), peak) if peak >= 0.008 else None
    import numpy as np

    size = round(0.02 * rate)
    begin = max(0, round(max(lower - 0.12, start - 1.12) * rate))
    stop = min(waveform.shape[-1], round(min(end, start + 0.30) * rate))
    frames = (stop - begin) // size
    if frames < 9:
        return None
    levels = frame_rms(waveform[..., begin:begin + frames * size], frames)
    typical = float(np.percentile(levels, 90))
    if typical < 0.008:
        return None
    active = levels >= max(0.004, typical * 0.20)
    attacks = []
    for i in range(5, frames - 2):
        stamp = (begin + i * size) / rate
        if (lower <= stamp <= start - 0.16 and abs(stamp - anchor) <= 0.55
                and not active[i - 5:i].any() and active[i:i + 3].all()):
            attacks.append(stamp)
    return min(attacks, key=lambda stamp: abs(stamp - anchor)) if attacks else None


def recover_late_cue_onsets(entries, lyrics, waveform, rate, decode_interval, log, *, references, starts,
                            language=""):
    """Revisit a confident cue whose pickup was occupied by a preceding misalignment."""
    activity = waveform if isinstance(waveform, VocalActivityProfile) else None
    for i, cue in enumerate(entries):
        confidence = cue.get("_ctc_confidence")
        if confidence is None or confidence < 0.20 or (activity is not None and cue.get("_timeline_group_repaired")):
            continue
        anchor = references.get(i)
        if anchor is None and i in starts:
            anchor = starts[i][0]
        if anchor is None or not 0.15 <= cue["start"] - anchor <= 1.1:
            continue
        previous = entries[i - 1] if i else None
        lower = previous["end"] if previous else 0.0
        prior_confidence = previous.get("_ctc_confidence") if previous else None
        if prior_confidence is not None and prior_confidence < 0.20:
            lower = max(previous["start"] + 0.30, previous["end"] - 0.45)
        attack = early_vocal_attack(waveform, rate, lower, cue["start"], anchor, cue["end"])
        if attack is None:
            continue
        lo = max(lower, attack - 0.08)
        hi = min(cue["end"], entries[i + 1]["start"]) if i + 1 < len(entries) else cue["end"]
        if hi - lo < (minimum_cue_duration(cue, language) if activity is not None else 0.25):
            continue
        try:
            corrected, = decode_interval(lyrics[i:i + 1], lo, hi)
        except (ValueError, RuntimeError) as exc:
            log(f"[起音护栏] 第 {i + 1} 句未找到更早的声学路径：{exc}")
            continue
        if (not accept_candidate([cue], [corrected], lo, hi, activity, language)
                or abs(corrected["start"] - attack) > 0.22
                or corrected["start"] > cue["start"] - 0.10
                or corrected.get("_ctc_confidence", 0.0) < confidence * 0.75):
            continue
        if previous and previous["end"] > corrected["start"]:
            cutoff = corrected["start"]
            floor = minimum_cue_duration(previous, language)
            if activity is not None and cutoff - previous["start"] < floor:
                lower = entries[i - 2]["end"] if i > 1 else 0.0
                lower = max(lower, previous["start"] - 0.35)
                try:
                    joint = decode_interval(lyrics[i - 1:i + 1], lower, hi)
                except (ValueError, RuntimeError):
                    continue
                if accept_candidate([previous, cue], joint, lower, hi, activity, language):
                    entries[i - 1:i + 1] = [{**old, **new, "_ctc_onset_repair_window": (lower, hi)}
                                            for old, new in zip((previous, cue), joint, strict=True)]
                continue
            clipped = [(span[0], min(span[1], cutoff)) if span and span[0] < cutoff else None
                       for span in previous["chars"]]
            previous.update(end=cutoff, chars=clipped)
            previous["_boundary_pauses"] = {j for j in previous.get("_boundary_pauses", ())
                                             if clipped[j] and any(clipped[j + 1:])}
        entries[i] = {**cue, **corrected, "_ctc_onset_repair_window": (lo, hi),
                      "_ctc_before_onset_repair": cue["start"]}
        log(f"[起音护栏] 第 {i + 1} 句用 CTC 恢复人声起音 {cue['start']:.2f}s → {corrected['start']:.2f}s")


def repair_asr_cues(entries, lyrics, starts, ends, guides, references, activity, duration,
                    decode_interval, log, language):
    for i, cue in enumerate(entries):
        guide = guides.get(i, {})
        voiced = [j for j, span in enumerate(cue["chars"]) if span is not None]
        if not voiced or not guide or len(guide) < 0.55 * len(voiced) or cue.get("_timeline_group_repaired"):
            continue
        if min(guide) > voiced[0] + 1 or max(guide) < voiced[-1] - 2:
            continue
        first = starts.get(i, (guide[min(guide)][0], 0))[0]
        last = ends.get(i, (guide[max(guide)][1], 0))[0]
        if i in references and abs(first - references[i]) > 0.65:
            continue
        stalls = silent_sweep_stalls(cue, activity)
        if not (stalls or abs(cue["start"] - first) > 0.65 or abs(cue["end"] - last) > 0.85):
            continue
        tail = cue["chars"][voiced[-1]]
        if (not stalls and abs(cue["start"] - first) <= 0.65 and cue["end"] > last
                and tail[1] - tail[0] >= 1.20
                and activity.active_fraction(*tail, ratio=0.12) >= 0.80):
            continue  # A word anchor can end well before a sustained sung note.
        previous_end = entries[i - 1]["end"] if i else 0.0
        following = entries[i + 1] if i + 1 < len(entries) else None
        if following and (below_minimum(following, language)
                          or (i + 1 in references and abs(following["start"] - references[i + 1]) > 0.65)):
            continue  # An unverified neighbor is never a hard ASR cutoff.
        lo = max(previous_end, first - 0.20)
        hi = min(duration, last + 0.20, following["start"] if following else duration)
        if hi - lo < minimum_cue_duration(cue, language):
            continue
        block = lyrics[i:i + 1]
        try:
            fixed = decode_interval(block, lo, hi, token_time_guides(block, [guide]))
        except (ValueError, RuntimeError) as exc:
            log(f"局部词锚未找到声学路径：{exc}")
            continue
        if accept_candidate([cue], fixed, lo, hi, activity, language):
            entries[i] = {**cue, **fixed[0], "_ctc_repair_window": (lo, hi)}
            log(f"MMS_FA 第 {i + 1} 句词锚重对齐 {lo:.2f}–{hi:.2f}s")


def repair_acoustic_timeline(entries, lyrics, references, activity, duration, decode_interval,
                             log, *, starts, ends, guides, language):
    for i, stamp in references.items():
        entries[i]["_lrc_reference"] = stamp
    prior = entries.copy()
    # Phase 3: trusted structural repairs first, bounded acoustic details second.
    repair_lrc_drift(entries, lyrics, duration, decode_interval, log, references=references,
                     activity=activity, language=language)
    repair_asr_cues(entries, lyrics, starts, ends, guides, references, activity, duration,
                    decode_interval, log, language)
    repair_torn_cues(entries, lyrics, activity, None, decode_interval, log, language=language)
    recover_late_cue_onsets(entries, lyrics, activity, None, decode_interval, log,
                            references=references, starts=starts, language=language)
    repair_cue_order(entries, lyrics, duration, decode_interval, log, references=references,
                     activity=activity, language=language, prior=prior)
    # Phase 4: retain usable vocal space for residual consecutive collapses.
    count = reallocate_collapsed_runs(entries, duration, activity, references, language)
    if count:
        log(f"[空隙分配] {count} 句已按发音拍数联合恢复")
class CtcPathError(ValueError):
    """This time window cannot accommodate the requested CTC path."""


def align_lyrics(fixed, audio, interludes, *, read_wav, device, log, language="ja",
                 asr_words=(), seam_silences=None, checkpoint=None, collect_metrics=False,
                 echo_gate_db=DEFAULT_ECHO_GATE_DB, activity=None):
    torch, torchaudio, bundle = load_backend()
    convert = None
    if language == "ja" or any(KANA.search(line["text"]) for line in fixed):
        import pykakasi

        convert = pykakasi.kakasi().convert
    vocab = bundle.get_dict(star=None)
    lyrics = []
    token_errors = {}
    for line in fixed:
        text = line["text"].strip()
        if not any(ch.isalnum() for ch in text):
            continue
        try:
            readings, by_mora, line_convert = tokenize_line(text, language, vocab, convert)
            ids = [token for reading in by_mora for mora in reading for token in mora]
            if not ids:
                raise ValueError("歌词行无法转换为 MMS_FA 音素")
        except (ValueError, IndexError, KeyError) as exc:
            token_errors[len(lyrics)] = exc
            readings, by_mora, line_convert, ids = [], [], None, []
        lyrics.append(({**line, "text": text}, readings, by_mora, line_convert, ids))

    if not lyrics or len(token_errors) == len(lyrics):
        raise ValueError("没有可对齐的歌词")
    fixed = [item[0] for item in lyrics]
    samples, sample_rate = read_wav(audio)
    if activity is None:
        activity = VocalActivityProfile(samples, sample_rate)
    waveform = torchaudio.functional.resample(
        torch.from_numpy(samples).unsqueeze(0), sample_rate, bundle.sample_rate,
    )
    duration = waveform.shape[-1] / bundle.sample_rate
    texts = [line[0]["text"] for line in lyrics]
    guides, scores = {}, {}
    starts, ends = match_asr_boundaries(texts, asr_words, convert, glyph_guides=guides,
                                       language=language, line_scores=scores)
    quiet_spans = interludes if seam_silences is None else seam_silences
    evidence = {i: stamp for i, (stamp, _) in starts.items()}
    for i, guide in guides.items():
        first = next((j for j in range(len(texts[i])) if j not in ass_silent_indices(texts[i])), None)
        if first is not None and guide and min(guide) <= first + 1 and scores.get(i, 0) >= 0.55:
            evidence.setdefault(i, guide[min(guide)][0])
    references = calibrated_lrc_starts(fixed, evidence)

    def limits_by_stamp(refs):
        return {lyrics[i][0]["lrc_start"]: bounds for i, bounds in synced_search_limits(refs, duration).items()}

    line_limits = limits_by_stamp(references)
    if references:
        log("[LRC 护栏] ASR 已核验同步歌词时钟，按参考区间限制分段搜索")
        for i, stamp in references.items():
            lo, hi = line_limits[fixed[i]["lrc_start"]]
            if i in starts and abs(starts[i][0] - stamp) > 2.0:
                starts.pop(i)
                ends.pop(i, None)
                guides.pop(i, None)
                continue
            if i in ends and not lo <= ends[i][0] <= hi:
                ends.pop(i)
            if i in guides:
                guides[i] = {glyph: (a, b) for glyph, (a, b) in guides[i].items() if lo <= a < b <= hi}
        windows = plan_synced_windows(len(texts), references, duration, quiet_spans)
    else:
        windows = plan_windows(len(texts), starts, ends, duration, quiet_spans)
    if len(windows) == 1 and duration > TARGET_WINDOW_MAX:
        log("MMS_FA 未找到可靠的相邻歌词锚点，保留一个搜索窗")
    predict = emission_predictor(torch, bundle, device, log, checkpoint=checkpoint)
    local_pass = False

    def decode_interval(block, start, end, token_guides=None, guide_weight=36, *, constrained=True):
        if any(not lyric[4] for lyric in block):
            raise CtcPathError("窗口包含无法罗马化的歌词")
        left = max(0, round((start - 3) * bundle.sample_rate))
        right = min(waveform.shape[-1], round((end + 3) * bundle.sample_rate))
        offset = left / bundle.sample_rate
        span_end = right / bundle.sample_rate
        chunk = waveform[:, left:right]
        emission, boundary = alignment_emissions(predict(chunk))
        if not emission.shape[1]:
            raise CtcPathError(f"{offset:.2f}s 的 CTC 窗没有可用帧")
        seconds_per_frame = (span_end - offset) / emission.shape[1]
        rms = activity.centers(offset, seconds_per_frame, emission.shape[1]) if boundary is not None else None
        # Padded audio gives the encoder context. The trellis may only consume
        # lyrics inside its owned interval, so adjacent searches cannot overlap.
        first_frame = max(0, math.ceil((start - offset) / seconds_per_frame - 1e-7))
        stop_frame = min(emission.shape[1], math.floor((end - offset) / seconds_per_frame + 1e-7))
        blocked = [(0, first_frame), (stop_frame, emission.shape[1])]
        blocked += [(max(0, round((a - offset) / seconds_per_frame)),
                     min(emission.shape[1], round((b - offset) / seconds_per_frame))) for a, b in interludes]
        for a, b in blocked:
            if a < b:
                emission[:, a:b, 1:] = -torch.inf
                emission[:, a:b, 0] = 0.0
                if boundary is not None:
                    boundary[a:b] = [(0.0, 0.0, 0.0)] * (b - a)
        return decode_window(block, emission, offset, seconds_per_frame, torch, torchaudio,
                             token_guides=token_guides, guide_weight=guide_weight,
                             collect_metrics=collect_metrics, boundary=boundary,
                             boundary_limits=(start, end), boundary_rms=rms, echo_gate_db=echo_gate_db,
                             line_limits=[line_limits.get(item[0].get("lrc_start")) for item in block] if constrained else None,
                             max_tail_extension=0.35 if local_pass else 4.0)

    def decode_macro(window, *, recover=False):
        first, last = window.first_line, window.stop_line
        log(f"MMS_FA 第 {first + 1}–{last} 句 {window.start:.2f}–{window.end:.2f}s")
        block = lyrics[first:last]
        priors = token_time_guides(block, (
            {j: span for j, span in guides.get(i, {}).items() if window.start <= span[0] < window.end}
            for i in range(first, last)
        )) if language == "en" else None
        try:
            rows = decode_interval(block, window.start, window.end, priors, guide_weight=18)
        except (ValueError, IndexError) as exc:
            if not recover:
                raise
            lo, hi = window.start, window.end
            if len(block) > 1:
                # Split the failing window around an anchor. Neighboring macro
                # windows keep their original path, clocks and boundary masks.
                mid = (first + last) // 2
                pivot = references.get(mid, starts.get(mid, (None,))[0])
                weights = [cue_units(item[0], language) for item in block]
                ratio = sum(weights[:mid-first]) / sum(weights)
                if pivot is None or not lo + 0.2 < pivot < hi - 0.2:
                    pivot = lo + (hi - lo) * ratio
                return (decode_macro(AlignmentWindow(first, mid, lo, pivot), recover=True)
                        + decode_macro(AlignmentWindow(mid, last, pivot, hi), recover=True))
            failure = token_errors.get(first, exc)
            log(f"[MMS_FA] 第 {first + 1} 句 {lo:.2f}–{hi:.2f}s 局部重试：{failure}")
            try:
                # Retain the owned interval and silence mask, relax only this cue's LRC prior.
                rows = decode_interval(block, lo, hi, constrained=False)
            except (ValueError, IndexError) as retry:
                failure = token_errors.get(first, retry)
                rows = estimated_cues([block[0][0]], lo, hi, language, activity,
                                      local_reason(failure, first, last, lo, hi))
                log(f"[MMS_FA] 第 {first + 1} 句仅按发音单位分配：{failure}")
        for row in rows:
            row["_ctc_window"] = (window.start, window.end)
            row.setdefault("_ctc_raw_chars", row["chars"].copy())
        return rows

    try:
        # Phase 2: no local ASR repairs are allowed before these passes.
        entries = [row for window in windows for row in decode_macro(window, recover=True)]
        if not references:
            references = calibrated_lrc_starts(entries)
            line_limits = limits_by_stamp(references)
            if references:
                synced = plan_synced_windows(len(texts), references, duration, quiet_spans)
                proposed = entries.copy()
                for window in synced:
                    a, b = window.first_line, window.stop_line
                    if any(below_minimum(row, language)
                           or (i in references and abs(row["start"] - references[i]) > 1.2)
                           or not window.start <= row["start"] < row["end"] <= window.end
                           for i, row in enumerate(entries[a:b], a)):
                        try:
                            rerun = decode_macro(window)
                        except (ValueError, RuntimeError) as exc:
                            log(f"[LRC 宏窗] 第 {a + 1}–{b} 句受限 CTC 未找到路径：{exc}")
                            continue
                        proposed[a:b] = rerun
                        log(f"[LRC 宏窗] 第 {a + 1}–{b} 句已用核验时钟重跑")
                if ordered_cues(proposed, 0.0, duration):
                    entries = proposed
            elif any(entry.get("lrc_start") is not None for entry in entries):
                log("[LRC 护栏] 未能核验同步歌词时钟，使用相邻声学锚点")
        local_pass = True
        repair_acoustic_timeline(entries, lyrics, references, activity, duration, decode_interval,
                                 log, starts=starts, ends=ends, guides=guides, language=language)
    finally:
        predict.close()
    return entries


def has_stall(entry):
    return any(sweep_stalls(entry).values())


def tighten_english_pickup(entry, guide, quiet_spans, floor):
    prefix = EN_LEADING_INTERJECTION.match(entry["text"])
    if prefix is None or not guide or min(guide) != prefix.end():
        return False
    body_index = prefix.end()
    span = entry["chars"][body_index]
    if span is None:
        return False
    body_start = span[0]
    anchor = guide[body_index][0]
    old_start = entry["start"]
    if (abs(body_start - anchor) > 0.20 or anchor - old_start < 0.25
            or not any(old_start < b <= body_start and a < b - 0.09 for a, b in quiet_spans)):
        return False
    start = max(anchor - 0.10, floor)
    if not old_start < start < body_start:
        return False
    scale = (body_start - start) / (body_start - old_start)
    for i, span in enumerate(entry["chars"][:body_index]):
        if span is not None:
            entry["chars"][i] = tuple(start + (t - old_start) * scale for t in span)
    entry["start"] = start
    return True


def trim_opening_across_vocal_break(entry, quiet_spans, start_hint=None):
    """Trim a stretched first glyph that reaches backwards across a vocal break."""
    voiced = [(i, span) for i, span in enumerate(entry["chars"]) if span is not None]
    if len(voiced) < 3:
        return False
    index, (start, end) = voiced[0]
    if end - start <= STALL_SECONDS:
        return False
    for quiet_start, restart in reversed(quiet_spans):
        if not (start + 0.10 <= quiet_start and restart - quiet_start >= 0.30
                and 0.04 <= end - restart <= 0.50):
            continue
        if start_hint is not None and abs(start_hint - start) <= abs(start_hint - restart):
            return False
        entry["chars"][index] = (restart, end)
        entry["start"] = restart
        return True
    return False


def refine_tails_at_vocal_break(entries, quiet_spans):
    """Use a clear phrase break to bound a CTC tail with uncertain duration."""
    for previous, following in zip(entries, entries[1:]):
        if previous.get("_boundary_refined"):
            continue
        chars = previous["chars"]
        index = next((i for i in range(len(chars) - 1, -1, -1) if chars[i] is not None), None)
        if index is None:
            continue
        start, end = chars[index]
        next_start = following["start"]
        if end - start > STALL_SECONDS:
            swallowed = next((a for a, b in quiet_spans if start + 0.25 <= a and b - a >= 0.32
                              and b <= end - 0.05 and 0 <= next_start - b <= 0.55), None)
            if swallowed is not None:
                chars[index] = (start, swallowed)
                previous["end"] = swallowed
            continue
        # Short CTC tails are handled by the bounded RMS extension at export.
        if not 0.25 <= end - start <= 0.55:
            continue
        quiet = next(((a, b) for a, b in quiet_spans if b > end), None)
        if quiet is None:
            continue
        breath_start, breath_end = quiet
        if (0.25 <= breath_start - end <= 1.8 and breath_end - breath_start >= 0.32
                and 0 <= next_start - breath_end <= 0.18):
            chars[index] = (start, breath_start)
            previous["end"] = breath_start


def pull_isolated_prefix(entry, start_hint=None, floor=0.0):
    """Reattach only a short false pickup, never a start supported by ASR."""
    spans = [(i, span) for i, span in enumerate(entry["chars"]) if span is not None]
    for size in (1, 2):
        if len(spans) < size + 3:
            break
        body = spans[size][1][0]
        tail = spans[size - 1][1]
        if body - tail[0] <= STALL_SECONDS or any(b - a > 0.45 for _, (a, b) in spans[:size]):
            continue
        if tail[0] - spans[0][1][0] > 0.65:
            continue
        if any(b[1][0] - a[1][0] > 0.65 for a, b in zip(spans[size:size + 2], spans[size + 1:size + 3])):
            continue
        start = body - size * 0.25
        if start < floor or (start_hint is not None and abs(start_hint - start) >= abs(start_hint - entry["start"])):
            continue
        for n, (i, _) in enumerate(spans[:size]):
            entry["chars"][i] = (start + n * 0.25, start + (n + 1) * 0.25)
        entry["start"] = start
        return True
    return False


def constrain_ctc_lines(lyrics, emission, target, line_limits, offset, hop, torch):
    """Give each cue its own label columns, preserving CTC runs across cue edges."""
    aliases, columns = {}, []
    for pos, (label, bounds) in enumerate(zip(target, (
            bounds for line, bounds in zip(lyrics, line_limits, strict=True) for _ in line[4]), strict=True)):
        if bounds is None:
            continue
        lo, hi = bounds
        key = (label, lo, hi)
        if key not in aliases:
            col = emission[:, :, label:label + 1].clone()
            a = max(0, math.ceil((lo - offset) / hop - 1e-7))
            b = max(0, math.floor((hi - offset) / hop + 1e-7))
            col[:, :a] = -torch.inf
            col[:, b:] = -torch.inf
            aliases[key] = emission.shape[2] + len(columns)
            columns.append(col)
        target[pos] = aliases[key]
    return torch.cat([emission, *columns], dim=-1).contiguous() if columns else emission


def decode_window(lyrics, emission, offset, seconds_per_frame, torch, torchaudio,
                  start_biases=None, token_guides=None, guide_weight=36, collect_metrics=False,
                  boundary=None, boundary_limits=None, boundary_rms=None, echo_gate_db=DEFAULT_ECHO_GATE_DB,
                  line_limits=None, max_tail_extension=4.0):
    acoustic_scores = emission
    target = [token for _, _, _, _, ids in lyrics for token in ids]
    if not target or any(not item[4] for item in lyrics) or any(
            not 0 < label < emission.shape[2] for label in target):
        raise CtcPathError(f"{offset:.2f}s 的 CTC 窗含空行或非法音素")
    separator = None
    if line_limits and any(line_limits):
        original = target.copy()
        emission = constrain_ctc_lines(lyrics, emission, target, line_limits, offset, seconds_per_frame, torch)
        # Two equal phonemes on opposite sides of a cue edge now have distinct
        # masks. Require a real blank frame between them, just as native CTC does.
        edges = {i for i in range(1, len(target))
                 if original[i] == original[i-1] and target[i] != target[i-1]}
        if edges:
            separator = emission.shape[2]
            # Tiny monotonic tie-breaker avoids TorchAudio forced_align's backtrack bug on flat blank copies.
            ramp = torch.linspace(0.0, -1e-4, emission.shape[1], device=emission.device, dtype=emission.dtype)
            sep_col = emission[:, :, :1] + ramp[None, :, None]
            emission = torch.cat([emission, sep_col], dim=-1).contiguous()
            target = [token for i, label in enumerate(target)
                      for token in ((separator, label) if i in edges else (label,))]
    elif start_biases or token_guides:
        # Alias the selected line's first label so its time prior never affects
        # identical acoustic labels in the other lines. Keep CTC repeat rules.
        timestamps = offset + torch.arange(emission.shape[1]) * seconds_per_frame
        columns = []
        priors = {}
        pos = 0
        for index, (_, _, _, _, ids) in enumerate(lyrics):
            if start_biases and index in start_biases:
                stamp = start_biases[index]
                priors[pos] = (stamp - 0.18, stamp + 0.18, 16)
            pos += len(ids)
        for pos, (lo, hi) in (token_guides or {}).items():
            priors[pos] = (lo - 0.08, hi + 0.08, guide_weight)
        base_tokens = target.copy()
        for pos, (lo, hi, weight) in priors.items():
            if not 0 <= pos < len(target):
                continue
            token = base_tokens[pos]
            prev = base_tokens[pos - 1] if pos else None
            following = base_tokens[pos + 1] if pos + 1 < len(target) else None
            if token not in (prev, following):
                penalty = weight * ((lo - timestamps).clamp_min(0) + (timestamps - hi).clamp_min(0))
                columns.append(emission[:, :, token:token + 1] - penalty[None, :, None])
                target[pos] = emission.shape[2] + len(columns) - 1
        if columns:
            emission = torch.cat([emission, *columns], dim=-1).contiguous()
    # Blank remains available throughout our masks. Earliest placement is
    # therefore sufficient, including the mandatory blank between repeats.
    # TorchAudio can backtrack out of bounds on an unreachable masked path.
    finite = torch.isfinite(emission[0]).cpu().numpy()
    frame = 0
    for pos, label in enumerate(target):
        if pos and label == target[pos - 1]:
            frame += 1
        while frame < len(finite) and not finite[frame, label]:
            frame += 1
        if frame >= len(finite):
            raise CtcPathError(f"{offset:.2f}s 的 CTC 窗第 {pos + 1}/{len(target)} 个音素无可用帧")
        frame += 1
    targets = torch.tensor([target], dtype=torch.int32)
    try:
        path, scores = torchaudio.functional.forced_align(emission, targets)
    except (IndexError, RuntimeError) as exc:
        raise CtcPathError(f"{offset:.2f}s 的 CTC 窗回溯失败：{exc}") from exc
    spans = torchaudio.functional.merge_tokens(path[0], scores[0])
    if [span.token for span in spans] != target or not torch.isfinite(scores).all():
        raise CtcPathError(f"{offset:.2f}s 的 CTC 窗未找到完整路径，请核对歌词和段界")

    if separator is not None:
        spans = [span for span in spans if span.token != separator]
    entries = []
    cursor = 0
    for i, (line, readings, by_mora, line_convert, _) in enumerate(lyrics):
        chars = [None] * len(line["text"])
        begin = cursor
        for reading, counts in zip(readings, by_mora):
            mora_spans = []
            for ids in counts:
                if ids:
                    mora_spans.append((offset + spans[cursor].start * seconds_per_frame,
                                       offset + spans[cursor + len(ids) - 1].end * seconds_per_frame))
                    cursor += len(ids)
                else:
                    mora_spans.append(None)
            project_reading(chars, reading, mora_spans, line_convert, line["text"])
        start = offset + spans[begin].start * seconds_per_frame
        end = offset + spans[cursor - 1].end * seconds_per_frame
        if line_limits and line_limits[i] is not None:
            lo, hi = line_limits[i]
            if not lo - 1e-7 <= start < end <= hi + 1e-7:
                raise CtcPathError(f"窗内第 {i + 1} 句 {start:.3f}–{end:.3f}s 越过 {lo:.3f}–{hi:.3f}s")
        entries.append({
            **line,
            "start": start,
            "end": end,
            "chars": chars,
            "_word_timed": True,
            "_ctc_timed": True,
        })
        if collect_metrics:
            # Use the original acoustic probabilities, excluding any anchor penalties.
            line_spans = spans[begin:cursor]
            line_ids = [token for group in by_mora for mora in group for token in mora]
            probabilities = [acoustic_scores[0, span.start:span.end, token].exp()
                             for span, token in zip(line_spans, line_ids, strict=True)]
            entries[-1]["_ctc_confidence"] = statistics.mean(p.mean().item() for p in probabilities)
            entries[-1]["_ctc_frame_confidence"] = torch.cat(probabilities).mean().item()
            entries[-1]["_ctc_metric_chars"] = chars.copy()
    if boundary is not None:
        for entry in entries:
            entry["_ctc_raw_chars"] = entry["chars"].copy()
        refine_entry_word_boundaries(entries, boundary, offset, seconds_per_frame, boundary_limits,
                                     rms=boundary_rms, echo_gate_db=echo_gate_db,
                                     max_tail_extension=max_tail_extension)
    return entries
