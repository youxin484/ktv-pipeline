"""Multilingual MMS_FA alignment with independent acoustic windows."""

import difflib
import gc
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache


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
        start = normalized.index(surface, cursor)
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
                    if (hira in SMALL_KANA and readings and readings[-1].end == offset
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
        letter = JA_LETTER_NAMES.get(unicodedata.normalize("NFKC", surface[reading.start:reading.end]))
        if (letter and len(reading.morae) == 1
                and not latin_neighbor(reading.start - 1, -1)
                and not latin_neighbor(reading.end, 1)):
            roman = letter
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
    translated = text.translate(NUMERALS)
    if KANA.search(text) or (language == "ja" and (
            KANJI_RUN.search(translated) or unicodedata.normalize("NFKC", text.strip()) in JA_LETTER_NAMES)):
        if convert is None:
            import pykakasi

            convert = pykakasi.kakasi().convert
        readings = mapped_readings(text, convert)
        return readings, reading_tokens(readings, convert, vocab, text), convert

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
    return readings, tokens, None


def project_reading(chars, reading, mora_spans, convert, surface):
    """Only split inside a dictionary block, preferring actual mora boundaries."""
    width = reading.end - reading.start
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
            glyph = surface[reading.start + index]
            known = morae("".join(item["hira"] for item in convert(glyph.translate(NUMERALS))))
            count = (len(voiced) - cursor) // remaining
            if (remaining > 1 and 0 < len(known) <= len(voiced) - cursor - remaining + 1
                    and [kana for kana, _ in voiced[cursor:cursor + len(known)]] == known):
                count = len(known)
            chars[reading.start + index] = (voiced[cursor][1][0], voiced[cursor + count - 1][1][1])
            cursor += count
    elif KANJI_RUN.fullmatch(surface[reading.start:reading.end].translate(NUMERALS)):
        # A fused kanji word may have fewer morae than glyphs (e.g. a one-mora reading).
        start, end = voiced[0][1][0], voiced[-1][1][1]
        for index in range(width):
            chars[reading.start + index] = (start + (end - start) * index / width,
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
    parts = [hiragana(ch).casefold().replace("’", "'") for ch in text]
    origins = [i for i, part in enumerate(parts) for _ in part]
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


def match_asr_boundaries(texts, words, convert=None, *, glyph_guides=None, language=""):
    """Find reliable line starts and ends in a monotonic transcript match."""
    if not words:
        return {}, {}
    if language == "en":
        return match_word_anchors(texts, words, glyph_guides)
    starts, ends, guide_scores = {}, {}, {}

    def key(text, phonetic):
        text = hiragana(text).casefold()
        if phonetic:
            text = "".join(token["hira"] for token in convert(text))
        return "".join(ch for ch in text if ch.isalnum())

    for phonetic in ((False, True) if convert else (False,)):
        lyrics, owners = [], []
        for text in texts:
            units = (mapped_readings(text, convert) if phonetic
                     else [Reading(i, i + 1, [ch]) for i, ch in enumerate(text)])
            letters, origins = [], []
            for unit in units:
                normalized = key("".join(unit.morae), False)
                letters.append(normalized)
                origins.extend(unit.start + i * (unit.end - unit.start) // len(normalized)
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


def emission_predictor(torch, bundle, device, log):
    model = bundle.get_model(with_star=False).eval()

    def infer(waveform, on_device):
        use_bf16 = on_device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        with torch.no_grad(), torch.autocast(on_device, dtype=torch.bfloat16, enabled=use_bf16):
            logits, _ = model.to(on_device)(waveform.to(on_device))
        return logits.float().contiguous()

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


def token_time_guides(block, guides):
    token_guides = {}
    pos = 0
    for (_, readings, by_mora, _, _), guide in zip(block, guides):
        for reading, groups in zip(readings, by_mora):
            bounds = [guide[j] for j in range(reading.start, reading.end) if j in guide]
            size = sum(map(len, groups))
            if bounds:
                token_guides.update((k, (bounds[0][0], bounds[-1][1])) for k in range(pos, pos + size))
            pos += size
    return token_guides


def align_lyrics(fixed, audio, interludes, *, read_wav, device, log, language="ja",
                 asr_words=(), seam_silences=None):
    torch, torchaudio, bundle = load_backend()
    convert = None
    if language == "ja" or any(KANA.search(line["text"]) for line in fixed):
        import pykakasi

        convert = pykakasi.kakasi().convert
    vocab = bundle.get_dict(star=None)
    lyrics = []
    for line in fixed:
        text = line["text"].strip()
        readings, by_mora, line_convert = tokenize_line(text, language, vocab, convert)
        ids = [token for reading in by_mora for mora in reading for token in mora]
        if not ids:
            raise ValueError(f"歌词行无法转换为 MMS_FA 音素：{text}")
        lyrics.append(({**line, "text": text}, readings, by_mora, line_convert, ids))

    samples, sample_rate = read_wav(audio)
    waveform = torchaudio.functional.resample(
        torch.from_numpy(samples).unsqueeze(0), sample_rate, bundle.sample_rate,
    )
    duration = waveform.shape[-1] / bundle.sample_rate
    texts = [line[0]["text"] for line in lyrics]
    guides = {}
    starts, ends = match_asr_boundaries(texts, asr_words, convert, glyph_guides=guides, language=language)
    quiet_spans = interludes if seam_silences is None else seam_silences
    windows = plan_windows(len(texts), starts, ends, duration, quiet_spans)
    if len(windows) == 1 and duration > TARGET_WINDOW_MAX:
        log("MMS_FA 未找到可靠的相邻歌词锚点，保留一个搜索窗")
    predict = emission_predictor(torch, bundle, device, log)
    def decode_interval(block, start, end, token_guides=None, guide_weight=36):
        left = max(0, round((start - 3) * bundle.sample_rate))
        right = min(waveform.shape[-1], round((end + 3) * bundle.sample_rate))
        offset = left / bundle.sample_rate
        span_end = right / bundle.sample_rate
        emission = predict(waveform[:, left:right]).cpu().log_softmax(-1)
        seconds_per_frame = (span_end - offset) / emission.shape[1]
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
        return decode_window(block, emission, offset, seconds_per_frame, torch, torchaudio,
                             token_guides=token_guides, guide_weight=guide_weight)

    entries = []
    try:
        for window in windows:
            log(f"MMS_FA 第 {window.first_line + 1}–{window.stop_line} 句 "
                f"{window.start:.2f}–{window.end:.2f}s"
                f"（音频 {max(0, window.start - 3):.2f}–{min(duration, window.end + 3):.2f}s）")
            block = lyrics[window.first_line:window.stop_line]
            # Word priors keep repeated English lines in their own part of the window,
            # including lines between anchors that Whisper skipped.
            window_guides = token_time_guides(block, (
                {j: span for j, span in guides.get(i, {}).items() if window.start <= span[0] < window.end}
                for i in range(window.first_line, window.stop_line)
            )) if language == "en" else None
            decoded = decode_interval(block, window.start, window.end, window_guides, guide_weight=18)
            for entry in decoded:
                entry["_ctc_window"] = (window.start, window.end)
                entry["_ctc_raw_chars"] = entry["chars"].copy()

            repairs = {}
            for i, entry in enumerate(decoded):
                index = window.first_line + i
                guide = guides.get(index) or {}
                voiced = [j for j, span in enumerate(entry["chars"]) if span is not None]
                if not voiced or len(guide) < 0.55 * len(voiced):
                    continue
                first_glyph, last_glyph = min(guide), max(guide)
                if first_glyph > voiced[0] + 1 or last_glyph < voiced[-1] - 2:
                    continue
                first = starts.get(index, (guide[first_glyph][0], 0))[0]
                last = ends.get(index, (guide[last_glyph][1], 0))[0]
                if (first < last and (has_stall(entry) or abs(entry["start"] - first) > 0.65
                                      or abs(entry["end"] - last) > 0.85)):
                    repairs[i] = (first, last, guide)

            for i, (first, last, guide) in repairs.items():
                original = decoded[i]
                start = max(window.start, first - 0.20, decoded[i - 1]["end"] if i else window.start)
                end = min(window.end, last + 0.20)
                if i + 1 in repairs:
                    end = min(end, repairs[i + 1][0] - 0.05)
                elif i + 1 < len(decoded):
                    end = min(end, decoded[i + 1]["start"])
                if end - start < 0.15:
                    continue
                try:
                    token_guides = token_time_guides(block[i:i + 1], [guide])
                    corrected, = decode_interval(block[i:i + 1], start, end, token_guides)
                    if has_stall(corrected):
                        continue
                    decoded[i] = {**original, **corrected, "_ctc_repair_window": (start, end)}
                    log(f"MMS_FA 第 {window.first_line + i + 1} 句词锚重对齐 {start:.2f}–{end:.2f}s")
                except (ValueError, RuntimeError) as exc:
                    log(f"局部词锚未找到声学路径：{exc}")
            for i, entry in enumerate(decoded):
                index = window.first_line + i
                start_hint = starts.get(index, (None, 0))[0]
                floor = decoded[i - 1]["end"] if i else window.start
                if trim_opening_across_vocal_break(entry, quiet_spans, start_hint):
                    log(f"MMS_FA 第 {index + 1} 句首音跨越人声停顿，已移到复唱位置")
                elif language == "en" and tighten_english_pickup(entry, guides.get(index, {}), quiet_spans, floor):
                    log(f"MMS_FA 第 {index + 1} 句英文语气词已贴近首个可靠词锚")
                elif pull_isolated_prefix(entry, start_hint, floor):
                    log(f"MMS_FA 第 {index + 1} 句孤立前置字已拉回")
            entries.extend(decoded)
    finally:
        predict.close()
    refine_tails_at_vocal_break(entries, quiet_spans)
    return entries


def has_stall(entry):
    spans = [span for span in entry["chars"] if span is not None]
    return (any(b[0] - a[0] > STALL_SECONDS for a, b in zip(spans, spans[1:]))
            or any(b - a > STALL_SECONDS for a, b in spans[:-1]))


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


def decode_window(lyrics, emission, offset, seconds_per_frame, torch, torchaudio,
                  start_biases=None, token_guides=None, guide_weight=36):
    target = [token for _, _, _, _, ids in lyrics for token in ids]
    if start_biases or token_guides:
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
            token = base_tokens[pos]
            prev = base_tokens[pos - 1] if pos else None
            following = base_tokens[pos + 1] if pos + 1 < len(target) else None
            if token not in (prev, following):
                penalty = weight * ((lo - timestamps).clamp_min(0) + (timestamps - hi).clamp_min(0))
                columns.append(emission[:, :, token:token + 1] - penalty[None, :, None])
                target[pos] = emission.shape[2] + len(columns) - 1
        if columns:
            emission = torch.cat([emission, *columns], dim=-1).contiguous()
    targets = torch.tensor([target], dtype=torch.int32)
    path, scores = torchaudio.functional.forced_align(emission, targets)
    spans = torchaudio.functional.merge_tokens(path[0], scores[0])
    if [span.token for span in spans] != target or not torch.isfinite(scores).all():
        raise ValueError(f"{offset:.2f}s 的 CTC 窗未找到完整路径，请核对歌词和段界")

    entries = []
    cursor = 0
    for line, readings, by_mora, line_convert, _ in lyrics:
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
        entries.append({
            **line,
            "start": offset + spans[begin].start * seconds_per_frame,
            "end": offset + spans[cursor - 1].end * seconds_per_frame,
            "chars": chars,
            "_word_timed": True,
            "_ctc_timed": True,
        })
    return entries
