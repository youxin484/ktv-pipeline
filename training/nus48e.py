"""Join NUS-48E lexical transcripts to the corpus' manual phone boundaries."""

import json
import math
import re
from collections import defaultdict


SILENCE = {"sil", "sp", "spn", "pau"}
WORD = re.compile(r"[a-z]+(?:'[a-z]+)*")
STRESS = str.maketrans("", "", "012")


def word_key(text):
    return "".join(WORD.findall(text.casefold().replace("’", "'")))


def load_pronunciations(path):
    dictionary = defaultdict(set)
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            fields = line.split("#", 1)[0].split()
            if len(fields) < 2 or fields[0].startswith(";;;"):
                continue
            word = re.sub(r"\(\d+\)$", "", fields[0].lower())
            dictionary[word].add(tuple(phone.lower().translate(STRESS) for phone in fields[1:]))
    return dictionary


def manual_phones(path):
    phones = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            start, end, phone = line.split()
            start, end = float(start), float(end)
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
                raise ValueError("invalid time range")
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: expected start_s end_s phone") from exc
        if phone.casefold() not in SILENCE and end > start:
            phones.append((start, end, phone.lower().translate(STRESS)))
    return phones


def match_manual_words(words, phones, dictionary):
    """Monotonic lexical matching using exact pronunciations and independent ASR for tie breaks.

    Zero-length 'sp' markers need not survive because word lengths come from
    pronunciations. A candidate cannot cross a substantial manually labeled rest.
    """
    symbols = tuple(phone for _, _, phone in phones)
    n = len(symbols)
    previous = [0.0] * (n + 1)
    trace = []
    for text, hint in words:
        variants = sorted(dictionary.get(word_key(text), ()))
        current = previous.copy()
        choices = [0] * (n + 1)
        for end in range(1, n + 1):
            if current[end - 1] > current[end]:
                current[end] = current[end - 1]
                choices[end] = -1
            for variant in variants:
                start = end - len(variant)
                if start < 0 or symbols[start:end] != variant:
                    continue
                if any(phones[i + 1][0] - phones[i][1] > 0.25 for i in range(start, end - 1)):
                    continue
                middle = (phones[start][0] + phones[end - 1][1]) / 2
                distance = abs(middle - hint) if hint is not None else 0
                if distance > 2:
                    continue
                # Prefer longer phonetic matches and small deviation from independent Whisper.
                score = previous[start] + len(variant) + 0.25 - 0.15 * distance
                if score > current[end]:
                    current[end] = score
                    choices[end] = len(variant)
        trace.append(choices)
        previous = current
    end = n
    matched = []
    for index in range(len(words) - 1, -1, -1):
        row = trace[index]
        while row[end] == -1:
            end -= 1
        if count := row[end]:
            matched.append((end - count, end, word_key(words[index][0])))
            end -= count
    return matched[::-1]


def nus_matches(meta_path, phone_path, dictionary):
    meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    phones = manual_phones(phone_path)
    sung = [(word["word"], (word["start"] + word["end"]) / 2)
            for word in meta.get("whisper_words", [])]
    read = [(word, None) for word in meta.get("lyric_words", [])]
    candidates = [match_manual_words(words, phones, dictionary) for words in (sung, read)]
    # Supplementary MMS word times are deliberately not used to define references.
    matches = max(candidates, key=lambda match: sum(end - start for start, end, _ in match))
    return phones, matches
