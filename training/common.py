"""Shared manifest, waveform and token handling."""

import json
import wave
from pathlib import Path

import numpy as np

from ja_ctc import tokenize_line

RATE = 16000


def latin_tokens(text, lang, vocab):
    _, groups, _ = tokenize_line(text, lang, vocab)
    labels = {index: char for char, index in vocab.items() if index != 0}
    return "".join(labels[index] for group in groups for mora in group for index in mora)


def read_manifest(path):
    path = Path(path)
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            rows.append({**row, "audio_path": path.parent / row["audio_path"]})
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    return rows


def write_manifest(path, rows):
    path = Path(path)
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def write_pcm(path, pcm):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        stream.writeframes(np.asarray(pcm, dtype="<i2").tobytes())


def read_pcm(path):
    with wave.open(str(path), "rb") as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, RATE):
            raise ValueError(f"{path}: expected 16 kHz mono PCM16 WAV")
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768


def no_voice_label(text):
    return (text.strip().casefold() in {"sil", "sp", "spn", "pau", "ap", "<sil>", "<eps>", "[sil]", "<unk>"}
            or not any(char.isalnum() for char in text))


def language_for(text, declared=None):
    if declared in {"en", "zh", "ja"}:
        return declared
    if any("\u3041" <= c <= "\u30fa" or "\uff66" <= c <= "\uff9f" for c in text):
        return "ja"
    if any("\u3400" <= c <= "\u9fff" for c in text):
        return "zh"
    return "en"
