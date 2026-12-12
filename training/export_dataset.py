"""Export train/validation WAV clips and manifests grouped by original song."""

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from ja_ctc import load_backend
from ktv_pipeline import require_tool, vocals_cache_path
from training.common import RATE, language_for, latin_tokens, no_voice_label, read_manifest, write_manifest, write_pcm
from training.nus48e import load_pronunciations, nus_matches


@dataclass(frozen=True)
class Interval:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Clip:
    audio: Path
    text: str
    lang: str
    song_id: str
    source: str
    start: float = 0.0
    end: float | None = None
    truth: Interval | None = None
    words: tuple[Interval, ...] = ()
    morae: tuple[Interval, ...] = ()
    singer_id: str = ""


def cached_songs(root):
    """Locate the correct stem; ambiguous old caches are skipped."""
    for debug in sorted(root.glob("*/work/entries_debug.json")):
        work = debug.parent
        try:
            meta_file = work / "meta.json"
            meta = json.loads(meta_file.read_text(encoding="utf-8-sig")) if meta_file.exists() else {}
            entries = json.loads(debug.read_text(encoding="utf-8-sig"))
            song = meta.get("song") or work.parent.name
            mix = work / "audio.wav"
            expected = vocals_cache_path(mix, work / "demucs", song=song) if mix.is_file() else None
            stems = list(work.glob("demucs/**/vocals.wav"))
            if expected and expected.is_file():
                audio = expected
            elif len(stems) == 1:
                audio = stems[0]
            else:
                print(f"跳过 {work.parent.name}：缺少唯一的 Demucs 人声缓存", file=sys.stderr)
                continue
            yield song, audio, entries, meta
        except (OSError, ValueError) as exc:
            print(f"跳过 {debug}: {exc}", file=sys.stderr)


def from_output(root):
    for song, audio, entries, meta in cached_songs(root):
        lang = language_for(" ".join(e["text"] for e in entries), meta.get("language"))
        for entry in entries:
            text = entry["text"].strip()
            if no_voice_label(text) or entry.get("timing_fallback") or entry.get("_timing_fallback"):
                continue
            # Older stable-ts debug files did not record per-line fallback.
            # Only export rows with positive evidence of an actual alignment.
            if not (entry.get("ctc_window") or entry.get("ctc_raw_chars")
                    or (entry.get("word_timed") and entry.get("timing_fallback") is False)):
                continue
            start, end = float(entry["start"]), float(entry["end"])
            if not (math.isfinite(start) and math.isfinite(end) and start >= 0 and 0.4 <= end - start <= 15):
                continue
            yield Clip(audio, text, lang, song, "output", start, end)


def from_opencpop(root):
    root = root if (root / "transcriptions.txt").is_file() else root / "segments"
    for number, line in enumerate((root / "transcriptions.txt").read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split("|")
        if len(fields) < 2:
            raise ValueError(f"transcriptions.txt:{number}: expected utterance_id|text|...")
        utterance, text = (field.strip() for field in fields[:2])
        match = re.fullmatch(r"(\d{4})\d{6}", utterance)
        if not match:
            raise ValueError(f"transcriptions.txt:{number}: invalid Opencpop utterance ID {utterance!r}")
        # The canonical utterance IDs consist of a four-digit song ID and six-digit segment ID.
        yield Clip(root / "wavs" / f"{utterance}.wav", text, "zh", f"opencpop:{match[1]}", "opencpop")


def from_nus48e(root, dictionary_path):
    dictionary = load_pronunciations(dictionary_path)
    corpus = root / "corpus"
    for audio in sorted(corpus.glob("*/sing/*.wav")):
        singer = audio.relative_to(corpus).parts[0]
        transcript = root / "whisper_align" / audio.relative_to(corpus).with_suffix(".json")
        phones, matches = nus_matches(transcript, audio.with_suffix(".txt"), dictionary)
        groups = []
        for first, end, word in matches:
            start_s, end_s = phones[first][0], phones[end - 1][1]
            if (not groups or first != groups[-1][-1][1]
                    or start_s - groups[-1][-1][2].end >= 0.65
                    or end_s - groups[-1][0][2].start > 12.0):
                groups.append([])
            groups[-1].append((first, end, Interval(start_s, end_s, word)))
        for group in groups:
            first, end = group[0][0], group[-1][1]
            phrase, words = make_phrase([word for _, _, word in group], "en")
            # Keep surrounding instrumental audio where available. Avoid adding
            # adjacent unlabeled vocal phones to the sample.
            start = max(0.0, phrase.start - 0.35, phones[first - 1][1] if first else 0)
            stop = min(phrase.end + 0.35, phones[end][0] if end < len(phones) else float("inf"))
            yield Clip(audio, phrase.text, "en", f"nus48e:{audio.stem}", "nus48e",
                       start, stop, phrase, words, singer_id=f"nus48e:{singer}")


GTS_LANGS = {"Chinese": "zh", "Japanese": "ja", "English": "en"}
NUS_TITLES = dict(enumerate((
    "Edelweiss", "Do-Re-Mi", "Jingle Bells", "Silent Night", "Wonderful Tonight",
    "Moon River", "Rhythm of the Rain", "I Have a Dream", "Love Me Tender",
    "Twinkle Twinkle Little Star", "You Are My Sunshine", "Proud of You", "",
    "Lemon Tree", "Can You Feel the Love Tonight", "", "Seasons in the Sun",
    "The Show", "The Rose", "Right Here Waiting",
), 1))


SONG_ALIASES = {
    "后来": "未来へ",
    "後來": "未来へ",
    "最初的梦想": "銀の龍の背に乗って",
    "最初的夢想": "銀の龍の背に乗って",
    "爱してる": "愛してる",
    "lovestroy": "lovestory",
}


def canonical_song(title):
    normalized = unicodedata.normalize("NFKC", title).casefold()
    normalized = re.sub(r"\s*\([^)]*(?:バージョン|version|cover|翻唱)[^)]*\)\s*$", "", normalized)
    key = "".join(c for c in normalized if c.isalnum())
    return SONG_ALIASES.get(key, key)


def gtsinger_words(audio):
    annotation = audio.with_suffix(".json")
    if annotation.is_file():
        records = json.loads(annotation_text(annotation))
        return [Interval(float(row["start_time"]), float(row["end_time"]), row["word"].strip())
                for row in records]
    for grid in (audio.with_suffix(".TextGrid"), audio.with_name(audio.stem + "_TextGrid")):
        if grid.is_file():
            for name, rows in parse_textgrid(grid).items():
                if name.casefold().strip() in {"word", "words", "lyrics", "text"}:
                    return rows
    return []


def from_gtsinger(root):
    for folder, lang in GTS_LANGS.items():
        branch = root / folder
        if not branch.is_dir():
            raise ValueError(f"GTSinger is missing {branch}")
        for audio in sorted(branch.rglob("*.wav")):
            parts = audio.relative_to(branch).parts
            if len(parts) != 5 or "speech" in parts[3].casefold():
                continue
            # singer / technique / song / rendition group / segment.wav
            song_id = f"song:{canonical_song(parts[2])}"
            words = []
            for word in gtsinger_words(audio):
                label = word.text
                if re.fullmatch(r"<[^>]+>", label) or no_voice_label(label):
                    continue
                if not (math.isfinite(word.start) and math.isfinite(word.end) and 0 <= word.start < word.end):
                    continue
                if words and word.start < words[-1].end - 0.03:
                    raise ValueError(f"{audio}: overlapping or out-of-order words")
                words.append(word)
            if not words:
                continue
            groups = [[words[0]]]
            for word in words[1:]:
                if word.end - groups[-1][0].start > 14.4:
                    groups.append([])
                groups[-1].append(word)
            for i, group in enumerate(groups):
                phrase, members = make_phrase(group, lang)
                previous_end = groups[i - 1][-1].end if i else 0
                next_start = groups[i + 1][0].start if i + 1 < len(groups) else float("inf")
                yield Clip(audio, phrase.text, lang, song_id, "gtsinger",
                           max(previous_end, phrase.start - 0.25),
                           min(next_start, phrase.end + 0.25), phrase, members,
                           singer_id=f"gtsinger:{parts[0]}")


def blind_song_ids(root):
    """Use cached MV titles for exclusion only; never load cached audio for training."""
    titles = set()
    for path in root.glob("*/work/meta.json"):
        meta = json.loads(path.read_text(encoding="utf-8-sig"))
        for title in (path.parents[1].name, meta.get("song")):
            if not title:
                continue
            titles.add(canonical_song(title))
            _, separator, song = title.partition(" ")
            if separator:
                titles.add(canonical_song(song))
        if meta.get("video"):
            titles.add(canonical_song(Path(meta["video"]).stem))
    return {f"song:{title}" for title in titles if title}


def annotation_text(path):
    data = path.read_bytes()
    return data.decode("utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")


def parse_lab(path):
    """Read HTK ticks (100 ns); each label is a lexical word or phrase."""
    intervals = []
    for number, row in enumerate(annotation_text(path).splitlines(), 1):
        if not row.strip() or row.lstrip().startswith("#"):
            continue
        try:
            start, end, label = row.split(maxsplit=2)
            intervals.append(Interval(int(start) / 1e7, int(end) / 1e7, label.strip().strip('"')))
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: expected start_tick end_tick label") from exc
    return intervals


# PJS uses Japanese HTK monophones. A consonant plus its following vowel
# contributes one timed mora; nasal and geminate closures have their own span.
PJS_VOWELS = "aiueo"
PJS_SYLLABLES = {
    "": "あ い う え お", "k": "か き く け こ", "g": "が ぎ ぐ げ ご",
    "s": "さ し す せ そ", "z": "ざ じ ず ぜ ぞ", "t": "た ち つ て と",
    "d": "だ ぢ づ で ど", "n": "な に ぬ ね の", "h": "は ひ ふ へ ほ",
    "b": "ば び ぶ べ ぼ", "p": "ぱ ぴ ぷ ぺ ぽ", "m": "ま み む め も",
    "r": "ら り る れ ろ", "y": "や い ゆ いぇ よ", "w": "わ うぃ う うぇ を",
    "sh": "しゃ し しゅ しぇ しょ", "j": "じゃ じ じゅ じぇ じょ",
    "ch": "ちゃ ち ちゅ ちぇ ちょ", "ts": "つぁ つぃ つ つぇ つぉ",
    "f": "ふぁ ふぃ ふ ふぇ ふぉ", "v": "ゔぁ ゔぃ ゔ ゔぇ ゔぉ",
    **{initial + "y": f"{kana}ゃ {kana} {kana}ゅ {kana}ぇ {kana}ょ"
       for initial, kana in zip("kgbpmnrh", "きぎびぴみにりひ", strict=True)},
}
PJS_SYLLABLES = {initial: dict(zip(PJS_VOWELS, kana.split(), strict=True))
                 for initial, kana in PJS_SYLLABLES.items()}


def pjs_morae(path):
    morae = []
    consonant = None
    previous_end = 0.0
    for phone in parse_lab(path):
        if not 0 <= phone.start <= phone.end or phone.start < previous_end - 0.001:
            raise ValueError(f"{path}: nonmonotone phoneme timestamps")
        previous_end = phone.end
        if phone.start == phone.end:
            continue
        name = phone.text
        if no_voice_label(name) or name.casefold() in {"exh", "gs", "vf", "xx"}:
            consonant = None
        elif name in {"N", "cl", "q"}:
            morae.append(Interval(phone.start, phone.end, "ん" if name == "N" else "っ"))
            consonant = None
        # Only fold devoiced vowels. N is a moraic nasal, n a consonant.
        elif (vowel := name.removesuffix(":").lower()) in PJS_SYLLABLES[""]:
            initial = consonant.text if consonant else ""
            spelling = PJS_SYLLABLES[initial][vowel]
            morae.append(Interval(consonant.start if consonant else phone.start, phone.end, spelling))
            consonant = None
        elif name in PJS_SYLLABLES:
            consonant = phone
        else:
            raise ValueError(f"{path}: unsupported PJS phoneme {name!r}")
    return morae


def from_pjs(root, manual=None):
    """Read only song WAVs and their HTK phone labels; prefer the manual v2 relabel."""
    audios = sorted(root.rglob("pjs*_song.wav"))
    if not audios:
        raise ValueError(f"{root}: no pjs*_song.wav files")
    if manual is None:
        manual = next((folder for parent in (root, root.parent)
                       if (folder := parent / "pjs-manual-labels").is_dir()), None)
    labels = {}
    if manual is not None:
        if not manual.is_dir():
            raise ValueError(f"{manual}: PJS manual-label directory does not exist")
        for lab in sorted(manual.rglob("*.lab")):
            song = lab.stem.removesuffix("_song")
            priority = 2 if "v2" in lab.relative_to(manual).parts or manual.name == "v2" else 1
            if song not in labels or priority > labels[song][0]:
                labels[song] = (priority, lab)
    for audio in audios:
        song = audio.stem.removesuffix("_song")
        if song in labels:
            lab = labels[song][1]
        else:
            lab = next((path for path in (audio.with_suffix(".lab"), audio.with_name(song + ".lab"))
                        if path.is_file()), None)
        if lab is None:
            raise ValueError(f"{audio}: missing PJS phoneme labels")
        for phrase, members in group_words(pjs_morae(lab), "ja"):
            yield Clip(audio, phrase.text, "ja", f"pjs:{song}", "pjs",
                       max(0.0, phrase.start - 0.15), phrase.end + 0.15, phrase, morae=members,
                       singer_id="pjs:singer01")


def parse_textgrid(path):
    """Read interval tiers from Praat long and short text files."""
    data = annotation_text(path)
    quoted = r'"((?:""|[^"])*)"'
    num = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
    unquote = lambda s: s.replace('""', '"')
    if re.search(r"(?m)^\s*item\s*\[\d+\]:", data):
        tiers = {}
        interval = re.compile(rf"xmin\s*=\s*({num})\s+xmax\s*=\s*({num})\s+text\s*=\s*{quoted}")
        for tier in re.split(r"(?m)^\s*item\s*\[\d+\]:", data)[1:]:
            name = re.search(rf"name\s*=\s*{quoted}", tier)
            if re.search(r'class\s*=\s*"IntervalTier"', tier) and name:
                tiers[unquote(name[1])] = [Interval(float(a), float(b), unquote(t))
                                           for a, b, t in interval.findall(tier)]
        return tiers
    body = data.splitlines()[2:]
    values = iter(re.findall(r'"(?:\"\"|[^"])*"|<[^>]+>|[^\s]+', "\n".join(body)))
    tiers = {}
    try:
        next(values), next(values)
        if next(values) != "<exists>":
            return tiers
        for _ in range(int(next(values))):
            kind, name = next(values), unquote(next(values)[1:-1])
            next(values), next(values)
            count = int(next(values))
            if kind == '"IntervalTier"':
                tiers[name] = [Interval(float(next(values)), float(next(values)),
                                        unquote(next(values)[1:-1])) for _ in range(count)]
            elif kind == '"TextTier"':
                for _ in range(count):
                    next(values), next(values)
            else:
                raise ValueError(f"unsupported tier type {kind}")
    except (StopIteration, ValueError) as exc:
        raise ValueError(f"{path}: invalid Praat TextGrid") from exc
    return tiers


def group_words(words, lang, gap=0.45):
    group = []
    for word in words:
        if group and (word.start - group[-1].end >= gap or word.end - group[0].start > 14.6):
            yield make_phrase(group, lang)
            group = []
        group.append(word)
    if group:
        yield make_phrase(group, lang)


def make_phrase(words, lang):
    separator = " " if lang == "en" else ""
    return Interval(words[0].start, words[-1].end, separator.join(w.text for w in words)), tuple(words)


def from_lab_dir(root, *, lang=None, lab_unit="line", tier=None, song_map=None):
    annotations = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in {".lab", ".textgrid"} and path.is_file():
            stem = path.with_suffix("")
            if stem not in annotations or path.suffix.lower() == ".textgrid":
                annotations[stem] = path
    for stem, path in annotations.items():
        audio = next((p for p in stem.parent.glob(stem.name + ".*") if p.suffix.lower() == ".wav"), None)
        if audio is None:
            print(f"跳过 {path}：缺少同名 WAV", file=sys.stderr)
            continue
        if path.suffix.lower() == ".lab":
            rows = parse_lab(path)
            lines, words = (rows, []) if lab_unit == "line" else ([], rows)
        else:
            tiers = parse_textgrid(path)
            selected = {name.casefold().strip(): rows for name, rows in tiers.items()}
            words = next((selected[n] for n in ("words", "word", "token", "tokens") if n in selected), [])
            lines = next((selected[n] for n in ("lines", "line", "sentence", "sentences", "phrase",
                                                 "lyrics", "text", "utterance", "utterances") if n in selected), [])
            if tier:
                key = tier.casefold().strip()
                if key not in selected:
                    raise ValueError(f"{path}: no interval tier named {tier!r}")
                if lab_unit == "word":
                    lines, words = [], selected[key]
                else:
                    lines = selected[key]
            if not lines and not words:
                print(f"跳过 {path}：没有可识别的歌词或词层，可用 --tier 指定", file=sys.stderr)
                continue
        lines = [row for row in lines if not no_voice_label(row.text)]
        words = [row for row in words if not no_voice_label(row.text)]
        language = language_for(" ".join(row.text for row in lines or words), lang)
        phrases = ((line, tuple(word for word in words
                                if line.start <= (word.start + word.end) / 2 < line.end))
                   for line in lines) if lines else group_words(words, language)
        song = stem.relative_to(root).as_posix()
        if song_map is not None and not song_map.get(song):
            raise ValueError(f"--lab-song-map is missing a song_id for {song!r}")
        song_id = song_map[song] if song_map is not None else f"lab:{song}"
        for phrase, members in phrases:
            yield Clip(audio, phrase.text, language, song_id, path.suffix.lower()[1:],
                       max(0.0, phrase.start - 0.15), phrase.end + 0.15, phrase, members)


def split_by_song(rows, val_ratio=0.2, seed=42):
    if not 0 < val_ratio < 1:
        raise ValueError("val ratio must be between 0 and 1")
    songs = sorted({row["song_id"] for row in rows})
    if len(songs) < 2:
        raise ValueError("至少需要两首歌才能按 song_id 切分训练与验证集")
    random.Random(seed).shuffle(songs)
    val_songs = set(songs[:max(1, min(len(songs) - 1, round(len(songs) * val_ratio)))])
    return ([r for r in rows if r["song_id"] not in val_songs],
            [r for r in rows if r["song_id"] in val_songs])


def split_by_language_and_song(rows, val_ratio=0.2, seed=42):
    if not 0 < val_ratio < 1:
        raise ValueError("val ratio must be between 0 and 1")
    songs = defaultdict(set)
    reverse = defaultdict(set)
    for row in rows:
        songs[row["lang"]].add(row["song_id"])
        reverse[row["song_id"]].add(row["lang"])
    if set(songs) != {"zh", "ja", "en"} or any(len(ids) < 2 for ids in songs.values()):
        raise ValueError("三语切分需要中、日、英每种语言至少两首不同的歌")
    goals = {lang: max(1, min(len(ids) - 1, round(len(ids) * val_ratio))) for lang, ids in songs.items()}
    ordered = sorted(reverse)
    random.Random(seed).shuffle(ordered)
    val = set()
    counts = dict.fromkeys(songs, 0)
    for lang in sorted(songs, key=lambda key: (len(songs[key]), key)):
        for song_id in ordered:
            if counts[lang] >= goals[lang]:
                break
            if song_id in val or song_id not in songs[lang]:
                continue
            if any(counts[other] + 1 >= len(songs[other]) for other in reverse[song_id]):
                continue
            val.add(song_id)
            for other in reverse[song_id]:
                counts[other] += 1
    if not all(counts.values()):
        raise ValueError("无法同时为各语种保留独立验证歌曲")
    return [r for r in rows if r["song_id"] not in val], [r for r in rows if r["song_id"] in val]


def decode_audio(ffmpeg, path):
    proc = subprocess.run([str(ffmpeg), "-nostdin", "-v", "error", "-i", str(path), "-vn",
                           "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"],
                          capture_output=True)
    if proc.returncode:
        message = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"FFmpeg 无法读取 {path}：{message}")
    return np.frombuffer(proc.stdout, dtype="<i2")


def decode_groups(groups, ffmpeg, workers):
    if workers == 1:
        for path, group in groups.items():
            yield path, group, decode_audio(ffmpeg, path)
        return
    items = list(groups.items())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(items), workers * 2):
            batch = items[offset:offset + workers * 2]
            signals = pool.map(lambda item: decode_audio(ffmpeg, item[0]), batch)
            for (path, group), samples in zip(batch, signals, strict=True):
                yield path, group, samples


def split_with_adaptation(rows, val_ratio, seed, max_output_fraction):
    reference = [row for row in rows if row["source"] != "output"]
    train, val = split_by_song(reference, val_ratio, seed)
    held_out = {row["song_id"] for row in val}
    local = [row for row in rows if row["source"] == "output" and row["song_id"] not in held_out]
    random.Random(seed).shuffle(local)
    limit = math.floor(len(train) * max_output_fraction / (1 - max_output_fraction))
    return train + local[:limit], val


def export_clips(clips, out, vocab, ffmpeg, val_ratio=0.2, seed=42, *,
                 max_output_fraction=None, stratify_lang=False, workers=1, write_splits=True):
    groups = defaultdict(list)
    for clip in clips:
        groups[clip.audio].append(clip)
    rows = []
    pcm_seen = set()
    duplicates = 0
    incomplete_morae = 0
    (out / "audio").mkdir(parents=True, exist_ok=True)
    for path, group, samples in decode_groups(groups, ffmpeg, workers):
        for clip in group:
            start = max(0, round(clip.start * RATE))
            end = min(len(samples), round(clip.end * RATE)) if clip.end is not None else len(samples)
            if clip.morae and clip.morae[-1].end > end / RATE + 0.001:
                complete = tuple(mora for mora in clip.morae if mora.end <= end / RATE + 0.001)
                incomplete_morae += len(clip.morae) - len(complete)
                if not complete:
                    continue
                end = min(end, round(clip.morae[len(complete)].start * RATE))
                phrase, _ = make_phrase(complete, clip.lang)
                clip = replace(clip, text=phrase.text, truth=phrase, morae=complete)
            if no_voice_label(clip.text):
                continue
            try:
                tokens = latin_tokens(clip.text, clip.lang, vocab)
            except ValueError as exc:
                print(f"跳过 {path} ({clip.start:.2f}s)：{exc}", file=sys.stderr)
                continue
            duration = (end - start) / RATE
            required = len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:]))
            # MMS_FA produces approximately one frame per 320 samples, with a 400 sample receptive field.
            if not tokens or not 0.4 <= duration <= 15 or required > (end - start - 400) // 320 + 1:
                continue
            key = hashlib.sha256(repr((path.resolve(), start, end, clip.text, clip.lang)).encode()).hexdigest()[:24]
            relative = f"audio/{key}.wav"
            row = {"audio_path": relative, "text": clip.text, "tokens": tokens, "lang": clip.lang,
                   "duration_s": duration, "song_id": clip.song_id, "singer_id": clip.singer_id,
                   "source": clip.source}
            if clip.truth:
                if not (start / RATE - 0.001 <= clip.truth.start < clip.truth.end <= end / RATE + 0.001):
                    continue
                def boundary(interval):
                    return {"text": interval.text, "start_s": round(interval.start - start / RATE, 6),
                            "end_s": round(interval.end - start / RATE, 6)}

                def indexed(intervals):
                    # Concatenated Japanese lyrics retain the spelling's original offsets,
                    # even across adjacent repeated labels or small kana.
                    exact = clip.lang == "ja" and "".join(i.text for i in intervals) == clip.text
                    position = 0
                    for interval in intervals:
                        item = boundary(interval)
                        if exact:
                            stop = position + len(interval.text)
                            item.update(char_start=position, char_end=stop)
                            position = stop
                        yield item

                row["truth"] = {"line": boundary(clip.truth), "words": list(indexed(clip.words))}
                if clip.morae:
                    row["truth"]["morae"] = list(indexed(clip.morae))
            pcm = samples[start:end]
            if stratify_lang:
                fingerprint = hashlib.sha256(pcm.tobytes()).digest()
                if fingerprint in pcm_seen:
                    duplicates += 1
                    continue
                pcm_seen.add(fingerprint)
            write_pcm(out / relative, pcm)
            rows.append(row)
    if incomplete_morae:
        print(f"PJS 跳过 {incomplete_morae} 个超出 WAV 的末尾假名拍", flush=True)
    if stratify_lang:
        print(f"排除 {duplicates} 条导出后波形完全相同的片段", flush=True)
        train, val = split_by_language_and_song(rows, val_ratio, seed)
    elif max_output_fraction is None:
        train, val = split_by_song(rows, val_ratio, seed)
    else:
        train, val = split_with_adaptation(rows, val_ratio, seed, max_output_fraction)
    if write_splits:
        for name, subset in (("manifest", rows), ("train", train), ("val", val)):
            write_manifest(out / f"{name}.jsonl", subset)
    return train, val


def assert_disjoint_song_splits(train, dev, test):
    """Hard guard: train, dev, and test must share zero song_id values pairwise."""
    splits = {
        "train": {row["song_id"] for row in train},
        "dev": {row["song_id"] for row in dev},
        "test": {row["song_id"] for row in test},
    }
    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        shared = sorted(splits[left] & splits[right])
        if shared:
            raise ValueError(f"song_id overlap between {left} and {right}: {shared}")


def protected_split_inputs(base, benchmark, out, dev_ratio, seed):
    if out.resolve() in {base.resolve().parent, benchmark.resolve().parent}:
        raise ValueError("write protected splits to a new directory to preserve the original manifests")
    rows, held_out = read_manifest(base), read_manifest(benchmark)
    if not held_out or not all(row.get("truth") for row in held_out):
        raise ValueError("the protected benchmark must have reference boundaries")
    protected_ids = {row["song_id"] for row in held_out}
    if protected_ids.intersection(row["song_id"] for row in rows):
        raise ValueError("base training and protected benchmark share song IDs")
    train, val = split_by_language_and_song(rows, dev_ratio, seed)
    assert_disjoint_song_splits(train, val, held_out)
    return train, val, held_out


def merge_pjs_split(train, val, base_splits, out):
    """Merge with a song-level development split of the old training set and lock test.jsonl."""
    base_train, base_val, benchmark = base_splits
    locked_ids = {row["song_id"] for row in base_train + base_val + benchmark}
    if any(row["song_id"] in locked_ids for row in train + val):
        raise ValueError("PJS song_id collides with the base or protected benchmark")
    # Also catch exact decoded PCM copied under a renamed WAV or song ID.
    def pcm_digest(path):
        import wave

        with wave.open(str(path), "rb") as wav:
            return hashlib.sha256(wav.readframes(wav.getnframes())).digest()

    protected_pcm = {pcm_digest(row["audio_path"]) for row in benchmark}
    candidates = {out / row["audio_path"] for row in train + val}
    candidates.update(row["audio_path"] for row in base_train + base_val)
    if any(pcm_digest(path) in protected_pcm for path in candidates):
        raise ValueError("a training or development waveform matches the protected benchmark")

    def portable(rows):
        for row in rows:
            audio = row["audio_path"].resolve()
            try:
                path = os.path.relpath(audio, out.resolve())
            except ValueError:  # Windows paths on different volumes
                path = str(audio)
            yield {**row, "audio_path": Path(path).as_posix()}

    merged_train = list(portable(base_train)) + train
    merged_dev = list(portable(base_val)) + val
    locked_test = list(portable(benchmark))
    assert_disjoint_song_splits(merged_train, merged_dev, locked_test)

    write_manifest(out / "pjs_train.jsonl", train)
    write_manifest(out / "pjs_val.jsonl", val)
    write_manifest(out / "train.jsonl", merged_train)
    write_manifest(out / "dev.jsonl", merged_dev)
    write_manifest(out / "val.jsonl", merged_dev)
    write_manifest(out / "test.jsonl", locked_test)
    write_manifest(out / "manifest.jsonl", merged_train + merged_dev)
    return merged_train, merged_dev


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-output", type=Path)
    parser.add_argument("--from-opencpop", type=Path)
    parser.add_argument("--from-nus48e", type=Path, help="NUS-48E corpus/ 与 whisper_align/ 所在目录")
    parser.add_argument("--from-gtsinger", type=Path, help="GTSinger 三语原始目录")
    parser.add_argument("--from-pjs", type=Path, help="PJS_corpus_ver1.1 with song WAVs and HTK labels")
    parser.add_argument("--pjs-manual-labels", type=Path, help="override the detected pjs-manual-labels directory")
    parser.add_argument("--base-train-manifest", type=Path, help="existing trilingual training split to mix with PJS")
    parser.add_argument("--benchmark-manifest", type=Path, help="immutable held-out benchmark; never used for training or early stopping")
    parser.add_argument("--base-dev-ratio", type=float, default=0.15, help="held-out song proportion within base training")
    parser.add_argument("--exclude-blind-output", type=Path, help="只读本地 MV 标题，用于排除同曲语料")
    parser.add_argument("--nus-dict", type=Path, help="CMU pronunciation dictionary，默认在 NUS-48E 根目录")
    parser.add_argument("--max-output-fraction", type=float, help="允许进入训练的本地 output 片段比例上限")
    parser.add_argument("--from-lab-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1, help="并行重采样的 WAV 文件数")
    parser.add_argument("--lab-lang", choices=["ja", "en", "zh"])
    parser.add_argument("--lab-unit", choices=["line", "word"], default="line")
    parser.add_argument("--tier", help="TextGrid 歌词层名")
    parser.add_argument("--lab-song-map", type=Path,
                        help="JSON 对象：相对标注文件路径（去除扩展名）到原始 song_id，用于已分段语料")
    args = parser.parse_args(argv)
    if not any((args.from_output, args.from_opencpop, args.from_lab_dir, args.from_nus48e, args.from_gtsinger, args.from_pjs)):
        parser.error("至少指定一个数据来源")
    if args.pjs_manual_labels and not args.from_pjs:
        parser.error("--pjs-manual-labels requires --from-pjs")
    if bool(args.base_train_manifest) != bool(args.benchmark_manifest):
        parser.error("--base-train-manifest and --benchmark-manifest must be supplied together")
    base_splits = None
    if args.base_train_manifest:
        if not args.from_pjs or any((args.from_output, args.from_opencpop, args.from_lab_dir,
                                    args.from_nus48e, args.from_gtsinger, args.max_output_fraction is not None)):
            parser.error("protected base-manifest merging requires PJS as the only new source")
        base_splits = protected_split_inputs(args.base_train_manifest, args.benchmark_manifest, args.out_dir,
                                             args.base_dev_ratio, args.seed)
    if args.from_gtsinger and (args.from_output or args.max_output_fraction is not None):
        parser.error("GTSinger 三语导出只接收语料库，不能混入本地 output")
    if args.max_output_fraction is not None and not 0 <= args.max_output_fraction < 1:
        parser.error("--max-output-fraction must be in [0, 1)")
    if args.workers < 1:
        parser.error("--workers must be positive")
    _, _, bundle = load_backend()
    clips = []
    if args.from_output:
        clips.extend(from_output(args.from_output))
    if args.from_opencpop:
        clips.extend(from_opencpop(args.from_opencpop))
    if args.from_nus48e:
        clips.extend(from_nus48e(args.from_nus48e, args.nus_dict or args.from_nus48e / "cmudict.dict"))
    if args.from_gtsinger:
        for i, clip in enumerate(clips):
            if clip.source == "nus48e":
                title = NUS_TITLES.get(int(clip.song_id.partition(":")[2]))
                if title:
                    clips[i] = replace(clip, song_id=f"song:{canonical_song(title)}")
        clips.extend(from_gtsinger(args.from_gtsinger))
    if args.from_pjs:
        clips.extend(from_pjs(args.from_pjs, args.pjs_manual_labels))
    if args.exclude_blind_output:
        exclusions = blind_song_ids(args.exclude_blind_output)
        kept = [clip for clip in clips if clip.song_id not in exclusions]
        print(f"本地盲测同曲排除 {len(clips) - len(kept)} 条语料", flush=True)
        clips = kept
    if args.from_lab_dir:
        mapping = None
        if args.lab_song_map:
            mapping = json.loads(args.lab_song_map.read_text(encoding="utf-8-sig"))
            if not isinstance(mapping, dict) or not all(isinstance(v, str) and v.strip() for v in mapping.values()):
                parser.error("--lab-song-map must be a JSON object with nonempty string values")
        clips.extend(from_lab_dir(args.from_lab_dir, lang=args.lab_lang, lab_unit=args.lab_unit,
                                  tier=args.tier, song_map=mapping))
    ffmpeg = require_tool("ffmpeg", "FFMPEG_BIN", "需要项目 bin 中的 ffmpeg 或 PATH。")
    train, val = export_clips(clips, args.out_dir, bundle.get_dict(star=None), ffmpeg, args.val_ratio, args.seed,
                              max_output_fraction=args.max_output_fraction, stratify_lang=bool(args.from_gtsinger),
                              workers=args.workers, write_splits=base_splits is None)
    if base_splits is not None:
        train, val = merge_pjs_split(train, val, base_splits, args.out_dir)
    print(f"已导出 {len(train)} 条训练、{len(val)} 条验证样本 → {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
