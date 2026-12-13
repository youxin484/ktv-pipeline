"""Regression checks for decorative glyphs and the synced-lyrics CTC guard."""

import re

import pytest

import ja_ctc as ctc
import ktv_pipeline as ktv


@pytest.mark.parametrize(("text", "language", "roman", "silent"), [
    (":-Duh yeah, :-D ;-Duh yeah", "ja", "duhyeahduhyeah", {0, 1, 12, 13, 14, 16, 17}),
    ("恋$ベット", "ja", "koibetto", {1}),
    ("中★文 ;-Duh yeah :-)", "zh", "zhongwenduhyeah", {1, 4, 5, 15, 16, 17}),
    ("喜☆欢♡你♥呀※ :-D ;-) :(", "zh", "xihuanniya", {1, 3, 5, 7, 9, 10, 11, 13, 14, 15, 17, 18}),
    ("声がDuh yeah", "ja", "koegaduhyeah", set()),
])
def test_decorative_glyphs_are_kept_at_original_offsets(text, language, roman, silent):
    vocab = {c: i for i, c in enumerate("-abcdefghijklmnopqrstuvwxyz'")}
    reverse = dict(zip(vocab.values(), vocab.keys()))
    readings, groups, convert = ctc.tokenize_line(text, language, vocab)
    labels = lambda sequences: "".join(reverse[i] for group in sequences for mora in group for i in mora)
    assert labels(groups) == roman
    assert ctc.decoration_indices(text) == silent
    chars = [None] * len(text)
    t = 1.0
    for reading, group in zip(readings, groups):
        spans = []
        for ids in group:
            spans.append((t, t + 0.1) if ids else None)
            t += 0.1 if ids else 0
        ctc.project_reading(chars, reading, spans, convert, text)
    for i in ctc.decoration_indices(text):
        assert chars[i] is None
    output = ktv.karaoke_text(text, chars, 1, t, ctc=True)
    assert re.sub(r"\{[^{}]*\}", "", output) == text
    glyph_tags = re.findall(r"(\{\\k(?:f)?\d+\})([^{}])", output)
    assert len(glyph_tags) == len(text)
    for i in ctc.decoration_indices(text):
        assert glyph_tags[i] == (r"{\k0}", text[i])
    assert re.sub(r"\{[^{}]*\}", "", ktv.ass_static_text(text)) == text


def make_cues():
    return [{"text": "あ", "lrc_start": 5.0 * i, "start": 5.0 * i + 3.0,
             "end": 5.0 * i + 4.0, "chars": [(5.0 * i + 3.0, 5.0 * i + 4.0)]}
            for i in range(8)]


def test_lrc_guard_redecodes_drift_and_neighbor_without_stamping_lrc_directly():
    entries = make_cues()
    entries[2]["end"] = 19.2
    entries[3].update(start=21.2, end=22.2, chars=[(21.2, 22.2)])
    untouched = entries[4].copy()
    calls = []

    def decode(block, begin, finish):
        calls.append((block, begin, finish))
        return [{"start": 13.13, "end": 13.85, "chars": [(13.13, 13.85)]},
                {"start": 18.23, "end": 19.2, "chars": [(18.23, 19.2)]}]

    ctc.repair_lrc_drift(entries, list(range(8)), 45.0, decode, lambda _: None)
    assert calls == [([2, 3], 11.5, 23.0)]
    assert entries[3]["start"] == 18.23
    assert entries[3]["_lrc_before_repair"] == (21.2, 22.2)
    assert entries[3]["_ctc_raw_chars"] == [(18.23, 19.2)]
    assert entries[4] == untouched


@pytest.mark.parametrize("incompatible", [False, True])
def test_lrc_guard_ignores_constant_offset_and_incompatible_clock(incompatible):
    entries = make_cues()
    if incompatible:
        for i, e in enumerate(entries):
            e["lrc_start"] = i * 3.0
    before = [e.copy() for e in entries]
    ctc.repair_lrc_drift(entries, list(range(8)), 45.0,
                         lambda *a: pytest.fail("must not decode"), lambda _: None)
    assert entries == before


def test_repeated_drifted_refrain_cannot_take_neighbor_audio():
    entries = make_cues()
    entries.extend({"text": "あ", "lrc_start": 5.0 * i, "start": 5.0 * i + 3.0,
                    "end": 5.0 * i + 4.0, "chars": [(5.0 * i + 3.0, 5.0 * i + 4.0)]}
                   for i in (8, 9))
    for i in (2, 3, 4):
        entries[i].update(start=entries[i]["start"] + 3, end=entries[i]["end"] + 3)
    calls = []

    def decode(block, begin, finish):
        index, = block
        calls.append((index, begin, finish))
        onset = 5.0 * index + 3.12
        return [{"start": onset, "end": onset + 0.7, "chars": [(onset, onset + 0.7)]}]

    ctc.repair_lrc_drift(entries, list(range(len(entries))), 50.0, decode, lambda _: None)
    assert [i for i, _, _ in calls] == [2, 3, 4]
    assert calls[0][1:] == pytest.approx((12.35, 18.55))
    assert entries[4]["start"] == pytest.approx(23.12)


def test_lrc_stamps_keep_plain_lyric_order_with_repeated_line():
    rows = ktv.parse_lrc_rows("[ar:Artist]\n[00:02.12]yeah!\n[00:04.30]次へ\n[00:06.02]yeah!\n")
    assert ktv.lrc_starts_for_lines(["yeah", "次へ", "yeah", "extra"], rows) == [2.12, 4.3, 6.02, None]


def test_verified_opening_prevents_ctc_jumping_from_98_to_232_seconds():
    torch, torchaudio, bundle = ctc.load_backend()
    stamps = [31.01, 34.47, 37.16, 41.35, 43.81, 46.97, 50.02, 52.79, 56.83,
              60.32, 66.98, 72.29, 77.70, 82.71, 92.62, 93.72, 98.50, 104.79,
              110.56, 113.76, 114.64, 119.31, 125.57, 133.41, 140.72, 143.94,
              146.54, 150.92, 154.55, 161.28, 166.33, 171.86, 176.75, 181.79]
    lines = [{"lrc_start": stamp, "text": "hi"} for stamp in stamps]
    onsets = {i: stamp + (0.55 if i < 16 else 133.86) for i, stamp in enumerate(stamps)}
    references = ctc.calibrated_lrc_starts(lines, onsets)
    assert references[16] == pytest.approx(99.05)
    windows = ctc.plan_synced_windows(len(lines), references, 300, [(65.74, 67.9), (211.88, 228.66)])
    owner = next(w for w in windows if w.first_line <= 16 < w.stop_line)
    assert owner.start < 99.05 < owner.end < 150

    vocab = bundle.get_dict(star=None)
    readings, groups, convert = ctc.tokenize_line("hi", "en", vocab)
    block = [(lines[16], readings, groups, convert, [vocab["h"], vocab["i"]])]
    emission = torch.full((1, 2500, len(vocab)), -60.0)
    emission[:, :, 0] = 0
    for frame, score in [(990, 7), (2324, 14)]:
        emission[:, frame, vocab["h"]] = score
        emission[:, frame + 1, vocab["i"]] = score
    before, = ctc.decode_window(block, emission, 0.0, 0.1, torch, torchaudio)
    after, = ctc.decode_window(block, emission, 0.0, 0.1, torch, torchaudio,
                               line_limits=[ctc.synced_search_limits(references, 300)[16]])
    assert before["start"] == pytest.approx(232.4)
    assert after["start"] == pytest.approx(99.0)
    assert ctc.synced_search_limits({16: 99.05, 17: 234.5}, 300)[16][1] == pytest.approx(124.05)


@pytest.mark.parametrize("synced", [False, True])
def test_backwards_rows_are_redecoded_in_lyric_order(synced):
    entries = [
        {"text": "preceding", "start": 90.0, "end": 95.0},
        {"text": "one", "start": 103.0, "end": 108.0},
        {"text": "two", "start": 99.0, "end": 101.0},
        {"text": "following", "start": 115.0, "end": 120.0},
    ]
    refs = {1: 98.0, 2: 104.0, 3: 115.0} if synced else {}
    calls = []

    def decode(block, start, end):
        calls.append((block, start, end))
        return [{"start": 98.2, "end": 99.2, "chars": [(98.2, 99.2)]},
                {"start": 104.1, "end": 105.2, "chars": [(104.1, 105.2)]}]

    ctc.repair_cue_order(entries, [e["text"] for e in entries], 125, decode, lambda _: None,
                         references=refs)
    assert calls == [(["one", "two"], 96.5 if synced else 95.0, 115.0)]
    assert [e["text"] for e in entries] == ["preceding", "one", "two", "following"]
    assert ctc.ordered_cues(entries, 0, 125)
    assert entries[1]["start"] == pytest.approx(98.2)
    assert entries[2]["chars"] == [(104.1, 105.2)]


def test_ass_validator_checks_lyric_order_before_rendering():
    entries = [{"text": "one", "start": 6.0, "end": 7.0},
               {"text": "two", "start": 3.0, "end": 4.0}]
    ass = ktv._dialogue(2, 3.0, 4.0, "KTV_UP", r"{\kf100}two")
    with pytest.raises(ktv.KtvError, match="相邻句演唱重叠"):
        ktv.validate_ass_invariants(entries, ass)


def test_cue_repair_expands_past_displaced_neighbors():
    spans = [(0, 5), (105, 110), (115, 120), (90, 94), (98, 100), (130, 135)]
    entries = [{"text": str(i), "start": a, "end": b} for i, (a, b) in enumerate(spans)]

    def decode(block, start, end):
        assert (block, start, end) == ([1, 2, 3, 4], 5, 130)
        return [{"start": 20 + 20 * i, "end": 25 + 20 * i} for i in range(4)]

    ctc.repair_cue_order(entries, list(range(6)), 140, decode, lambda _: None, references={})
    assert ctc.ordered_cues(entries, 0, 140)
    assert [e["text"] for e in entries] == list(map(str, range(6)))


def test_asr_japanese_readings_ignore_unmatched_tokens_without_losing_offsets():
    # pykakasi can repeat its preceding token when it drops an ASR symbol.
    def convert(text):
        assert text == "君🎵と君だ"
        return [{"orig": word, "hira": hira} for word, hira in (
            ("君", "きみ"), ("君", "きみ"), ("と", "と"), ("君", "きみ"),
            ("�", ""), ("だ", "だ"),
        )]

    readings = ctc.mapped_readings("君🎵と君だ", convert)
    assert [(r.start, r.end, r.morae) for r in readings] == [
        (0, 1, ["き", "み"]), (2, 3, ["と"]), (3, 4, ["き", "み"]), (4, 5, ["だ"]),
    ]


def test_default_checkpoint_prefers_installed_v4(tmp_path, monkeypatch):
    v2 = tmp_path / "song-mms-v2.pt"
    v3 = tmp_path / "song-mms-v3.pt"
    v35 = tmp_path / "song-mms-v3.5.pt"
    v4 = tmp_path / "song-mms-v4.pt"
    monkeypatch.setattr(ktv, "DEFAULT_ALIGNER_CKPT", v4)
    assert ktv.resolve_aligner_checkpoint() is None
    v2.touch()
    assert ktv.resolve_aligner_checkpoint() == v2
    v3.touch()
    assert ktv.resolve_aligner_checkpoint() == v3
    v35.touch()
    assert ktv.resolve_aligner_checkpoint() == v35
    v4.touch()
    assert ktv.resolve_aligner_checkpoint() == v4
    assert ktv.resolve_aligner_checkpoint(v35) == v35
    assert ktv.resolve_aligner_checkpoint(v3) == v3
    assert ktv.resolve_aligner_checkpoint(v2) == v2
    assert ktv.resolve_aligner_checkpoint("baseline") is None


def test_ja_language_auto_routes_to_v5_ja_and_respects_overrides(tmp_path, monkeypatch):
    v35 = tmp_path / "song-mms-v3.5.pt"
    v4 = tmp_path / "song-mms-v4.pt"
    v5ja = tmp_path / "song-mms-v5-ja.pt"
    monkeypatch.setattr(ktv, "DEFAULT_ALIGNER_CKPT", v4)
    v35.touch()
    v4.touch()

    # When v5-ja is missing, ja safely falls back to v4 (and v3.5 if v4 is absent).
    assert ktv.resolve_aligner_checkpoint(language="ja") == v4
    assert ktv.resolve_aligner_checkpoint(language="zh") == v4
    assert ktv.resolve_aligner_checkpoint(language="en") == v4

    # When v5-ja is present, ja automatically routes to it while zh/en stay on v4.
    v5ja.touch()
    assert ktv.resolve_aligner_checkpoint(language="ja") == v5ja
    assert ktv.resolve_aligner_checkpoint(language="JA") == v5ja
    assert ktv.resolve_aligner_checkpoint(language="zh") == v4
    assert ktv.resolve_aligner_checkpoint(language="en") == v4
    assert ktv.resolve_aligner_checkpoint() == v4

    # Explicit checkpoint always overrides language routing.
    assert ktv.resolve_aligner_checkpoint(v4, language="ja") == v4
    assert ktv.resolve_aligner_checkpoint(v35, language="ja") == v35
    assert ktv.resolve_aligner_checkpoint("baseline", language="ja") is None

    # auto_ktv summary preserves the routed checkpoint filename for QQ/UI reporting.
    import auto_ktv
    ja_sum = auto_ktv.alignment_summary({"alignment": "mms_fa", "aligner_checkpoint": str(v5ja), "lyrics_source": "lrclib"})
    zh_sum = auto_ktv.alignment_summary({"alignment": "mms_fa", "aligner_checkpoint": str(v4), "lyrics_source": "lrclib"})
    assert ja_sum["checkpoint"] == "song-mms-v5-ja.pt"
    assert zh_sum["checkpoint"] == "song-mms-v4.pt"


def test_masked_pinyin_window_rejected_before_native_backtracking(monkeypatch):
    torch, audio, bundle = ctc.load_backend()
    vocab = bundle.get_dict(star=None)
    text = "等到放晴的那天也许我会比较好一点"
    readings, groups, convert = ctc.tokenize_line(text, "zh", vocab)
    ids = [label for group in groups for mora in group for label in mora]
    assert len(ids) == 47 and ids[43] == vocab["d"]
    scores = torch.zeros(1, 100, len(vocab))
    scores[:, :50, 1:] = -torch.inf
    block = [({"text": text}, readings, groups, convert, ids)]
    monkeypatch.setattr(audio.functional, "forced_align", lambda *_: pytest.fail("unreachable trellis"))
    with pytest.raises(ctc.CtcPathError, match="44/47"):
        ctc.decode_window(block, scores, 0, .02, torch, audio, line_limits=[(0, 1.86)])


@pytest.mark.parametrize("ids, frames", [([1, 1], 2), ([1], 0), ([0], 1), ([3], 2), ([], 1)])
def test_invalid_ctc_window(ids, frames):
    torch, audio, _ = ctc.load_backend()
    with pytest.raises(ctc.CtcPathError):
        ctc.decode_window([({}, [], [], None, ids)], torch.zeros(1, frames, 3), 0, .02, torch, audio)


def test_native_index_error_retries_acoustically_and_skips_symbols(monkeypatch):
    import numpy as np

    torch, audio, bundle = ctc.load_backend()
    vocab = bundle.get_dict(star=None)
    scores = torch.full((1, 50, len(vocab)), -50.)
    scores[:, :, 0] = 0
    for i, char in enumerate("dian"):
        scores[:, 5 + i, vocab[char]] = 10

    def predict(_):
        return scores

    predict.close = lambda: None
    monkeypatch.setattr(ctc, "emission_predictor", lambda *a, **kw: predict)
    monkeypatch.setattr(ctc, "calibrated_lrc_starts", lambda rows, onsets=None: {0: .1} if onsets is not None else {})
    native = audio.functional.forced_align
    calls = []

    def forced_align(emission, targets):
        calls.append(emission.shape[-1])
        if len(calls) == 1:
            raise IndexError("invalid backtrack")
        return native(emission, targets)

    monkeypatch.setattr(audio.functional, "forced_align", forced_align)
    fixed = [{"text": ""}, {"text": "♫ …"}, {"text": "点", "lrc_start": .1}]
    row, = ctc.align_lyrics(fixed, None, [], language="zh", device="cpu", log=lambda _: None,
                            read_wav=lambda _: (np.zeros(16000, dtype=np.float32), 16000))
    assert calls[0] > calls[1] == len(vocab)
    assert row["text"] == "点" and row["start"] == pytest.approx(.1)


def test_title_only_query_skips_isolated_intro_credit():
    rows = [{"text": "歌手 - 歌名", "lrc_start": .18}, {"text": "歌词", "lrc_start": 29}]
    assert ktv.drop_lrc_title_credit(rows, "歌名") == rows[1:]
    rows[1]["lrc_start"] = 2
    assert ktv.drop_lrc_title_credit(rows, "歌名") == rows
