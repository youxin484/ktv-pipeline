import json
import re
import string
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import auto_ktv
import ja_ctc
import ktv_pipeline as ktv
import mcp_server


VOCAB = {c: i for i, c in enumerate("-" + string.ascii_lowercase + "'")}
LETTERS = {i: c for c, i in VOCAB.items()}


def entry(text, start, end):
    return {"text": text, "trans": "", "start": start, "end": end,
            "chars": ktv.uniform_char_times(text, start, end), "_ctc_timed": True}


def render(entries, mode="roll"):
    return ktv.build_ass(entries, mode=mode, font="SimHei", font_size=68, lead=1.2, title="test")


def test_all_entry_points_default_to_alternating():
    assert ktv.build_parser().parse_args([]).mode == "alternating"
    assert auto_ktv.build_parser().parse_args([]).mode == "alternating"
    argv, _ = mcp_server.build_argv({"song": "Song"})
    assert ktv.build_parser().parse_args(argv).mode == "alternating"


def test_bilingual_without_translations_falls_back_to_alternating():
    mode, reason = ktv.resolve_subtitle_mode("bilingual", [{"trans": ""}, {"trans": "  "}])
    assert mode == "alternating"
    assert "没有可用译文" in reason


def test_missing_deepseek_key_uses_asr_lyrics_for_requested_bilingual(monkeypatch):
    monkeypatch.setattr(ktv, "deepseek_key_available", lambda: False)
    monkeypatch.setattr(ktv, "request_lyrics_and_meta", lambda *a, **k: pytest.fail("should not call API"))
    rough = [{"text": "貴方は今立ち上がる"}]
    meta, fixed, reason = ktv.request_lyrics_or_fallback(
        "歌", rough, True, ktv.ApiBudget(2), None, ""
    )
    assert fixed == [{"text": rough[0]["text"], "trans": ""}]
    assert meta["title"] == "【KTV字幕】歌（逐字扫色）"
    assert "DEEPSEEK_API_KEY" in reason
    assert ktv.resolve_subtitle_mode("bilingual", fixed)[0] == "alternating"


def test_japanese_ruby_splits_known_pykakasi_boundary_error():
    text = "貴方は今立ち上がる"
    tokens = ktv.ruby_tokens(text)
    expected = [
        ("今", "いま"), ("立", "た"),
    ]
    assert [(orig, reading) for _, orig, reading, _ in tokens if orig in ("今", "立")] == expected
    assert [(orig, reading) for orig, reading in ktv.ja_tokens(text) if orig in ("今", "立")] == expected


def test_bilingual_ruby_events_are_word_positioned_by_main_text_width(monkeypatch):
    class Font:
        def __init__(self, size):
            self.size = size

        def getlength(self, value):
            return sum(self.size if ord(ch) > 0x3000 else self.size * 0.55 for ch in value)

        def getbbox(self, value, anchor=None):
            return (0, -self.size, int(self.getlength(value)), 0)

    monkeypatch.setattr(ktv, "_pil_font", lambda _font, size: Font(size))
    text = "貴方は今立ち上がる"
    tokens = ktv.ruby_tokens(text)
    cue = entry(text, 5.0, 7.0)
    cue["trans"] = "你现在站起来"
    cue["ruby_tokens"] = tokens
    ass = render([cue], mode="bilingual")
    ruby_lines = [line for line in ass.splitlines() if ",KTV_RUBY," in line]
    assert len(ruby_lines) == len(tokens)

    observed = []
    for line in ruby_lines:
        match = re.search(r"\\pos\((\d+),(\d+)\)\}", line)
        assert match, line
        observed.append((int(match.group(1)), int(match.group(2))))
    font = Font(68)
    prefix = [ktv._text_width(font, text[:i]) for i in range(len(text) + 1)]
    line_width = prefix[-1] + len(text) - 1
    left = (ktv.PLAY_RES_X - line_width) / 2
    expected = []
    for idx, _orig, _kana, klen in tokens:
        token_width = prefix[idx + klen] - prefix[idx] + klen - 1
        expected.append(round(left + prefix[idx] + idx + token_width / 2))
    assert [x for x, _ in observed] == expected
    word_centers = {orig: x for (x, _), (_, orig, _, _) in zip(observed, tokens)}
    assert word_centers["貴方"] == expected[0]
    assert word_centers["今"] == expected[1]
    assert word_centers["立"] == expected[2]
    assert len({x for x, _ in observed[:3]}) == 3
    assert all(y == observed[0][1] for _, y in observed)


def test_alternating_layout_keeps_two_centered_tracks_and_ruby():
    first = entry("貴方", 1.0, 2.0)
    first["ruby_tokens"] = ktv.ruby_tokens(first["text"])
    second = entry("今立ち上がる", 2.1, 3.0)
    second["ruby_tokens"] = ktv.ruby_tokens(second["text"])
    ass = render([first, second], mode="alternating")
    assert ",KTV_UP," in ass and ",KTV_DOWN," in ass
    assert r"{\an2\pos(960,780)}" in ass
    assert r"{\an2\pos(960,940)}" in ass
    assert ",KTV_RUBY," in ass


def test_long_adjacent_ruby_is_scaled_to_avoid_overlap(monkeypatch):
    class Font:
        def __init__(self, size):
            self.size = size

        def getlength(self, value):
            return len(value) * self.size

        def getbbox(self, value, anchor=None):
            return (0, -self.size, self.getlength(value), 0)

    monkeypatch.setattr(ktv, "_pil_font", lambda _font, size: Font(size))
    cue = entry("慌然", 1.0, 2.0)
    cue["trans"] = "慌張"
    cue["ruby_tokens"] = [(0, "慌", "あわてふため", 1), (1, "然", "ぜん", 1)]
    ass = render([cue], mode="bilingual")
    ruby_lines = [line for line in ass.splitlines() if ",KTV_RUBY," in line]
    scales = []
    for line in ruby_lines:
        match = re.search(r"\\fscx(\d+)", line)
        if match:
            scales.append(int(match.group(1)))
    assert len(ruby_lines) == 2
    assert scales and min(scales) < 100


def test_ass_canvas_uses_source_aspect_ratio():
    assert ktv.ass_canvas_for_video(1080, 1080) == (1080, 1080)
    assert ktv.ass_canvas_for_video(1440, 1080) == (1440, 1080)
    assert ktv.ass_canvas_for_video(1920, 1080) == (1920, 1080)
    assert ktv.ass_canvas_for_video(1080, 1920) == (608, 1080)


def test_video_resolution_is_read_from_first_ffprobe_video_stream(monkeypatch, tmp_path):
    monkeypatch.setattr(
        ktv, "run_cmd", lambda *a, **k: SimpleNamespace(stdout='{"streams":[{"width":1080,"height":1080}]}')
    )
    assert ktv.probe_video_resolution("ffprobe", tmp_path / "square.mp4") == (1080, 1080)


def test_square_canvas_ruby_coordinates_match_each_kanji(monkeypatch):
    class Font:
        def __init__(self, size):
            self.size = size

        def getlength(self, value):
            return len(value) * self.size

        def getbbox(self, value, anchor=None):
            return (0, -self.size, self.getlength(value), 0)

    monkeypatch.setattr(ktv, "_pil_font", lambda _font, size: Font(size))
    text = "木漏れ日は足を舐む"
    tokens = ktv.ruby_tokens(text)
    assert [(orig, kana) for _, orig, kana, _ in tokens] == [
        ("木", "き"), ("漏れ", "も"), ("日", "にち"), ("足", "あし"), ("舐", "な"),
    ]
    cue = entry(text, 2.0, 4.0)
    cue["trans"] = "歌词翻译"
    cue["ruby_tokens"] = tokens
    ass = ktv.build_ass(
        [cue], mode="bilingual", font="SimHei", font_size=68, lead=1.2, title="square",
        play_res_x=1080, play_res_y=1080,
    )
    ktv.validate_ass_invariants([cue], ass)
    assert "PlayResX: 1080" in ass and "PlayResY: 1080" in ass
    assert "LayoutResX: 1080" in ass and "LayoutResY: 1080" in ass
    main_line = next(line for line in ass.splitlines() if ",KTV_MAIN," in line)
    assert r"\pos(540,930)" in main_line

    ruby_lines = [line for line in ass.splitlines() if ",KTV_RUBY," in line]
    actual = [int(re.search(r"\\pos\((\d+),", line).group(1)) for line in ruby_lines]
    font = Font(68)
    expected = [x for _, _, x in ktv.ruby_phrase_centers(text, tokens, font, play_res_x=1080)]
    assert actual == expected
    assert expected == [264, 333, 471, 609, 747]


def test_narrow_canvas_scales_long_main_and_ruby_together(monkeypatch):
    class Font:
        def __init__(self, size):
            self.size = size

        def getlength(self, value):
            return len(value) * self.size

        def getbbox(self, value, anchor=None):
            return (0, -self.size, self.getlength(value), 0)

    monkeypatch.setattr(ktv, "_pil_font", lambda _font, size: Font(size))
    text = "木" * 20
    cue = entry(text, 1.0, 2.0)
    cue["ruby_tokens"] = [(i, "木", "き", 1) for i in range(len(text))]
    ass = ktv.build_ass(
        [cue], mode="alternating", font="SimHei", font_size=68, lead=1.2, title="narrow",
        play_res_x=1080, play_res_y=1080,
    )
    main_line = next(line for line in ass.splitlines() if ",KTV_UP," in line)
    assert r"\pos(540,780)" in main_line
    assert r"\fscx70\fscy70" in main_line
    ruby_line = next(line for line in ass.splitlines() if ",KTV_RUBY," in line)
    assert r"\fscx70\fscy70" in ruby_line


@pytest.mark.parametrize(("lang", "text", "expected"), [
    ("ja", "ずっと眠ってる", "zuttonemutteru"),
    ("ja", "「夢中」Stay with me", "muchuustaywithme"),
    ("zh", "重庆，Don’t 哭", "chongqingdon'tku"),
    ("en", "Ｈｅｌｌｏ, DON’T go!", "hellodon'tgo"),
    ("en", "Stay with me 世界", "staywithmeshijie"),
])
def test_ctc_token_mapping(lang, text, expected):
    readings, tokens, convert = ja_ctc.tokenize_line(text, lang, VOCAB)
    actual = "".join(LETTERS[token] for group in tokens for mora in group for token in mora)
    assert actual == expected
    chars = [None] * len(text)
    offset = 0
    for reading, group in zip(readings, tokens, strict=True):
        spans = []
        for ids in group:
            spans.append((offset, offset + len(ids)) if ids else None)
            offset += len(ids)
        ja_ctc.project_reading(chars, reading, spans, convert, text)
    assert all(span is not None for ch, span in zip(text, chars) if ch.isalpha())
    if lang == "zh":
        assert chars[:3] == [(0, 5), (5, 9), None]


def test_unknown_script_cannot_silently_drop_letters():
    with pytest.raises(ValueError, match="罗马化"):
        ja_ctc.tokenize_line("Hello Привет", "en", VOCAB)


@pytest.mark.parametrize(("lang", "text", "expected"), [
    ("ja", "お星さまの引き立て役Ｂです", "ohoshisamanohikitateyakubiidesu"),
    ("ja", "お陰でSです", "okagedeesudesu"),
    ("ja", "C", "shii"),
    ("ja", "これは'B'です Big STAR", "koreha'bii'desubigstar"),
    ("en", "B is for Bird", "bisforbird"),
])
def test_japanese_letter_names_keep_latin_words_intact(lang, text, expected):
    readings, groups, _ = ja_ctc.tokenize_line(text, lang, VOCAB)
    assert "".join(LETTERS[c] for group in groups for mora in group for c in mora) == expected
    if len(text) == 1:
        assert len(readings) == 1


def test_ruby_uses_the_same_contextual_reading_as_ctc():
    text = "全てがあの子のお陰なわけない"
    ruby = {pos: reading for pos, _, reading, _ in ktv.ruby_tokens(text)}
    assert ruby[text.index("陰")] == "かげ"


def test_ctc_windows_split_at_matched_boundaries_and_keep_silence():
    texts = ["Morning lights", "The open gate", "Stars above us", "Until forever",
             "The falling rain", "Tomorrow comes", "The sun returns", "Stay here with me"]
    stamps = [(3, 7), (22, 26), (34, 38), (51, 55), (70, 74), (85, 89), (92, 96), (122, 128)]
    words = [(text, start, end, 0.95) for text, (start, end) in zip(texts, stamps)]
    words.insert(3, ("unrelated backing shout", 41, 42, 0.25))
    starts, ends = ja_ctc.match_asr_boundaries(texts, words)
    windows = ja_ctc.plan_windows(len(texts), starts, ends, 142, [(39, 50), (89.3, 91.5)])
    assert [(w.first_line, w.stop_line) for w in windows] == [(0, 3), (3, 6), (6, 8)]
    assert windows[0].end == 44.5
    assert all(a.end == b.start for a, b in zip(windows, windows[1:]))
    assert windows[-1].end == 142
    weak = [(text, start, end, 0.1) for text, (start, end) in zip(texts, stamps)]
    starts, ends = ja_ctc.match_asr_boundaries(texts, weak)
    assert ja_ctc.plan_windows(len(texts), starts, ends, 142, [(39, 50)]) == [
        ja_ctc.AlignmentWindow(0, 8, 0, 142),
    ]


def test_english_anchors_keep_refrain_occurrences_in_order():
    refrain = "Under the silver moon"
    lyrics = ["Walking through a quiet city", refrain, "Open up the gate tonight",
              refrain, "We go dancing in the rain", refrain, "Morning comes to take us home"]
    recalled = [lyrics[0], lyrics[1], lyrics[2], lyrics[4], lyrics[5], lyrics[6]]
    words = [(line, start, start + 1.6, 0.99) for line, start in zip(recalled, (8, 22, 31, 67, 80, 90))]
    guides = {}
    starts, ends = ja_ctc.match_asr_boundaries(lyrics, words, glyph_guides=guides, language="en")
    assert list(starts) == [0, 1, 2, 4, 5, 6]
    assert [starts[i][0] for i in starts] == [8, 22, 31, 67, 80, 90]
    assert ends[1][0] == pytest.approx(23.6)
    assert guides[5][0][0] == 80


def test_english_anchor_progress_rejects_a_remote_refrain():
    lyrics = ["morning"] * 30 + ["silver", "moon"]
    heard = [("silver", 0.0, 0.4, 0.99), ("moon", 0.5, 0.8, 0.99)]
    heard += [("rain", i, i + 0.4, 0.95) for i in range(1, 30)]
    assert ja_ctc.match_anchor_tokens(lyrics, heard) == []


def test_missing_english_refrain_anchors_detect_local_asr_omissions():
    chorus = "oh I oh I"
    lyrics = ["start right here", chorus, "follow the path", chorus, "see the light", chorus, "find your way home"]
    full = [(line, 2.0 * i, 2.0 * i + 1, 0.99) for i, line in enumerate(lyrics)]
    sparse = [word for i, word in enumerate(full) if i not in {1, 3}]
    assert ja_ctc.missing_english_refrain_anchors(lyrics, sparse) == 2
    assert ja_ctc.missing_english_refrain_anchors(lyrics, full) == 0


def test_english_anchor_guides_keep_original_glyph_offsets():
    words = [("find", 1.0, 1.2, 0.99), ("moon", 1.25, 1.5, 0.99)]
    guides = {}
    ja_ctc.match_asr_boundaries(["ﬁnd Ｍｏｏｎ"], words, glyph_guides=guides, language="en")
    assert guides[0][0] == (1.0, 1.2)
    assert 3 not in guides[0]
    assert guides[0][4] == (1.25, 1.5)


def test_english_asr_does_not_attach_a_missed_chant_to_the_next_short_word():
    words = [("I'm", 3.0, 6.25, 0.99), ("heading", 6.28, 6.5, 0.99), ("home", 6.5, 6.8, 0.95)]
    starts, _ = ja_ctc.match_asr_boundaries(["I'm heading home"], words, language="en")
    assert starts[0][0] == pytest.approx(5.95)


@pytest.mark.parametrize(("quiet", "expected"), [([(3.1, 3.25)], 3.4), ([], 3.0)])
def test_english_unmatched_interjection_only_moves_after_a_vocal_break(quiet, expected):
    cue = {"text": "Oh, I'm", "start": 3.0,
           "chars": [(3.0, 3.02), (3.47, 3.49), None, None, (3.5, 3.55), None, (3.56, 3.62)]}
    ja_ctc.tighten_english_pickup(cue, {4: (3.5, 3.62)}, quiet, 2.9)
    assert cue["start"] == pytest.approx(expected)
    assert cue["chars"][4] == (3.5, 3.55)


def test_ctc_local_anchor_preserves_offsets_and_other_labels():
    torch = pytest.importorskip("torch")
    torchaudio = pytest.importorskip("torchaudio")
    if not hasattr(torchaudio.functional, "forced_align"):
        pytest.skip("installed TorchAudio lacks the CTC operator")
    lyrics = [
        ({"text": "A"}, [ja_ctc.Reading(0, 1, ["a"])], [[[1]]], None, [1]),
        ({"text": "B"}, [ja_ctc.Reading(0, 1, ["b"])], [[[2]]], None, [2]),
    ]
    emission = torch.full((1, 12, 3), -15.0)
    emission[:, :, 0] = 0
    emission[0, 1, 1] = 10
    emission[0, 8, 1] = 9
    emission[0, 10, 2] = 10
    emission = emission.log_softmax(-1)
    before = ja_ctc.decode_window(lyrics, emission, 50, 0.1, torch, torchaudio)
    after = ja_ctc.decode_window(lyrics, emission, 50, 0.1, torch, torchaudio, {0: 50.8})
    assert before[0]["start"] == pytest.approx(50.1)
    assert after[0]["start"] == pytest.approx(50.8)
    assert after[0]["chars"][0] == pytest.approx((50.8, 50.9))
    assert after[1] == before[1]


def test_voiced_join_without_quiet_frames_is_not_cut():
    starts = {1: (45.04, 1.0)}
    ends = {0: (45.0, 1.0)}
    assert ja_ctc.plan_windows(2, starts, ends, 90, []) == [ja_ctc.AlignmentWindow(0, 2, 0, 90)]


@pytest.mark.parametrize("start_hint", [None, 3.8, 1.0])
def test_isolated_pickup_is_only_moved_if_not_supported(start_hint):
    entry = {"start": 1.0, "chars": [(1.0, 1.08), (4.0, 4.1), (4.2, 4.3), (4.4, 4.5)]}
    assert ja_ctc.pull_isolated_prefix(entry, start_hint) is (start_hint != 1.0)
    assert entry["start"] == (1.0 if start_hint == 1.0 else 3.75)


@pytest.mark.parametrize(("quiet", "hint", "expected"), [
    ([(2.10, 2.85)], None, 2.85),
    ([(2.10, 2.85)], 1.1, 1.0),
    ([(2.10, 2.25)], None, 1.0),
    ([], None, 1.0),
])
def test_ctc_stretched_opening_only_moves_across_a_vocal_break(quiet, hint, expected):
    entry = {"start": 1.0, "chars": [None, (1.0, 3.10), (3.25, 3.4), (3.45, 3.6)]}
    assert ja_ctc.trim_opening_across_vocal_break(entry, quiet, hint) == (expected != 1.0)
    assert entry["start"] == expected
    assert entry["chars"] == [None, (expected, 3.10), (3.25, 3.4), (3.45, 3.6)]


@pytest.mark.parametrize(("quiet", "following_start", "expected"), [
    ([(4.4, 4.9)], 5.0, 4.4),
    ([(3.4, 3.6), (4.4, 4.9)], 5.0, 3.0),
    ([(4.4, 4.9)], 5.3, 3.0),
])
def test_ctc_held_vowel_uses_the_first_quiet_break(quiet, following_start, expected):
    first = {"end": 3.0, "chars": [(2.0, 2.6), (2.7, 3.0), None]}
    ja_ctc.refine_tails_at_vocal_break([first, {"start": following_start}], quiet)
    assert first["end"] == expected
    assert first["chars"][-2] == (2.7, expected)


def test_ctc_tail_does_not_sweep_through_a_vocal_break():
    first = {"end": 4.8, "chars": [(1.7, 2.0), (2.0, 4.8), None]}
    ja_ctc.refine_tails_at_vocal_break([first, {"start": 4.9}], [(4.1, 4.5)])
    assert first["end"] == 4.1
    assert first["chars"][-2] == (2.0, 4.1)


@pytest.mark.parametrize(("next_start", "previous_end", "next_end"), [(2.8, 2.78, 4.0), (1.2, 3.0, 5.82)])
def test_overlap_repair_preserves_unvoiced_glyphs(next_start, previous_end, next_end):
    previous = {"start": 1.0, "end": 3.0, "chars": [None, (1.0, 3.0), None]}
    following = {"start": next_start, "end": 4.0, "chars": [None, (next_start, 4.0), None]}
    ktv.enforce_no_overlap([previous, following])
    assert previous["end"] == pytest.approx(previous_end)
    assert following["end"] == pytest.approx(next_end)
    assert following["start"] >= previous["end"]
    for cue in (previous, following):
        assert cue["chars"][0] is cue["chars"][-1] is None
        assert cue["chars"][1] == pytest.approx((cue["start"], cue["end"]))


def test_ass_rejects_internal_pause_but_allows_countdown_wait():
    cue = {"text": "AB", "start": 2.0, "end": 7.0}
    body = r"{\k200}{\kf25}A{\k346}{\kf50}B"
    line = ktv._dialogue(2, 0.0, 7.0, "KTV_UP", body)
    with pytest.raises(ktv.KtvError, match="句内静默"):
        ktv.validate_ass_invariants([cue], line)
    rendered = ktv.karaoke_text("AB", [(2.0, 2.1), (6.5, 7.0)], 2.0, 7.0, ctc=True)
    assert rendered.startswith(r"{\kf450}A")
    ktv.validate_ass_invariants([cue], ktv._dialogue(2, 0.0, 7.0, "KTV_UP", r"{\k200}" + rendered))


@pytest.mark.parametrize("ctc", [True, False])
def test_punctuation_does_not_inherit_or_donate_sweep_duration(ctc):
    symbols = "？?!！。、，,…~～・（）()「」『』"
    text = "あ" + symbols + "い？"
    chars = [(1.0, 1.2)] + [(1.2, 1.4)] * len(symbols) + [(1.4, 1.5), (1.5, 4.08)]
    ass = ktv.karaoke_text(text, chars, 1.0, 4.08, ctc=ctc)
    assert all(r"{\k0}" + ch in ass for ch in symbols)
    assert ass.endswith(r"{\kf10}い{\k0}？") if ctc else ass.endswith(r"{\kf30}い{\k0}？")
    assert sum(map(int, re.findall(r"\\kf(\d+)", ass))) == 50

    cue = {"text": text, "start": 1.0, "end": 4.08, "chars": chars}
    ktv.repair_sweep_edges([cue])
    assert cue["end"] == pytest.approx(1.5)
    assert all(cue["chars"][i] is None for i, ch in enumerate(text) if ktv.ass_unvoiced(ch))


def test_false_first_glyph_uses_second_voiced_onset():
    cue = {"text": "「あ？い」", "start": 1.0, "end": 3.8,
           "chars": [None, (1.0, 1.05), (1.05, 3.5), (3.5, 3.8), None]}
    ktv.repair_sweep_edges([cue])
    assert cue["start"] == pytest.approx(3.2)
    assert cue["chars"][1] == pytest.approx((3.2, 3.5))
    assert cue["chars"][3] == (3.5, 3.8)
    assert cue["chars"][2] is None


@pytest.mark.parametrize("timing", [ktv.weighted_char_times, ktv.uniform_char_times])
def test_distributed_sweep_gives_punctuation_no_share(timing):
    text = "（あ，い？）"
    spans = timing(text, 1.0, 2.0)
    assert all(a == b for ch, (a, b) in zip(text, spans) if ktv.ass_unvoiced(ch))
    assert sum(b - a for a, b in spans) == pytest.approx(1.0)


@pytest.mark.parametrize("mode", ["roll", "next", "alternating", "bilingual"])
def test_ass_modes_keep_preview_and_punctuation_tagged(mode):
    entries = [entry("「Hello, world!」", 14, 17.94), entry("今日何食べた？", 18.06, 19),
               entry("好きな本は？", 19, 19.96)]
    ass = render(entries, mode)
    ktv.validate_ass_invariants(entries, ass)
    assert r"{\k0}「" in ass and r"{\k0}？" in ass and r"{\k0}," in ass
    if mode == "roll":
        assert entries[2]["appear_start"] == pytest.approx(18.06)
        assert r"{\an2\pos(960,780)}" in ass
        assert r"{\an2\pos(960,940)}" in ass
    else:
        assert r"\1c&HFFFFFF&\2c&HFFFFFF&" in ass


@pytest.mark.parametrize(("body", "message"), [
    ("Hello", "行首"),
    (r"{\an2}Hello", "字形缺少"),
    (r"{\kf20}Hello!", "标点缺少"),
])
def test_invalid_ass_event_is_rejected(body, message):
    with pytest.raises(ktv.KtvError, match=message):
        ktv.validate_ass_invariants([entry("Hello!", 1, 2)], ktv._dialogue(2, 1, 2, "KTV_UP", body))


def test_both_separate_overlap_invariants_are_enforced():
    entries = [entry("One", 1, 2), entry("Two", 2, 3)]
    ass = ktv._dialogue(2, 1, 2.2, "KTV_UP", r"{\kf100}One") + "\n"
    ass += ktv._dialogue(2, 2, 3, "KTV_UP", r"{\kf100}Two")
    with pytest.raises(ktv.KtvError, match="同轨"):
        ktv.validate_ass_invariants(entries, ass)
    entries[1]["start"] = 1.9
    with pytest.raises(ktv.KtvError, match="相邻句演唱重叠"):
        ktv.validate_ass_invariants(entries, ass)


def test_long_interlude_stays_clear_until_countdown():
    entries = [entry("One", 1, 2), entry("Next", 20, 22)]
    for e in entries:
        del e["_ctc_timed"]
    ass = render(entries)
    ktv.validate_ass_invariants(entries, ass)
    events = [line.split(",", 9) for line in ass.splitlines() if line.startswith("Dialogue: ")]
    assert events[0][2] == "0:00:02.00"
    assert events[1][1] == "0:00:16.50"
    assert events[1][9].count(r"{\kf100}▍") == 3


def test_backing_filter_keeps_vocal_quotes_and_partial_brackets():
    remove = ["(echo)", "（和声）", "[echo]", "【伴唱】", "(echo (quiet))"]
    keep = ["「誰かを好きになることなんて私分からなくてさ」", "『主唱』",
            "[aside] we sing [aside]", "(mismatch]", "lead (echo)"]
    assert ktv.drop_backing_lines([{"text": t} for t in remove + keep]) == [{"text": t} for t in keep]


def test_lyric_and_video_cache_require_same_song(tmp_path):
    lyrics = tmp_path / "lyrics_source.json"
    lyrics.write_text(json.dumps({"lines": ["may be a different song"]}), encoding="utf-8")
    assert ktv.cached_lyrics(lyrics, "YOASOBI アイドル") == (None, None)
    ktv.write_song_cache(lyrics, "ＹＯＡＳＯＢＩ「アイドル」", {"lines": ["正しい歌詞"]})
    assert ktv.cached_lyrics(lyrics, "yoasobi アイドル")[0] == ["正しい歌詞"]
    assert ktv.cached_lyrics(lyrics, "YOASOBI 夜に駆ける") == (None, None)
    with pytest.raises(ValueError, match="歌名"):
        ktv.write_song_cache(lyrics, "Different", {"song": "YOASOBI アイドル", "lines": ["wrong"]})

    video = tmp_path / "YOASOBI アイドル.mp4"
    video.touch()
    assert auto_ktv.find_cached_video(tmp_path, "YOASOBI アイドル", 2160) is None
    ktv.write_song_cache(video.with_name(video.name + ".source.json"), "YOASOBI アイドル", {"height": 2160})
    assert auto_ktv.find_cached_video(tmp_path, "YOASOBI 夜に駆ける", 2160) is None
    assert auto_ktv.find_cached_video(tmp_path, "YOASOBI アイドル", 1080) is None
    assert auto_ktv.find_cached_video(tmp_path, "YOASOBI アイドル", 2160) == video
    assert auto_ktv.find_cached_video(tmp_path, "YOASOBI アイドル", 0) == video


def test_lrc_ranker_penalizes_missing_vocal_coverage_and_merged_lines(monkeypatch, tmp_path):
    lyrics = ["故事的小黃花", "從出生那年就飄著", "消失的下雨天", "我好想再淋一遍"]
    spoken = "你要等我多久"
    heard = ["故事的小黄花", "从出生那年就飘着", "消失的下雨天", "我好想再淋一遍"]
    entries = [(spoken, 0, 0.8, 0.9)]
    for i, line in enumerate(heard):
        start = 40 + i * 6
        entries.extend((char, start + j * 0.3, start + (j + 1) * 0.3, 0.9)
                       for j, char in enumerate(line))

    def candidate(identifier, duration, lines):
        return {"id": identifier, "trackName": "晴天", "artistName": "周杰倫", "duration": duration,
                "rows": [(0, line) for line in lines]}

    short = candidate(1, 100, lyrics[:2])
    merged = candidate(2, 100, [" ".join(lyrics)])
    split = candidate(3, 65, ["周杰倫 - 晴天", "詞：周杰倫", *lyrics])
    cache = tmp_path / "lyrics_source.json"
    scores = []
    for item in (short, merged):
        monkeypatch.setattr(ktv, "_lrc_candidates", lambda _: [item])
        _, data = ktv.pick_lrc_text("周杰倫 晴天", 100, "", cache, min_score=0, language="zh", asr_words=entries)
        cache.unlink()
        scores.append(data["selection"])
    monkeypatch.setattr(ktv, "_lrc_candidates", lambda _: [short, merged, split])
    lines, data = ktv.pick_lrc_text("周杰倫 晴天", 100, "", cache, language="zh", asr_words=entries)
    assert lines == lyrics and data["source"] == "3/晴天"
    assert data["selection"]["matched_vocal_seconds"] > scores[0]["matched_vocal_seconds"]
    assert data["selection"]["effective_chars"] > scores[0]["effective_chars"]
    assert data["selection"]["text_coverage"] == scores[1]["text_coverage"]
    assert data["selection"]["long_line_penalty"] == 0 < scores[1]["long_line_penalty"]


def test_legacy_lrc_cache_is_rescored_and_manual_lyrics_are_kept(tmp_path):
    path = tmp_path / "lyrics_source.json"
    song = "周杰倫 晴天"
    ktv.write_song_cache(path, song, {"lines": ["消失的下雨天"], "source": "38170393/Sunny Day"})
    assert ktv.cached_lyrics(path, song) == (None, None)
    ktv.write_song_cache(path, song, {"lines": ["我好想再淋一遍"], "source": "本地已校对歌词"})
    assert ktv.cached_lyrics(path, song)[0] == ["我好想再淋一遍"]


def test_lrc_search_cleans_full_query_then_prefers_closest_title_match(monkeypatch, tmp_path):
    queries = []
    lines = ["君の声が聞こえる", "言葉を届けたい"]
    def find(query):
        queries.append(query)
        if query != "テレパシ":
            return []
        return [
            {"id": i, "trackName": title, "artistName": "DECO*27", "duration": duration,
             "rows": [(0, line) for line in lines]}
            for i, title, duration in [(1, "テレパシ", 188), (2, "テレパシ", 145), (3, "違う歌", 144)]
        ]
    monkeypatch.setattr(ktv, "_lrc_candidates", find)
    output, meta = ktv.pick_lrc_text("DECO＊27 テレパシ（MV版） feat. 初音ミク", 144, "".join(lines),
                                    tmp_path / "lyrics_source.json", language="ja",
                                    video_title="DECO＊27 - テレパシ (MV版) feat. 初音ミク")
    assert queries == ["テレパシ DECO27", "テレパシ"]
    assert output == lines and meta["source"] == "2/テレパシ"


def test_default_aligner_with_baseline_override(tmp_path, monkeypatch):
    weight = tmp_path / "models" / "song-mms-v2.pt"
    monkeypatch.setattr(ktv, "DEFAULT_ALIGNER_CKPT", weight)
    assert ktv.resolve_aligner_checkpoint() is None
    weight.parent.mkdir()
    weight.touch()
    assert ktv.resolve_aligner_checkpoint() == weight
    assert ktv.resolve_aligner_checkpoint(Path("baseline")) is None
    assert ktv.resolve_aligner_checkpoint(tmp_path / "missing.pt") is None
    argv, _ = mcp_server.build_argv({"song": "song", "aligner_ckpt": "baseline", "lyrics": "my lyrics.txt"})
    args = ktv.build_parser().parse_args(argv)
    assert ktv.resolve_aligner_checkpoint(args.aligner_ckpt) is None
    assert args.lyrics == Path("my lyrics.txt")


@pytest.mark.parametrize("manual", [False, True])
def test_lyrics_fallback_is_in_summary_and_manual_file_overrides_search(tmp_path, monkeypatch, manual):
    video = tmp_path / "test.mp4"
    video.touch()
    args = ["song", "--video", str(video), "--outdir", str(tmp_path), "--language", "fr", "--ass-only", "--offline-text"]
    if manual:
        lyrics = tmp_path / "correct.lrc"
        lyrics.write_text("[ar:Author]\n[00:01.000]Texte exact\n", encoding="utf-8-sig")
        args.extend(["--lyrics", str(lyrics)])
    monkeypatch.setattr(ktv, "require_tool", lambda *a: "")
    monkeypatch.setattr(ktv, "probe_duration", lambda *a: 10)
    monkeypatch.setattr(ktv, "probe_video_resolution", lambda *a: (1920, 1080))
    monkeypatch.setattr(ktv, "extract_wav", lambda *a: None)
    monkeypatch.setattr(ktv, "load_asr", lambda *a: object())
    monkeypatch.setattr(ktv, "transcribe_audio", lambda *a: SimpleNamespace(segments=[]))
    monkeypatch.setattr(ktv, "merge_segments_into_lines", lambda _: [{"text": "Texte entendu"}])
    monkeypatch.setattr(ktv, "pick_lrc_text",
                        lambda *a, **kw: pytest.fail("manual lyrics must bypass LRCLIB") if manual else (None, None))
    def align(model, audio, fixed, lang):
        assert fixed[0]["text"] == ("Texte exact" if manual else "Texte entendu")
        return [entry(fixed[0]["text"], 2, 3)]
    monkeypatch.setattr(ktv, "entries_from_align", align)
    summary = ktv.pipeline(ktv.build_parser().parse_args(args))
    assert summary["lyrics_source"] == ("manual" if manual else "asr")
    assert summary["warnings"] == ([] if manual else [ktv.ASR_LYRICS_WARNING])


def test_vocal_cache_is_bound_to_song_and_audio(tmp_path):
    wav = tmp_path / "audio.wav"
    wav.write_bytes(b"audio A")
    old = ktv.vocals_cache_path(wav, tmp_path, "Ｓｏｎｇ Ａ")
    assert old == ktv.vocals_cache_path(wav, tmp_path, "song a")
    assert old != ktv.vocals_cache_path(wav, tmp_path, "song b")
    wav.write_bytes(b"audio B")
    assert old != ktv.vocals_cache_path(wav, tmp_path, "song a")


@pytest.mark.parametrize(("vocal_end", "following", "expected"), [
    (1.24, 1.50, 1.24),
    (1.24, 1.13, 1.08),
    (2.20, 3.10, 2.00),
    (0.84, 1.50, 0.84),
])
def test_vocal_tail_stops_at_noise_next_line_and_cap(monkeypatch, vocal_end, following, expected):
    samples = np.zeros(8000, dtype=np.float32)
    samples[600:round(vocal_end * 1000)] = 0.12
    monkeypatch.setattr(ktv, "read_wav_mono", lambda _: (samples, 1000))
    one = entry("甲乙。", 0.6, 0.84)
    one["chars"] = [(0.6, 0.8), (0.8, 0.84), None]
    two = entry("下一句", following, following + 0.9)
    ktv.extend_tail_by_vocals([one, two], Path("vocals.wav"))
    assert one["chars"][0] == (0.6, 0.8)
    assert one["chars"][1] == pytest.approx((0.8, expected))
    assert one["chars"][2] is None
    assert two["start"] == following


@pytest.mark.parametrize(("copyright", "source", "dtime", "height", "expected_kind"), [
    (0, "", 0, 0, 1),
    (0, "https://example.com/mv", 0, 2160, 2),
    (1, "https://example.com/mv", 8, 1080, 1),
    (2, "https://example.com/mv", 3, 2160, 2),
])
def test_upload_and_resolution_arguments(monkeypatch, copyright, source, dtime, height, expected_kind):
    argv = ["Song", "--copyright", str(copyright), "--source", source,
            "--dtime", str(dtime), "--max-height", str(height)]
    core = ktv.build_parser().parse_args(argv)
    auto = auto_ktv.build_parser().parse_args(argv)
    fields = {"copyright": copyright, "source": source, "dtime": dtime, "max_height": height}
    mcp_argv, _ = mcp_server.build_argv({"song": "Song", **fields})
    direct = ktv.build_parser().parse_args(mcp_argv)
    def call_workflow(song, args):
        return {"song": song, "source": args.source, "delay": args.delay_hours,
                "copyright": args.copyright, "height": args.max_height}
    monkeypatch.setattr(auto_ktv, "run_song", call_workflow)
    assert mcp_server.call_workflow({"song_query": "Song", **fields}) == {
        "song": "Song", "source": source, "delay": dtime, "copyright": copyright, "height": height,
    }
    assert (core.copyright, core.source, core.dtime, core.max_height) == (
        direct.copyright, direct.source, direct.dtime, direct.max_height,
    ) == (auto.copyright, auto.source, auto.delay_hours, auto.max_height)
    monkeypatch.setattr(ktv, "find_biliup", lambda: None)
    monkeypatch.setattr(ktv.time, "time", lambda: 1700000000)
    cmd = ktv.upload_to_bilibili(Path("song.mp4"), None, {}, source_url=source, tid=130,
                                 dtime=dtime, cookie=None, dry_run=True, copyright=copyright)["cmd"]
    assert cmd[cmd.index("--copyright") + 1] == str(expected_kind)
    assert ("--source" in cmd) == (expected_kind == 2)
    if dtime:
        assert int(cmd[cmd.index("--dtime") + 1]) == 1700000000 + max(dtime * 3600, 14700)
    else:
        assert "--dtime" not in cmd


@pytest.mark.parametrize("height", [0, 1080, 2160])
def test_download_applies_height_cap(monkeypatch, tmp_path, height):
    def download(cmd, **kwargs):
        selector = cmd[cmd.index("-f") + 1]
        assert selector.count(f"[height<={height}]") == (2 if height else 0)
        path = Path(cmd[cmd.index("-o") + 1]).with_name("video.mp4")
        path.touch()
        return SimpleNamespace(rc=0, stdout=str(path))
    monkeypatch.setattr(ktv, "run_cmd", download)
    assert ktv.download_mv({"url": "https://example.com/mv"}, tmp_path, None, None, height).exists()


@pytest.mark.parametrize(("language", "should_attempt_ctc"), [("zh", True), ("fr", False)])
def test_pipeline_falls_back_without_losing_cached_lyrics(monkeypatch, tmp_path, language, should_attempt_ctc):
    video = tmp_path / "movie.mp4"
    video.touch()
    work, _ = ktv.prepare_dirs(tmp_path)
    lyrics = "保持原文" if language == "zh" else "Bonjour mon ami"
    ktv.write_song_cache(work / "lyrics_source.json", "song", {"language": language, "lines": [lyrics]})
    args = ktv.build_parser().parse_args(
        ["song", "--video", str(video), "--outdir", str(tmp_path), "--ass-only", "--offline-text", "--asr-device", "cpu"]
    )
    monkeypatch.setattr(ktv, "require_tool", lambda *a: "")
    monkeypatch.setattr(ktv, "probe_duration", lambda *a: 10)
    monkeypatch.setattr(ktv, "probe_video_resolution", lambda *a: (1920, 1080))
    monkeypatch.setattr(ktv, "extract_wav", lambda *a: None)
    monkeypatch.setattr(ktv, "separate_vocals", lambda *a, **kw: work / "vocals.wav")
    monkeypatch.setattr(ktv, "read_wav_mono", lambda _: (np.zeros(16000, dtype=np.float32), 16000))
    monkeypatch.setattr(ktv, "load_asr", lambda *a: object())
    attempts = []

    def broken_ctc(*a, **kw):
        attempts.append(kw["language"])
        raise TypeError("incompatible torchaudio interface")

    def stable_align(model, audio, fixed, lang):
        assert lang == language and fixed[0]["text"] == lyrics
        e = entry(lyrics, 2, 3)
        del e["_ctc_timed"]
        return [e]

    monkeypatch.setattr(ja_ctc, "align_lyrics", broken_ctc)
    monkeypatch.setattr(ktv, "entries_from_align", stable_align)
    result = ktv.pipeline(args)
    assert attempts == ([language] if should_attempt_ctc else [])
    assert result["alignment"] == "stable_ts"
    assert ",KTV_RUBY," not in Path(result["ass"]).read_text(encoding="utf-8-sig")


def test_auto_shares_one_api_budget_with_alignment(monkeypatch, tmp_path):
    args = auto_ktv.build_parser().parse_args(["Song", "--outdir", str(tmp_path), "--ass-only"])
    budgets = []

    def resolve(song, args, budget):
        budgets.append(budget)
        budget.consume("pick")
        return tmp_path / "movie.mp4", "", True

    def pipeline(args, *, budget):
        assert budget is budgets[0]
        budget.consume("lyrics")
        with pytest.raises(ktv.KtvError, match="2 次"):
            budget.consume("metadata")
        return {"ok": True, "ass": "ktv.ass", "api_calls": budget.calls}

    monkeypatch.setattr(auto_ktv, "resolve_video", resolve)
    monkeypatch.setattr(ktv, "pipeline", pipeline)
    assert auto_ktv.run_song("Song", args)["api_calls"] == 2


@pytest.mark.parametrize(("lang", "text", "expected"), [
    ("ja", "1, 2, 3", "ichinisan"),
    ("zh", "1 2 3", "yiersan"),
    ("en", "1, 2, 3", "onetwothree"),
    ("en", "I got 99 problems", "igotninenineproblems"),
])
def test_numeric_lines_produce_ctc_tokens_across_languages(lang, text, expected):
    readings, groups, _ = ja_ctc.tokenize_line(text, lang, VOCAB)
    actual = "".join(LETTERS[token] for group in groups for mora in group for token in mora)
    assert actual == expected
    assert readings


@pytest.mark.parametrize("style", ["KTV_MAIN", "KTV_TRANS", "KTV_NEXT"])
def test_ass_invariants_reject_non_roll_track_overlaps_and_bad_ruby(style):
    entries = [entry("One", 1, 2), entry("Two", 2, 3)]
    ass = (ktv._dialogue(2, 1, 2.3, style, r"{\kf100}One") + "\n"
           + ktv._dialogue(2, 2, 3, style, r"{\kf100}Two"))
    with pytest.raises(ktv.KtvError, match=f"{style} 同轨"):
        ktv.validate_ass_invariants(entries, ass)

    bad_ruby = (ktv._dialogue(2, 1, 2, "KTV_UP", r"{\kf100}One") + "\n"
                + ktv._dialogue(3, 1, 2, "KTV_RUBY", r"{\1c&HFFFFFF&\2c&HFFFFFF&}かな"))
    with pytest.raises(ktv.KtvError, match="KTV_RUBY"):
        ktv.validate_ass_invariants([entries[0]], bad_ruby)

    oob_ruby = (ktv._dialogue(2, 1, 2, "KTV_UP", r"{\kf100}One") + "\n"
                + ktv._dialogue(3, 1, 2, "KTV_RUBY", r"{\an2\pos(2500,500)}{\1c&HFFFFFF&\2c&HFFFFFF&}かな"))
    with pytest.raises(ktv.KtvError, match="坐标越界"):
        ktv.validate_ass_invariants([entries[0]], oob_ruby)


def test_bilingual_ruby_starts_at_preview_start():
    cue = entry("夢中", 5.0, 6.5)
    cue["trans"] = "沉迷"
    cue["ruby_tokens"] = ktv.ruby_tokens("夢中")
    ass = render([cue], mode="bilingual")
    ktv.validate_ass_invariants([cue], ass)
    ruby_lines = [line for line in ass.splitlines() if ",KTV_RUBY," in line]
    if ruby_lines:
        assert ruby_lines[0].split(",", 9)[1] == ktv.fmt_ass_time(cue["appear_start"])


def test_dry_run_upload_runs_without_upload_flag(monkeypatch, tmp_path):
    video = tmp_path / "movie.mp4"
    video.touch()
    work, _ = ktv.prepare_dirs(tmp_path)
    ktv.write_song_cache(work / "lyrics_source.json", "song", {"language": "fr", "lines": ["Bonjour"]})
    args = ktv.build_parser().parse_args([
        "--video", str(video), "--outdir", str(tmp_path),
        "--offline-text", "--asr-device", "cpu", "--dry-run-upload", "--", "song",
    ])
    monkeypatch.setattr(ktv, "require_tool", lambda *a: "")
    monkeypatch.setattr(ktv, "probe_duration", lambda *a: 10)
    monkeypatch.setattr(ktv, "probe_video_resolution", lambda *a: (1920, 1080))
    monkeypatch.setattr(ktv, "extract_wav", lambda *a: None)
    monkeypatch.setattr(ktv, "load_asr", lambda *a: object())
    monkeypatch.setattr(ktv, "entries_from_align", lambda *a: [entry("Bonjour", 2, 3)])
    monkeypatch.setattr(ktv, "detect_nvenc", lambda *a: False)

    def fake_render(ffmpeg, video_p, ass_p, out_p, **kw):
        out_p.write_bytes(b"mp4")

    monkeypatch.setattr(ktv, "render_video", fake_render)
    monkeypatch.setattr(ktv, "extract_cover", lambda *a: False)
    calls = []

    def fake_upload(*a, **kw):
        calls.append(kw["dry_run"])
        return {"uploaded": False, "dry_run": kw["dry_run"], "cmd": ["biliup", "upload"]}

    monkeypatch.setattr(ktv, "upload_to_bilibili", fake_upload)
    res = ktv.pipeline(args)
    assert calls == [True]
    assert res["upload"]["dry_run"] is True


def test_hyphen_song_cache_dir_and_batch_isolation(monkeypatch, tmp_path):
    custom_cache = tmp_path / "my_cache"
    args = auto_ktv.build_parser().parse_args([
        "--outdir", str(tmp_path), "--cache-dir", str(custom_cache), "--ass-only", "--", "-ERROR",
    ])
    captured = {}

    def fake_resolve(song, a, budget):
        return tmp_path / "movie.mp4", "", False

    def fake_pipeline(ns, *, budget):
        captured["song"] = ns.song
        captured["cache_dir"] = ns.cache_dir
        captured["separate_vocals"] = ns.separate_vocals
        return {"ok": True, "ass": str(tmp_path / "ktv.ass"), "api_calls": 0}

    monkeypatch.setattr(auto_ktv, "resolve_video", fake_resolve)
    monkeypatch.setattr(ktv, "pipeline", fake_pipeline)
    assert auto_ktv.run_song("-ERROR", args)["ok"] is True
    assert captured == {"song": "-ERROR", "cache_dir": str(custom_cache), "separate_vocals": True}

    mcp_argv, _ = mcp_server.build_argv({"song": "-ERROR", "separate_vocals": False})
    parsed = ktv.build_parser().parse_args(mcp_argv)
    assert parsed.song == "-ERROR" and parsed.separate_vocals is False

    prefix = "A" * 45
    assert auto_ktv.safe_dir_name(prefix + "_1") != auto_ktv.safe_dir_name(prefix + "_2")

    batch = tmp_path / "songs.txt"
    batch.write_text("-ERROR\nGood Song\n", encoding="utf-8")
    releases = []
    monkeypatch.setattr(ktv, "release_cuda_memory", lambda: releases.append(1))

    def flaky_run_song(song, a):
        if song == "-ERROR":
            raise RuntimeError("boom")
        return {"ok": True, "ass": str(tmp_path / "ok.ass")}

    monkeypatch.setattr(auto_ktv, "run_song", flaky_run_song)
    rc = auto_ktv.main(["--batch", str(batch), "--outdir", str(tmp_path / "out"), "--ass-only"])
    assert rc == 1
    assert len(releases) == 2
    assert "-ERROR\tboom" in (tmp_path / "out" / "failures.log").read_text(encoding="utf-8")


def test_timing_from_words_preserves_whitespace_positions():
    entries = ktv.timing_from_words(
        [{"text": "hello world", "trans": ""}],
        [("hello", 1.0, 1.5), ("world", 1.6, 2.0)],
    )
    assert entries is not None
    assert len(entries[0]["chars"]) == len("hello world")
    assert entries[0]["chars"][0] == (1.0, 1.5)
    assert entries[0]["chars"][-1] == (1.6, 2.0)


def test_transcribe_audio_oom_fallback_releases_cuda_and_uses_compat(monkeypatch):
    events = []

    class DummyGPUModel:
        def cpu(self):
            events.append("cpu")

        def transcribe(self, path, **kwargs):
            raise RuntimeError("CUDA out of memory")

    class DummyCPUModel:
        def transcribe(self, path, word_timestamps=True, regroup=True, vad=True):
            events.append(("fallback", path))
            return "ok"

    monkeypatch.setattr(ktv, "_cuda_available", lambda: True)
    monkeypatch.setattr(ktv, "release_cuda_memory", lambda: events.append("release"))
    monkeypatch.setattr(ktv, "load_asr", lambda name, dev: DummyCPUModel())
    assert ktv.transcribe_audio(DummyGPUModel(), Path("a.wav"), None) == "ok"
    assert events == ["cpu", "release", ("fallback", "a.wav")]


def test_vocal_trim_stops_fallback_before_long_silence(tmp_path):
    import wave

    rate = 8000
    samples = np.zeros(rate * 6, dtype=np.int16)
    samples[rate:rate * 2] = 10000
    samples[rate * 4:rate * 5] = 10000
    path = tmp_path / "vocals.wav"
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.tobytes())
    cue = {"text": "あいうえお", "start": 1.0, "end": 5.0,
           "chars": ktv.weighted_char_times("あいうえお", 1.0, 5.0),
           "_timing_fallback": True}

    result = ktv.trim_to_vocal_activity([cue], path)

    assert result[0]["start"] == pytest.approx(1.0)
    assert result[0]["end"] == pytest.approx(2.06, abs=0.03)
    assert result[0]["chars"][-1][1] == pytest.approx(result[0]["end"])
    assert max(end - start for start, end in result[0]["chars"] if start is not None) < 0.9


def test_ctc_microspikes_borrow_time_from_later_glyphs_without_moving_end():
    cue = {"text": "遥か遠", "start": 1.0, "end": 2.0,
           "chars": [(1.0, 1.02), (1.02, 1.04), (1.04, 2.0)],
           "_ctc_timed": True}

    ktv.smooth_short_char_spans([cue])

    durations = [end - start for start, end in cue["chars"]]
    assert durations[0] == pytest.approx(0.06)
    assert durations[1] == pytest.approx(0.06)
    assert cue["chars"][0][0] == 1.0
    assert cue["chars"][-1][1] == pytest.approx(2.0)


def test_vocal_onset_uses_supported_raw_ctc_first_glyph(tmp_path):
    import wave

    rate = 8000
    samples = np.zeros(rate * 4, dtype=np.int16)
    samples[rate:round(rate * 1.8)] = 10000
    path = tmp_path / "vocals.wav"
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.tobytes())
    cue = {"text": "遥か", "start": 1.30, "end": 1.70,
           "chars": [(1.30, 1.40), (1.45, 1.70)],
           "_ctc_timed": True, "_ctc_raw_chars": [(1.0, 1.40), (1.45, 1.70)]}

    result = ktv.trim_to_vocal_activity([cue], path)

    assert result[0]["start"] == pytest.approx(1.0)
    assert result[0]["chars"][0] == pytest.approx((1.0, 1.40))


def test_offline_mv_scoring_avoids_shortened_and_derivative_versions():
    cands = [
        {
            "id": "short",
            "title": "Michael Jackson - Thriller (Official Video - Shortened Version)",
            "channel": "Michael Jackson",
            "duration": 202,
            "description": 'Michael Jackson - "Thriller" (Shortened Version)',
            "channel_is_verified": True,
            "url": "https://youtu.be/short",
        },
        {
            "id": "cover",
            "title": "Thriller - Acoustic Cover by Someone",
            "channel": "CoverGuy",
            "duration": 240,
            "description": "",
            "url": "https://youtu.be/cover",
        },
        {
            "id": "nightcore",
            "title": "Thriller (Nightcore / Sped Up / 8D Audio)",
            "channel": "NC",
            "duration": 180,
            "description": "",
            "url": "https://youtu.be/nc",
        },
        {
            "id": "karaoke",
            "title": "Thriller (Karaoke / Instrumental / 1 Hour)",
            "channel": "Sing",
            "duration": 300,
            "description": "",
            "url": "https://youtu.be/kar",
        },
        {
            "id": "topic",
            "title": "Thriller (2003 Edit)",
            "channel": "Michael Jackson",
            "duration": 312,
            "description": "Provided to YouTube by Epic Thriller (2003 Edit) · Michael Jackson",
            "channel_is_verified": True,
            "url": "https://youtu.be/topic",
        },
        {
            "id": "lyrics",
            "title": "Michael Jackson - Thriller (Lyrics)",
            "channel": "LyricLandia",
            "duration": 358,
            "description": "",
            "url": "https://youtu.be/lyrics",
        },
    ]
    best, idx = ktv.pick_offline_mv("Thriller", cands)
    assert best["id"] == "topic" and idx == 5
    # 非标准版分数显著低于官方标准版
    short_score = ktv.score_mv_candidate(cands[0], song="Thriller", rank=0)
    topic_score = ktv.score_mv_candidate(cands[4], song="Thriller", rank=4)
    assert topic_score > short_score + 30
    for bad_idx in (1, 2, 3):
        assert ktv.score_mv_candidate(cands[bad_idx], song="Thriller", rank=bad_idx) < 0
    # 明确搜 Official Music Video 与普通 Cover 时，Official Music Video 胜出
    mv_cand = {"id": "mv", "title": "Artist - Song (Official Music Video)", "channel": "Artist", "duration": 225, "url": "u1"}
    teaser_cand = {"id": "t", "title": "Artist - Song (Official Teaser)", "channel": "Artist", "duration": 120, "url": "u2"}
    assert ktv.pick_offline_mv("Song", [teaser_cand, mv_cand])[0]["id"] == "mv"
    # 用户主动搜 Cover 时不误伤 Cover
    assert ktv.score_mv_candidate(cands[1], song="Thriller Cover", rank=0) > ktv.score_mv_candidate(cands[1], song="Thriller", rank=0) + 40


def test_offline_mv_picker_rejects_ja_karaoke_and_prefers_bracketed_official(tmp_path):
    cands = [
        {"id": "tft", "title": "Hoshimachi Suisei – BIBBIDIBA / THE FIRST TAKE", "channel": "THE FIRST TAKE", "duration": 231, "view_count": 3_331_366, "url": "u1"},
        {"id": "mv", "title": "Hoshimachi Suisei - BIBBIDIBA (official)", "channel": "Suisei Channel", "duration": 172, "view_count": 187_597_985, "url": "u2"},
        {"id": "karaoke", "title": "【カラオケ】ビビデバ / 星街すいせい - VTuber", "channel": "カラオケ歌っちゃ王", "duration": 171, "view_count": 1_356_055, "url": "u3"},
        {"id": "react", "title": "星街すいせい - ビビデバ / THE FIRST TAKE リアクション", "channel": "Coffee & Reactions", "duration": 355, "view_count": 4_160, "url": "u4"},
        {"id": "band", "title": "Bibideba / Suisei Hoshimachi | Symphonic Band", "channel": "大阪桐蔭高等学校吹奏楽部OB会", "duration": 123, "view_count": 166_453, "url": "u5"},
    ]
    best, idx = ktv.pick_offline_mv("ビビデバ", cands)
    assert best["id"] == "mv" and idx == 2
    assert ktv.score_mv_candidate(cands[2], song="ビビデバ", rank=2) < 0
    assert ktv.score_mv_candidate(cands[3], song="ビビデバ", rank=3) < 0
    assert ktv.score_mv_candidate(cands[4], song="ビビデバ", rank=4) < 0

    # Stale v2 cache containing a karaoke track must be skipped by find_cached_video
    cache_dir = tmp_path / "downloads" / auto_ktv.OFFLINE_PICK_CACHE_VERSION / "abc"
    cache_dir.mkdir(parents=True)
    bad = cache_dir / "【カラオケ】ビビデバ.mp4"
    bad.write_bytes(b"fake")
    ktv.write_song_cache(
        bad.with_name(bad.name + ".source.json"),
        "ビビデバ",
        {"title": "【カラオケ】ビビデバ / 星街すいせい", "channel": "カラオケ歌っちゃ王",
         "height": 1080, "pick_version": auto_ktv.OFFLINE_PICK_CACHE_VERSION},
    )
    assert auto_ktv.find_cached_video(tmp_path / "downloads", "ビビデバ", 1080,
                                      pick_version=auto_ktv.OFFLINE_PICK_CACHE_VERSION) is None


def test_parse_artist_track_from_title_handles_common_formats():
    assert ktv.parse_artist_track_from_title(
        "Michael Jackson - Thriller (Official Video - Shortened Version)", song="Thriller"
    ) == ("Michael Jackson", "Thriller")
    assert ktv.parse_artist_track_from_title(
        "Thriller - Michael Jackson (Official Video)", song="Thriller"
    ) == ("Michael Jackson", "Thriller")
    assert ktv.parse_artist_track_from_title(
        "Thriller (2003 Edit)", song="Thriller", channel="Michael Jackson - Topic"
    ) == ("Michael Jackson", "Thriller")
    assert ktv.parse_artist_track_from_title(
        "周杰倫 Jay Chou【晴天 Sunny Day】Official MV", song="晴天"
    ) == ("周杰倫 Jay Chou", "晴天 Sunny Day")
    assert ktv.parse_artist_track_from_title(
        "Thriller (Lyrics)", song="Thriller", channel="LyricLandia"
    ) == ("", "")


def test_lrc_secondary_lookup_uses_artist_and_track_from_video_title(monkeypatch, tmp_path):
    lyrics = [
        "It's close to midnight and something evil's lurking in the dark",
        "Under the moonlight you see a sight that almost stops your heart",
        "You try to scream but terror takes the sound before you make it",
        "You start to freeze as horror looks you right between the eyes",
    ]
    asr_text = " ".join(lyrics)
    structured_calls = []

    # 1) Bare query 未命中，从 "Artist - Title (...)" 二次精确查 LRCLIB 命中
    monkeypatch.setattr(ktv, "_lrc_candidates", lambda q: [])
    def fake_structured(track, artist, timeout=20):
        structured_calls.append((track, artist))
        return [{
            "id": 7023103, "duration": 312.0, "trackName": "Thriller", "artistName": "Michael Jackson",
            "rows": [(10.0 + i * 5, line) for i, line in enumerate(lyrics)],
            "synced_rows": [(10.0 + i * 5, line) for i, line in enumerate(lyrics)],
        }]
    monkeypatch.setattr(ktv, "_lrc_candidates_by_artist_track", fake_structured)

    out, meta = ktv.pick_lrc_text(
        "Thriller", 312.0, asr_text, tmp_path / "lrc1.json",
        language="en", video_title="Michael Jackson - Thriller (Official Video - Shortened Version)",
    )
    assert structured_calls == [("Thriller", "Michael Jackson")]
    assert out == lyrics and meta["source"] == "7023103/Thriller"

    # 2) Topic 标题无 " - " 时，利用 video_channel 补全歌手二次精确查 LRCLIB 命中
    structured_calls.clear()
    out2, meta2 = ktv.pick_lrc_text(
        "Thriller", 312.0, asr_text, tmp_path / "lrc2.json",
        language="en", video_title="Thriller (2003 Edit)", video_channel="Michael Jackson",
    )
    assert structured_calls == [("Thriller", "Michael Jackson")]
    assert out2 == lyrics and meta2["source"] == "7023103/Thriller"


def test_auto_ktv_offline_mode_uses_offline_mv_scoring(monkeypatch, tmp_path):
    picked = {}
    cands = [
        {"id": "s1", "title": "Artist - Demo (Official Video - Shortened Version)", "channel": "Artist", "duration": 180, "url": "https://youtu.be/s1"},
        {"id": "ok", "title": "Artist - Demo (Official Music Video)", "channel": "Artist", "duration": 240, "url": "https://youtu.be/ok"},
    ]
    monkeypatch.setattr(ktv, "search_candidates", lambda *a: list(cands))
    monkeypatch.setattr(ktv, "pick_official_mv", lambda *a: pytest.fail("offline_text must not call LLM pick"))
    def fake_download(cand, dest, *a):
        picked["cand"] = cand
        out = dest / "Artist - Demo (Official Music Video).mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"mp4")
        return out
    monkeypatch.setattr(ktv, "download_mv", fake_download)
    monkeypatch.setattr(ktv, "require_tool", lambda *a: "ffprobe")
    monkeypatch.setattr(ktv, "run_cmd", lambda *a, **kw: SimpleNamespace(stdout="1080\n", rc=0, tail=""))

    args = auto_ktv.build_parser().parse_args([
        "Demo", "--offline-text", "--cache-downloads", str(tmp_path / "dl"),
    ])
    video, url, used_pick = auto_ktv.resolve_video("Demo", args, ktv.ApiBudget(2))
    assert used_pick is False
    assert picked["cand"]["id"] == "ok" and url == "https://youtu.be/ok"
    side = json.loads(Path(str(video) + ".source.json").read_text(encoding="utf-8"))
    assert side["channel"] == "Artist" and side["title"] == cands[1]["title"]
    assert side["pick_version"] == auto_ktv.OFFLINE_PICK_CACHE_VERSION


def test_explicit_artist_track_query_prefers_structured_lrclib_then_falls_back(monkeypatch, tmp_path):
    assert ktv.parse_explicit_artist_track("Michael Jackson - Thriller") == ("Michael Jackson", "Thriller")
    assert ktv.parse_explicit_artist_track("周杰伦 / 晴天") == ("周杰伦", "晴天")
    assert ktv.parse_explicit_artist_track("周杰伦《晴天》") == ("周杰伦", "晴天")
    assert ktv.parse_explicit_artist_track("Thriller") == ("", "")
    assert ktv.parse_explicit_artist_track("Jay-Z") == ("", "")
    assert ktv.parse_explicit_artist_track("DECO＊27 テレパシ（MV版） feat. 初音ミク") == ("", "")

    lyrics = ["故事的小黃花", "從出生那年就飄著", "消失的下雨天", "我好想再淋一遍"]
    asr_text = "".join(lyrics)
    events = []

    def fake_structured(track, artist, timeout=20):
        events.append(("structured", artist, track))
        return [{
            "id": 9001, "duration": 269.0, "trackName": "晴天", "artistName": "周杰伦",
            "rows": [(10.0 + i * 5, line) for i, line in enumerate(lyrics)],
            "synced_rows": [(10.0 + i * 5, line) for i, line in enumerate(lyrics)],
        }]
    def fail_fuzzy(q):
        events.append(("fuzzy", q))
        return []

    monkeypatch.setattr(ktv, "_lrc_candidates_by_artist_track", fake_structured)
    monkeypatch.setattr(ktv, "_lrc_candidates", fail_fuzzy)

    out, meta = ktv.pick_lrc_text("周杰伦《晴天》", 269.0, asr_text, tmp_path / "lrc_exp.json", language="zh")
    assert out == lyrics and meta["source"] == "9001/晴天"
    # 结构化命中后无需再做模糊查询
    assert events == [("structured", "周杰伦", "晴天")]

    # 结构化未命中时，平滑回退到模糊查询
    events.clear()
    monkeypatch.setattr(ktv, "_lrc_candidates_by_artist_track", lambda t, a, timeout=20: (events.append(("structured", a, t)), [])[1])
    def fallback_fuzzy(q):
        events.append(("fuzzy", q))
        return [{
            "id": 9002, "duration": 269.0, "trackName": "晴天", "artistName": "周杰倫",
            "rows": [(10.0 + i * 5, line) for i, line in enumerate(lyrics)],
            "synced_rows": [(10.0 + i * 5, line) for i, line in enumerate(lyrics)],
        }]
    monkeypatch.setattr(ktv, "_lrc_candidates", fallback_fuzzy)
    out2, meta2 = ktv.pick_lrc_text("周杰伦 / 晴天", 269.0, asr_text, tmp_path / "lrc_fb.json", language="zh")
    assert out2 == lyrics and meta2["source"] == "9002/晴天"
    assert events == [("structured", "周杰伦", "晴天"), ("fuzzy", "晴天 周杰伦")]


def test_offline_cache_version_v2_ignores_legacy_downloads(monkeypatch, tmp_path):
    cache_dir = tmp_path / "downloads"
    legacy_dir = cache_dir / "oldhash-1080"
    legacy_dir.mkdir(parents=True)
    legacy_mp4 = legacy_dir / "Michael Jackson - Thriller (Official Video - Shortened Version).mp4"
    legacy_mp4.write_bytes(b"legacy-short")
    ktv.write_song_cache(Path(str(legacy_mp4) + ".source.json"), "Thriller", {
        "url": "https://youtu.be/short", "title": legacy_mp4.stem, "height": 1080,
    })

    # 旧缓存没有 pick_version=v2，必须跳过，避免复用旧版短剪辑
    assert auto_ktv.find_cached_video(cache_dir, "Thriller", 1080, pick_version="v2") is None

    searches = []
    cands = [
        {"id": "short", "title": "Michael Jackson - Thriller (Official Video - Shortened Version)", "channel": "Michael Jackson", "duration": 202, "url": "https://youtu.be/short"},
        {"id": "full", "title": "Thriller (2003 Edit)", "channel": "Michael Jackson", "duration": 312, "description": "Provided to YouTube by Epic", "url": "https://youtu.be/full"},
    ]
    monkeypatch.setattr(ktv, "search_candidates", lambda *a: (searches.append(a[0]), list(cands))[1])
    def fake_download(cand, dest, *a):
        out = dest / f"{cand['id']}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"v2-full-video")
        return out
    monkeypatch.setattr(ktv, "download_mv", fake_download)
    monkeypatch.setattr(ktv, "require_tool", lambda *a: "ffprobe")
    monkeypatch.setattr(ktv, "run_cmd", lambda *a, **kw: SimpleNamespace(stdout="1080\n", rc=0, tail=""))

    args = auto_ktv.build_parser().parse_args([
        "Thriller", "--offline-text", "--cache-downloads", str(cache_dir),
    ])
    v1, url1, _ = auto_ktv.resolve_video("Thriller", args, ktv.ApiBudget(2))
    assert url1 == "https://youtu.be/full"
    assert auto_ktv.OFFLINE_PICK_CACHE_VERSION in v1.parts
    assert len(searches) == 1

    # 第二次直接命中 v2 缓存，不再重搜
    v2, url2, _ = auto_ktv.resolve_video("Thriller", args, ktv.ApiBudget(2))
    assert v2 == v1 and url2 == "https://youtu.be/full"
    assert len(searches) == 1


def test_mv_relevance_rejects_unrelated_popular_mv_and_prefers_matching_artist_title():
    # 同歌手热门无关 MV（1亿播放 + Official MV）不能顶包目标歌名
    kataomoi = {
        "id": "wrong",
        "title": "Aimer 『Kataomoi』MUSIC VIDEO（FULL version）",
        "channel": "Aimer Official YouTube Channel",
        "duration": 215,
        "view_count": 100_000_000,
        "channel_is_verified": True,
        "url": "https://youtu.be/wrong",
    }
    love_mv = {
        "id": "right",
        "title": "Aimer - L-O-V-E",
        "channel": "Aimer - Topic",
        "duration": 182,
        "view_count": 50_000,
        "url": "https://youtu.be/right",
    }
    assert ktv.mv_candidate_relevance(kataomoi, "aimer L-O-V-E")["relevant"] is False
    assert ktv.mv_candidate_relevance(love_mv, "aimer L-O-V-E")["relevant"] is True
    assert ktv.score_mv_candidate(love_mv, song="aimer L-O-V-E", rank=1) > ktv.score_mv_candidate(kataomoi, song="aimer L-O-V-E", rank=0) + 80
    best, idx = ktv.pick_offline_mv("aimer L-O-V-E", [kataomoi, love_mv])
    assert best["id"] == "right" and idx == 2

    # 全部候选都无关时必须快速失败，绝不静默做成别的歌
    with pytest.raises(ktv.KtvError, match="高度匹配的原版 MV"):
        ktv.pick_offline_mv("aimer L-O-V-E", [kataomoi])
    with pytest.raises(ktv.KtvError, match="高度匹配的原版 MV"):
        ktv.pick_offline_mv("Vaundy 僕は今日も", [
            {"id": "v1", "title": "忘れる前に", "channel": "Vaundy", "duration": 251, "url": "https://youtu.be/v1"},
        ])
    with pytest.raises(ktv.KtvError, match="高度匹配的原版 MV"):
        ktv.pick_offline_mv("奎萨 Static Heart", [
            {"id": "q1", "title": "赫兹海的夜晚", "channel": "奎萨", "duration": 220, "url": "https://youtu.be/q1"},
        ])

    # 倒置标题 "歌名 - 歌手" 与含额外前缀的合理标题应保持放行
    reversed_cand = {"id": "rev", "title": "L-O-V-E - Aimer", "channel": "Music", "duration": 185, "url": "u"}
    assert ktv.mv_candidate_relevance(reversed_cand, "Aimer - L-O-V-E")["relevant"] is True
    eurobeat = {"id": "eb", "title": "Initial D - No One Sleep In Tokyo", "channel": "Eurobeat", "duration": 290, "url": "u"}
    assert ktv.mv_candidate_relevance(eurobeat, "Edo Boys No One Sleep In Tokyo")["relevant"] is True


def test_mv_picker_penalizes_reverb_echo_and_modded_versions():
    cands = [
        {"id": "echo", "title": "KAKO - 15cm | Echo × Reverb |", "channel": "Vibes", "duration": 195, "view_count": 200_000, "url": "u1"},
        {"id": "bass", "title": "KAKO - 15cm (Bass Boosted)", "channel": "Bass", "duration": 195, "view_count": 100_000, "url": "u2"},
        {"id": "piano", "title": "KAKO - 15cm (Piano Cover)", "channel": "Piano", "duration": 195, "view_count": 100_000, "url": "u3"},
        {"id": "clean", "title": "KAKO - 15cm (Official Audio)", "channel": "KAKO", "duration": 192, "view_count": 12_000, "url": "u4"},
    ]
    for bad in cands[:3]:
        assert ktv.has_strong_mv_penalty(bad, song="KAKO 15cm") is True
        assert ktv.score_mv_candidate(bad, song="KAKO 15cm", rank=0) < 0
    best, idx = ktv.pick_offline_mv("KAKO 15cm", cands)
    assert best["id"] == "clean" and idx == 4

    # 歌名本身叫 Echo 时不误伤
    echo_song = {"id": "es", "title": "Crusher-P - ECHO (Official)", "channel": "Crusher-P", "duration": 230, "url": "u5"}
    assert ktv.has_strong_mv_penalty(echo_song, song="Echo") is False
    assert ktv.score_mv_candidate(echo_song, song="Echo", rank=0) > 40


def test_find_cached_video_skips_modded_and_irrelevant_stale_caches(tmp_path):
    cache_dir = tmp_path / "downloads"
    ver = auto_ktv.OFFLINE_PICK_CACHE_VERSION

    # 1) 旧缓存命中 Echo × Reverb 魔改词 → 跳过
    d1 = cache_dir / ver / "kako"
    d1.mkdir(parents=True)
    f1 = d1 / "KAKO - 15cm Echo Reverb.mp4"
    f1.write_bytes(b"mod")
    ktv.write_song_cache(Path(str(f1) + ".source.json"), "KAKO 15cm", {
        "title": "KAKO - 15cm | Echo × Reverb |", "channel": "Vibes", "height": 1080, "pick_version": ver,
    })
    assert auto_ktv.find_cached_video(cache_dir, "KAKO 15cm", 1080, pick_version=ver) is None

    # 2) 旧缓存张冠李戴（aimer L-O-V-E 存了 Kataomoi）→ 跳过
    d2 = cache_dir / ver / "aimer"
    d2.mkdir(parents=True)
    f2 = d2 / "Aimer Kataomoi.mp4"
    f2.write_bytes(b"wrong")
    ktv.write_song_cache(Path(str(f2) + ".source.json"), "aimer L-O-V-E", {
        "title": "Aimer 『Kataomoi』MUSIC VIDEO（FULL version）",
        "channel": "Aimer Official YouTube Channel",
        "height": 1080, "pick_version": ver,
    })
    assert auto_ktv.find_cached_video(cache_dir, "aimer L-O-V-E", 1080, pick_version=ver) is None

    # 3) 正常匹配的旧缓存（ビビデバ -> BIBBIDIBA）→ 保持命中
    d3 = cache_dir / ver / "bibideba"
    d3.mkdir(parents=True)
    f3 = d3 / "Hoshimachi Suisei - BIBBIDIBA (official).mp4"
    f3.write_bytes(b"ok")
    ktv.write_song_cache(Path(str(f3) + ".source.json"), "ビビデバ", {
        "title": "Hoshimachi Suisei - BIBBIDIBA (official)",
        "channel": "Suisei Channel",
        "height": 1080, "pick_version": ver,
    })
    hit = auto_ktv.find_cached_video(cache_dir, "ビビデバ", 1080, pick_version=ver)
    assert hit == f3


def test_detect_asr_gibberish_blocks_hallucinations_and_allows_clean_lyrics():
    # 1) 真实高混响火星文（中英碎片乱拼 + 异常越南语变音符）
    gibberish = [
        "寫ờ 懂 發 dehydrate", "我", "thrill", "事 instability",
        "大 Indiana", "h bothered", "Knowledge", "寻思 他姐 Volkswagen",
        "ieval", "kia", "bed ch", "你 shortly",
    ]
    assert ktv.detect_asr_gibberish(gibberish, duration=190.0, language="zh") is not None

    # 2) 生僻 CJK 扩展区 / 异常语系字符混入
    exotic = ["正常的歌词第一行", "正常的歌词第二行", "㐀㐁㐂乱码字符", "正常的歌词第四行", "正常的歌词第五行", "正常的歌词第六行"]
    assert ktv.detect_asr_gibberish(exotic, duration=180.0, language="zh") is not None

    # 3) 长歌极度稀疏输出（>=90s 仅 3 行有效词）
    sparse = ["Try.", "Wait.", "Okay."]
    assert ktv.detect_asr_gibberish(sparse, duration=210.0, language="en") is not None

    # 4) Whisper 死循环重复幻觉
    looped = ["Thank you for watching."] * 14 + ["Bye."]
    assert ktv.detect_asr_gibberish(looped, duration=180.0, language="en") is not None

    # 5) 正常纯 ASR（含双语副歌、完整中文/日文/英文歌、短测试片段）绝不误杀
    clean_ja_bilingual = [
        "努力 未来 a beautiful star",
        "努力 未来 a beautiful star",
        "努力 未来 a beautiful star",
        "ランドリー今日はガラ空きでラッキーデイ",
        "かったりい油汚れもこれでバイバイ",
        "誰だ誰だ頭の中呼びかける声は",
        "あれが欲しいこれが欲しいと歌っている",
        "幸せになりたい楽して生きていたい",
        "この手に掴みたいあなたのその胸の中",
        "ハッピーで埋め尽くしてレストインピースまで行こうぜ",
        "いつか見た地獄もいいところ愛をばら撒いて",
        "アイラブユー貶してくれ全部奪って笑ってくれマイハニー",
    ]
    assert ktv.detect_asr_gibberish(clean_ja_bilingual, duration=193.0, language="ja") is None

    clean_zh = [
        "故事的小黄花 从出生那年就飘着",
        "童年的荡秋千 随记忆一直晃到现在",
        "吹着前奏望着天空 我想起花瓣试着掉落",
        "为你翘课的那一天 花落的那一天",
        "教室的那一间 我怎么看不见",
        "消失的下雨天 我好想再淋一遍",
        "没想到失去的勇气我还留着",
        "好想再问一遍 你会等待还是离开",
    ]
    assert ktv.detect_asr_gibberish(clean_zh, duration=269.0, language="zh") is None

    clean_en = [
        "It's close to midnight and something evil's lurking in the dark",
        "Under the moonlight you see a sight that almost stops your heart",
        "You try to scream but terror takes the sound before you make it",
        "You start to freeze as horror looks you right between the eyes",
        "You're paralyzed because this is thriller thriller night",
        "And no one's gonna save you from the beast about to strike",
    ]
    assert ktv.detect_asr_gibberish(clean_en, duration=312.0, language="en") is None

    # 短合成单测片段（<90s）不触发长歌稀疏熔断
    assert ktv.detect_asr_gibberish(["hello world", "second line"], duration=12.0, language="en") is None


def test_search_candidates_retries_without_bracket_gloss_and_matches_relevance(monkeypatch):
    seen_queries = []

    def fake_run_cmd(cmd, **kw):
        q = next(x for x in cmd if str(x).startswith("ytsearch"))
        seen_queries.append(q)
        if "幽会" in q:
            return SimpleNamespace(stdout="", tail="", rc=0)
        return SimpleNamespace(
            stdout=json.dumps({
                "id": "abc12345678",
                "title": "Artist - Rendezvous (Official Music Video)",
                "duration": 210,
                "channel": "Artist",
                "url": "https://www.youtube.com/watch?v=abc12345678",
            }) + "\n",
            tail="",
            rc=0,
        )

    monkeypatch.setattr(ktv, "ytdlp_base", lambda: ["yt-dlp"])
    monkeypatch.setattr(ktv, "ytdlp_cookie_args", lambda *a: [])
    monkeypatch.setattr(ktv, "ytdlp_runtime_args", lambda: [])
    monkeypatch.setattr(ktv, "run_cmd", fake_run_cmd)

    cands = ktv.search_candidates("Rendezvous（幽会）", 5, "", "")
    assert seen_queries == ["ytsearch5:Rendezvous（幽会）", "ytsearch5:Rendezvous"]
    assert len(cands) == 1 and cands[0]["id"] == "abc12345678"
    # 相关性判定也兼容去掉括号译名后的主歌名，但绝不放行完全无关歌曲
    rel_ok = ktv.mv_candidate_relevance(cands[0], "Rendezvous（夏日午后的幽会）")
    assert rel_ok["relevant"] is True and rel_ok["track_rel"] == 1.0
    rel_bad = ktv.mv_candidate_relevance(
        {"title": "Artist - Completely Different Song (Official MV)", "channel": "Artist"},
        "Rendezvous（幽会）",
    )
    assert rel_bad["relevant"] is False
