import json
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
