"""Regression coverage for the isolated v3.5 training and evaluation paths."""

from argparse import Namespace
from collections import Counter
from pathlib import Path
import random

import numpy as np
import pytest
import torch

import ja_ctc
from training import eval_benchmark as benchmark
from training import export_dataset as exporter
from training import train_mms_ctc as trainer
from training.acoustic_augmentation import augment_waveform, reflected
from training.common import write_manifest, write_pcm
from training.model_v3 import DualHeadMMSFA


LAB = """0 1000000 SP
1000000 1500000 k
1500000 2800000 a
2800000 3500000 cl
3500000 4200000 ch
4200000 6600000 u
6600000 7300000 N
7300000 9000000 o
9000000 11000000 AP
"""


def test_pjs_manual_override_and_mora_export(tmp_path, monkeypatch):
    root = tmp_path / "PJS_corpus_ver1.1"
    first = root / "pjs001"
    second = root / "pjs002"
    for song, pcm in ((first, 10), (second, 20)):
        song.mkdir(parents=True)
        write_pcm(song / f"{song.name}_song.wav", np.full(19200, pcm))
        write_pcm(song / f"{song.name}_speech.wav", np.full(19200, pcm))
        (song / f"{song.name}.lab").write_text(LAB.replace(" k\n", " t\n"), encoding="utf8")
    manual = tmp_path / "pjs-manual-labels"
    for version, labels in (("v1", LAB.replace(" k\n", " m\n")), ("v2", LAB)):
        directory = manual / version
        directory.mkdir(parents=True)
        (directory / "pjs001_song.lab").write_text(labels, encoding="utf8")

    clips = list(exporter.from_pjs(root))
    assert [(c.song_id, c.text) for c in clips] == [("pjs:pjs001", "かっちゅんお"), ("pjs:pjs002", "たっちゅんお")]
    assert clips[0].morae[2] == exporter.Interval(0.35, 0.66, "ちゅ")
    assert all(clip.audio.name.endswith("_song.wav") for clip in clips)
    monkeypatch.setattr(exporter, "decode_audio", lambda ff, wav: np.full(19200, 42, dtype=np.int16))
    _, _, bundle = ja_ctc.load_backend()
    train, val = exporter.export_clips(clips, tmp_path / "out", bundle.get_dict(star=None), None)
    assert {row["song_id"] for row in train}.isdisjoint(row["song_id"] for row in val)
    assert all(row["tokens"] and not row["truth"]["words"] for row in train + val)
    for row in train + val:
        mora = row["truth"]["morae"][2]
        assert (mora["text"], mora["char_start"], mora["char_end"]) == ("ちゅ", 2, 4)



def test_pjs_export_drops_only_a_mora_that_extends_past_the_wav(tmp_path, monkeypatch):
    candidates = []
    for name, end in (("early", 0.95), ("late", 1.05)):
        morae = (exporter.Interval(0.1, 0.65, "か"), exporter.Interval(0.65, end, "な"))
        candidates.append(exporter.Clip(tmp_path / f"{name}.wav", "かな", "ja", name, "pjs",
                                        end=end + 0.15, truth=exporter.Interval(0.1, end, "かな"),
                                        morae=morae))
    monkeypatch.setattr(exporter, "decode_audio", lambda ff, path: np.ones(16000, dtype=np.int16))
    _, _, bundle = ja_ctc.load_backend()
    train, val = exporter.export_clips(candidates, tmp_path / "export", bundle.get_dict(star=None), None)
    rows = {row["song_id"]: row for row in train + val}
    assert rows["early"]["text"] == "かな"
    assert rows["late"]["text"] == "か"
    assert rows["late"]["truth"]["line"]["end_s"] == 0.65
    assert len(rows["late"]["truth"]["morae"]) == 1

def test_merge_keeps_benchmark_untouched_and_checks_waveforms(tmp_path):
    source = tmp_path / "original"
    out = tmp_path / "new"
    source.mkdir()
    out.mkdir()
    truth = {"line": {"start_s": 0.1, "end_s": 0.4, "text": "a"}}
    rows = []
    for i, lang in enumerate(("en", "ja", "zh") * 2):
        piano = f"{i}.wav"
        write_pcm(source / piano, np.full(8000, i))
        rows.append({"audio_path": piano, "lang": lang, "song_id": f"base-{i}", "truth": truth})
    locked = {"audio_path": "hold.wav", "lang": "ja", "song_id": "benchmark", "truth": truth}
    write_pcm(source / "hold.wav", np.full(8000, 9))
    base = source / "train.jsonl"
    benchmark_path = source / "val.jsonl"
    write_manifest(base, rows)
    write_manifest(benchmark_path, [locked])
    before = benchmark_path.read_bytes()

    with pytest.raises(ValueError, match="new directory"):
        exporter.protected_split_inputs(base, benchmark_path, source, 0.2, 42)
    partitions = exporter.protected_split_inputs(base, benchmark_path, out, 0.2, 42)
    write_pcm(out / "pjs.wav", np.full(8000, 9))
    pjs = {"audio_path": "pjs.wav", "lang": "ja", "song_id": "pjs:new", "truth": truth}
    with pytest.raises(ValueError, match="waveform.*protected benchmark"):
        exporter.merge_pjs_split([pjs], [], partitions, out)
    assert not (out / "train.jsonl").exists()
    write_pcm(out / "pjs.wav", np.full(8000, 99))
    write_pcm(out / "other.wav", np.full(8000, 98))
    train, val = exporter.merge_pjs_split([pjs], [{**pjs, "audio_path": "other.wav", "song_id": "pjs:other"}], partitions, out)
    assert not {row["song_id"] for row in train} & {row["song_id"] for row in val}
    assert not any(row["song_id"] == "benchmark" for row in train + val)
    assert benchmark_path.read_bytes() == before


@pytest.mark.parametrize(("sizes", "expected"), [
    ((24, 14, 12), {"en": 17, "ja": 17, "zh": 16}),
    ((90, 7, 3), {"en": 50, "ja": 35, "zh": 15}),
])
def test_equal_sampler_preserves_epoch_size_and_caps_repeats(sizes, expected):
    rows = [{"lang": lang, "index": i} for lang, size in zip(("en", "ja", "zh"), sizes)
            for i in range(size)]
    seed = random.Random(42)
    drawn = trainer.balanced_epoch(rows, seed, equal=True)
    assert len(drawn) == len(rows)
    assert Counter(row["lang"] for row in drawn) == expected
    assert max(Counter((row["lang"], row["index"]) for row in drawn).values()) <= 5
    assert drawn == trainer.balanced_epoch(rows, random.Random(42), equal=True)


@pytest.mark.parametrize("stress", [False, True])
@pytest.mark.parametrize("amplitude", [0.0, 0.3])
def test_augmentation_is_finite_deterministic_and_preserves_length(stress, amplitude):
    audio = amplitude * torch.sin(torch.arange(9231) * 0.17)

    def transform():
        return augment_waveform(audio, rng=random.Random(31),
                                generator=torch.Generator().manual_seed(31), stress=stress)

    result = transform()
    assert torch.equal(result, transform())
    assert result.shape == audio.shape and result.isfinite().all()
    if amplitude:
        assert not torch.equal(result, audio)
    else:
        assert not result.any()


def test_reflections_keep_the_original_onset_without_wrap():
    audio = torch.zeros(16)
    audio[9] = 1.0
    signal = reflected(audio, [(2, 0.4), (10, 1.0)])
    assert signal.nonzero().flatten().tolist() == [9, 11]
    assert signal[9] == 1.0 and len(signal) == len(audio)


def test_mora_supervision_remains_auxiliary_and_uses_original_timestamps():
    logits = torch.zeros(1, 25, 3, requires_grad=True)
    row = {"truth": {"words": [], "morae": [{"text": "っ", "start_s": 0.12, "end_s": 0.26}]}}
    clean = trainer.training_losses(torch.tensor(0.0), logits, [row], [25], [0.5])
    assert clean.supervised_frames == 0
    weighted = trainer.training_losses(torch.tensor(0.0), logits, [row], [25], [0.5], mora_weight=0.25)
    full = trainer.training_losses(torch.tensor(0.0), logits, [row], [25], [0.5], mora_weight=1.0)
    assert weighted.supervised_frames == 25
    torch.testing.assert_close(weighted.boundary, full.boundary * torch.tensor([1, 0.25, 0.25]))
    weighted.total((0.5, 1, 1)).backward()
    assert logits.grad.isfinite().all() and logits.grad.abs().sum() > 0


def test_hot_start_preserves_v3_boundary_head_and_optimizer_uses_it(tmp_path):
    _, _, bundle = ja_ctc.load_backend()
    tiny = trainer.TinyBundle(bundle)
    existing = DualHeadMMSFA(tiny.get_model(with_star=False))
    with torch.no_grad():
        existing.boundary_head.bias.copy_(torch.tensor([0.2, 0.4, 0.6]))
    checkpoint = tmp_path / "song-mms-v3.pt"
    trainer.save_checkpoint(torch, existing, checkpoint, bundle.get_dict(star=None),
                            Namespace(), 2, {})
    loaded = ja_ctc.load_aligner_model(torch, tiny, checkpoint, enable_boundary_head=True)
    torch.testing.assert_close(loaded.boundary_head.bias, existing.boundary_head.bias)
    assert loaded.boundary_head.bias in set(trainer.configure_model(loaded, 1))


def test_stress_benchmark_reuses_identical_degradation_and_reports_separately(tmp_path, monkeypatch):
    torch_module, torchaudio, bundle = ja_ctc.load_backend()
    waveform = tmp_path / "clip.wav"
    pcm = np.round(9000 * np.sin(np.arange(8000) * 0.15)).astype(np.int16)
    write_pcm(waveform, pcm)
    label = {"text": "hi", "start_s": 0.1, "end_s": 0.3}
    inputs = [{"audio_path": waveform, "text": "hi", "lang": "en",
               "truth": {"line": label, "words": [label]}}]
    seen = []
    vocab = bundle.get_dict(star=None)

    def predictor(*args, **kwargs):
        def predict(audio):
            seen.append(audio.clone())
            emission = torch.full((1, 25, len(vocab)), -20.0)
            emission[0, :, 0] = 0
            emission[0, 5, vocab["h"]] = 4
            emission[0, 6, vocab["i"]] = 4
            return emission
        predict.close = lambda: None
        return predict

    monkeypatch.setattr(ja_ctc, "emission_predictor", predictor)
    args = (inputs, torch_module, torchaudio, bundle)
    clean = benchmark.evaluate_reference(*args, None, "cpu")
    first = benchmark.evaluate_reference(*args, None, "cpu", stress_seed=42)
    second = benchmark.evaluate_reference(*args, Path("dummy.pt"), "cpu", stress_seed=42)
    assert first == second and clean[1] == first[1]
    assert torch.equal(seen[1], seen[2]) and not torch.equal(seen[0], seen[1])
    text = benchmark.build_report({"v3": clean}, {}, Path("dummy.pt"),
                                  stressed={"v3": first}, stress_seed=42)
    assert "真值边界" in text and "鲁棒性压力评测" in text


def test_singer_id_exported_for_gtsinger_nus48e_and_pjs(tmp_path, monkeypatch):
    # 1) PJS
    pjs_root = tmp_path / "PJS_corpus_ver1.1"
    for song in ("pjs001", "pjs002"):
        d = pjs_root / song
        d.mkdir(parents=True)
        write_pcm(d / f"{song}_song.wav", np.full(19200, 10))
        (d / f"{song}.lab").write_text(LAB, encoding="utf8")
    pjs_clips = list(exporter.from_pjs(pjs_root))
    assert pjs_clips and all(c.singer_id == "pjs:singer01" for c in pjs_clips)

    # 2) GTSinger
    gts_root = tmp_path / "GTSinger"
    for folder, singer, word in (("Chinese", "ZH-Alto-1", "好"), ("Japanese", "JA-Tenor-1", "か"), ("English", "EN-Alto-2", "hi")):
        seg_dir = gts_root / folder / singer / "Breathy" / f"song_{folder}" / "Breathy_Group"
        seg_dir.mkdir(parents=True)
        wav = seg_dir / "0000.wav"
        write_pcm(wav, np.full(16000, 10))
        wav.with_suffix(".json").write_text(
            f'[{{"start_time": 0.1, "end_time": 0.6, "word": "{word}"}}]', encoding="utf8"
        )
    gts_clips = list(exporter.from_gtsinger(gts_root))
    assert {(c.lang, c.singer_id) for c in gts_clips} == {
        ("zh", "gtsinger:ZH-Alto-1"),
        ("ja", "gtsinger:JA-Tenor-1"),
        ("en", "gtsinger:EN-Alto-2"),
    }

    # 3) NUS-48E
    nus_root = tmp_path / "NUS-48E"
    wav = nus_root / "corpus" / "ADIZ" / "sing" / "01.wav"
    wav.parent.mkdir(parents=True)
    write_pcm(wav, np.full(16000, 10))
    wav.with_suffix(".txt").write_text("0.1 0.3 HH\n0.3 0.6 AY\n", encoding="utf8")
    tr = nus_root / "whisper_align" / "ADIZ" / "sing" / "01.json"
    tr.parent.mkdir(parents=True)
    tr.write_text('{"text": "hi"}', encoding="utf8")
    dct = nus_root / "cmudict.dict"
    dct.write_text("hi HH AY\n", encoding="utf8")
    monkeypatch.setattr(exporter, "load_pronunciations", lambda p: {"hi": (("HH", "AY"),)})
    monkeypatch.setattr(exporter, "nus_matches", lambda t, p, d: ([(0.1, 0.3, "HH"), (0.3, 0.6, "AY")], [(0, 2, "hi")]))
    nus_clips = list(exporter.from_nus48e(nus_root, dct))
    assert len(nus_clips) == 1 and nus_clips[0].singer_id == "nus48e:ADIZ"

    # Export JSONL preserves singer_id
    monkeypatch.setattr(exporter, "decode_audio", lambda ff, path: np.full(19200, 10, dtype=np.int16))
    _, _, bundle = ja_ctc.load_backend()
    train, val = exporter.export_clips(pjs_clips + gts_clips + nus_clips, tmp_path / "exported",
                                       bundle.get_dict(star=None), None)
    by_source = {row["source"]: row["singer_id"] for row in train + val}
    assert by_source["pjs"] == "pjs:singer01"
    assert by_source["gtsinger"].startswith("gtsinger:")
    assert by_source["nus48e"] == "nus48e:ADIZ"


def test_three_way_disjoint_song_splits_guard_and_outputs(tmp_path):
    with pytest.raises(ValueError, match="train and dev"):
        exporter.assert_disjoint_song_splits([{"song_id": "s1"}], [{"song_id": "s1"}], [{"song_id": "s3"}])
    with pytest.raises(ValueError, match="train and test"):
        exporter.assert_disjoint_song_splits([{"song_id": "s1"}], [{"song_id": "s2"}], [{"song_id": "s1"}])
    with pytest.raises(ValueError, match="dev and test"):
        exporter.assert_disjoint_song_splits([{"song_id": "s1"}], [{"song_id": "s2"}], [{"song_id": "s2"}])

    source = tmp_path / "base"
    out = tmp_path / "data_v4"
    source.mkdir()
    out.mkdir()
    truth = {"line": {"start_s": 0.1, "end_s": 0.4, "text": "a"}}
    rows = []
    for i, lang in enumerate(("en", "ja", "zh") * 2):
        wav = f"{i}.wav"
        write_pcm(source / wav, np.full(8000, i + 1))
        rows.append({"audio_path": wav, "lang": lang, "song_id": f"base-{i}", "truth": truth})
    locked = {"audio_path": "hold.wav", "lang": "ja", "song_id": "test-only", "truth": truth}
    write_pcm(source / "hold.wav", np.full(8000, 99))
    base = source / "train.jsonl"
    bench = source / "val.jsonl"
    write_manifest(base, rows)
    write_manifest(bench, [locked])

    partitions = exporter.protected_split_inputs(base, bench, out, 0.25, 42)
    write_pcm(out / "p1.wav", np.full(8000, 51))
    write_pcm(out / "p2.wav", np.full(8000, 52))
    p1 = {"audio_path": "p1.wav", "lang": "ja", "song_id": "pjs:pjs001", "singer_id": "pjs:singer01", "truth": truth}
    p2 = {"audio_path": "p2.wav", "lang": "ja", "song_id": "pjs:pjs002", "singer_id": "pjs:singer01", "truth": truth}
    train, dev = exporter.merge_pjs_split([p1], [p2], partitions, out)
    assert (out / "train.jsonl").is_file()
    assert (out / "dev.jsonl").is_file()
    assert (out / "val.jsonl").is_file()
    assert (out / "test.jsonl").is_file()
    assert (out / "dev.jsonl").read_text(encoding="utf8") == (out / "val.jsonl").read_text(encoding="utf8")
    test_rows = exporter.read_manifest(out / "test.jsonl")
    exporter.assert_disjoint_song_splits(train, dev, test_rows)


def test_train_save_every_epoch_and_dev_boundary_mae_selection_and_early_stop(tmp_path, monkeypatch):
    torch_mod, torchaudio_mod, bundle = ja_ctc.load_backend()
    tiny = trainer.TinyBundle(bundle)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for i, (text, freq) in enumerate((("hi", 220), ("go", 330))):
        pcm = np.sin(np.arange(8000) * (2 * np.pi * freq / trainer.RATE)) * 6000
        write_pcm(data_dir / f"{i}.wav", pcm)
        word = {"text": text, "start_s": 0.08, "end_s": 0.43}
        row = {"audio_path": f"{i}.wav", "text": text, "tokens": text, "lang": "en",
               "duration_s": 0.5, "song_id": f"s-{i}", "singer_id": "test:1", "source": "smoke",
               "truth": {"line": word, "words": [word]}}
        write_manifest(data_dir / ("train.jsonl" if i == 0 else "dev.jsonl"), [row])

    # Epoch 1 -> MAE 80, Epoch 2 -> MAE 45 (best!), Epoch 3 -> MAE 60 (stale 1), Epoch 4 -> MAE 70 (stale 2 -> early stop!)
    # Even if val_ctc_loss keeps dropping, selection & early stopping must strictly follow dev_boundary_mae_ms.
    mae_seq = iter([80.0, 45.0, 60.0, 70.0, 30.0])
    eval_calls = []

    def fake_dev_eval(t, ta, model, rows, vocab, device):
        val = next(mae_seq)
        eval_calls.append(val)
        return {"dev_boundary_mae_ms": val, "dev_boundary_mae_by_lang": {"en": val},
                "dev_boundary_failures": 0, "dev_boundary_eval_s": 0.01}

    monkeypatch.setattr(trainer, "evaluate_dev_boundary_mae", fake_dev_eval)
    out_dir = tmp_path / "run"
    args = Namespace(
        train=data_dir / "train.jsonl",
        val=data_dir / "dev.jsonl",
        out_dir=out_dir,
        device="cpu",
        epochs=5,
        freeze_layers=1,
        grad_accum=1,
        batch_size=1,
        batch_seconds=28,
        log_every=0,
        max_grad_norm=1.0,
        lr=1e-4,
        weight_decay=0.01,
        balance_lang=False,
        balanced_lang_sampling=False,
        early_stop_patience=2,
        save_every_epoch=True,
        select_metric="dev_boundary_mae",
        warmup_steps=1,
        seed=42,
        fp16=False,
        data_aug=False,
        augment=False,
        mora_boundary_weight=0.0,
        init_ckpt=None,
        enable_boundary_head=True,
        boundary_weights=(0.5, 1.0, 1.0),
    )
    trainer.train(args, torch_mod, tiny, torchaudio=torchaudio_mod)

    assert eval_calls == [80.0, 45.0, 60.0, 70.0]
    for ep in (1, 2, 3, 4):
        assert (out_dir / f"epoch_{ep:02d}.pt").is_file()
    assert not (out_dir / "epoch_05.pt").exists()
    best_payload = torch_mod.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    last_payload = torch_mod.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
    assert best_payload["meta"]["epoch"] == 2
    assert best_payload["meta"]["validation"]["dev_boundary_mae_ms"] == 45.0
    assert last_payload["meta"]["epoch"] == 4
    assert last_payload["meta"]["validation"]["dev_boundary_mae_ms"] == 70.0


def test_ja_lab_phonemes_glottal_markers_seconds_and_tail_clamp(tmp_path):
    _, _, bundle = ja_ctc.load_backend()
    vocab = bundle.get_dict(star=None)

    # 1) 100ns ticks with GlottalStop, Edge, br, devoiced A/I/O/U, dy/ty/v/fy, kw/gw
    tick_lab = tmp_path / "ticks.lab"
    tick_lab.write_text(
        "0 1000000 sil\n"
        "1000000 1200000 GlottalStop\n"
        "1200000 2200000 dy\n"
        "2200000 3200000 u\n"
        "3200000 3400000 Edge\n"
        "3400000 4200000 ty\n"
        "4200000 5200000 I\n"
        "5200000 5500000 br\n"
        "5500000 6300000 v\n"
        "6300000 7300000 A\n"
        "7300000 8100000 fy\n"
        "8100000 9100000 O\n"
        "9100000 9700000 k\n"
        "9700000 10100000 w\n"
        "10100000 11100000 U\n"
        "11100000 12000000 pau\n",
        encoding="utf8",
    )
    morae = exporter.ja_lab_morae(tick_lab, max_duration=1.15)
    assert [m.text for m in morae] == ["でゅ", "てぃ", "ゔぁ", "ふょ", "く"]
    assert morae[0] == exporter.Interval(0.12, 0.32, "でゅ")
    assert morae[4] == exporter.Interval(0.91, 1.11, "く")
    toks = exporter.latin_tokens("".join(m.text for m in morae), "ja", vocab)
    assert "glottal" not in toks and "edge" not in toks and "br" not in toks
    assert toks == "deyuteivafuyoku"

    # 2) Decimal seconds format + trailing pau extending slightly past WAV duration (clamped, no error)
    sec_lab = tmp_path / "secs.lab"
    sec_lab.write_text(
        "0.000 0.200 sil\n"
        "0.200 0.350 g\n"
        "0.350 0.450 w\n"
        "0.450 0.700 a\n"
        "0.700 2.500 pau\n",
        encoding="utf8",
    )
    sec_morae = exporter.ja_lab_morae(sec_lab, max_duration=1.80)
    assert sec_morae == [exporter.Interval(0.20, 0.70, "ぐぁ")]


def test_ja_lab_dir_slices_vocal_span_without_stretching_long_tail_silence(tmp_path, monkeypatch):
    # WAV is 20s long (simulating long trailing silence); voiced singing is only 0.5s..1.4s.
    root = tmp_path / "db"
    for name in ("akatombo", "furusato"):
        song_dir = root / name
        song_dir.mkdir(parents=True)
        write_pcm(song_dir / f"{name}.wav", np.zeros(20 * exporter.RATE, dtype=np.int16))
        (song_dir / f"{name}.lab").write_text(
            "0 5000000 sil\n"
            "5000000 6500000 k\n"
            "6500000 9500000 a\n"
            "9500000 11000000 n\n"
            "11000000 14000000 a\n"
            "14000000 205000000 pau\n",  # extends 0.5s past 20s WAV end
            encoding="utf8",
        )
    clips = list(exporter.from_ja_lab_dir(root, source="oniku", singer_id="oniku:female01"))
    assert len(clips) == 2
    clip = clips[0]
    assert clip.song_id == "song:akatonbo"
    assert clip.singer_id == "oniku:female01"
    assert clip.text == "かな"
    assert clip.start == pytest.approx(0.35)
    assert clip.end == pytest.approx(1.55)
    assert clip.truth == exporter.Interval(0.5, 1.4, "かな")

    _, _, bundle = ja_ctc.load_backend()
    monkeypatch.setattr(exporter, "decode_audio", lambda ff, path: np.ones(20 * exporter.RATE, dtype=np.int16))
    train, val = exporter.export_clips(clips, tmp_path / "out", bundle.get_dict(star=None), None, write_splits=False)
    by_id = {row["song_id"]: row for row in train + val}
    row = by_id["song:akatonbo"]
    assert row["duration_s"] == pytest.approx(1.2)
    assert row["truth"]["line"]["start_s"] == pytest.approx(0.15)
    assert row["truth"]["line"]["end_s"] == pytest.approx(1.05)


def test_ja_song_canonicalization_and_protected_merge_against_base(tmp_path):
    # Cross-style (Ver2.0.2 / Normal / Soft) & cross-corpus deduplication
    assert exporter.canonical_ja_lab_song("WAVE") == exporter.canonical_ja_lab_song("WAVE-3_normal")
    assert exporter.canonical_ja_lab_song("WAVE") == exporter.canonical_ja_lab_song("WAVE+3_soft")
    assert exporter.canonical_ja_lab_song("2018") == exporter.canonical_ja_lab_song("20186")
    assert exporter.canonical_ja_lab_song("shootingstar") == exporter.canonical_ja_lab_song("shooting_star4")
    assert exporter.canonical_ja_lab_song("akatombo") == exporter.canonical_ja_lab_song("akatonbo")
    assert exporter.canonical_ja_lab_song("arupusu_itimanjaku") == exporter.canonical_ja_lab_song("arupusu_ichimanjaku")
    assert exporter.canonical_ja_lab_song("arupusu_itimanjaku") == exporter.canonical_ja_lab_song("alps3030m")
    assert exporter.canonical_ja_lab_song("hato_low") == exporter.canonical_ja_lab_song("hato")
    assert exporter.canonical_ja_lab_song("my_grandfathers_clock_2_3") == "mygrandfathersclock"
    assert exporter.canonical_ja_lab_song("dramatica_ritsu") == exporter.canonical_ja_lab_song("dramatica_teto")

    # Protected split merge with base_dev_manifest + shared song pinned to base_train + benchmark collision check
    base_dir = tmp_path / "base"
    out_dir = tmp_path / "data_v5"
    base_dir.mkdir()
    out_dir.mkdir()
    truth = {"line": {"start_s": 0.1, "end_s": 0.4, "text": "a"}}
    for idx in range(4):
        write_pcm(base_dir / f"{idx}.wav", np.full(8000, idx + 1))
    base_train = base_dir / "train.jsonl"
    base_dev = base_dir / "dev.jsonl"
    bench = base_dir / "test.jsonl"
    write_manifest(base_train, [
        {"audio_path": "0.wav", "lang": "en", "song_id": "song:twinkletwinklelittlestar", "truth": truth},
    ])
    write_manifest(base_dev, [
        {"audio_path": "1.wav", "lang": "ja", "song_id": "song:baseonlydev", "truth": truth},
    ])
    write_manifest(bench, [
        {"audio_path": "2.wav", "lang": "ja", "song_id": "song:lockedtest", "truth": truth},
    ])

    partitions = exporter.protected_split_inputs(base_train, bench, out_dir, 0.15, 42, base_dev=base_dev)
    shared = {"audio_path": "s.wav", "lang": "ja", "song_id": "song:twinkletwinklelittlestar", "truth": truth}
    fresh_a = {"audio_path": "fa.wav", "lang": "ja", "song_id": "song:akatonbo", "truth": truth}
    fresh_b = {"audio_path": "fb.wav", "lang": "ja", "song_id": "song:furusato", "truth": truth}
    new_train, new_dev = exporter.split_against_base([shared, fresh_a, fresh_b], partitions, 0.5, 42)
    assert any(r["song_id"] == "song:twinkletwinklelittlestar" for r in new_train)
    assert all(r["song_id"] != "song:twinkletwinklelittlestar" for r in new_dev)

    with pytest.raises(ValueError, match="protected benchmark"):
        exporter.split_against_base([{"song_id": "song:lockedtest"}], partitions, 0.5, 42)

    for fn, val in (("s.wav", 10), ("fa.wav", 11), ("fb.wav", 12)):
        write_pcm(out_dir / fn, np.full(8000, val))
    merged_train, merged_dev = exporter.merge_pjs_split(new_train, new_dev, partitions, out_dir)
    merged_test = exporter.read_manifest(out_dir / "test.jsonl")
    exporter.assert_disjoint_song_splits(merged_train, merged_dev, merged_test)
    assert not (out_dir / "pjs_train.jsonl").exists()

