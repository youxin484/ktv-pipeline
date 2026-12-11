import re
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

import ja_ctc
import ktv_pipeline as ktv
from training import eval_benchmark, train_mms_ctc
from training.common import RATE, write_manifest, write_pcm
from training.model_v3 import MODEL_VERSION, DualHeadMMSFA, frame_boundary_loss, frame_boundary_targets


@pytest.fixture
def tiny():
    _, _, bundle = ja_ctc.load_backend()
    return train_mms_ctc.TinyBundle(bundle)


def test_v3_hot_start_keeps_the_exact_v2_ctc_projection(tiny, tmp_path):
    base = tiny.get_model(with_star=False).eval()
    models = tmp_path / "models"
    models.mkdir()
    checkpoint = models / "song-mms-v2.pt"
    vocab = tiny.get_dict(star=None)
    torch.save({"model_state_dict": base.state_dict(), "vocab": vocab}, checkpoint)
    model = ja_ctc.load_aligner_model(torch, tiny, checkpoint, enable_boundary_head=True).eval()
    assert isinstance(model, DualHeadMMSFA)
    assert set(model.state_dict()) - set(base.state_dict()) == {"boundary_head.weight", "boundary_head.bias"}
    audio = torch.randn(1, 8000)
    with torch.inference_mode():
        v2_ctc, _ = base(audio)
        ctc, _, boundary = model(audio)
        batched_ctc, lengths, batched_boundary = model(audio.expand(2, -1), torch.tensor([8000, 6400]))
    torch.testing.assert_close(ctc.log_softmax(-1), v2_ctc, rtol=0, atol=0)
    assert boundary.shape == (*ctc.shape[:2], 3)
    assert batched_boundary.shape == (*batched_ctc.shape[:2], 3)
    assert 0 < lengths[1] < lengths[0] == batched_ctc.shape[1]
    train_mms_ctc.configure_model(model, freeze_layers=1)
    assert all(p.requires_grad for p in model.boundary_head.parameters())
    assert not any(p.requires_grad for p in model.model.feature_extractor.parameters())


def test_frame_labels_and_mask_exclude_unknown_and_padded_frames():
    rows = [
        {"truth": {"words": [{"start_s": 0.04, "end_s": 0.10}, {"start_s": 0.14, "end_s": 0.16}]}},
        {"truth": {"line": {"start_s": 0.02, "end_s": 0.08}}},
        {"truth": {"words": [{"start_s": 0.02}]}},
    ]
    lengths, durations = [8, 4, 4], [0.16, 0.08, 0.08]
    labels, mask = frame_boundary_targets(rows, lengths, durations, 10)
    assert mask[0].tolist() == [True] * 8 + [False] * 2
    assert not mask[1:].any()
    assert labels[0, :, 0].tolist() == [0, 0, 1, 1, 1, 0, 0, 1, 0, 0]
    assert torch.where(labels[0, :, 1] == 1)[0].tolist() == [2, 7]
    assert torch.where(labels[0, :, 2] == 1)[0].tolist() == [5, 7]
    assert float(labels[0, 1, 1]) == pytest.approx(np.exp(-0.5))
    logits = torch.zeros_like(labels, requires_grad=True)
    terms, count = frame_boundary_loss(logits, rows, lengths, durations)
    assert count == 8 and (terms > 0).all()
    terms.sum().backward()
    assert not logits.grad[~mask].any()
    terms, count = frame_boundary_loss(logits[1:], rows[1:], lengths[1:], durations[1:])
    assert count == 0 and terms.tolist() == [0, 0, 0]


def test_padded_training_batch_keeps_ctc_for_unlabelled_audio(tmp_path, tiny):
    model = DualHeadMMSFA(tiny.get_model(with_star=False)).eval()
    rows = []
    for i, n in enumerate((8000, 6400)):
        path = tmp_path / f"{i}.wav"
        write_pcm(path, np.zeros(n, dtype=np.int16))
        rows.append({"audio_path": path, "target_ids": [1, 2]})
    rows[0]["truth"] = {"words": [{"start_s": 0.12, "end_s": 0.48}]}
    criterion = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    losses, greedy = train_mms_ctc.forward_batch(torch, model, rows, "cpu", False, criterion, greedy=True)
    assert losses.ctc.isfinite() and len(greedy) == len(rows)
    assert losses.supervised_frames == model(torch.zeros(1, 8000))[0].size(1)
    losses.total((0.5, 1.0, 1.0)).backward()
    assert model.boundary_head.weight.grad.abs().sum() > 0
    assert model.model.aux.weight.grad.abs().sum() > 0


def test_boundary_refinement_extends_without_crossing_and_uses_offset_peak():
    probs = [[0.05, 0.01, 0.01] for _ in range(40)]
    for i in list(range(4, 24)) + list(range(27, 37)):
        probs[i][0] = 0.95
    probs[4][1] = 0.97
    probs[27][1] = 0.97
    probs[32][2] = 0.97
    before = [(0.14, 0.18), (0.32, 0.34), (0.58, 0.60)]
    actual = ja_ctc.refine_spans_with_boundary_head(before, probs, 0.02)
    assert actual[0] == pytest.approx((0.09, 0.32))
    assert actual[1] == pytest.approx((0.32, 0.48))
    assert actual[2] == pytest.approx((0.55, 0.65))
    assert all(a < b for a, b in actual)
    assert all(a[1] <= b[0] for a, b in zip(actual, actual[1:]))
    quiet = [[0.1, 0.1, 0.1]] * 40
    assert ja_ctc.refine_spans_with_boundary_head(before, quiet, 0.02) == before


def test_echo_gate_stops_at_dry_voice_despite_high_active_probability():
    dry = 0.20
    echo = dry * 10 ** (-14 / 20)
    waveform = np.repeat([dry] * 20 + [echo] * 20, 320)
    rms = ja_ctc.frame_rms(waveform, 40)
    probs = [[0.97, 0.01, 0.01]] * 40
    spans = [(12.0, 12.16)]
    gated = ja_ctc.refine_spans_with_boundary_head(spans, probs, 0.02, offset=12, rms=rms)
    assert gated[0][1] == pytest.approx(12.40)
    loose = ja_ctc.refine_spans_with_boundary_head(
        spans, probs, 0.02, offset=12, rms=rms, echo_gate_db=-18, max_tail_extension=0.35,
    )
    assert loose[0][1] == pytest.approx(12.51)


def test_echo_gate_preserves_a_natural_fade_and_rejects_one_frame_vad_dip():
    rms = [0.20] * 10 + np.linspace(0.20, 0.02, 20).tolist() + [0.0] * 10
    probs = [[0.97, 0.01, 0.01] for _ in rms]
    probs[15][0] = 0.1
    probs[28][2] = 0.95
    spans = ja_ctc.refine_spans_with_boundary_head([(0.0, 0.16)], probs, 0.02, rms=rms)
    assert spans[0][1] == pytest.approx(0.57)


@pytest.mark.parametrize("quiet_signal", ["vad", "rms"])
def test_ass_preserves_200ms_breath_as_empty_wait(quiet_signal):
    voiced = [[0.95, 0.01, 0.01]] * 30
    rms = [0.20] * 30
    if quiet_signal == "rms":
        rms[10:20] = [0.02] * 10
    else:
        voiced[10:20] = [[0.10, 0.01, 0.01]] * 10
    entry = {
        "text": "あ、い", "start": 1.0, "end": 1.6,
        "chars": [(1.0, 1.2), None, (1.4, 1.6)], "_ctc_timed": True, "_boundary_refined": True,
    }
    ja_ctc.mark_sweep_pauses(entry, voiced, rms, 1.0, 0.02, 10 ** (-12 / 20))
    assert entry["_boundary_pauses"] == {0}
    ktv.smooth_short_char_spans([entry])
    ass = ktv.build_ass([entry], mode="alternating", font="SimHei", font_size=68, lead=0, title="test")
    ktv.validate_ass_invariants([entry], ass)
    row, = [line for line in ass.splitlines() if line.startswith("Dialogue: 2,")]
    assert row.endswith(r"{\kf20}あ{\k20}{\k0}、{\kf20}い")
    assert sum(map(int, re.findall(r"\\kf?(\d+)", row))) == 60


def test_benchmark_and_pipeline_keep_boundary_head_tails(tmp_path, monkeypatch):
    torch, torchaudio, bundle = ja_ctc.load_backend()
    audio = tmp_path / "example.wav"
    write_pcm(audio, np.zeros(RATE, dtype=np.int16))
    vocab = bundle.get_dict(star=None)
    scores = torch.full((1, 50, len(vocab)), -50.0)
    scores[:, :, 0] = 0
    scores[:, 5, vocab["h"]] = 10
    scores[:, 6, vocab["i"]] = 10
    probs = torch.zeros(50, 3)
    probs[5:23, 0] = 0.95
    fixed = {"audio_path": audio, "text": "hi", "lang": "en"}
    word = {"text": "hi", "start_s": 0.10, "end_s": 0.46}
    row = {**fixed, "truth": {"line": word, "words": [word]}}

    def predictor(*args, checkpoint=None, **kwargs):
        def predict(_audio):
            return (scores, probs) if checkpoint else scores
        predict.close = lambda: None
        return predict

    monkeypatch.setattr(ja_ctc, "emission_predictor", predictor)
    before, _, _ = eval_benchmark.evaluate_reference([row], torch, torchaudio, bundle, None, "cpu")
    after, _, failures = eval_benchmark.evaluate_reference([row], torch, torchaudio, bundle, Path("v3.pt"), "cpu")
    assert not failures
    assert before["词尾"] == pytest.approx([320])
    assert after["词尾"] == pytest.approx([0])
    assert after["句尾"] == pytest.approx([0])
    entries = ja_ctc.align_lyrics(
        [fixed], audio, [], read_wav=ktv.read_wav_mono, language="en",
        device="cpu", log=lambda _: None, checkpoint=Path("v3.pt"),
    )
    assert entries[0]["_boundary_refined"]
    ktv.trim_to_vocal_activity(entries, audio)
    ktv.trim_tail_silence(entries, audio)
    ktv.extend_tail_by_vocals(entries, audio)
    assert entries[0]["end"] == pytest.approx(0.46)


def test_v3_checkpoint_marker_and_legacy_predictor(tmp_path, tiny):
    base = tiny.get_model(with_star=False).eval()
    baseline = ja_ctc.load_aligner_model(torch, tiny)
    assert type(baseline) is type(base) and not hasattr(baseline, "boundary_head")
    v2 = tmp_path / "v2.pt"
    torch.save(base.state_dict(), v2)
    model = ja_ctc.load_aligner_model(torch, tiny, v2, enable_boundary_head=True)
    model.boundary_head.bias.data.fill_(0.25)
    v3 = tmp_path / "v3.pt"
    vocab = tiny.get_dict(star=None)
    train_mms_ctc.save_checkpoint(torch, model, v3, vocab, Namespace(), 1, {"val_boundary_loss": 0.5})
    payload = torch.load(v3, weights_only=True)
    assert payload["model_version"] == MODEL_VERSION
    assert payload["meta"]["validation"]["val_boundary_loss"] == 0.5
    loaded = ja_ctc.load_aligner_model(torch, tiny, v3)
    torch.testing.assert_close(loaded.boundary_head.bias, model.boundary_head.bias)
    audio = torch.randn(1, 8000)
    predict = ja_ctc.emission_predictor(torch, tiny, "cpu", lambda _: None, checkpoint=v2)
    try:
        with torch.inference_mode():
            legacy = predict(audio)
            expected, _ = base(audio)
        torch.testing.assert_close(legacy, expected, atol=0, rtol=0)
    finally:
        predict.close()
    predict = ja_ctc.emission_predictor(torch, tiny, "cpu", lambda _: None, checkpoint=v3)
    try:
        ctc, boundary = predict(audio)
        assert boundary.shape == (ctc.size(1), 3)
        torch.testing.assert_close(ctc.log_softmax(-1), expected, atol=0, rtol=0)
    finally:
        predict.close()
    bad = tmp_path / "bad.pt"
    torch.save({"model_version": MODEL_VERSION, "model_state_dict": base.state_dict()}, bad)
    with pytest.raises(ja_ctc.AlignerCheckpointError, match="boundary_head"):
        ja_ctc.load_aligner_model(torch, tiny, bad)


def test_benchmark_cli_reports_v2_and_v3_for_all_languages(tmp_path, monkeypatch):
    left, right = tmp_path / "song-mms-v2.pt", tmp_path / "best.pt"
    left.touch()
    right.touch()
    manifest = tmp_path / "val.jsonl"
    write_manifest(manifest, [{"audio_path": "test.wav", "lang": lang, "truth": {"words": [{}]}}
                              for lang in ("zh", "ja", "en")])
    calls = []

    def measure(rows, torch, torchaudio, bundle, checkpoint, device, *, by_language):
        calls.append(checkpoint)
        keys = ["句首", "句尾", "词首", "词尾"]
        for row in rows:
            by_language[row["lang"]] = ({key: [30] for key in keys}, {key: 1 for key in keys}, [])
        return {key: [30] * len(rows) for key in keys}, {key: len(rows) for key in keys}, []

    monkeypatch.setattr(eval_benchmark, "evaluate_reference", measure)
    report = tmp_path / "report.md"
    eval_benchmark.main(["--ckpt", str(right), "--reference-ckpt", str(left), "--manifest", str(manifest),
                         "--report", str(report), "--device", "cpu"])
    assert calls == [left, right]
    text = report.read_text(encoding="utf-8")
    for language in ("中文", "日语", "英语", "总体"):
        assert f"| {language} | 对照（song-mms-v2） | 词尾 |" in text
        assert f"| {language} | 微调 | 句首 |" in text
    assert "<50ms | <100ms" in text
