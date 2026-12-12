"""Fine-tune the existing MMS_FA wav2vec2 encoder and CTC head."""

import argparse
import math
import random
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import ja_ctc
from ja_ctc import load_backend, load_aligner_model
from ktv_pipeline import build_parser as pipeline_parser
from training.acoustic_augmentation import augment_waveform
from training.common import RATE, read_manifest, read_pcm, write_manifest, write_pcm
from training.eval_benchmark import reference_errors
from training.model_v3 import MODEL_VERSION, frame_boundary_loss


def edit_distance(left, right):
    row = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        next_row = [i]
        for j, b in enumerate(right, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (a != b)))
        row = next_row
    return row[-1]


def configure_model(model, freeze_layers):
    core = model.model
    layers = core.encoder.transformer.layers
    if not 0 <= freeze_layers <= len(layers):
        raise ValueError(f"--freeze-layers must be between 0 and {len(layers)}")
    model.requires_grad_(False)
    for layer in layers[freeze_layers:]:
        layer.requires_grad_(True)
    # MMS_FA uses this norm before block 1. Freezing it prevents the
    # backward pass from traversing the frozen encoder prefix.
    if not core.encoder.transformer.layer_norm_first:
        core.encoder.transformer.layer_norm.requires_grad_(True)
    core.aux.requires_grad_(True)
    if hasattr(model, "boundary_head"):
        model.boundary_head.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def samples_from_manifest(path, vocab):
    rows = read_manifest(path)
    for row in rows:
        tokens = row["tokens"]
        if not isinstance(tokens, str) or not tokens or any(vocab.get(c, 0) == 0 for c in tokens):
            raise ValueError(f"{row['audio_path']}: tokens must be Latin labels from MMS_FA with no blank")
        row["target_ids"] = [vocab[c] for c in tokens]
    return rows


def balanced_epoch(rows, rng, cap=5, *, equal=False):
    """Sample a fixed-size epoch using tempered counts or near-equal language quotas."""
    if not rows:
        return []
    groups = defaultdict(list)
    for row in rows:
        groups[row["lang"]].append(row)
    if equal:
        if cap < 1:
            raise ValueError("the per-sample repeat cap must be at least one")
        capacities = {lang: len(group) * cap for lang, group in groups.items()}
        quotas = dict.fromkeys(sorted(groups), 0)
        remaining = len(rows)
        while remaining:
            available = [lang for lang in quotas if quotas[lang] < capacities[lang]]
            share, extra = divmod(remaining, len(available))
            for i, lang in enumerate(available):
                count = min(capacities[lang] - quotas[lang], share + (i < extra))
                quotas[lang] += count
                remaining -= count
    else:
        largest = max(map(len, groups.values()))
        weights = {lang: len(group) * min(cap, math.sqrt(largest / len(group)))
                   for lang, group in groups.items()}
        target = {lang: len(rows) * weight / sum(weights.values()) for lang, weight in weights.items()}
        quotas = {lang: max(1, int(count)) for lang, count in target.items()}
        for lang in sorted(target, key=lambda k: (quotas[k] - target[k], k))[:len(rows) - sum(quotas.values())]:
            quotas[lang] += 1
    selected = []
    for lang, group in groups.items():
        full, remaining = divmod(quotas[lang], len(group))
        selected.extend(group * full)
        selected.extend(rng.sample(group, remaining))
    rng.shuffle(selected)
    return selected


@dataclass
class BatchLoss:
    ctc: object
    boundary: object
    supervised_frames: int

    def total(self, weights):
        return self.ctc if not self.supervised_frames else self.ctc + self.boundary.dot(self.boundary.new_tensor(weights))


def training_losses(ctc, boundary_logits, rows, frames, durations, *, mora_weight=0.0):
    if boundary_logits is None:
        return BatchLoss(ctc, None, 0)
    channels, count = frame_boundary_loss(boundary_logits, rows, frames, durations)
    if mora_weight:
        indices = [i for i, row in enumerate(rows)
                   if (truth := row.get("truth") or {}).get("morae") and not truth.get("words")]
        if indices:
            # Treat PJS morae as auxiliary supervision. Keep the lexical head
            # and its checkpoint layout; give the auxiliary onset/offset less weight.
            auxiliary = [{"truth": {"words": rows[i]["truth"]["morae"]}} for i in indices]
            mora_channels, mora_count = frame_boundary_loss(
                boundary_logits[indices], auxiliary, [frames[i] for i in indices],
                [durations[i] for i in indices],
            )
            if mora_count:
                weights = channels.new_tensor((1.0, mora_weight, mora_weight))
                channels = (channels * count + mora_channels * weights * mora_count) / (count + mora_count)
                count += mora_count
    return BatchLoss(ctc, channels, count)


def forward_sample(torch, model, row, device, amp, criterion, *, augment=False, greedy=False, mora_weight=0.0):
    # MMS_FA's wrapper normalizes across the whole input tensor. A single
    # unpadded utterance keeps normalization identical to inference.
    audio = torch.from_numpy(read_pcm(row["audio_path"])).to(device)
    if not 0.4 * RATE <= audio.numel() <= 15 * RATE:
        raise ValueError(f"{row['audio_path']}: expected 0.4–15 seconds per clip")
    if augment == "online":
        audio = augment_waveform(audio, rate=RATE)
    elif augment:
        gain = 10 ** (random.uniform(-3.0, 3.0) / 20)
        noise = audio.square().mean().sqrt() * random.uniform(0, 0.025)
        audio = (audio * gain + torch.randn_like(audio) * noise).clamp(-1, 1)

    ids = row["target_ids"]
    with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=amp):
        output = model(audio.unsqueeze(0))
    if len(output) == 3:
        log_probs, _, boundary_logits = output
        log_probs = log_probs.float().log_softmax(-1)
    else:
        log_probs, _ = output
        boundary_logits = None
    frames = log_probs.size(1)
    if frames < len(ids) + sum(a == b for a, b in zip(ids, ids[1:])):
        raise ValueError(f"{row['audio_path']}: not enough encoder frames for CTC target")
    loss = criterion(log_probs.float().transpose(0, 1),
                     torch.tensor(ids, device=device, dtype=torch.long), [frames], [len(ids)])
    losses = training_losses(loss, boundary_logits, [row], [frames], [audio.numel() / RATE], mora_weight=mora_weight)
    if not greedy:
        return losses
    path = log_probs[0].argmax(-1).unique_consecutive().tolist()
    return losses, [[label for label in path if label != 0]]


def forward_batch(torch, model, rows, device, amp, criterion, *, augment=False, greedy=False, mora_weight=0.0):
    if len(rows) == 1:
        return forward_sample(torch, model, rows[0], device, amp, criterion,
                              augment=augment, greedy=greedy, mora_weight=mora_weight)
    audios = [torch.from_numpy(read_pcm(row["audio_path"])) for row in rows]
    lengths = torch.tensor([audio.numel() for audio in audios], device=device)
    if any(not 0.4 * RATE <= audio.numel() <= 15 * RATE for audio in audios):
        raise ValueError("expected 0.4–15 seconds per clip")
    if augment == "online":
        audios = [augment_waveform(audio.to(device), rate=RATE) for audio in audios]
    signal = torch.nn.utils.rnn.pad_sequence(audios, batch_first=True).to(device)
    mask = torch.arange(signal.shape[1], device=device)[None, :] < lengths[:, None]
    n = lengths[:, None]
    if augment is True:
        gains = signal.new_tensor([10 ** (random.uniform(-3, 3) / 20) for _ in rows])[:, None]
        noise = signal.new_tensor([random.uniform(0, 0.025) for _ in rows])[:, None]
        noise = noise * (signal.square().sum(dim=1, keepdim=True) / n).sqrt()
        signal = (signal * gains + torch.randn_like(signal) * noise).clamp(-1, 1).masked_fill(~mask, 0)
    # Preserve MMS_FA's per-utterance normalization when padding a batch.
    centered = (signal - signal.sum(dim=1, keepdim=True) / n).masked_fill(~mask, 0)
    signal = centered * (centered.square().sum(dim=1, keepdim=True) / n + 1e-5).rsqrt()
    with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=amp):
        if hasattr(model, "boundary_head"):
            logits, frame_lengths, boundary_logits = model(signal, lengths, normalized=True)
        else:
            logits, frame_lengths = model.model(signal, lengths)
            boundary_logits = None
    log_probs = logits.float().log_softmax(-1)
    ids = [row["target_ids"] for row in rows]
    frames = frame_lengths.tolist()
    for row, count, target in zip(rows, frames, ids, strict=True):
        if count < len(target) + sum(a == b for a, b in zip(target, target[1:])):
            raise ValueError(f"{row['audio_path']}: not enough encoder frames for CTC target")
    loss = criterion(log_probs.transpose(0, 1),
                     torch.tensor([label for target in ids for label in target], device=device),
                     frames, list(map(len, ids)))
    losses = training_losses(loss, boundary_logits, rows, frames, [audio.numel() / RATE for audio in audios],
                             mora_weight=mora_weight)
    if greedy:
        paths = log_probs.argmax(dim=-1).tolist()
        return losses, [[label for i, label in enumerate(path[:count])
                       if label != 0 and (i == 0 or label != path[i - 1])]
                      for path, count in zip(paths, frames, strict=True)]
    return losses


def microbatches(rows, size, rng=None, max_seconds=28):
    if size == 1:
        return [[row] for row in rows]
    buckets = defaultdict(list)
    for row in rows:
        upper = next(bound for bound in (2, 4, 6, 9, 12, 15) if row["duration_s"] <= bound)
        buckets[upper].append(row)
    batches = []
    for upper, group in buckets.items():
        width = min(size, max(1, max_seconds // upper))
        batches.extend(group[i:i + width] for i in range(0, len(group), width))
    if rng:
        rng.shuffle(batches)
    return batches


def save_checkpoint(torch, model, path, vocab, args, epoch, metrics):
    tmp = path.with_suffix(".pt.tmp")
    hparams = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    payload = {"model_state_dict": model.state_dict(), "vocab": vocab,
               "meta": {"architecture": "torchaudio.pipelines.MMS_FA", "with_star": False,
                        "sample_rate": RATE, "blank": 0, "epoch": epoch,
                        "hyperparameters": hparams, "validation": metrics}}
    if hasattr(model, "boundary_head"):
        payload["model_version"] = MODEL_VERSION
        payload["meta"]["model_version"] = MODEL_VERSION
    torch.save(payload, tmp)
    tmp.replace(path)


def optimizer_step(torch, model, batch, device, amp, criterion, optimizer, scaler, params, args):
    # Long clips can overflow FP16 gradients at the starting loss scale.
    # Retry the same accumulation group so a skipped step never drops its data.
    sample_count = sum(map(len, batch))
    augment = "online" if args.augment else args.data_aug
    for use_amp in ([True, True, True, False] if amp else [False]):
        optimizer.zero_grad(set_to_none=True)
        finite_loss = True
        batch_loss, batch_ctc = 0.0, 0.0
        for rows in batch:
            losses = forward_batch(torch, model, rows, device, use_amp, criterion, augment=augment,
                                   mora_weight=args.mora_boundary_weight)
            loss = losses.total(args.boundary_weights)
            weighted = loss * (len(rows) / sample_count)
            scaled_loss = scaler.scale(weighted) if use_amp else weighted
            if not torch.isfinite(loss).item():
                finite_loss = False
                break
            batch_loss += loss.detach().item() * len(rows)
            batch_ctc += losses.ctc.detach().item() * len(rows)
            scaled_loss.backward()
        if finite_loss:
            if use_amp:
                scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            if torch.isfinite(norm).item():
                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                    if amp:
                        print("FP16 重试后仍溢出，本步已用 FP32 完成。")
                return batch_loss, batch_ctc
        if use_amp:
            scaler.update(new_scale=max(1.0, scaler.get_scale() / 2))
    raise ValueError(f"{batch[0][0]['audio_path']}: non-finite loss or gradient in FP32")


def evaluate_dev_boundary_mae(torch, torchaudio, model, rows, vocab, device):
    """Evaluate clean dev 3-language 4-edge equal-weight MAE using the in-memory model."""
    eval_start = time.perf_counter()
    truth_rows = [row for row in rows if row.get("truth")]
    if not truth_rows:
        raise ValueError("--select-metric dev_boundary_mae requires truth boundaries in --val")
    dual_head = hasattr(model, "boundary_head")
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    by_language = {}
    failures = 0
    model.eval()
    with torch.no_grad():
        for row in truth_rows:
            entry = None
            try:
                audio = torch.from_numpy(read_pcm(row["audio_path"])).unsqueeze(0)
                readings, groups, convert = ja_ctc.tokenize_line(row["text"], row["lang"], vocab)
                ids = [token for group in groups for mora in group for token in mora]
                if not ids:
                    raise ValueError("lyric has no MMS_FA targets")
                block = [(row, readings, groups, convert, ids)]
                with torch.autocast(device, dtype=torch.bfloat16, enabled=use_bf16):
                    output = model(audio.to(device))
                ctc = output[0].float().contiguous()
                raw = (ctc, output[2][0].float().sigmoid()) if dual_head else ctc
                emission, boundary = ja_ctc.alignment_emissions(raw)
                rms = ja_ctc.frame_rms(audio, emission.size(1)) if boundary is not None else None
                entry, = ja_ctc.decode_window(
                    block, emission, 0, audio.size(1) / RATE / emission.size(1),
                    torch, torchaudio, boundary=boundary, boundary_rms=rms,
                    echo_gate_db=ja_ctc.DEFAULT_ECHO_GATE_DB,
                )
            except (RuntimeError, ValueError, OSError):
                failures += 1
            lang = row["lang"]
            if lang not in by_language:
                by_language[lang] = (defaultdict(list), defaultdict(int))
            reference_errors(row, entry, by_language[lang][0], by_language[lang][1])

    cell_means = []
    per_lang = {}
    for lang in sorted(by_language):
        lang_errors, lang_expected = by_language[lang]
        edges = [statistics.mean(lang_errors[key]) for key in lang_expected if lang_errors[key]]
        if edges:
            per_lang[lang] = round(statistics.mean(edges), 2)
            cell_means.extend(edges)
    if not cell_means:
        raise ValueError("dev_boundary_mae produced no paired reference boundaries")
    return {
        "dev_boundary_mae_ms": round(statistics.mean(cell_means), 4),
        "dev_boundary_mae_by_lang": per_lang,
        "dev_boundary_failures": failures,
        "dev_boundary_eval_s": round(time.perf_counter() - eval_start, 2),
    }


def train(args, torch, bundle, torchaudio=None):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    amp = args.fp16 and device == "cuda"
    if args.fp16 and not amp:
        print("FP16 需要 CUDA，本次使用 CPU FP32。")
    vocab = bundle.get_dict(star=None)
    train_rows = samples_from_manifest(args.train, vocab)
    val_rows = samples_from_manifest(args.val, vocab)
    if not train_rows or not val_rows:
        raise ValueError("train and val manifests must both contain samples")
    overlap = {row["song_id"] for row in train_rows} & {row["song_id"] for row in val_rows}
    if overlap:
        raise ValueError(f"song_id leakage between train and val: {sorted(overlap)}")

    save_every_epoch = bool(getattr(args, "save_every_epoch", False))
    select_metric = getattr(args, "select_metric", "val_ctc_loss")
    if select_metric == "dev_boundary_mae" and torchaudio is None:
        _, torchaudio, _ = load_backend()
    if select_metric == "dev_boundary_mae" and not any(row.get("truth") for row in val_rows):
        raise ValueError("--select-metric dev_boundary_mae requires truth boundaries in --val")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = load_aligner_model(torch, bundle, args.init_ckpt,
                               enable_boundary_head=args.enable_boundary_head)
    boundary_enabled = hasattr(model, "boundary_head")
    params = configure_model(model, args.freeze_layers)
    model.to(device)
    print(f"设备 {device} | FP16 {amp} | boundary_head={boundary_enabled} | "
          f"可训练参数 {sum(p.numel() for p in params):,}")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=128.0)
    criterion = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    balance = args.balance_lang or args.balanced_lang_sampling
    first_rows = (balanced_epoch(train_rows, random.Random(args.seed + 1), equal=args.balanced_lang_sampling)
                  if balance else train_rows)
    total_steps = args.epochs * math.ceil(
        len(microbatches(first_rows, args.batch_size, max_seconds=args.batch_seconds)) / args.grad_accum)
    warmup = min(args.warmup_steps, total_steps // 5)
    step = 0
    best = float("inf")
    stale_epochs = 0
    val_batches = microbatches(val_rows, args.batch_size, max_seconds=args.batch_seconds)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, train_ctc = 0.0, 0.0
        if balance:
            epoch_rows = balanced_epoch(train_rows, random.Random(args.seed + epoch),
                                        equal=args.balanced_lang_sampling)
            print(f"epoch={epoch} train_language_counts={dict(Counter(r['lang'] for r in epoch_rows))}", flush=True)
        else:
            random.shuffle(train_rows)
            epoch_rows = train_rows
        model.train()
        # Frozen transformer blocks otherwise still use dropout / layer drop.
        # LayerDrop is checked by the parent transformer, so disable that check
        # while keeping dropout active inside unfrozen blocks.
        transformer = model.model.encoder.transformer
        transformer.layer_drop = 0.0
        for layer in transformer.layers[:args.freeze_layers]:
            layer.eval()
        batches = microbatches(epoch_rows, args.batch_size, random.Random(args.seed + epoch),
                              args.batch_seconds)
        for offset in range(0, len(batches), args.grad_accum):
            batch = batches[offset:offset + args.grad_accum]
            if step < warmup:
                factor = (step + 1) / warmup
            else:
                progress = min(1, (step - warmup) / max(1, total_steps - warmup - 1))
                factor = 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
            optimizer.param_groups[0]["lr"] = args.lr * factor
            loss, ctc = optimizer_step(torch, model, batch, device, amp, criterion, optimizer, scaler, params, args)
            train_loss += loss
            train_ctc += ctc
            step += 1
            if args.log_every and step % args.log_every == 0:
                print(f"progress epoch={epoch} step={step} elapsed_s={time.perf_counter()-epoch_start:.1f}",
                      flush=True)
        model.eval()
        val_loss, edits, denominator = 0.0, 0, 0
        val_boundary, val_boundary_frames = 0.0, 0
        with torch.no_grad():
            for rows in val_batches:
                losses, predictions = forward_batch(torch, model, rows, device, amp, criterion, greedy=True,
                                                    mora_weight=args.mora_boundary_weight)
                val_loss += losses.ctc.item() * len(rows)
                if losses.supervised_frames:
                    val_boundary += losses.boundary.sum().item() * losses.supervised_frames
                    val_boundary_frames += losses.supervised_frames
                for prediction, row in zip(predictions, rows, strict=True):
                    edits += edit_distance(prediction, row["target_ids"])
                    denominator += len(row["target_ids"])
        metrics = {"train_ctc_loss": train_ctc / len(train_rows),
                   "val_ctc_loss": val_loss / len(val_rows), "val_cer": edits / denominator}
        boundary_log = ""
        if boundary_enabled:
            boundary_loss = val_boundary / val_boundary_frames if val_boundary_frames else None
            metrics.update(train_loss=train_loss / len(train_rows), val_boundary_loss=boundary_loss,
                           val_boundary_frames=val_boundary_frames)
            boundary_log = (f"val_boundary_loss={boundary_loss:.5f} " if boundary_loss is not None
                            else "val_boundary_loss=n/a ")
        dev_mae_log = ""
        if select_metric == "dev_boundary_mae":
            dev_stats = evaluate_dev_boundary_mae(torch, torchaudio, model, val_rows, vocab, device)
            metrics.update(dev_stats)
            lang_parts = " ".join(f"{lang}={val:.2f}" for lang, val in dev_stats["dev_boundary_mae_by_lang"].items())
            dev_mae_log = (
                f"dev_boundary_mae_ms={dev_stats['dev_boundary_mae_ms']:.2f} "
                f"({lang_parts} fail={dev_stats['dev_boundary_failures']} eval_s={dev_stats['dev_boundary_eval_s']:.1f}) "
            )
        if not all(math.isfinite(value) for value in metrics.values() if isinstance(value, (int, float))):
            raise ValueError("Non-finite training or validation metric")
        print(f"epoch={epoch} steps={step} train_ctc_loss={metrics['train_ctc_loss']:.5f} "
              f"val_ctc_loss={metrics['val_ctc_loss']:.5f} val_cer={metrics['val_cer']:.4f} "
              f"{boundary_log}{dev_mae_log}elapsed_s={time.perf_counter() - epoch_start:.2f}", flush=True)
        save_checkpoint(torch, model, args.out_dir / "last.pt", vocab, args, epoch, metrics)
        if save_every_epoch:
            save_checkpoint(torch, model, args.out_dir / f"epoch_{epoch:02d}.pt", vocab, args, epoch, metrics)
        score = metrics["dev_boundary_mae_ms"] if select_metric == "dev_boundary_mae" else metrics["val_ctc_loss"]
        if score < best:
            best = score
            stale_epochs = 0
            save_checkpoint(torch, model, args.out_dir / "best.pt", vocab, args, epoch, metrics)
        else:
            stale_epochs += 1
            if args.early_stop_patience and stale_epochs >= args.early_stop_patience:
                print(f"early_stop epoch={epoch} metric={select_metric} stale_epochs={stale_epochs}", flush=True)
                break
    peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0.0
    reserved = torch.cuda.max_memory_reserved() / 2**20 if device == "cuda" else 0.0
    return step, peak, reserved


class TinyBundle:
    """Offline smoke fixture with the same torchaudio wrapper, modules and targets."""

    def __init__(self, bundle):
        self.base = bundle

    def get_dict(self, *, star):
        return self.base.get_dict(star=star)

    def get_model(self, *, with_star):
        from torchaudio.pipelines._wav2vec2 import utils

        params = {**self.base._params, "extractor_conv_layer_config": [
            (16, kernel, stride) for _, kernel, stride in self.base._params["extractor_conv_layer_config"]],
            "encoder_embed_dim": 16, "encoder_pos_conv_groups": 4,
            "encoder_num_layers": 2, "encoder_num_heads": 2, "encoder_ff_interm_features": 32}
        model = utils._get_model(self.base._model_type, params)
        return utils._extend_model(model, normalize_waveform=True,
                                   apply_log_softmax=True, append_star=with_star)


def base_model_cached(torch, bundle):
    return (Path(torch.hub.get_dir()) / "checkpoints" / Path(bundle._path).name).is_file()


def smoke_test(args, torch, torchaudio, bundle):
    t0 = time.perf_counter()
    tiny = args.smoke_tiny or not base_model_cached(torch, bundle)
    if tiny:
        print("离线小模型冒烟：使用同一 torchaudio 架构族、封装和词表的缩小模型。")
        bundle = TinyBundle(bundle)
        torch.set_num_threads(1)
        args.freeze_layers = 1
    else:
        print("使用已缓存的完整 MMS_FA 权重进行冒烟验证。")
        v2 = Path(__file__).resolve().parents[1] / "models/song-mms-v2.pt"
        if args.enable_boundary_head and args.init_ckpt is None and v2.is_file():
            args.init_ckpt = v2
    with tempfile.TemporaryDirectory(prefix="mms-ctc-") as temp:
        root = Path(temp)
        for i, (text, frequency) in enumerate((("hi", 220), ("go", 330))):
            pcm = np.sin(np.arange(8000) * (2 * np.pi * frequency / RATE)) * 6000
            write_pcm(root / f"{i}.wav", pcm)
            row = {"audio_path": f"{i}.wav", "text": text, "tokens": text, "lang": "en",
                   "duration_s": 0.5, "song_id": f"synthetic-{i}", "source": "smoke"}
            if args.enable_boundary_head:
                word = {"text": text, "start_s": 0.08, "end_s": 0.43}
                row["truth"] = {"line": word, "words": [word]}
            write_manifest(root / ("train.jsonl" if i == 0 else "val.jsonl"), [row])
        args.train, args.val = root / "train.jsonl", root / "val.jsonl"
        args.out_dir, args.epochs, args.grad_accum = root / "run", 2, 1
        steps, peak, reserved = train(args, torch, bundle)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        path = args.out_dir / "best.pt"
        parsed = pipeline_parser().parse_args(["--aligner-ckpt", str(path)])
        reloaded = load_aligner_model(torch, bundle, parsed.aligner_ckpt).eval()
        with torch.no_grad():
            result = reloaded(torch.from_numpy(read_pcm(root / "1.wav")).unsqueeze(0))
            output = result[0]
        if steps != 2 or output.shape[-1] != len(bundle.get_dict(star=None)) or not output.isfinite().all():
            raise RuntimeError("Smoke test did not complete two steps and a valid checkpoint reload")
        if args.enable_boundary_head:
            from training.eval_benchmark import build_report, evaluate_reference

            if len(result) != 3 or result[2].shape != (*output.shape[:2], 3) or not result[2].isfinite().all():
                raise RuntimeError("Smoke test did not reload aligned boundary logits")
            del reloaded
            by_language = {"v3": {}}
            metrics = evaluate_reference(read_manifest(args.val), torch, torchaudio, bundle, path, "cpu",
                                         by_language=by_language["v3"])
            if metrics[2] or sum(map(len, metrics[0].values())) != 4:
                raise RuntimeError(f"Smoke test benchmark did not match all four edges: {metrics[2]}")
            report = root / "eval_report.md"
            report.write_text(build_report({"v3": metrics}, {}, path, by_language), encoding="utf-8")
            print("smoke_eval=passed paired_edges=4 report_written=true")
        print(f"smoke_test=passed steps={steps} elapsed_s={time.perf_counter() - t0:.2f} "
              f"cuda_peak_allocated_mib={peak:.1f} cuda_peak_reserved_mib={reserved:.1f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--val", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "runs" / "mms_ctc")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--freeze-layers", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1, help="长度分桶后的最大微批次大小")
    parser.add_argument("--batch-seconds", type=int, default=28, help="单个微批次的填充音频总秒数上限")
    parser.add_argument("--log-every", type=int, default=0, help="每 N 个优化器更新打印训练进度")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    sampler = parser.add_mutually_exclusive_group()
    sampler.add_argument("--balance-lang", action="store_true", help="legacy square-root language sampling")
    sampler.add_argument("--balanced-lang-sampling", action="store_true",
                         help="near-equal language quotas with at most five copies per sample each epoch")
    parser.add_argument("--early-stop-patience", type=int, default=3, help="0 关闭早停")
    parser.add_argument("--save-every-epoch", action="store_true",
                        help="每轮额外独立保存 epoch_XX.pt（不覆盖前轮）")
    parser.add_argument("--select-metric", choices=["val_ctc_loss", "dev_boundary_mae"], default="val_ctc_loss",
                        help="选择 best.pt 与早停依据的验证指标")
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    degradation = parser.add_mutually_exclusive_group()
    degradation.add_argument("--data-aug", action="store_true", help="legacy gain and low-level white noise")
    degradation.add_argument("--augment", action="store_true", help="online time-preserving acoustic degradation")
    parser.add_argument("--mora-boundary-weight", type=float, default=0.0,
                        help="weight for auxiliary PJS mora onset/offset supervision; 0 disables it")
    parser.add_argument("--init-ckpt", type=Path, help="从 MMS_FA 微调权重初始化")
    parser.add_argument("--enable-boundary-head", action="store_true")
    parser.add_argument("--w-act", type=float, default=0.5, help="发声 BCE 权重")
    parser.add_argument("--w-on", type=float, default=1.0, help="词首 BCE 权重")
    parser.add_argument("--w-off", type=float, default=1.0, help="词尾 BCE 权重")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-tiny", action="store_true", help="强制使用离线小模型（仅冒烟测试）")
    args = parser.parse_args(argv)
    args.boundary_weights = (args.w_act, args.w_on, args.w_off)
    if (min(args.epochs, args.grad_accum, args.batch_size) < 1 or args.batch_seconds < 15
            or min(args.warmup_steps, args.early_stop_patience, args.log_every) < 0
            or not math.isfinite(args.weight_decay) or args.weight_decay < 0
            or not all(math.isfinite(x) and x > 0 for x in (args.lr, args.max_grad_norm))):
        parser.error("invalid optimizer settings")
    if not all(math.isfinite(w) and w >= 0 for w in args.boundary_weights):
        parser.error("boundary loss weights must be finite and nonnegative")
    if not 0 <= args.mora_boundary_weight <= 1:
        parser.error("--mora-boundary-weight must be in [0, 1]")
    if args.mora_boundary_weight and not args.enable_boundary_head:
        parser.error("--mora-boundary-weight requires --enable-boundary-head")
    if args.init_ckpt is not None and not args.init_ckpt.is_file():
        parser.error(f"initial checkpoint does not exist: {args.init_ckpt}")
    if args.smoke_tiny and not args.smoke_test:
        parser.error("--smoke-tiny requires --smoke-test")
    if not args.smoke_test and not (args.train and args.val):
        parser.error("provide --train and --val")
    torch, torchaudio, bundle = load_backend()
    if args.smoke_test:
        smoke_test(args, torch, torchaudio, bundle)
    else:
        _, peak, reserved = train(args, torch, bundle, torchaudio=torchaudio)
        print(f"cuda_peak_allocated_mib={peak:.1f} cuda_peak_reserved_mib={reserved:.1f}")


if __name__ == "__main__":
    main()
