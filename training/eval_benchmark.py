"""Compare original and fine-tuned MMS_FA on reference clips and cached songs."""

import argparse
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ja_ctc
import ktv_pipeline as ktv
from training.acoustic_augmentation import augment_waveform
from training.common import RATE, language_for, no_voice_label, read_manifest, read_pcm
from training.export_dataset import cached_songs


def boundary_metrics(errors):
    if not errors:
        return ("—",) * 4
    return (f"{statistics.mean(errors):.2f}", f"{statistics.median(errors):.2f}",
            f"{sum(e < 50 for e in errors) / len(errors):.1%}",
            f"{sum(e < 100 for e in errors) / len(errors):.1%}")


def reference_errors(row, entry, errors, expected):
    truth = row["truth"]
    line = truth.get("line")
    if line:
        expected["句首"] += 1
        expected["句尾"] += 1
        if entry:
            errors["句首"].append(abs(entry["start"] - line["start_s"]) * 1000)
            delta = (entry["end"] - line["end_s"]) * 1000
            errors["句尾"].append(abs(delta))
            errors.setdefault("句尾偏差", []).append(delta)
    cursor = 0
    for word in truth.get("words", []):
        expected["词首"] += 1
        expected["词尾"] += 1
        if not entry:
            continue
        text = word["text"].strip()
        start = word.get("char_start", row["text"].find(text, cursor))
        end = word.get("char_end", start + len(text))
        if not 0 <= start < end <= len(row["text"]):
            continue
        cursor = end
        spans = [span for span in entry["chars"][start:end] if span is not None]
        if spans:
            errors["词首"].append(abs(spans[0][0] - word["start_s"]) * 1000)
            errors["词尾"].append(abs(spans[-1][1] - word["end_s"]) * 1000)


def evaluate_reference(rows, torch, torchaudio, bundle, checkpoint, device, *, by_language=None,
                       echo_gate_db=ja_ctc.DEFAULT_ECHO_GATE_DB, stress_seed=None):
    errors, expected = defaultdict(list), defaultdict(int)
    vocab = bundle.get_dict(star=None)
    predict = ja_ctc.emission_predictor(torch, bundle, device, print, checkpoint=checkpoint)
    failures = []
    try:
        for i, row in enumerate(rows):
            entry = None
            try:
                audio = torch.from_numpy(read_pcm(row["audio_path"]))
                if stress_seed is not None:
                    seed = stress_seed + i
                    audio = augment_waveform(audio, rng=random.Random(seed),
                                             generator=torch.Generator().manual_seed(seed), stress=True)
                audio = audio.unsqueeze(0)
                readings, groups, convert = ja_ctc.tokenize_line(row["text"], row["lang"], vocab)
                ids = [token for group in groups for mora in group for token in mora]
                if not ids:
                    raise ValueError("lyric has no MMS_FA targets")
                block = [(row, readings, groups, convert, ids)]
                emission, boundary = ja_ctc.alignment_emissions(predict(audio))
                rms = ja_ctc.frame_rms(audio, emission.size(1)) if boundary is not None else None
                entry, = ja_ctc.decode_window(block, emission, 0, audio.size(1) / RATE / emission.size(1),
                                               torch, torchaudio, boundary=boundary, boundary_rms=rms,
                                               echo_gate_db=echo_gate_db)
            except (RuntimeError, ValueError, OSError) as exc:
                failures.append(f"{row['audio_path'].name}: {exc}")
            reference_errors(row, entry, errors, expected)
            if by_language is not None:
                if row["lang"] not in by_language:
                    by_language[row["lang"]] = (defaultdict(list), defaultdict(int), [])
                lang_errors, lang_expected, lang_failures = by_language[row["lang"]]
                reference_errors(row, entry, lang_errors, lang_expected)
                if entry is None:
                    lang_failures.append(failures[-1])
    finally:
        predict.close()
    return errors, expected, failures


def song_cases(path, device, asr_model):
    """Share independent Whisper anchors between the two acoustic models."""
    cases = []
    model = None
    try:
        for song, audio, entries, meta in cached_songs(path):
            work = audio
            while work.name != "work" and work != path and work != work.parent:
                work = work.parent
            lyrics = work / "lyrics_fixed.txt"
            if lyrics.is_file():
                texts = [line.split("|", 2)[1] for line in lyrics.read_text(encoding="utf-8-sig").splitlines()
                         if "|" in line]
            else:
                texts = [entry["text"] for entry in entries]
            fixed = ktv.drop_backing_lines([{"text": t.strip(), "trans": ""} for t in texts
                                            if not no_voice_label(t)])
            if not fixed:
                continue
            lang = language_for(" ".join(row["text"] for row in fixed), meta.get("language"))
            try:
                if model is None:
                    model = ktv.load_asr(asr_model, device)
                anchors = ktv.asr_anchor_words(ktv.transcribe_audio(model, audio, lang))
            except Exception as exc:
                print(f"{song}: 未取得独立 ASR 锚点，使用无锚点 CTC：{exc}")
                anchors = []
            gaps = ktv.detect_interlude_silences(audio)
            seams = ktv.detect_interlude_silences(audio, min_len=0.10 if lang == "en" else 0.18)
            cases.append((song, audio, fixed, lang, anchors, gaps, seams))
    finally:
        model = None
        ktv.release_cuda_memory()
    return cases


def evaluate_cached(cases, checkpoint, device, asr_model, *, echo_gate_db=None):
    results = []
    for song, audio, fixed, lang, anchors, gaps, seams in cases:
        row = {"song": song, "lines": len(fixed), "ctc_lines": 0, "fallback": False,
               "fallback_lines": 0, "confidence": [], "short_count": 0, "char_count": 0, "error": ""}
        try:
            entries = ja_ctc.align_lyrics(
                fixed, audio, gaps, read_wav=ktv.read_wav_mono, device=device, log=print,
                language=lang, asr_words=anchors, seam_silences=seams, checkpoint=checkpoint,
                collect_metrics=True, **({"echo_gate_db": echo_gate_db} if echo_gate_db is not None else {}),
            )
            if not entries or len(entries) != len(fixed):
                raise ValueError("CTC returned fewer entries than expected")
            for entry in entries:
                if entry.get("_timing_fallback"):
                    row["fallback_lines"] += 1
                    continue
                row["ctc_lines"] += 1
                row["confidence"].append(entry["_ctc_confidence"])
                spans = [span for span in entry["_ctc_metric_chars"] if span is not None]
                row["char_count"] += len(spans)
                row["short_count"] += sum(0 <= end - start <= 0.0300001 for start, end in spans)
        except ja_ctc.AlignerCheckpointError:
            raise
        except (RuntimeError, ValueError, OSError) as exc:
            row["fallback"] = True
            row["error"] = str(exc)
            model = None
            try:
                model = ktv.load_asr(asr_model, device)
                fallback = ktv.entries_from_align(model, audio, fixed, lang) or []
                row["fallback_lines"] = len(fallback)
            except Exception as fallback_error:
                row["error"] += f" | stable-ts: {fallback_error}"
            finally:
                model = None
                ktv.release_cuda_memory()
        results.append(row)
    return results


def ratio(numerator, denominator):
    return f"{numerator / denominator:.1%}" if denominator else "—"


def mean_confidence(values):
    return f"{statistics.mean(values):.4f}" if values else "—"


def cell(text):
    return str(text).replace("|", r"\|").replace("\r", " ").replace("\n", " ")


def build_report(reference, cached, checkpoint, by_language=None, *, reference_checkpoint=None,
                 stressed=None, stressed_by_language=None, stress_seed=None):
    lines = ["# MMS_FA 对齐对比", "", f"微调权重：{cell(checkpoint.resolve())}", ""]
    if reference_checkpoint is not None:
        lines += [f"对照权重：{cell(reference_checkpoint.resolve())}", ""]
    for title, results, language_results, is_stress in (
        ("真值边界", reference, by_language, False),
        ("鲁棒性压力评测（混响与低信噪比）", stressed, stressed_by_language, True),
    ):
        if not results:
            continue
        lines += [f"## {title}", ""]
        if is_stress:
            lines += [f"共享同一验证清单、时间真值和随机种子（{stress_seed}）。"
                      "两版权重使用相同的混响和 3–8 dB 干扰，直达声的时间原点不变。", ""]
        lines += ["误差为绝对误差。失败或无法映射的边界计入总数，误差与命中率按已配对边界计算。",
                  "真值时间相对于清单所指 WAV 的开头。", "",
                  "| 语种 | 模型 | 边界 | 已配对/总数 | MAE (ms) | 中位数 (ms) | <50ms | <100ms |",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
        signed = []
        for lang, title in (("zh", "中文"), ("ja", "日语"), ("en", "英语"), (None, "总体")):
            for label, overall in results.items():
                group = overall if lang is None else (language_results or {}).get(label, {}).get(lang)
                if group is None:
                    continue
                errors, expected, _ = group
                if deltas := errors.get("句尾偏差"):
                    ordered = sorted(deltas)
                    n = len(ordered)
                    signed.append(f"| {title} | {label} | {n} | {statistics.mean(deltas):+.2f} | "
                                  f"{statistics.median(deltas):+.2f} | {ordered[(n - 1) // 10]:+.2f} | "
                                  f"{ordered[n - 1 - n // 10]:+.2f} | "
                                  f"{sum(d < 0 for d in deltas)} | {sum(d > 0 for d in deltas)} |")
                for key, n in expected.items():
                    values = errors[key]
                    lines.append(f"| {title} | {label} | {key} | {len(values)}/{n} | " +
                                 " | ".join(boundary_metrics(values)) + " |")
        if signed:
            lines += ["", "句尾有符号偏差（预测减真值，单位 ms）。负值为提前截尾，正值为拖尾，零值均不计入方向次数。", "",
                      "| 语种 | 模型 | 已配对 | 均值 | 中位数 | P10 | P90 | 提前 | 拖尾 |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|", *signed]
        for label, (_, _, failures) in results.items():
            if failures:
                lines += ["", f"{label} 对齐失败 {len(failures)} 条", ""]
                lines += [f"- {cell(error)}" for error in failures]
        lines.append("")
    if cached:
        lines += ["## 缓存歌曲", "",
                  "两种权重使用相同的本地人声、歌词及独立 Whisper 锚点。成功率按 CTC 完整对齐的歌词行数计算。",
                  "置信度是 CTC 对齐标签上的原始声学概率，按句平均。毛刺率基于平滑前的字时长。"
                  "回退率为尝试 stable-ts 的歌曲占比。缓存歌曲结果没有人工时间真值。", "",
                  "| 模型 | 歌曲 | CTC 成功率 | 平均置信度 | ≤30ms 毛刺 | stable-ts 回退率 | 回退产出的行数 |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for label, rows in cached.items():
            groups = [("全部", rows)] + [(row["song"], [row]) for row in rows]
            for name, subset in groups:
                def count(key):
                    return sum(row[key] for row in subset)
                confidence = [v for row in subset for v in row["confidence"]]
                lines.append(f"| {label} | {cell(name)} | {ratio(count('ctc_lines'), count('lines'))} | "
                             f"{mean_confidence(confidence)} | {ratio(count('short_count'), count('char_count'))} | "
                             f"{ratio(count('fallback'), len(subset))} | {count('fallback_lines')} |")
        for label, rows in cached.items():
            lines.extend(f"\n- {label} / {cell(row['song'])}：{cell(row['error'])}"
                         for row in rows if row["error"])
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--reference-ckpt", type=Path, help="对照权重，例如 v2，默认原版 MMS_FA")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--train-manifest", type=Path, help="验证歌曲互斥，并标明缓存歌曲是否用于训练")
    parser.add_argument("--robustness-stress", action="store_true",
                        help="add a separately scored, deterministic noisy/reverberant copy of the benchmark")
    parser.add_argument("--stress-seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, help="缓存歌曲根目录（通常为 output）")
    parser.add_argument("--report", type=Path, default=Path(__file__).resolve().with_name("eval_report.md"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--echo-gate-db", type=ktv.echo_gate_db_arg, help="v3 RMS 相对门限，默认 -12 dB")
    parser.add_argument("--asr-model", default="medium")
    args = parser.parse_args(argv)
    if not (args.manifest or args.output_dir):
        parser.error("provide --manifest and/or --output-dir")
    if args.robustness_stress and not args.manifest:
        parser.error("--robustness-stress requires --manifest")
    if args.stress_seed < 0:
        parser.error("--stress-seed must be non-negative")
    if not args.ckpt.is_file():
        parser.error(f"checkpoint does not exist: {args.ckpt}")
    if args.reference_ckpt is not None and not args.reference_ckpt.is_file():
        parser.error(f"reference checkpoint does not exist: {args.reference_ckpt}")
    torch, torchaudio, bundle = ja_ctc.load_backend()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    rows = [row for row in read_manifest(args.manifest) if row.get("truth")] if args.manifest else []
    if args.manifest and not rows:
        parser.error("manifest has no truth boundaries")
    training_songs = None
    if args.train_manifest:
        training_songs = {row["song_id"] for row in read_manifest(args.train_manifest)}
        shared = training_songs.intersection(row["song_id"] for row in rows)
        if shared:
            parser.error(f"song_id leakage between train and benchmark: {sorted(shared)}")
    cases = song_cases(args.output_dir, device, args.asr_model) if args.output_dir else []
    if args.output_dir and not cases:
        parser.error("no usable songs with cached vocals and entries_debug.json")
    reference, cached, by_language = {}, {}, {}
    stressed, stressed_by_language = {}, {}
    reference_label = f"对照（{args.reference_ckpt.stem}）" if args.reference_ckpt else "原版"
    for label, checkpoint in ((reference_label, args.reference_ckpt), ("微调", args.ckpt)):
        gate = {"echo_gate_db": args.echo_gate_db} if args.echo_gate_db is not None else {}
        if rows:
            by_language[label] = {}
            reference[label] = evaluate_reference(rows, torch, torchaudio, bundle, checkpoint, device,
                                                  by_language=by_language[label], **gate)
        if args.robustness_stress:
            stressed_by_language[label] = {}
            stressed[label] = evaluate_reference(
                rows, torch, torchaudio, bundle, checkpoint, device,
                by_language=stressed_by_language[label], stress_seed=args.stress_seed, **gate,
            )
        if cases:
            cached[label] = evaluate_cached(cases, checkpoint, device, args.asr_model, **gate)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    notes = []
    if any(row.get("source") == "gtsinger" for row in rows):
        notes.append("GTSinger 的参考边界来自人工标注的词段。句段边界取最外侧歌词词段的起止时间。")
    if any(row.get("source") == "nus48e" for row in rows):
        notes.append("NUS-48E 的句段和词参考边界来自人工音素时间与词典配对，仅涵盖成功配对的歌词。")
    if training_songs is not None:
        if rows:
            notes.append(f"独立真值集含 {len(rows)} 条片段，歌号与训练清单无重叠。")
        seen = [song for song, *_ in cases if song in training_songs]
        if seen:
            notes.append("缓存歌曲中用于训练适配的歌曲：" + "、".join(map(cell, seen)) + "。这些结果用于观察域内表现。")
    if all(set(groups) == {"zh", "ja", "en"} for groups in by_language.values()) and len(by_language) == 2:
        scores = {}
        for label, groups in by_language.items():
            means = [statistics.mean(errors[key])
                     for errors, expected, _ in groups.values()
                     for key in expected if errors[key]]
            if len(means) == 12:
                scores[label] = statistics.mean(means)
        if len(scores) == 2:
            notes.append(f"三语、四类边界等权 MAE：{reference_label} {scores[reference_label]:.2f} ms，"
                         f"微调 {scores['微调']:.2f} ms。")
    report = build_report(reference, cached, args.ckpt, by_language, reference_checkpoint=args.reference_ckpt, stressed=stressed,
                          stressed_by_language=stressed_by_language, stress_seed=args.stress_seed)
    if notes:
        report = report.replace("## ", "\n".join(notes) + "\n\n## ", 1)
    args.report.write_text(report, encoding="utf-8")
    print(args.report.resolve())


if __name__ == "__main__":
    main()
