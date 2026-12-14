#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""qwen_alt.py —— 基于 Qwen/Qwen3-ASR-1.7B 的本地歌声干声听写兜底模块。

设计目标：
1. 专门针对 Demucs 分离后的 vocals.wav：先按人声能量与静音间隙切成自然乐句（跳过纯间奏，单段 <= 25s），
   避免长静音幻觉与 12GB 显存膨胀。
2. 直接加载本地 models/Qwen3-ASR-1.7B（或 KTV_QWEN3_ASR_DIR 指定目录；支持原版 thinker.* 权重自动映射与 HF 格式，
   关闭远程 kernel 下载，零外部 API Token）。
3. 推理完毕在 finally 中立刻释放模型与显存缓存（del + gc.collect + torch.cuda.empty_cache），
   绝不与后续 song-mms-v5-ja / v4 争抢 RTX 3060 12GB 显存。
4. 本地未安装权重或依赖缺失时抛出 Qwen3AsrUnavailable，供上游优雅回退到原有 faster-whisper/stable-ts。
"""

from __future__ import annotations

import gc
import json
import os
import re
import time
from pathlib import Path
from typing import Callable

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_LOCAL_MODEL_DIR = HERE / "models" / "Qwen3-ASR-1.7B"
SAMPLE_RATE = 16000

_LANG_NAME_TO_CODE = {
    "chinese": "zh",
    "mandarin": "zh",
    "cantonese": "zh",
    "yue": "zh",
    "zh": "zh",
    "japanese": "ja",
    "ja": "ja",
    "jp": "ja",
    "english": "en",
    "en": "en",
    "korean": "ko",
    "ko": "ko",
    "french": "fr",
    "fr": "fr",
    "german": "de",
    "de": "de",
    "spanish": "es",
    "es": "es",
    "italian": "it",
    "it": "it",
    "russian": "ru",
    "ru": "ru",
}

_CODE_TO_QWEN_LANG = {
    "zh": "Chinese",
    "ja": "Japanese",
    "en": "English",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "it": "Italian",
    "ru": "Russian",
}

_PROMPT_AUTO = (
    "<|im_start|>system\n<|im_end|>\n"
    "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
    "<|im_start|>assistant\n"
)


class Qwen3AsrUnavailable(RuntimeError):
    """Raised when local Qwen3-ASR weights or required runtime packages are missing."""


def normalize_qwen_lang(raw: str | None) -> str:
    s = str(raw or "").strip().lower()
    if not s or s == "none":
        return ""
    if s in _LANG_NAME_TO_CODE:
        return _LANG_NAME_TO_CODE[s]
    head = re.split(r"[\s_\-]+", s)[0]
    return _LANG_NAME_TO_CODE.get(head, head[:2] if len(head) == 2 and head.isalpha() else "")


def _env_or_dotenv(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    env_file = HERE / ".env"
    if env_file.is_file():
        try:
            for line in env_file.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                if k.strip() == name:
                    return v.strip().strip('"').strip("'")
        except OSError:
            pass
    return ""


def resolve_qwen3_model_dir(model_dir: str | Path | None = None) -> Path | None:
    """Locate local Qwen3-ASR-1.7B directory (explicit arg -> KTV_QWEN3_ASR_DIR -> repo models/)."""
    candidates: list[Path] = []
    if model_dir:
        candidates.append(Path(model_dir))
    env_dir = _env_or_dotenv("KTV_QWEN3_ASR_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(DEFAULT_LOCAL_MODEL_DIR)

    for cand in candidates:
        try:
            if cand.is_dir() and (cand / "config.json").is_file() and any(cand.glob("*.safetensors")):
                return cand
        except OSError:
            continue
    return None


def is_qwen3_available(model_dir: str | Path | None = None) -> bool:
    if resolve_qwen3_model_dir(model_dir) is None:
        return False
    try:
        import safetensors  # noqa: F401
        import transformers  # noqa: F401
        return hasattr(transformers, "Qwen3ASRForConditionalGeneration")
    except Exception:
        return False


def _load_mono_16k(audio_path: str | Path) -> tuple[np.ndarray, int]:
    """Read WAV/audio into float32 mono 16kHz numpy array."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"音频文件不存在：{path}")

    wav: np.ndarray
    sr: int
    try:
        import soundfile as sf
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        wav = np.asarray(data, dtype=np.float32)
    except Exception:
        import wave
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"不支持的 WAV 位深：{sw}")
        wav = arr.reshape(-1, ch) if ch > 1 else arr

    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = np.ascontiguousarray(wav, dtype=np.float32)

    if sr != SAMPLE_RATE and wav.size > 0:
        import torch
        import torchaudio
        resampled = torchaudio.functional.resample(torch.from_numpy(wav), sr, SAMPLE_RATE)
        wav = resampled.numpy().astype(np.float32, copy=False)
        sr = SAMPLE_RATE
    return wav, sr


def segment_vocal_phrases(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    *,
    max_chunk_sec: float = 25.0,
    min_chunk_sec: float = 0.6,
    min_silence_sec: float = 0.55,
    rms_ratio: float = 0.08,
    rms_floor: float = 0.006,
    pad_sec: float = 0.20,
    hop_sec: float = 0.02,
) -> list[tuple[float, float]]:
    """Segment vocal stem into natural phrase windows (skipping instrumental silence, each <= max_chunk_sec)."""
    if wav is None or len(wav) == 0 or sr <= 0:
        return []
    duration = len(wav) / float(sr)
    if duration <= 0.1:
        return []

    hop = max(1, int(round(sr * hop_sec)))
    n_frames = len(wav) // hop
    if n_frames == 0:
        return [(0.0, duration)] if float(np.sqrt(np.mean(wav ** 2))) >= rms_floor else []

    frames = wav[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    peak_ref = float(np.percentile(rms, 95))
    threshold = max(float(rms_floor), peak_ref * float(rms_ratio))
    active = rms >= threshold

    # Extract raw voiced runs
    raw_runs: list[list[int]] = []
    idx = 0
    while idx < n_frames:
        if not active[idx]:
            idx += 1
            continue
        j = idx + 1
        while j < n_frames and active[j]:
            j += 1
        raw_runs.append([idx, j])
        idx = j

    if not raw_runs:
        return []

    # Merge runs separated by brief breath gaps (< min_silence_sec)
    gap_frames = max(1, int(round(min_silence_sec / hop_sec)))
    merged: list[list[int]] = [raw_runs[0]]
    for lo, hi in raw_runs[1:]:
        if lo - merged[-1][1] <= gap_frames:
            merged[-1][1] = hi
        else:
            merged.append([lo, hi])

    # Split any run longer than max_chunk_sec at its lowest-RMS valley
    max_frames = max(2, int(round(max_chunk_sec / hop_sec)))
    split_runs: list[tuple[int, int]] = []
    for lo, hi in merged:
        cur = lo
        while hi - cur > max_frames:
            search_lo = cur + max(1, int(max_frames * 0.45))
            search_hi = min(hi - 1, cur + max_frames)
            if search_hi <= search_lo:
                cut = cur + max_frames
            else:
                # Smooth RMS slightly (5-frame moving average) so split lands in a genuine breath valley
                win = rms[search_lo : search_hi + 1]
                if len(win) >= 5:
                    kernel = np.ones(5, dtype=np.float64) / 5.0
                    smooth = np.convolve(win, kernel, mode="same")
                    cut = search_lo + int(np.argmin(smooth))
                else:
                    cut = search_lo + int(np.argmin(win))
            split_runs.append((cur, cut))
            cur = cut
        split_runs.append((cur, hi))

    # Convert to padded seconds, keeping adjacent segments non-overlapping and <= max_chunk_sec
    segments: list[tuple[float, float]] = []
    for lo, hi in split_runs:
        s0 = max(0.0, lo * hop_sec - pad_sec)
        s1 = min(duration, hi * hop_sec + pad_sec)
        if s1 - s0 > max_chunk_sec:
            # Trim padding back to strictly enforce <= max_chunk_sec
            s0 = lo * hop_sec
            s1 = min(duration, s0 + max_chunk_sec)
        if s1 - s0 < min_chunk_sec:
            continue
        if segments and s0 < segments[-1][1]:
            mid = (segments[-1][1] + s0) / 2.0
            segments[-1] = (segments[-1][0], round(mid, 3))
            s0 = mid
        if s1 - s0 >= min_chunk_sec:
            segments.append((round(s0, 3), round(s1, 3)))

    # Fallback if all vocal runs were tiny (< min_chunk_sec)
    if not segments and split_runs:
        lo, hi = split_runs[0][0], split_runs[-1][1]
        s0 = max(0.0, lo * hop_sec)
        s1 = min(duration, max(s0 + 0.5, hi * hop_sec))
        if s1 - s0 <= max_chunk_sec:
            segments.append((round(s0, 3), round(s1, 3)))
    return segments


def _clean_chunk_text(text: str) -> str:
    s = str(text or "").strip()
    if "<asr_text>" in s:
        s = s.split("<asr_text>", 1)[1].strip()
    s = re.sub(r"[\u266a\u266b\u266c\u2669]+", " ", s)  # strip music notes ♪♫
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return ""
    # Drop pure punctuation or extreme single-character stutter hallucination (e.g. "啊啊啊啊啊啊啊")
    if not re.search(r"[A-Za-z0-9\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", s):
        return ""
    if re.fullmatch(r"(.)\1{5,}", re.sub(r"\s+", "", s)):
        return ""
    # Collapse pathological 4+ consecutive exact phrase loops inside one chunk
    s = re.sub(r"(.{2,24}?)(?:[\s,，。!！?？]*\1){3,}", r"\1", s)
    return s.strip()


def _split_long_clause(line: str, max_cjk: int = 24, max_words: int = 14) -> list[str]:
    """Split an overly long single clause on commas/pauses into natural KTV-sized lines."""
    cjk_n = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", line))
    words_n = len(re.findall(r"[A-Za-z0-9']+", line))
    if cjk_n <= max_cjk and words_n <= max_words:
        return [line]

    parts = [p.strip() for p in re.split(r"[，,、；;]+", line) if p.strip()]
    if len(parts) <= 1:
        return [line]

    merged: list[str] = []
    buf = ""
    for part in parts:
        cand = f"{buf} {part}".strip() if buf else part
        c_cjk = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", cand))
        c_words = len(re.findall(r"[A-Za-z0-9']+", cand))
        if buf and (c_cjk > max_cjk or c_words > max_words):
            merged.append(buf)
            buf = part
        else:
            buf = cand
    if buf:
        merged.append(buf)
    return merged


def split_chunk_to_lines(text: str, start_sec: float, end_sec: float, language: str = "") -> list[dict]:
    """Clean and split a chunk's transcription into KTV lyric lines with proportional coarse anchors."""
    cleaned = _clean_chunk_text(text)
    if not cleaned:
        return []

    raw_sentences = [
        seg.strip()
        for seg in re.split(r"(?:\r?\n|[。！？!?]+|(?<!\d)\.(?!\d)\s+)", cleaned)
        if seg and seg.strip()
    ]
    lines: list[str] = []
    for sent in raw_sentences:
        sent = sent.strip(" \t\r\n.,，。、")
        if not sent or not re.search(r"[A-Za-z0-9\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", sent):
            continue
        lines.extend(_split_long_clause(sent))

    if not lines:
        return []

    span = max(0.2, float(end_sec) - float(start_sec))
    weights = [max(1, len(re.sub(r"\s+", "", ln))) for ln in lines]
    total_w = float(sum(weights))
    cursor = float(start_sec)
    out: list[dict] = []
    for i, (ln, w) in enumerate(zip(lines, weights)):
        dur = span * (w / total_w)
        nxt = float(end_sec) if i == len(lines) - 1 else min(float(end_sec), cursor + dur)
        out.append({
            "text": ln,
            "start": round(cursor, 3),
            "end": round(max(cursor + 0.1, nxt), 3),
            "language": language,
        })
        cursor = nxt
    return out


def _remap_thinker_key(key: str) -> str:
    if key.startswith("thinker.audio_tower.proj1."):
        return "model.multi_modal_projector.linear_1." + key[len("thinker.audio_tower.proj1."):]
    if key.startswith("thinker.audio_tower.proj2."):
        return "model.multi_modal_projector.linear_2." + key[len("thinker.audio_tower.proj2."):]
    if key.startswith("thinker.audio_tower."):
        return "model.audio_tower." + key[len("thinker.audio_tower."):]
    if key.startswith("thinker.model."):
        return "model.language_model." + key[len("thinker.model."):]
    if key.startswith("thinker.lm_head."):
        return "lm_head." + key[len("thinker.lm_head."):]
    return key


def _load_qwen3_model_and_processor(model_dir: Path, device: str):
    """Load Qwen3-ASR-1.7B locally (supports both original thinker.* checkpoint and HF layout)."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Qwen3ASRConfig, Qwen3ASRForConditionalGeneration

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    target_device = device if use_cuda else "cpu"
    if use_cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)

    if "thinker_config" in raw_cfg:
        tc = raw_cfg["thinker_config"]
        ac = dict(tc["audio_config"])
        if ac.get("model_type") == "qwen3_asr_audio_encoder":
            ac["model_type"] = "qwen3_asr_encoder"
        tx = dict(tc["text_config"])
        hf_cfg = Qwen3ASRConfig(
            audio_config=ac,
            text_config=tx,
            audio_token_id=tc.get("audio_token_id", 151676),
            tie_word_embeddings=bool(tx.get("tie_word_embeddings", False)),
        )
        state = {}
        for sf_file in sorted(model_dir.glob("*.safetensors")):
            shard = load_file(str(sf_file), device="cpu")
            for k, v in shard.items():
                state[_remap_thinker_key(k)] = v
        with torch.device("meta"):
            model = Qwen3ASRForConditionalGeneration(hf_cfg)
        missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
        del state
        if missing:
            raise RuntimeError(f"Qwen3-ASR 权重缺少关键参数（{len(missing)} 项，例如 {missing[:3]}）")
        # Materialize the two tiny non-persistent buffer modules on CPU (<1ms)
        pe = getattr(model.model.audio_tower, "positional_embedding", None)
        if pe is not None and pe.positional_embedding.device.type == "meta":
            model.model.audio_tower.positional_embedding = type(pe)(
                pe.positional_embedding.shape[0], pe.positional_embedding.shape[1]
            )
        rot = getattr(model.model.language_model, "rotary_emb", None)
        if rot is not None and any(b.device.type == "meta" for b in rot.buffers()):
            model.model.language_model.rotary_emb = type(rot)(config=hf_cfg.text_config)
        model = model.to(device=target_device, dtype=dtype)
    else:
        model = Qwen3ASRForConditionalGeneration.from_pretrained(
            str(model_dir),
            dtype=dtype,
            device_map=target_device if use_cuda else None,
            local_files_only=True,
            use_kernels=False,
        )
        if not use_cuda:
            model = model.to(device="cpu", dtype=dtype)

    model.eval()
    return model, processor, target_device, dtype


def _build_prompt(language: str | None) -> str:
    code = normalize_qwen_lang(language)
    qwen_lang = _CODE_TO_QWEN_LANG.get(code)
    if qwen_lang:
        return f"{_PROMPT_AUTO}language {qwen_lang}<asr_text>"
    return _PROMPT_AUTO


def _cleanup_cuda(torch_mod) -> None:
    gc.collect()
    try:
        if torch_mod is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
            if hasattr(torch_mod.cuda, "ipc_collect"):
                torch_mod.cuda.ipc_collect()
    except Exception:
        pass


def transcribe_vocals_qwen3(
    audio_path: str | Path,
    *,
    language: str | None = None,
    model_dir: str | Path | None = None,
    device: str | None = None,
    max_chunk_sec: float = 25.0,
    max_new_tokens: int = 256,
    log_fn: Callable[[str], None] | None = None,
) -> dict:
    """Transcribe a Demucs vocal stem with local Qwen3-ASR-1.7B and release GPU VRAM in finally."""
    resolved_dir = resolve_qwen3_model_dir(model_dir)
    if resolved_dir is None:
        raise Qwen3AsrUnavailable("本地未找到 Qwen3-ASR-1.7B 权重目录")

    try:
        import torch
        import transformers  # noqa: F401
        if not hasattr(transformers, "Qwen3ASRForConditionalGeneration"):
            raise Qwen3AsrUnavailable("当前 transformers 版本不支持 Qwen3ASRForConditionalGeneration")
    except Qwen3AsrUnavailable:
        raise
    except Exception as exc:
        raise Qwen3AsrUnavailable(f"缺少 Qwen3-ASR 运行依赖：{exc}") from exc

    t0 = time.time()
    wav, sr = _load_mono_16k(audio_path)
    segments = segment_vocal_phrases(wav, sr, max_chunk_sec=max_chunk_sec)
    if not segments:
        return {
            "lines": [],
            "language": normalize_qwen_lang(language),
            "segments_count": 0,
            "peak_vram_mb": 0.0,
            "elapsed_sec": round(time.time() - t0, 2),
            "model_dir": str(resolved_dir),
        }

    req_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    use_cuda = req_device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    model = None
    processor = None
    peak_vram_mb = 0.0
    all_lines: list[dict] = []
    lang_votes: dict[str, int] = {}
    forced_code = normalize_qwen_lang(language)
    prompt = _build_prompt(forced_code)

    try:
        if log_fn:
            log_fn(f"[Qwen3-ASR] 加载本地权重 {resolved_dir}（{len(segments)} 段人声乐句）")
        model, processor, target_device, dtype = _load_qwen3_model_and_processor(resolved_dir, req_device)

        for start_sec, end_sec in segments:
            i0 = max(0, int(round(start_sec * sr)))
            i1 = min(len(wav), int(round(end_sec * sr)))
            chunk = wav[i0:i1]
            if len(chunk) < int(sr * 0.25):
                continue
            # Qwen3ASREncoder requires mel feature length to be a multiple of n_window*2 (100 frames = 1.0s at 16kHz).
            rem = len(chunk) % sr
            if rem != 0:
                chunk = np.pad(chunk, (0, sr - rem), mode="constant")

            inputs = processor(text=[prompt], audio=[chunk], return_tensors="pt")
            inputs = {
                k: (v.to(target_device, dtype=dtype) if torch.is_floating_point(v) else v.to(target_device))
                for k, v in inputs.items()
            }
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            gen = out[:, inputs["input_ids"].shape[1]:]
            raw_text = processor.decode(gen[0], skip_special_tokens=True)

            if forced_code:
                chunk_lang = forced_code
                trans_text = raw_text
            else:
                parsed = processor.parse_output(raw_text)
                chunk_lang = normalize_qwen_lang(parsed.get("language"))
                trans_text = parsed.get("transcription") or ""

            del inputs, out, gen

            chunk_lines = split_chunk_to_lines(trans_text, start_sec, end_sec, language=chunk_lang)
            if chunk_lines:
                all_lines.extend(chunk_lines)
                if chunk_lang:
                    weight = sum(len(re.sub(r"\s+", "", x["text"])) for x in chunk_lines)
                    lang_votes[chunk_lang] = lang_votes.get(chunk_lang, 0) + max(1, weight)

        if use_cuda:
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    finally:
        del model
        del processor
        _cleanup_cuda(torch)

    # Filter consecutive exact duplicate hallucination lines (> 3 repeats in a row across chunks)
    deduped: list[dict] = []
    repeat_streak = 0
    prev_norm = ""
    for item in all_lines:
        cur_norm = re.sub(r"[\s\W_]+", "", item["text"].casefold())
        if cur_norm and cur_norm == prev_norm:
            repeat_streak += 1
            if repeat_streak >= 3:
                continue
        else:
            repeat_streak = 0
            prev_norm = cur_norm
        deduped.append(item)

    detected_lang = forced_code or (max(lang_votes, key=lang_votes.get) if lang_votes else "")
    return {
        "lines": deduped,
        "language": detected_lang,
        "segments_count": len(segments),
        "peak_vram_mb": peak_vram_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "model_dir": str(resolved_dir),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="使用本地 Qwen3-ASR-1.7B 听写人声干声（vocals.wav）")
    p.add_argument("audio", help="WAV 音频路径（推荐 Demucs vocals.wav）")
    p.add_argument("--language", default="", help="可选语种提示（zh / ja / en）")
    p.add_argument("--model-dir", default="", help="可选 Qwen3-ASR-1.7B 权重目录")
    p.add_argument("--device", default="", help="cuda:0 或 cpu")
    p.add_argument("--max-chunk-sec", type=float, default=25.0)
    args = p.parse_args(argv)

    res = transcribe_vocals_qwen3(
        args.audio,
        language=args.language or None,
        model_dir=args.model_dir or None,
        device=args.device or None,
        max_chunk_sec=args.max_chunk_sec,
        log_fn=print,
    )
    print(json.dumps({
        "language": res["language"],
        "segments_count": res["segments_count"],
        "lines_count": len(res["lines"]),
        "peak_vram_mb": res["peak_vram_mb"],
        "elapsed_sec": res["elapsed_sec"],
    }, ensure_ascii=False))
    for i, ln in enumerate(res["lines"], 1):
        print(f"{i:02d}|[{ln['start']:6.2f}-{ln['end']:6.2f}] {ln['text']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
