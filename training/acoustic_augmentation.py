"""On-the-fly degradations that retain the dry vocal's time origin."""

import random

import torch
from torch.nn import functional as F


def lowpass(signal, width):
    # Short odd-length symmetric filter, with no group delay.
    return F.avg_pool1d(signal[None, None], width, stride=1, padding=width // 2)[0, 0]


def reflected(signal, taps):
    """Causal sparse room convolution with the unshifted dry signal as tap 0."""
    result = signal.clone()
    for delay, gain in taps:
        if delay < signal.numel():
            result[delay:].add_(signal[:-delay], alpha=gain)
    return result


def interference(signal, rng, generator, rate):
    noise = torch.randn(signal.shape, dtype=signal.dtype, device=signal.device, generator=generator)
    kind = rng.choice(("narrow", "drums", "colored"))
    if kind == "narrow":
        return lowpass(noise, 5) - lowpass(noise, 19)
    if kind == "drums":
        period = round(rate * rng.uniform(0.14, 0.48))
        clock = (torch.arange(signal.numel(), device=signal.device) + rng.randrange(period)) % period
        envelope = 0.05 + (-clock.float() / (0.018 * rate)).exp()
        return (noise + 2 * lowpass(noise, 9)) * envelope
    # Octave-like smoothing gives low frequencies more energy than white noise.
    return 0.25 * noise + lowpass(noise, 5) + 2 * lowpass(noise, 17) + 3 * lowpass(noise, 49)


def augment_waveform(audio, *, rng=None, generator=None, rate=16000, stress=False):
    """Apply sample-aligned color, reflections and interference to mono waveform."""
    rng = random if rng is None else rng
    source = audio.float()
    signal = source * 10 ** (rng.uniform(-3, 3) / 20)
    if stress or rng.random() < 0.65:
        decay = rng.uniform(0.08, 0.20) if stress else rng.uniform(0.05, 0.15)
        taps = []
        for lower, upper in ((0.012, 0.035), (0.04, 0.08), (0.09, 0.16), (0.17, 0.24)):
            delay = rng.uniform(lower, upper)
            strength = rng.uniform(0.18, 0.42) if stress else rng.uniform(0.08, 0.30)
            taps.append((max(1, round(rate * delay)), strength * (2 ** (-delay / decay))))
        signal = reflected(signal, taps)
    if rng.random() < 0.30:
        # Jitter a quiet secondary path; the vocal and its labels keep the
        # original origin and the original sample count.
        delay = max(1, round(rate * rng.uniform(0.001, 0.006)))
        signal = reflected(signal, [(delay, rng.uniform(0.04, 0.15))])
    if rng.random() < 0.45:
        mode = rng.choice(("band", "telephone", "overload"))
        if mode == "overload":
            driven = rng.uniform(1.4, 3.2)
            effect = (signal * driven).tanh() / driven
        else:
            wide = rng.choice((3, 5, 7))
            narrow = rng.choice((17, 23, 31)) if mode == "telephone" else rng.choice((31, 43, 55))
            effect = lowpass(signal, wide) - lowpass(signal, narrow)
        signal = signal.lerp(effect, rng.uniform(0.25, 0.70))
    if stress or rng.random() < 0.65:
        noise = interference(signal, rng, generator, rate)
        snr_db = rng.uniform(3, 8) if stress else rng.uniform(7, 24)
        scale = signal.square().mean().sqrt() * (10 ** (-snr_db / 20))
        scale = scale * noise.square().mean().clamp_min(1e-8).rsqrt()
        signal = signal + noise * scale
    return signal.clamp(-1, 1)
