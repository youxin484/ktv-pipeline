"""MMS_FA's CTC projection and a three-channel frame classifier."""

import math
from collections.abc import Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


MODEL_VERSION = "v3_dual_head"
BOUNDARY_CHANNELS = ("vocal_active", "word_onset", "word_offset")


class DualHeadMMSFA(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.model = base.model
        self.boundary_head = nn.Linear(self.model.aux.in_features, len(BOUNDARY_CHANNELS))

    def forward(self, waveforms, lengths=None, *, normalized=False):
        if not normalized:
            waveforms = F.layer_norm(waveforms, waveforms.shape)
        features, lengths = self.model.feature_extractor(waveforms, lengths)
        hidden = self.model.encoder(features, lengths)
        return self.model.aux(hidden), lengths, self.boundary_head(hidden)


def frame_boundary_targets(rows, frame_lengths, durations, padded_frames, *, sigma=1.0):
    """Build clip-relative labels on the same frame grid used by forced alignment."""
    targets = np.zeros((len(rows), padded_frames, len(BOUNDARY_CHANNELS)), dtype=np.float32)
    mask = np.zeros(targets.shape[:2], dtype=bool)
    for i, (row, count, duration) in enumerate(zip(rows, frame_lengths, durations, strict=True)):
        words = (row.get("truth") or {}).get("words") or []
        if not words or count == 0:
            continue
        spans = []
        for word in words:
            if not isinstance(word, Mapping):
                break
            start, end = word.get("start_s"), word.get("end_s")
            if not (isinstance(start, (int, float)) and isinstance(end, (int, float))
                    and math.isfinite(start) and math.isfinite(end)
                    and -0.001 <= start < end <= duration + 0.001 and start < duration and end > 0):
                break
            spans.append((max(0, start), min(duration, end)))
        if len(spans) != len(words):
            continue  # Partial annotation cannot label the remaining frames as silence.
        centers = (np.arange(count) + 0.5) * duration / count
        mask[i, :count] = True
        for start, end in spans:
            active = targets[i, :count, 0]
            active[(centers >= start) & (centers <= end)] = 1.0
            for channel, stamp in ((1, start), (2, end)):
                peak = min(count - 1, int(stamp * count / duration))
                radius = math.ceil(3 * sigma)
                lo, hi = max(0, peak - radius), min(count, peak + radius + 1)
                soft = np.exp(-0.5 * ((np.arange(lo, hi) - peak) / sigma) ** 2)
                target = targets[i, lo:hi, channel]
                np.maximum(target, soft, out=target)
    return torch.from_numpy(targets), torch.from_numpy(mask)


def frame_boundary_loss(logits, rows, frame_lengths, durations):
    targets, mask = frame_boundary_targets(rows, frame_lengths, durations, logits.size(1))
    count = int(mask.sum())
    if not count:
        return logits.new_zeros(len(BOUNDARY_CHANNELS), dtype=torch.float32), 0
    active_logits = logits.float()[mask.to(logits.device)]
    terms = F.binary_cross_entropy_with_logits(
        active_logits, targets[mask].to(logits.device), reduction="none",
        pos_weight=active_logits.new_tensor((2.0, 8.0, 8.0)),
    )
    return terms.mean(dim=0), count
