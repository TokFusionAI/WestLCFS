"""Causal context windows, scored blocks, and elapsed-time per-layer attention mask."""
from __future__ import annotations

import dataclasses

import numpy as np
import torch

CADENCE_REF_SECONDS = 0.002048
SCORE_BLOCK = 512


@dataclasses.dataclass(frozen=True)
class ContextLevel:
    label: str
    nominal_samples: int
    seconds: float


CONTEXT_LEVELS = tuple(
    ContextLevel(f"h{samples:04d}", samples,
                 round((samples - 1) * CADENCE_REF_SECONDS, 6))
    for samples in (1, 32, 128, 256, 512, 1024, 2048)
)
_CONTEXT_BY_LABEL = {x.label: x for x in CONTEXT_LEVELS}


def context_level(label: str) -> ContextLevel:
    try:
        return _CONTEXT_BY_LABEL[str(label)]
    except KeyError as exc:
        allowed = ", ".join(_CONTEXT_BY_LABEL)
        raise ValueError(
            f"context must be one of {allowed}, got {label!r}") from exc


@dataclasses.dataclass(frozen=True)
class ScoredWindow:
    window_start: int
    window_end: int
    block_start: int
    block_end: int


def scored_windows(time, level: ContextLevel, score_block: int = SCORE_BLOCK):
    t = np.asarray(time, dtype=np.float64)
    if t.ndim != 1 or t.size == 0:
        raise ValueError("native time must be a non-empty one-dimensional array")
    if not np.isfinite(t).all() or not (np.diff(t) > 0).all():
        raise ValueError("native time must be finite and strictly increasing")
    if score_block <= 0:
        raise ValueError("score_block must be positive")
    out = []
    for block_start in range(0, t.size, int(score_block)):
        block_end = min(block_start + int(score_block), t.size)
        cutoff = t[block_start] - level.seconds
        window_start = int(np.searchsorted(t, cutoff, side="left"))
        out.append(ScoredWindow(
            window_start, block_end, block_start, block_end))
    return out


def layer_attention_mask(time, history_valid, real,
                         context_seconds: float, depth: int):
    if depth <= 0:
        raise ValueError("depth must be positive")
    if context_seconds < 0:
        raise ValueError("context_seconds must be non-negative")
    if time.ndim != 2 or history_valid.shape != time.shape or real.shape != time.shape:
        raise ValueError("time, history_valid, and real must have shape (B,L)")
    dt = time[:, :, None] - time[:, None, :]
    edge = float(context_seconds) / int(depth)
    allowed = ((dt >= 0.0) & (dt <= edge) &
               real[:, :, None] & real[:, None, :] &
               history_valid[:, None, :])
    diagonal = torch.eye(
        time.shape[1], dtype=torch.bool, device=time.device)[None]
    allowed = allowed | diagonal
    return allowed[:, None, :, :]
