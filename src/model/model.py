"""Sequence backbones: Causal Transformer with time-aware RoPE (``ActSeqAttn``),
Snapshot ResMLP (``ActSeqResMLP``), and Causal LSTM (``ActSeqLSTM``).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import n_out_for

ROPE_BASE = 10000.0


def inv_freqs(dim, base=ROPE_BASE):
    """``theta_k = base ** (-2k/dim)`` for ``k = 0 .. dim/2-1`` (float64)."""
    if dim % 2:
        raise ValueError(f"dim must be even, got {dim}")
    return base ** (-(np.arange(0, dim, 2, dtype=np.float64) / dim))


def apply_rope(x, pos, freqs):
    """Rotate ``x`` (B,H,L,D) by ``pos`` * ``freqs``."""
    ang = pos[:, None, :, None] * freqs[None, None, None, :]      # (B,1,L,D/2)
    cos, sin = torch.cos(ang), torch.sin(ang)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


class CausalAttention(nn.Module):
    """Causal multi-head self-attention with time-aware RoPE on Q/K."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        if d % heads:
            raise ValueError(f"d_model {d} must be divisible by heads {heads}")
        self.h, self.dh, self.p = heads, d // heads, dropout
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x, rope_pos, rope_freqs, attn_mask=None):
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (z.view(B, L, self.h, self.dh).transpose(1, 2) for z in (q, k, v))
        if rope_pos is not None:
            q = apply_rope(q, rope_pos, rope_freqs)
            k = apply_rope(k, rope_pos, rope_freqs)
        dropout = self.p if self.training else 0.0
        if attn_mask is None:
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=dropout)
        else:
            if attn_mask.shape != (B, 1, L, L):
                raise ValueError(
                    f"attention mask must have shape {(B,1,L,L)}, "
                    f"got {tuple(attn_mask.shape)}")
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask,
                is_causal=False, dropout_p=dropout)
        return self.proj(out.transpose(1, 2).reshape(B, L, D))


class _SequenceHead(nn.Module):
    """Shared input projection, final norm/linear head, and optional contact layers."""

    def __init__(self, n_act, d):
        super().__init__()
        self.in_proj = nn.Linear(n_act, d)
        self.contact_snap = None
        self.contact_head = None

    def _init_head(self, d, n_out):
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, n_out)

    def _apply_head(self, h, x):
        h_norm = self.norm(h)
        out = self.out(h_norm)
        if self.contact_head is not None:
            out = self.contact_head(h_norm, out, x)
        elif self.contact_snap is not None:
            out = self.contact_snap(out, x)
        return out


class ActSeqAttn(_SequenceHead):
    """Pre-LayerNorm causal Transformer with time-aware RoPE."""

    def __init__(self, n_act, n_out=34, d=256, heads=8, depth=6, ffn=1024,
                 dropout=0.1, pe="rope_time"):
        if pe != "rope_time":
            raise ValueError(f"pe must be 'rope_time', got {pe!r}")
        super().__init__(n_act, d)
        self.pe = pe
        self.attn = nn.ModuleList([CausalAttention(d, heads, dropout) for _ in range(depth)])
        self.ln_a = nn.ModuleList([nn.LayerNorm(d) for _ in range(depth)])
        self.ln_f = nn.ModuleList([nn.LayerNorm(d) for _ in range(depth)])
        self.ff = nn.ModuleList([
            nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Dropout(dropout),
                          nn.Linear(ffn, d)) for _ in range(depth)])
        self._init_head(d, n_out)
        self.register_buffer(
            "rope_freqs", torch.from_numpy(inv_freqs(d // heads)).float(),
            persistent=False)

    def forward(self, x, p, attn_mask=None):
        h = self.in_proj(x)
        assert p.dim() == 2, \
            f"{self.pe} needs (B,L) offsets, got {tuple(p.shape)}"
        rope_pos = p
        for at, na, ff, nf in zip(self.attn, self.ln_a, self.ff, self.ln_f):
            h = h + at(na(h), rope_pos, self.rope_freqs, attn_mask)
            h = h + ff(nf(h))
        return self._apply_head(h, x)


class ActSeqResMLP(_SequenceHead):
    """Snapshot Pre-LN residual MLP (zero temporal history)."""

    def __init__(self, n_act, n_out=34, d=512, depth=9, ffn=512, dropout=0.1):
        super().__init__(n_act, d)
        self.lns = nn.ModuleList([nn.LayerNorm(d) for _ in range(depth)])
        self.ff = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d, ffn), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(ffn, d), nn.Dropout(dropout),
            )
            for _ in range(depth)
        ])
        self._init_head(d, n_out)

    def forward(self, x, p=None, attn_mask=None):
        h = self.in_proj(x)
        for ln, ff in zip(self.lns, self.ff):
            h = h + ff(ln(h))
        return self._apply_head(h, x)


class ActSeqLSTM(_SequenceHead):
    """Unidirectional (causal) Pre-LN residual LSTM."""

    def __init__(self, n_act, n_out=34, d=384, depth=4, dropout=0.1):
        super().__init__(n_act, d)
        self.lns = nn.ModuleList([nn.LayerNorm(d) for _ in range(depth)])
        self.lstms = nn.ModuleList(
            [nn.LSTM(d, d, batch_first=True) for _ in range(depth)]
        )
        self.drop = nn.Dropout(dropout)
        self._init_head(d, n_out)

    def _apply(self, fn):
        out = super()._apply(fn)
        for lstm in getattr(self, "lstms", ()):
            lstm.flatten_parameters()
        return out

    def forward(self, x, p=None, attn_mask=None):
        h = self.in_proj(x)
        for ln, lstm in zip(self.lns, self.lstms):
            y, _ = lstm(ln(h))
            h = h + self.drop(y)
        return self._apply_head(h, x)


def build_model(cfg):
    a = cfg.arch
    n_out = n_out_for(cfg.n_rho, cfg.points, cfg.anchor)
    if cfg.backbone == "transformer":
        model = ActSeqAttn(
            n_act=cfg.inputs, n_out=n_out, d=a.d_model,
            heads=a.heads, depth=a.depth, ffn=a.ffn,
            dropout=a.dropout, pe=a.pe)
    elif cfg.backbone == "mlp":
        model = ActSeqResMLP(
            n_act=cfg.inputs, n_out=n_out, d=a.d_model,
            depth=a.depth, ffn=a.ffn, dropout=a.dropout)
    elif cfg.backbone == "lstm":
        model = ActSeqLSTM(
            n_act=cfg.inputs, n_out=n_out, d=a.d_model,
            depth=a.depth, dropout=a.dropout)
    else:
        raise ValueError(f"unknown backbone {cfg.backbone!r}")
    if cfg.contact_head == "wall_regions":
        from src.data.config import load_data_config
        from src.data.quality import load_wall
        from .contact_snap import ContactRegionHead
        model.contact_head = ContactRegionHead(
            a.d_model, cfg.n_rho, load_wall(load_data_config().wall_file))
    elif cfg.contact_wall_band_mm > 0:
        from src.data.config import load_data_config
        from src.data.quality import load_wall
        from .contact_snap import ContactWallSnap
        model.contact_snap = ContactWallSnap(
            cfg.n_rho, load_wall(load_data_config().wall_file), cfg.contact_wall_band_mm / 1000.0)
    return model
