"""Wall-contact heads: 5 mm wall-band snap (``ContactWallSnap``) and the
differentiable 4-region along-wall polyline head (``ContactRegionHead``).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .geometry import N_CENTER, POINT_NAMES

ANTENNA_VERTICES = 26   # the wall's first vertices are the movable outboard limiter

# 4 physical regions of the 164-vertex NICE limiter:
# 0: outboard antenna (0..25, moves in R), 1: upper (26..75),
# 2: inboard bumper (75..113), 3: lower (113..163).
NICE_REGION_SLICES = ((0, 26), (26, 76), (75, 114), (113, 164))


def nearest_on_wall(p, wall_r, wall_z):
    """``(..., 2)`` nearest point of the closed polygons ``(wall_r, wall_z)``
    (each ``(..., V)``) to the points ``p`` (..., 2)."""
    ar, az = wall_r, wall_z
    br, bz = torch.roll(wall_r, -1, dims=-1), torch.roll(wall_z, -1, dims=-1)
    dr, dz = br - ar, bz - az
    pr, pz = p[..., :1], p[..., 1:2]
    u = (((pr - ar) * dr + (pz - az) * dz) / (dr * dr + dz * dz + 1e-12)).clamp(0.0, 1.0)
    qr, qz = ar + u * dr, az + u * dz
    k = ((qr - pr) ** 2 + (qz - pz) ** 2).argmin(-1, keepdim=True)
    return torch.cat([qr.gather(-1, k), qz.gather(-1, k)], -1)


def snap_to_wall(p, wall_r, wall_z, band):
    """``p`` pulled to within ``band`` (m) of the polygon."""
    q = nearest_on_wall(p, wall_r, wall_z)
    off = p - q
    dist = torch.sqrt((off * off).sum(-1, keepdim=True) + 1e-18)
    return q + off * torch.clamp(band / dist, max=1.0)


class ContactWallSnap(nn.Module):
    """Pulls the predicted contact point to within ``band_m`` of the shifted
    first wall using a straight-through estimator."""

    def __init__(self, n_rho, wall, band_m):
        super().__init__()
        wall = np.asarray(wall, np.float64)
        moves = np.zeros(len(wall))
        moves[:ANTENNA_VERTICES] = 1.0
        self.col = int(n_rho) + N_CENTER + 2 * POINT_NAMES.index("contact")
        f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)  # noqa: E731
        self.register_buffer("wall", f(wall))
        self.register_buffer("moves", f(moves))
        self.register_buffer("band", f(float(band_m)))
        self.register_buffer("target_mean", torch.zeros(2))
        self.register_buffer("target_std", torch.ones(2))
        self.register_buffer("shift_mean", torch.zeros(()))
        self.register_buffer("shift_std", torch.ones(()))

    @torch.no_grad()
    def set_normalization(self, feature_mean, feature_std, target_mean, target_std):
        c = slice(self.col, self.col + 2)
        dev = self.wall.device
        self.target_mean.copy_(torch.as_tensor(np.asarray(target_mean)[c], dtype=torch.float32, device=dev))
        self.target_std.copy_(torch.as_tensor(np.asarray(target_std)[c], dtype=torch.float32, device=dev))
        self.shift_mean.copy_(torch.as_tensor(float(np.asarray(feature_mean)[-1]), device=dev))
        self.shift_std.copy_(torch.as_tensor(float(np.asarray(feature_std)[-1]), device=dev))

    def physical(self, out, x):
        """``(contact (..., 2) m, shift (...) m)`` of normalized ``out`` / ``x``."""
        c = out[..., self.col:self.col + 2].float() * self.target_std + self.target_mean
        shift = x[..., -1].float() * self.shift_std + self.shift_mean
        return c, shift

    def forward(self, out, x):
        c, shift = self.physical(out, x)
        wall_r = self.wall[:, 0] + shift[..., None] * self.moves
        wall_z = self.wall[:, 1].expand_as(wall_r)
        with torch.no_grad():
            snapped = snap_to_wall(c, wall_r, wall_z, self.band)
            step = ((snapped - self.target_mean) / self.target_std).to(out.dtype) - out[..., self.col:self.col + 2]
        norm = out[..., self.col:self.col + 2] + step
        return torch.cat([out[..., :self.col], norm, out[..., self.col + 2:]], -1)


class ContactRegionHead(nn.Module):
    """Differentiable 4-region wall contact head: predicts 4 region logits + 4
    normalized along-wall arc-length positions ``s_r`` in ``[0, 1]``, maps each
    ``s_r`` to the shifted wall polyline, and writes the argmax-region point
    into the standard contact ``(R, Z)`` output slot.
    """

    def __init__(self, d_model, n_rho, wall, region_slices=NICE_REGION_SLICES):
        super().__init__()
        wall = np.asarray(wall, np.float64)
        self.n_regions = len(region_slices)
        self.col = int(n_rho) + N_CENTER + 2 * POINT_NAMES.index("contact")
        self.region_logits = nn.Linear(int(d_model), self.n_regions)
        self.region_arc = nn.Linear(int(d_model), self.n_regions)

        lengths = [hi - lo for lo, hi in region_slices]
        max_m = max(lengths)
        reg_pts = np.zeros((self.n_regions, max_m, 2), dtype=np.float32)
        reg_arc = np.ones((self.n_regions, max_m), dtype=np.float32)
        for r, (lo, hi) in enumerate(region_slices):
            pts = wall[lo:hi]
            m = len(pts)
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            cum = cum / max(float(cum[-1]), 1e-12)
            reg_pts[r, :m] = pts
            reg_pts[r, m:] = pts[-1]
            reg_arc[r, :m] = cum

        self.region_lengths = tuple(lengths)
        self.register_buffer("reg_pts", torch.from_numpy(reg_pts))
        self.register_buffer("reg_arc", torch.from_numpy(reg_arc))
        self.register_buffer("target_mean", torch.zeros(2))
        self.register_buffer("target_std", torch.ones(2))
        self.register_buffer("shift_mean", torch.zeros(()))
        self.register_buffer("shift_std", torch.ones(()))
        self.last_aux = None

    @torch.no_grad()
    def set_normalization(self, feature_mean, feature_std, target_mean, target_std):
        c = slice(self.col, self.col + 2)
        dev = self.reg_pts.device
        self.target_mean.copy_(torch.as_tensor(np.asarray(target_mean)[c], dtype=torch.float32, device=dev))
        self.target_std.copy_(torch.as_tensor(np.asarray(target_std)[c], dtype=torch.float32, device=dev))
        self.shift_mean.copy_(torch.as_tensor(float(np.asarray(feature_mean)[-1]), device=dev))
        self.shift_std.copy_(torch.as_tensor(float(np.asarray(feature_std)[-1]), device=dev))

    def points_from_arc(self, s, shift):
        """``(..., n_regions, 2)`` physical (R, Z) m from normalized arc lengths
        ``s`` (..., n_regions) in [0, 1] and antenna ``shift`` (...) m."""
        outs = []
        for r, m in enumerate(self.region_lengths):
            sr = s[..., r].contiguous()
            arc_r = self.reg_arc[r, :m]
            j = torch.searchsorted(arc_r, sr, right=True).clamp(1, m - 1) - 1
            c0, c1 = arc_r[j], arc_r[j + 1]
            u = ((sr - c0) / (c1 - c0).clamp_min(1e-12)).clamp(0.0, 1.0)
            v0, v1 = self.reg_pts[r, j], self.reg_pts[r, j + 1]
            q = v0 + u[..., None] * (v1 - v0)
            if r == 0:
                q = torch.stack([q[..., 0] + shift, q[..., 1]], dim=-1)
            outs.append(q)
        return torch.stack(outs, dim=-2)

    @torch.no_grad()
    def nearest_region(self, p, shift):
        """``(...,)`` int64 index of the wall region nearest to ``p`` (..., 2) m."""
        pr, pz = p[..., 0:1], p[..., 1:2]
        d2_list = []
        for r, m in enumerate(self.region_lengths):
            pts = self.reg_pts[r, :m]
            ar = pts[:-1, 0]
            br = pts[1:, 0]
            az = pts[:-1, 1]
            bz = pts[1:, 1]
            if r == 0:
                ar = ar + shift[..., None]
                br = br + shift[..., None]
            dr, dz = br - ar, bz - az
            u = (((pr - ar) * dr + (pz - az) * dz) / (dr * dr + dz * dz + 1e-12)).clamp(0.0, 1.0)
            qr, qz = ar + u * dr, az + u * dz
            d2 = ((qr - pr) ** 2 + (qz - pz) ** 2).min(dim=-1).values
            d2_list.append(d2)
        return torch.stack(d2_list, dim=-1).argmin(dim=-1)

    def forward(self, h_norm, out, x):
        shift = x[..., -1].float() * self.shift_std + self.shift_mean
        logits = self.region_logits(h_norm).float()
        s = torch.sigmoid(self.region_arc(h_norm).float())
        region_pts = self.points_from_arc(s, shift)           # (..., 4, 2) m
        self.last_aux = (logits, region_pts, shift, self.nearest_region)
        r_pred = logits.argmax(dim=-1)
        idx = r_pred[..., None, None].expand(*r_pred.shape, 1, 2)
        chosen = torch.take_along_dim(region_pts, idx, dim=-2)[..., 0, :]
        # Keep out[..., col:col+2] in the autograd graph with 0 weight for DDP
        norm = ((chosen - self.target_mean) / self.target_std).to(out.dtype) + 0.0 * out[..., self.col:self.col + 2]
        return torch.cat([out[..., :self.col], norm, out[..., self.col + 2:]], dim=-1)
