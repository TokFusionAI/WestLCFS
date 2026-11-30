"""Polygon-space loss functions for the 32-ray GMAG model (``GmagLoss``) and
360-ray Stage-2 Huber + Chamfer benchmarks (``UniformHuberLoss``).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from .geometry import GMAG_STEP, N_CENTER, N_GMAG, POINT_NAMES

HUBER_MM = 5.0
GMAG_LOSS_FORMS = ("huber", "mse")
_EPS = 1e-12


def huber(d, delta=HUBER_MM):
    """Huber of a non-negative distance ``d``: quadratic below ``delta``."""
    return torch.where(d < delta, 0.5 * d * d / delta, d - 0.5 * delta)


def _distance(a, b):
    return torch.sqrt(((a - b) ** 2).sum(-1) + _EPS)


def segment_distance(p, poly):
    """``(..., N)`` distance of points ``p`` (..., N, 2) to the closed polygon
    ``poly`` (..., M, 2)."""
    a = poly[..., None, :, :]
    ab = torch.roll(poly, -1, dims=-2)[..., None, :, :] - a
    ap = p[..., :, None, :] - a
    u = ((ap * ab).sum(-1) / ((ab * ab).sum(-1) + _EPS)).clamp(0.0, 1.0)
    d = torch.sqrt(((ap - u[..., None] * ab) ** 2).sum(-1) + _EPS)
    return d.min(-1).values


def segment_distance_fast(p, poly, row_chunk=64):
    """Exact ``segment_distance(p, poly)`` with O(N) backward memory via chunked
    no-grad argmin over segments followed by differentiable segment gather."""
    lead = p.shape[:-2]
    n_pts, n_seg = p.shape[-2], poly.shape[-2]
    r_total = math.prod(lead) if lead else 1
    if r_total == 0:
        return p.new_empty(*lead, n_pts)
    p_flat = p.reshape(r_total, n_pts, 2)
    poly_flat = poly.reshape(r_total, n_seg, 2)
    ab_flat = torch.roll(poly_flat, -1, dims=-2) - poly_flat
    ab2_flat = (ab_flat * ab_flat).sum(-1) + _EPS
    chunk = max(int(row_chunk), 1)
    idx_chunks = []
    with torch.no_grad():
        for i0 in range(0, r_total, chunk):
            p_c = p_flat[i0:i0 + chunk]
            a_c = poly_flat[i0:i0 + chunk]
            ab_c = ab_flat[i0:i0 + chunk]
            ab2_c = ab2_flat[i0:i0 + chunk]
            apx = p_c[:, :, None, 0] - a_c[:, None, :, 0]
            apz = p_c[:, :, None, 1] - a_c[:, None, :, 1]
            abx = ab_c[:, None, :, 0]
            abz = ab_c[:, None, :, 1]
            u = ((apx * abx + apz * abz) / ab2_c[:, None, :]).clamp_(0.0, 1.0)
            d2 = (apx - u * abx) ** 2 + (apz - u * abz) ** 2
            idx_chunks.append(d2.argmin(dim=-1))
    idx = torch.cat(idx_chunks, dim=0)
    idx2 = idx.unsqueeze(-1).expand(-1, -1, 2)
    a_star = torch.gather(poly_flat, 1, idx2)
    ab_star = torch.gather(ab_flat, 1, idx2)
    ap_star = p_flat - a_star
    ab2_star = (ab_star * ab_star).sum(-1) + _EPS
    u_star = ((ap_star * ab_star).sum(-1) / ab2_star).clamp(0.0, 1.0)
    d = torch.sqrt(((ap_star - u_star.unsqueeze(-1) * ab_star) ** 2).sum(-1) + _EPS)
    return d.reshape(*lead, n_pts)


class GmagLoss:
    def __init__(self, n_rho, target_mean, target_std, device, lcfs_weight=1.0,
                 chamfer_weight=0.2, anchor_weight=1.0, point_weight=1.0,
                 huber_delta=HUBER_MM, loss_form="huber"):
        if loss_form not in GMAG_LOSS_FORMS:
            raise ValueError(f"loss_form must be one of {GMAG_LOSS_FORMS}, got {loss_form!r}")
        as_t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.n_rho = int(n_rho)
        self.k = len(POINT_NAMES)
        self.mean, self.std = as_t(target_mean), as_t(target_std)
        self.steps = torch.arange(1, N_GMAG, dtype=torch.float32, device=device) * GMAG_STEP
        self.lcfs_weight, self.chamfer_weight = float(lcfs_weight), float(chamfer_weight)
        self.anchor_weight, self.point_weight = float(anchor_weight), float(point_weight)
        self.delta = float(huber_delta)
        self.loss_form = str(loss_form)
        self.inv_scale2 = 1.0 / (float(self.std[:self.n_rho].mean()) ** 2)

    def _parts(self, y):
        phys = y.float() * self.std + self.mean
        n = self.n_rho + N_CENTER
        cand = phys[..., n:n + 2 * self.k].reshape(*phys.shape[:-1], self.k, 2)
        logits = y[..., n + 2 * self.k:n + 3 * self.k].float()
        return phys[..., :self.n_rho], phys[..., self.n_rho:n], cand, logits

    def polygon(self, radii, pole, p0):
        """``(..., 32, 2)`` m from the radii, pole and point 0."""
        th = torch.atan2(p0[..., 1] - pole[..., 1], p0[..., 0] - pole[..., 0])[..., None] + self.steps
        rest = pole[..., None, :] + radii[..., None] * torch.stack([torch.cos(th), torch.sin(th)], -1)
        return torch.cat([p0[..., None, :], rest], dim=-2)

    def row_terms(self, pred, target, point_mask, contact_aux=None, training=False):
        """``(..., )`` per-row loss of normalized ``pred``/``target``."""
        pr, pp, pc, logits = self._parts(pred)
        tr, tp, tc, onehot = self._parts(target)
        anchor = onehot.argmax(-1)
        reg_term = 0.0
        if contact_aux is not None:
            logits_reg, region_pts, shift, nearest_region = contact_aux
            true_reg = nearest_region(tc[..., 2, :], shift)
            lim_w = point_mask[..., 2].to(pc.dtype)
            reg_ce = F.cross_entropy(
                logits_reg.reshape(-1, logits_reg.shape[-1]),
                true_reg.reshape(-1), reduction="none").reshape(true_reg.shape)
            # Zero-weighted touch keeps every region head parameter in the DDP autograd graph
            reg_term = self.anchor_weight * (reg_ce * lim_w) + 0.0 * (logits_reg.sum() + region_pts.sum())
            if training:
                idx = true_reg[..., None, None].expand(*true_reg.shape, 1, 2)
                tf_ct = torch.take_along_dim(region_pts, idx, dim=-2)[..., 0, :]
                pc = torch.cat([pc[..., :2, :], tf_ct[..., None, :]], dim=-2)
        pick = lambda c: torch.take_along_dim(c, anchor[..., None, None].expand(*anchor.shape, 1, 2),
                                              dim=-2)[..., 0, :]
        P = self.polygon(pr, pp, pick(pc))
        T = self.polygon(tr, tp, pick(tc))
        ce = F.cross_entropy(logits.reshape(-1, self.k), anchor.reshape(-1),
                             reduction="none").reshape(anchor.shape)
        if self.loss_form == "mse":
            pts = (((P - T) ** 2).sum(-1) * self.inv_scale2).mean(-1)
            chamfer = (0.5 * ((segment_distance(P, T) ** 2).mean(-1)
                              + (segment_distance(T, P) ** 2).mean(-1)) * self.inv_scale2
                       if self.chamfer_weight > 0 else 0.0)
            pt = (((pc - tc) ** 2).sum(-1) * self.inv_scale2 * point_mask.to(pc.dtype)).sum(-1)
        else:
            pts = huber(_distance(P, T) * 1e3, self.delta).mean(-1)
            chamfer = (0.5 * 1e3 * (segment_distance(P, T).mean(-1) + segment_distance(T, P).mean(-1))
                       if self.chamfer_weight > 0 else 0.0)
            pt = (huber(_distance(pc, tc) * 1e3, self.delta) * point_mask.to(pc.dtype)).sum(-1)
        return (self.lcfs_weight * (pts + self.chamfer_weight * chamfer)
                + self.anchor_weight * ce + self.point_weight * pt + reg_term)

    def numerator(self, pred, target, loss_mask, point_mask, contact_aux=None, training=False):
        """``(numerator, scored rows)``."""
        w = loss_mask.to(torch.float32)
        return (self.row_terms(pred, target, point_mask, contact_aux=contact_aux,
                               training=training) * w).sum(), w.sum()


class UniformHuberLoss:
    """Two-stage Huber (mm) + symmetric Chamfer loss for ``uniform`` and
    ``uniform_pole`` contour models, matching ``GmagLoss`` on scored rows."""

    def __init__(self, n_rho, target_mean, target_std, device, n_points=0,
                 lcfs_weight=1.0, chamfer_weight=0.1, point_weight=0.5,
                 point_weights=(), huber_delta=HUBER_MM, row_chunk=64):
        as_t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.n_rho = int(n_rho)
        self.n_points = int(n_points)
        self.mean, self.std = as_t(target_mean), as_t(target_std)
        theta = torch.arange(self.n_rho, dtype=torch.float32, device=device) * (
            2.0 * torch.pi / self.n_rho)
        self.unit = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)
        self.lcfs_weight = float(lcfs_weight)
        self.chamfer_weight = float(chamfer_weight)
        self.point_weight = float(point_weight)
        self.delta = float(huber_delta)
        self.row_chunk = int(row_chunk)
        if self.n_points > 0:
            pw = tuple(point_weights) if len(point_weights) else (1.0,) * self.n_points
            self.point_weights = torch.as_tensor(pw, dtype=torch.float32, device=device)
        else:
            self.point_weights = None

    def _contour(self, phys):
        radii = phys[..., :self.n_rho]
        centre = phys[..., self.n_rho:self.n_rho + N_CENTER]
        return centre.unsqueeze(-2) + radii.unsqueeze(-1) * self.unit

    def numerator(self, pred, target, loss_mask, point_mask=None, contact_aux=None, training=False):
        """``(numerator, scored rows)`` matching ``GmagLoss.numerator``."""
        w = loss_mask.to(torch.float32)
        den = w.sum()
        rows = loss_mask.bool()
        if not rows.any():
            return pred.sum() * 0.0, den
        p_phys = pred[rows].float() * self.std + self.mean
        t_phys = target[rows].float() * self.std + self.mean
        P = self._contour(p_phys)
        T = self._contour(t_phys)
        pts = huber(_distance(P, T) * 1e3, self.delta).mean(-1)
        chamfer = (0.5 * 1e3 * (segment_distance_fast(P, T, self.row_chunk).mean(-1)
                                + segment_distance_fast(T, P, self.row_chunk).mean(-1))
                   if self.chamfer_weight > 0 else 0.0)
        if self.n_points > 0 and self.point_weight > 0 and point_mask is not None:
            n = self.n_rho + N_CENTER
            end = n + 2 * self.n_points
            pm = point_mask[rows].to(torch.float32)
            pc = p_phys[:, n:end].reshape(-1, self.n_points, 2)
            tc = torch.nan_to_num(t_phys[:, n:end].reshape(-1, self.n_points, 2), nan=0.0)
            pt = (huber(_distance(pc, tc) * 1e3, self.delta) * pm * self.point_weights).sum(-1)
        else:
            pt = 0.0
        row_loss = self.lcfs_weight * (pts + self.chamfer_weight * chamfer) + self.point_weight * pt
        return (row_loss * w[rows]).sum() + 0.0 * pred.sum(), den
