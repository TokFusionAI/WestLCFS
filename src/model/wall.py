"""Movable outboard antenna limiter shift readers and uniform-ray point loss."""
from __future__ import annotations

import pathlib

import numpy as np
import torch

ANTENNA_VERTICES = 26         # the wall's first vertices are the movable outboard limiter
ANTENNA_RETRACTED = 0.0045    # m, the shift reported with the antennas retracted
ANTENNA_TIME_LEAD = 2.0       # s, the IMAS mobile-wall trace starts this long before t = 0
POSLPA_FILE = "AntennaOffset/gmag_poslpa_c7.h5"
ANTENNA_OFFSET_FILE = "AntennaOffset/antenna_gmag_offset.csv"
_GMAG_OFFSETS = {}


def poslpa_shift(antenna_h5, time, wall):
    """``(nt,)`` float32 shift (m) of the antenna front from ``GMAG_POSLPA``
    at ``time`` (s, GMAG time base): POSLPA minus ``wall``'s antenna front R
    at Z = 0. Returns None when the shot is missing from ``POSLPA_FILE``."""
    import h5py
    table = pathlib.Path(antenna_h5).parent.parent / POSLPA_FILE
    shot = pathlib.Path(antenna_h5).stem
    with h5py.File(table, "r") as f:
        if shot not in f or "poslpa" not in f[shot]:
            return None
        t = np.asarray(f[shot]["time"], np.float64)
        r = np.asarray(f[shot]["poslpa"], np.float64)
    ok = np.isfinite(t) & np.isfinite(r)
    if ok.sum() < 2:
        return None
    wall = np.asarray(wall, np.float64)
    r0 = np.interp(0.0, wall[:ANTENNA_VERTICES, 1], wall[:ANTENNA_VERTICES, 0])
    return (np.interp(np.asarray(time, np.float64), t[ok], r[ok]) - r0).astype(np.float32)


def gmag_base_shift(antenna_h5, time, wall):
    """The antenna position GMAG reads: ``poslpa_shift``, else ``imas_shift``."""
    shift = poslpa_shift(antenna_h5, time, wall)
    return imas_shift(antenna_h5, time, wall) if shift is None else shift


def gmag_offset(antenna_h5):
    """The shot's GMAG offset (m) for ``antenna_h5`` from ``ANTENNA_OFFSET_FILE``."""
    import csv
    antenna_h5 = pathlib.Path(antenna_h5)
    table = antenna_h5.parent.parent / ANTENNA_OFFSET_FILE
    if table not in _GMAG_OFFSETS:
        with open(table, newline="") as stream:
            _GMAG_OFFSETS[table] = {int(r["shot"]): float(r["offset_mm"]) * 1e-3
                                    for r in csv.DictReader(stream)}
    return _GMAG_OFFSETS[table][int(antenna_h5.stem)]


def imas_shift(h5_path, time, wall):
    """``(nt,)`` float32: radial shift (m, negative inward) of the movable
    outboard limiter from the IMAS mobile-wall trace ``<shot>.h5``."""
    import h5py
    h5_path = pathlib.Path(h5_path)
    if not h5_path.is_file():
        return None
    with h5py.File(h5_path, "r") as f:
        if "wall" not in f or "mobile_r" not in f["wall"]:
            return None
        idx = np.asarray(f["wall/mobile_idx"])
        if not np.array_equal(idx, np.arange(ANTENNA_VERTICES)):
            raise ValueError(f"{h5_path}: mobile_idx is not 0..{ANTENNA_VERTICES - 1}")
        t = np.asarray(f["wall/mobile_time"], np.float64)
        r = np.asarray(f["wall/mobile_r"][:, 0], np.float64)
    ok = np.isfinite(t) & np.isfinite(r)
    if ok.sum() < 2:
        return None
    t, r = t[ok], r[ok]
    shift = r - float(np.asarray(wall, np.float64)[0, 0])
    return np.interp(np.asarray(time, np.float64), t - (t[0] + ANTENNA_TIME_LEAD),
                     shift).astype(np.float32)


def antenna_shift(h5_path, time, wall, gmag=False):
    """``(nt,)`` float32 antenna-front shift (m, negative inward) at ``time``.
    When ``gmag`` is True, returns ``gmag_base_shift + gmag_offset`` capped at
    ``ANTENNA_RETRACTED``."""
    if not gmag:
        return imas_shift(h5_path, time, wall)
    shift = gmag_base_shift(h5_path, time, wall)
    if shift is None:
        return None
    return np.minimum(shift + gmag_offset(h5_path), ANTENNA_RETRACTED).astype(np.float32)


class LcfsPointLoss:
    """Squared (R, Z) distance loss on the rebuilt uniform-ray contour points,
    normalized by the mean target radius std."""

    def __init__(self, n_rho, target_mean, target_std, device):
        as_t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.n_rho = int(n_rho)
        theta = torch.arange(self.n_rho, dtype=torch.float32, device=device) * (
            2 * torch.pi / self.n_rho)
        self.cos, self.sin = torch.cos(theta), torch.sin(theta)
        self.mean = as_t(target_mean)[:self.n_rho + 2]
        self.std = as_t(target_std)[:self.n_rho + 2]
        self.factor = float((self.n_rho + 2) / self.n_rho
                            / float(self.std[:self.n_rho].mean()) ** 2)

    def points(self, y):
        """``(R, Z)``, each ``(..., n_rho)`` m, of normalized rows ``y``."""
        phys = y[..., :self.n_rho + 2].float() * self.std + self.mean
        radii, centre = phys[..., :self.n_rho], phys[..., self.n_rho:]
        return centre[..., :1] + radii * self.cos, centre[..., 1:2] + radii * self.sin

    def numerator(self, pred, target, loss_mask):
        """``(numerator, scored rows)``."""
        pr, pz = self.points(pred)
        tr, tz = self.points(target)
        err = ((pr - tr) ** 2 + (pz - tz) ** 2).sum(-1) * self.factor
        weight = loss_mask.to(err.dtype)
        return (err * weight).sum(), weight.sum()
