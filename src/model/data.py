"""Native-time context series and scored-block dataset batches."""
from __future__ import annotations

import dataclasses
import pathlib

import numpy as np
import torch
from torch.utils.data import Dataset

from .context import SCORE_BLOCK, scored_windows
from .geometry import (ANCHOR_TOL_M, POINT_NAMES, gmag_targets,
                       radii_from_polyline, uniform_theta)

N_CENTER = 2
NPZ_FIELDS = ("time", "Y", "center", "bnd_RZ", "pf_ref", "pf_actual", "ip_ref",
              "common_valid")
POINT_FIELDS = ("xpoints", "contact")
POINT_TOL = 0.01          # m; a real X-point / contact point lies on the truth LCFS


def _require(npz, fields, path, shot):
    missing = [f for f in fields if f not in npz.files]
    if missing:
        raise ValueError(f"shot {shot}: {path} is missing field(s) {missing}")


def load_target(npz_path):
    """``(T (nt, 34) float64, finite (nt,) bool)`` for one NpzGeom shot."""
    with np.load(npz_path) as d:
        for name in ("Y", "center"):
            if name not in d.files:
                raise ValueError(f"{npz_path}: missing field {name!r}")
        Y = d["Y"].astype(float)
        C = d["center"].astype(float)
    if Y.ndim != 2 or Y.shape[1] != 32:
        raise ValueError(f"{npz_path}: expected 32 rho columns, got {Y.shape}")
    if C.shape != (Y.shape[0], N_CENTER):
        raise ValueError(f"{npz_path}: center must be (nt, {N_CENTER}), got {C.shape}")
    T = np.concatenate([Y, C], axis=1)
    return T, np.isfinite(T).all(axis=1)


def assemble_inputs(pf_ref, pf_actual, ip_ref):
    ref = np.asarray(pf_ref, np.float32)
    actual = np.asarray(pf_actual, np.float32)
    ip = np.asarray(ip_ref, np.float32).reshape(-1, 1)
    if ref.shape != actual.shape or ref.ndim != 2 or ref.shape[1] != 10:
        raise ValueError(
            "PF reference and actual arrays must both have shape (nt, 10)")
    if ip.shape[0] != ref.shape[0]:
        raise ValueError("Ip_ref length does not match PF arrays")
    return np.column_stack([actual, ip]).astype(np.float32)


def modal_cadence(time):
    """The modal sample spacing in seconds, rounded to nanoseconds."""
    dt = np.diff(np.asarray(time, dtype=np.float64))
    if dt.size == 0:
        raise ValueError("need at least 2 samples to infer a cadence")
    u, c = np.unique(np.round(dt, 9), return_counts=True)
    return float(u[int(np.argmax(c))])


def point_set(points):
    """The configured point names: ``True`` -> all of ``POINT_NAMES``,
    ``False``/``None`` -> none, else the given names."""
    if points is True:
        return POINT_NAMES
    if not points:
        return ()
    return tuple(points)


def distance_to_lcfs(points, bnd):
    """``(nt,)`` distance (m) from each slice's point to its closed LCFS
    polyline ``bnd`` (nt, n, 2); NaN where either is non-finite."""
    a = np.asarray(bnd, np.float64)
    p = np.asarray(points, np.float64)[:, None, :]
    ab = np.roll(a, -1, axis=1) - a
    with np.errstate(invalid="ignore", divide="ignore"):
        u = np.clip(((p - a) * ab).sum(-1) / (ab * ab).sum(-1), 0.0, 1.0)
        d = np.linalg.norm(a + u[..., None] * ab - p, axis=-1).min(axis=1)
    return np.where(np.isfinite(d), d, np.nan)


def limited_rows(xpoints, contact, bnd, tol=ANCHOR_TOL_M):
    """``(nt,)`` bool: limited slices where GMAG_BND point 0 is the contact point."""
    xpoints = np.asarray(xpoints, np.float64)
    contact = np.asarray(contact, np.float64)
    p0 = np.asarray(bnd, np.float64)[:, 0, :]
    cand = np.stack([xpoints[:, 0:2], xpoints[:, 2:4], contact], axis=1)
    nonzero = np.isfinite(cand).all(-1) & (cand != 0).any(-1)
    with np.errstate(invalid="ignore"):
        d0 = np.where(nonzero, np.linalg.norm(cand - p0[:, None, :], axis=-1), np.inf)
    near = d0 <= tol
    return near[:, 2] & ~near[:, 0] & ~near[:, 1]


def point_targets(xpoints, contact, bnd, tol=POINT_TOL):
    """``(targets (nt, 6), real (nt, 3))`` in ``POINT_NAMES`` order.

    Only real points on the LCFS are targets (NaN where not real).
    """
    xpoints = np.asarray(xpoints, np.float64)
    contact = np.asarray(contact, np.float64)
    pts = [xpoints[:, 0:2], xpoints[:, 2:4], contact]
    limited = limited_rows(xpoints, contact, bnd)
    real = np.zeros((xpoints.shape[0], len(POINT_NAMES)), bool)
    for k, p in enumerate(pts):
        if POINT_NAMES[k] == "contact":
            real[:, k] = limited
        else:
            on = distance_to_lcfs(p, bnd) <= tol
            nonzero = np.isfinite(p).all(1) & (p != 0).any(1)
            real[:, k] = nonzero & on
    targets = np.concatenate(pts, axis=1)
    targets[~np.repeat(real, 2, axis=1)] = np.nan
    return targets, real


def _gmag_parts(npz_path):
    """``(radii, anchor, ok, pole, bnd, xpoints, contact)`` of one shot."""
    with np.load(npz_path) as d:
        _require(d, POINT_FIELDS + ("bnd_RZ", "pole"), npz_path, pathlib.Path(npz_path).stem)
        bnd = np.asarray(d["bnd_RZ"], np.float64)
        pole = np.asarray(d["pole"], np.float64)
        xp = np.asarray(d["xpoints"], np.float64)
        ct = np.asarray(d["contact"], np.float64)
    cand = np.stack([xp[:, 0:2], xp[:, 2:4], ct], axis=1)
    radii, anchor, ok = gmag_targets(bnd, pole, cand)
    return radii, anchor, ok, pole, bnd, xp, ct


def gmag_series_target(npz_path, target_finite):
    """``(target (nt, 31 + 2 + 6 + 3), point_real (nt, 3))`` of lcfs_layout gmag."""
    radii, anchor, _ok, pole, bnd, xp, ct = _gmag_parts(npz_path)
    pt, real = point_targets(xp, ct, bnd)
    pt = pt.reshape(-1, len(POINT_NAMES), 2)
    rows = np.arange(len(anchor))
    pt[rows, anchor] = bnd[:, 0]
    real[rows, anchor] = True
    real &= target_finite[:, None]
    onehot = np.eye(len(POINT_NAMES))[anchor]
    target = np.concatenate([radii, pole, pt.reshape(-1, 2 * len(POINT_NAMES)), onehot], axis=1)
    return target, real


def gmag_offgrid_rows(npz_path):
    """``(nt,)`` bool: slices whose GMAG_BND points are off GMAG's polar grid
    or whose point 0 matches no candidate (excluded from training/val loss only)."""
    return ~_gmag_parts(npz_path)[2]


def offband_contact_rows(npz_path, band_m):
    """``(nt,)`` bool: slices whose contact target lies more than ``band_m``
    from the shifted wall (excluded from loss for ``ContactWallSnap``)."""
    from src.data.config import load_data_config
    from src.data.quality import load_wall
    from src.model.contact_snap import ANTENNA_VERTICES
    global _ANTENNA_WALL
    if _ANTENNA_WALL is None:
        _ANTENNA_WALL = load_wall(load_data_config().wall_file)
    _radii, anchor, _ok, _pole, bnd, xp, ct = _gmag_parts(npz_path)
    _t, real = point_targets(xp, ct, bnd)
    k = POINT_NAMES.index("contact")
    target = np.where((anchor == k)[:, None], bnd[:, 0], ct)
    rows = np.flatnonzero((anchor == k) | real[:, k])
    out = np.zeros(len(anchor), bool)
    if not len(rows):
        return out
    with np.load(npz_path) as d:
        time = np.asarray(d["time"], np.float64)
    shift = antenna_feature(npz_path, time, gmag=True)[:, 0].astype(np.float64)
    w = np.asarray(_ANTENNA_WALL, np.float64)
    for v in np.unique(shift[rows]):
        r = rows[shift[rows] == v]
        a = w.copy()
        a[:ANTENNA_VERTICES, 0] += v
        ab = np.roll(a, -1, axis=0) - a
        p = target[r][:, None]
        u = np.clip(((p - a) * ab).sum(-1) / (ab * ab).sum(-1), 0.0, 1.0)
        dist = np.linalg.norm(a + u[..., None] * ab - p, axis=-1).min(1)
        out[r] = dist > float(band_m)
    return out


@dataclasses.dataclass(frozen=True)
class ContextSeries:
    features: np.ndarray
    target: np.ndarray
    score_valid: np.ndarray
    history_valid: np.ndarray
    time: np.ndarray
    point_real: np.ndarray | None = None


def antenna_feature(npz_path, time, gmag=False):
    """``(nt, 1)`` float32: antenna limiter radial shift (m, negative inward)."""
    from src.data.config import load_data_config
    from src.data.quality import load_wall
    from src.model.wall import ANTENNA_RETRACTED, antenna_shift
    global _ANTENNA_WALL
    if _ANTENNA_WALL is None:
        _ANTENNA_WALL = load_wall(load_data_config().wall_file)
    npz_path = pathlib.Path(npz_path)
    h5 = npz_path.parent.parent / "Antenna" / f"{npz_path.stem}.h5"
    try:
        shift = antenna_shift(h5, time, _ANTENNA_WALL, gmag=gmag)
    except OSError:
        shift = None
    if shift is None:
        shift = np.full(len(time), ANTENNA_RETRACTED, np.float32)
    return np.asarray(shift, np.float32).reshape(-1, 1)


_ANTENNA_WALL = None


def load_series(npz_path, n_rho, points=(), antenna_input=False,
                layout="uniform", beli_input=False):
    """One NpzGeom shot as a ``ContextSeries``."""
    points = point_set(points)
    npz_path = pathlib.Path(npz_path)
    shot = npz_path.stem
    with np.load(npz_path) as d:
        _require(d, NPZ_FIELDS, npz_path, shot)
        ref = np.asarray(d["pf_ref"], np.float32)
        actual = np.asarray(d["pf_actual"], np.float32)
        ip_ref = np.asarray(d["ip_ref"], np.float32).reshape(-1, 1)
        common_valid = np.asarray(d["common_valid"], bool)
        time = np.asarray(d["time"], np.float64)
    target, target_finite = load_target(npz_path)
    if layout == "gmag":
        target, point_real = gmag_series_target(npz_path, target_finite)
    elif layout == "uniform_pole" or int(n_rho) != target.shape[1] - N_CENTER:
        with np.load(npz_path) as d:
            bnd = np.asarray(d["bnd_RZ"], np.float64)
            if layout == "uniform_pole":
                _require(d, ("pole",), npz_path, shot)
                center = np.asarray(d["pole"], np.float64)
            else:
                center = target[:, -2:]
        theta = uniform_theta(int(n_rho))
        radii = np.full((bnd.shape[0], len(theta)), np.nan)
        for i in range(bnd.shape[0]):
            if target_finite[i]:
                radii[i] = radii_from_polyline(bnd[i], center[i], theta)
        target = np.concatenate([radii, center], axis=1)
        target_finite = target_finite & np.isfinite(target).all(axis=1)
    if layout != "gmag":
        point_real = None
    if points and layout != "gmag":
        with np.load(npz_path) as d:
            _require(d, POINT_FIELDS + ("bnd_RZ",), npz_path, shot)
            pt, point_real = point_targets(d["xpoints"], d["contact"], d["bnd_RZ"])
        keep = [POINT_NAMES.index(p) for p in points]
        pt = pt.reshape(-1, len(POINT_NAMES), 2)[:, keep].reshape(-1, 2 * len(keep))
        point_real = point_real[:, keep] & target_finite[:, None]
        target = np.concatenate([target, pt], axis=1)
    history_valid = np.isfinite(actual).all(1) & np.isfinite(ip_ref).all(1)
    score_valid = common_valid & target_finite
    try:
        features = assemble_inputs(ref, actual, ip_ref)
    except ValueError as exc:
        raise ValueError(f"shot {shot}: {exc}") from exc
    if beli_input:
        with np.load(npz_path) as d:
            _require(d, ("S",), npz_path, shot)
            beli = np.asarray(d["S"][:, 0], np.float32).reshape(-1, 1)
        history_valid = history_valid & np.isfinite(beli).all(1)
        features = np.concatenate([features, beli], axis=1)
    if antenna_input:
        features = np.concatenate(
            [features, antenna_feature(npz_path, time, gmag=antenna_input == "gmag")], axis=1)
    features = np.nan_to_num(
        features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    target = np.nan_to_num(
        target, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    n = time.size
    if any(x.shape[0] != n for x in (features, target, score_valid, history_valid)):
        raise ValueError(f"shot {shot}: native row-count mismatch")
    return ContextSeries(features, target, score_valid, history_valid, time,
                         point_real)


@dataclasses.dataclass(frozen=True)
class ContextItem:
    features: torch.Tensor
    target: torch.Tensor
    loss_mask: torch.Tensor
    position: torch.Tensor
    time: torch.Tensor
    history_valid: torch.Tensor
    point_mask: torch.Tensor | None = None


@dataclasses.dataclass(frozen=True)
class ContextBatch:
    features: torch.Tensor
    target: torch.Tensor
    loss_mask: torch.Tensor
    position: torch.Tensor
    time: torch.Tensor
    history_valid: torch.Tensor
    real: torch.Tensor
    point_mask: torch.Tensor | None = None


class ContextDataset(Dataset):
    def __init__(self, npz_dir, shots, context, feature_mean, feature_std,
                 target_mean, target_std, n_rho, score_block=SCORE_BLOCK,
                 points=(), exclude_rows=None, antenna_input=False,
                 layout="uniform", beli_input=False):
        self.context = context
        self.n_rho = int(n_rho)
        self.points = point_set(points)
        self.feature_mean = np.asarray(feature_mean, np.float32)
        self.feature_std = np.maximum(
            np.asarray(feature_std, np.float32), 1e-6)
        self.target_mean = np.asarray(target_mean, np.float32)
        self.target_std = np.maximum(
            np.asarray(target_std, np.float32), 1e-6)
        self.series = []
        self.cadences = []
        self.index = []
        for shot in map(int, shots):
            s = load_series(pathlib.Path(npz_dir) / f"{shot}.npz", self.n_rho,
                            self.points, antenna_input=antenna_input,
                            layout=layout, beli_input=beli_input)
            if exclude_rows is not None:
                drop = exclude_rows(pathlib.Path(npz_dir) / f"{shot}.npz")
                s = dataclasses.replace(s, score_valid=s.score_valid & ~drop)
            series_index = len(self.series)
            self.series.append((shot, s))
            self.cadences.append(modal_cadence(s.time))
            try:
                windows = scored_windows(s.time, context, score_block)
            except ValueError as exc:
                raise ValueError(f"shot {shot}: {exc}") from exc
            self.index.extend((series_index, w) for w in windows)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, item_index):
        series_index, window = self.index[item_index]
        _shot, s = self.series[series_index]
        ws, we = window.window_start, window.window_end
        a = ((s.features[ws:we] - self.feature_mean) /
             self.feature_std).astype(np.float32)
        y = ((s.target[ws:we] - self.target_mean) /
             self.target_std).astype(np.float32)
        loss = s.score_valid[ws:we].copy()
        loss[:window.block_start - ws] = False
        cadence = self.cadences[series_index]
        position = ((s.time[ws:we] - s.time[ws]) /
                    cadence).astype(np.float32)
        local_time = (s.time[ws:we] - s.time[ws]).astype(np.float64)
        point_mask = None
        if s.point_real is not None:
            point_mask = torch.from_numpy(s.point_real[ws:we] & loss[:, None])
        return ContextItem(
            torch.from_numpy(a), torch.from_numpy(y),
            torch.from_numpy(loss), torch.from_numpy(position),
            torch.from_numpy(local_time),
            torch.from_numpy(s.history_valid[ws:we]), point_mask)


def pad_context_collate(items):
    batch, width = len(items), max(x.features.shape[0] for x in items)
    n_act, n_out = items[0].features.shape[1], items[0].target.shape[1]
    features = torch.zeros(batch, width, n_act, dtype=torch.float32)
    target = torch.zeros(batch, width, n_out, dtype=torch.float32)
    loss = torch.zeros(batch, width, dtype=torch.bool)
    position = torch.zeros(batch, width, dtype=torch.float32)
    time = torch.zeros(batch, width, dtype=torch.float64)
    history = torch.zeros(batch, width, dtype=torch.bool)
    real = torch.zeros(batch, width, dtype=torch.bool)
    point_mask = None
    if items[0].point_mask is not None:
        point_mask = torch.zeros(batch, width, items[0].point_mask.shape[1],
                                 dtype=torch.bool)
    for i, x in enumerate(items):
        n = x.features.shape[0]
        features[i, :n] = x.features
        target[i, :n] = x.target
        loss[i, :n] = x.loss_mask
        position[i, :n] = x.position
        time[i, :n] = x.time
        history[i, :n] = x.history_valid
        real[i, :n] = True
        if point_mask is not None:
            point_mask[i, :n] = x.point_mask
    return ContextBatch(
        features, target, loss, position, time, history, real, point_mask)


def normalization(npz_dir, shots, n_rho, points=(), antenna_input=False,
                  layout="uniform", beli_input=False):
    """Compute training-set feature/target normalization mean and std."""
    points = point_set(points)
    feature_rows, target_rows, real_rows = [], [], []
    for shot in sorted(int(s) for s in shots):
        series = load_series(pathlib.Path(npz_dir) / f"{shot}.npz", n_rho, points,
                             antenna_input=antenna_input, layout=layout,
                             beli_input=beli_input)
        feature_rows.append(series.features[series.score_valid])
        target_rows.append(series.target[series.score_valid])
        if points:
            real_rows.append(series.point_real[series.score_valid])
    if not any(len(rows) for rows in feature_rows):
        raise ValueError("no score-valid training rows for normalization")
    X, Y = np.concatenate(feature_rows), np.concatenate(target_rows)

    def pair(block):
        return (block.mean(0).astype(np.float32),
                np.maximum(block.std(0), 1e-6).astype(np.float32))

    x_mean, x_std = pair(X)
    if not points:
        return (x_mean, x_std, *pair(Y))
    n_pres = len(points) if layout == "gmag" else 0
    n_lcfs = Y.shape[1] - 2 * len(points) - n_pres
    y_mean, y_std = pair(Y[:, :n_lcfs])
    real = np.concatenate(real_rows)
    p_mean, p_std = [], []
    for k in range(len(points)):
        rows = Y[real[:, k], n_lcfs + 2 * k:n_lcfs + 2 * k + 2]
        if len(rows):
            m, s = pair(rows)
        else:
            m, s = np.zeros(2, np.float32), np.ones(2, np.float32)
        p_mean.append(m)
        p_std.append(s)
    return (x_mean, x_std,
            np.concatenate([y_mean, *p_mean, np.zeros(n_pres, np.float32)]),
            np.concatenate([y_std, *p_std, np.ones(n_pres, np.float32)]))
