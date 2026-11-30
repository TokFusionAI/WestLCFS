"""Build: one merged shot -> ``NpzGeom/<shot>.npz``; then ``meta.json``.

Per shot: evaluates S0-S8 over the merged record, slices to the inclusive kept
window, computes ray radii, geometry targets, PF/Ip arrays, and ``common_valid``,
then applies the shot-level ``max_fail_fraction`` filter and writes ``meta.json``.
"""
from __future__ import annotations

import datetime
import json
import pathlib
import re
import shutil

import h5py
import numpy as np

from . import quality
from .common import StageError, check_absent, run_shots

COMMON_VALID = ("valid & isfinite(Y).all(1) & isfinite(center).all(1) & (time >= 0) "
                "& isfinite(pf_ref).all(1) & isfinite(pf_actual).all(1) "
                "& isfinite(ip_ref).all(1)")
PE_FORMULA = "PE[:,2i]=sin(t/base**(2i/(2*pairs))), 2i+1=cos(...)"
MERGED_NAME = re.compile(r"(\d+)\.h5")


def theta_grid(n_angles):
    """Uniform angle grid in [0, 2π): θ = 0 outboard (+R), counter-clockwise."""
    return np.arange(n_angles) / n_angles * 2 * np.pi


def periodic_interp(query, xp, fp):
    """Linear interpolation of a 2π-periodic function sampled at ascending
    ``xp`` in [0, 2π), one sample wrapped across the seam each side."""
    xp = np.asarray(xp, float)
    fp = np.asarray(fp, float)
    xe = np.concatenate([xp[-1:] - 2 * np.pi, xp, xp[:1] + 2 * np.pi])
    fe = np.concatenate([fp[-1:], fp, fp[:1]])
    return np.interp(query, xe, fe)


def radii_on_grid(R, Z, origin, theta):
    """Radius of one boundary about ``origin`` at every ``theta``."""
    th = np.arctan2(Z - origin[1], R - origin[0]) % (2 * np.pi)
    r = np.hypot(R - origin[0], Z - origin[1])
    order = np.argsort(th)
    return periodic_interp(theta, th[order], r[order])


def time_encoding(t, pairs, base):
    """``(nt, 2 * pairs)`` float32: ``PE[:, 2i] = sin(t / base**(2i / (2 pairs)))``,
    ``PE[:, 2i + 1] = cos(...)``, ``t`` in ignitron seconds."""
    t = np.asarray(t, float).reshape(-1)
    d = 2 * pairs
    i = np.arange(pairs)
    angle = t[:, None] / (base ** (2 * i / d))[None, :]
    out = np.empty((t.size, d), np.float32)
    out[:, 0::2] = np.sin(angle)
    out[:, 1::2] = np.cos(angle)
    return out


def time_encoding_names(pairs, base):
    names = []
    for k in range(pairs):
        period = 2 * np.pi * base ** (2 * k / (2 * pairs))
        names += [f"pe_sin_{k}_T{period:.1f}s", f"pe_cos_{k}_T{period:.1f}s"]
    return names


def keep_span(keep):
    """Inclusive ``(i0, i1)`` covering every kept slice, or None."""
    kept = np.where(np.asarray(keep, bool))[0]
    if kept.size == 0:
        return None
    return int(kept[0]), int(kept[-1])


def input_channels(cfg):
    """``[(column, scope), ...]`` -- one X column each, in config order."""
    return [(group.column, scope) for group in cfg.inputs for scope in group.scopes]


def input_layout(cfg):
    """``(layout, n_features)`` for ``meta.json``."""
    layout, start = [], 0
    for group in cfg.inputs:
        n = len(group.scopes)
        layout.append({"input_name": group.name, "channels": n, "cols": [start, start + n],
                       "nodes": list(group.scopes), "unit": ""})
        start += n
    names = time_encoding_names(cfg.time_pe_pairs, cfg.time_pe_base)
    layout.append({"input_name": "time_pe", "channels": len(names),
                   "cols": [start, start + len(names)], "nodes": names, "unit": ""})
    return layout, start + len(names)


def _center(hf, nt, target):
    """``(2, nt)`` (Rgeom, Zgeom) in metres; all-NaN when absent or misshaped."""
    path = f"inputs/{target.center_node}"
    if path in hf:
        gm = hf[path]
        if gm.ndim == 2 and gm.shape[0] > max(target.center_channels) and gm.shape[1] == nt:
            return np.asarray(gm, float)[list(target.center_channels)] * target.center_scale
    return np.full((2, nt), np.nan)


def _point(hf, point, window, nt):
    """``(nt, len(point.channels))`` float32 in metres; all-NaN when absent."""
    path = f"inputs/{point.node}"
    if path in hf:
        values = hf[path]
        if (values.ndim == 2 and values.shape[0] > max(point.channels)
                and values.shape[1] >= window.stop):
            rows = np.asarray(values, float)[list(point.channels), window]
            return (rows.T * point.scale).astype(np.float32)
    return np.full((nt, len(point.channels)), np.nan, np.float32)


def _pf_column(hf, path, window, shot):
    if path not in hf:
        raise KeyError(f"shot {shot}: {path} is missing from the merged file "
                       "(the PF fields need it)")
    return np.asarray(hf[path][window], float)


def contact_inputs(hf, cfg, shot, t_all, wall):
    """``{contact, xpoints, antenna_shift}`` over the whole merged record for
    S6/S8, or ``{}`` when ``points`` lacks ``contact`` or ``xpoints``."""
    from src.model.wall import ANTENNA_RETRACTED, antenna_shift
    by_name = {p.name: p for p in cfg.points}
    if not {"contact", "xpoints"} <= by_name.keys():
        return {}
    every = slice(0, t_all.size)
    h5 = pathlib.Path(cfg.datasets_dir) / "Antenna" / f"{int(shot)}.h5"
    try:
        shift = antenna_shift(h5, t_all, wall, gmag=True)
    except OSError:
        shift = None
    if shift is None:
        shift = np.full(t_all.size, ANTENNA_RETRACTED)
    return {"contact": _point(hf, by_name["contact"], every, t_all.size),
            "xpoints": _point(hf, by_name["xpoints"], every, t_all.size),
            "antenna_shift": np.asarray(shift, float)}


def build_one(shot, cfg, merged_dir, out_dir, wall):
    """Write ``<out_dir>/<shot>.npz``; return its summary and streaming sums."""
    theta = theta_grid(cfg.target.n_angles)
    channels = input_channels(cfg)
    with h5py.File(pathlib.Path(merged_dir) / f"{int(shot)}.h5", "r") as hf:
        bnd = np.asarray(hf[f"targets/{cfg.target.node}"][:], float)
        t_all = np.asarray(hf["time"], float).reshape(-1)
        center_all = _center(hf, bnd.shape[1], cfg.target)
        verdict = quality.evaluate(bnd, center_all, t_all, cfg.quality, wall,
                                   cfg.target.n_points,
                                   **contact_inputs(hf, cfg, shot, t_all, wall))
        span = keep_span(verdict.keep)
        if span is None:
            raise ValueError(f"shot {shot}: empty kept window -- no slice passes S0-S8")
        window = slice(span[0], span[1] + 1)
        time = t_all[window]
        nt = time.size
        center = center_all[:, window]

        X = np.full((nt, len(channels) + 2 * cfg.time_pe_pairs), np.nan, np.float32)
        for k, (column, scope) in enumerate(channels):
            path = f"dcs/{scope}/{column}"
            if path in hf:
                values = np.asarray(hf[path], float).reshape(-1)[window]
                if values.shape == (nt,):
                    X[:, k] = values.astype(np.float32)
        X[:, len(channels):] = time_encoding(time, cfg.time_pe_pairs, cfg.time_pe_base)

        S = np.full((nt, len(cfg.scalars)), np.nan, np.float32)
        for k, scalar in enumerate(cfg.scalars):
            path = f"inputs/{scalar.node}"
            if path in hf:
                values = np.asarray(hf[path], float)
                if values.ndim == 2 and values.shape[0] > scalar.channel:
                    column = values[scalar.channel, window]
                    if column.shape == (nt,):
                        S[:, k] = (column * scalar.scale).astype(np.float32)

        pf_ref = np.column_stack([_pf_column(hf, f"dcs/{s}/ref", window, shot)
                                  for s in cfg.pf_scopes]).astype(np.float32)
        pf_actual = np.column_stack([_pf_column(hf, f"dcs/{s}/actual", window, shot)
                                     for s in cfg.pf_scopes]).astype(np.float32)
        ip_ref = _pf_column(hf, f"dcs/{cfg.ip_scope}/ref", window, shot)
        ip_ref = ip_ref.reshape(-1, 1).astype(np.float32)
        points = {p.name: _point(hf, p, window, nt) for p in cfg.points}

    g = bnd[:, window].reshape(cfg.target.n_points, 2, nt)
    R, Z = g[:, 0, :], g[:, 1, :]
    keep = verdict.keep[window]
    Y = np.full((nt, theta.size), np.nan, np.float32)
    for j in np.flatnonzero(keep):
        Y[j] = radii_on_grid(R[:, j], Z[:, j], (center[0, j], center[1, j]), theta)
    valid = keep & np.isfinite(Y).all(axis=1)
    if not valid.any():
        raise ValueError(f"shot {shot}: no valid slice in the kept window")
    time32 = time.astype(np.float32)
    center32 = center.T.astype(np.float32)
    common_valid = (valid & np.isfinite(Y).all(1) & np.isfinite(center32).all(1)
                    & (time32 >= 0) & np.isfinite(pf_ref).all(1)
                    & np.isfinite(pf_actual).all(1) & np.isfinite(ip_ref).all(1))
    np.savez(pathlib.Path(out_dir) / f"{int(shot)}.npz",
             X=X, Y=Y, S=S, bnd_RZ=np.transpose(g, (2, 0, 1)).astype(np.float32),
             time=time32, valid=valid, center=center32, fail=verdict.fail[window],
             only=verdict.only[window], flags=verdict.flags[window],
             pf_ref=pf_ref, pf_actual=pf_actual, ip_ref=ip_ref, common_valid=common_valid,
             **points)

    s_valid = valid & np.isfinite(S).all(axis=1)
    Xv, Yv, Sv = (X[valid].astype(np.float64), Y[valid].astype(np.float64),
                  S[s_valid].astype(np.float64))
    finite = np.isfinite(Xv)
    return {"shot": int(shot), "n_slices": int(nt),
            "t_start": float(time[0]), "t_end": float(time[-1]),
            "reject": quality.first_failure_counts(verdict),
            "X_sum": np.where(finite, Xv, 0.0).sum(0),
            "X_sumsq": np.where(finite, Xv * Xv, 0.0).sum(0),
            "X_cnt": finite.sum(axis=0),
            "Y_sum": Yv.sum(0), "Y_sumsq": (Yv * Yv).sum(0), "n_valid": int(valid.sum()),
            "S_sum": Sv.sum(0), "S_sumsq": (Sv * Sv).sum(0),
            "n_scalar_valid": int(s_valid.sum()), "n_common": int(common_valid.sum())}


def reduce_stats(per_shot, eps):
    """Dataset mean and population std of X, Y and S from per-shot float64 sums."""
    x_sum = np.sum([np.asarray(d["X_sum"], float) for d in per_shot], axis=0)
    x_sumsq = np.sum([np.asarray(d["X_sumsq"], float) for d in per_shot], axis=0)
    x_cnt = np.sum([np.asarray(d["X_cnt"], float) for d in per_shot], axis=0)
    y_sum = np.sum([np.asarray(d["Y_sum"], float) for d in per_shot], axis=0)
    y_sumsq = np.sum([np.asarray(d["Y_sumsq"], float) for d in per_shot], axis=0)
    n = float(sum(int(d["n_valid"]) for d in per_shot))
    with np.errstate(invalid="ignore", divide="ignore"):
        denom = np.maximum(x_cnt, 1.0)
        x_mean = np.where(x_cnt > 0, x_sum / denom, 0.0)
        x_std = np.sqrt(np.maximum(np.where(x_cnt > 0, x_sumsq / denom, 0.0)
                                   - x_mean ** 2, 0.0))
    y_mean = y_sum / n
    y_std = np.sqrt(np.maximum(y_sumsq / n - y_mean ** 2, 0.0))
    s_sum = np.sum([np.asarray(d["S_sum"], float) for d in per_shot], axis=0)
    s_sumsq = np.sum([np.asarray(d["S_sumsq"], float) for d in per_shot], axis=0)
    n_s = float(sum(int(d["n_scalar_valid"]) for d in per_shot))
    s_mean = s_sum / max(n_s, 1.0)
    s_std = np.sqrt(np.maximum(s_sumsq / max(n_s, 1.0) - s_mean ** 2, 0.0))
    return {"X_mean": x_mean, "X_std": np.maximum(x_std, eps),
            "Y_mean": y_mean, "Y_std": np.maximum(y_std, eps), "n_valid": n,
            "S_mean": s_mean, "S_std": np.maximum(s_std, eps), "n_scalar_valid": n_s}


def provenance(cfg):
    """Absolute, symlink-resolved paths for ``meta.json``."""
    return {"raw_dcs_dir": str(pathlib.Path(cfg.dcs_dir).resolve()),
            "raw_gmag_dir": str(pathlib.Path(cfg.gmag_dir).resolve()),
            "data_config": str(pathlib.Path(cfg.path).resolve()),
            "data_config_sha256": cfg.sha256,
            "build_date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}


def build_meta(cfg, payloads, provenance_block, dropped_shots=()):
    """Build ``meta.json`` from per-shot summaries in ascending shot order."""
    layout, n_features = input_layout(cfg)
    q, n_pf = cfg.quality, len(cfg.pf_scopes)
    norm = reduce_stats(payloads, cfg.norm_std_floor)
    total = int(sum(p["n_slices"] for p in payloads))
    n_common = int(sum(p["n_common"] for p in payloads))
    return {
        "origin": "per_slice_gmag_geom",
        "theta_deg": [float(x) for x in np.degrees(theta_grid(cfg.target.n_angles))],
        "target": {"node": cfg.target.node, "repr": "polar_r_theta",
                   "n_angles": cfg.target.n_angles, "unit": "m",
                   "center": "per-slice, stored in the 'center' array"},
        "filters": {
            "module": "src.data.quality",
            "criteria": [{"code": c.code, "title": c.title, "detail": c.detail,
                          "requires": list(c.requires)} for c in quality.CRITERIA],
            "thresholds": {"convex_min": q.convex_min, "convex_eps": q.convex_eps,
                           "wall_file": cfg.wall_file.name, "wall_tol_cm": q.wall_tol_cm,
                           "r_span_min": q.r_span_min, "min_edge_cm": q.min_edge_cm,
                           "winding_tol": q.winding_tol,
                           "contact_gap_mm": q.contact_gap_mm,
                           "usn_min_s": q.usn_min_s, "usn_gap_s": q.usn_gap_s,
                           "usn_near_s": q.usn_near_s, "usn_sustained_s": q.usn_sustained_s,
                           "usn_min_duty": q.usn_min_duty,
                           "xpoint_wall_mm": q.xpoint_wall_mm,
                           "max_fail_fraction": q.max_fail_fraction},
            "dropped_shots": list(dropped_shots),
            "rejected_by_first_failure": {
                code: int(sum(p["reject"][code] for p in payloads)) for code in quality.CODES},
            "note": quality.NOTE},
        "inputs": layout,
        "n_features": n_features,
        "time_pe": {"pairs": cfg.time_pe_pairs, "base": cfg.time_pe_base,
                    "pos": "ignitron time [s]", "formula": PE_FORMULA,
                    "columns": time_encoding_names(cfg.time_pe_pairs, cfg.time_pe_base)},
        "arrays": {"X": ["nt", n_features], "Y": ["nt", cfg.target.n_angles],
                   "S": ["nt", len(cfg.scalars)], "bnd_RZ": ["nt", cfg.target.n_points, 2],
                   "time": ["nt"], "valid": ["nt"], "center": ["nt", 2], "fail": ["nt"],
                   "only": ["nt"], "flags": ["nt"], "pf_ref": ["nt", n_pf],
                   "pf_actual": ["nt", n_pf], "ip_ref": ["nt", 1], "common_valid": ["nt"],
                   **{p.name: ["nt", len(p.channels)] for p in cfg.points}},
        "norm": {"X_mean": norm["X_mean"].tolist(), "X_std": norm["X_std"].tolist(),
                 "Y_mean": norm["Y_mean"].tolist(), "Y_std": norm["Y_std"].tolist(),
                 "n_valid": int(norm["n_valid"]), "S_mean": norm["S_mean"].tolist(),
                 "S_std": norm["S_std"].tolist(),
                 "n_scalar_valid": int(norm["n_scalar_valid"])},
        "shots": [{k: p[k] for k in ("shot", "n_slices", "t_start", "t_end")}
                  for p in payloads],
        "n_shots": len(payloads),
        "total_slices": total,
        "scalars": [{"name": s.name, "node": s.node, "channel": s.channel, "scale": s.scale}
                    for s in cfg.scalars],
        "points": [{"name": p.name, "node": p.node, "channels": list(p.channels),
                    "scale": p.scale, "unit": "m"} for p in cfg.points],
        "pf": {"pf_scopes": list(cfg.pf_scopes), "n_common": n_common,
               "coverage_fraction": n_common / total, "common_valid": COMMON_VALID},
        "provenance": provenance_block,
    }


def run_build(cfg, workers=1, overwrite=False):
    """Build every merged shot and publish ``cfg.npz_dir`` with ``meta.json``."""
    merged = cfg.merged_dir
    shots = (sorted(int(m.group(1)) for p in merged.iterdir()
                    if (m := MERGED_NAME.fullmatch(p.name))) if merged.is_dir() else [])
    if not shots:
        raise StageError(f"build: no merged shots under {merged} -- "
                         "run `python prepare_data.py merge` first")
    wall = quality.load_wall(cfg.wall_file)
    check_absent(cfg.npz_dir, "build", overwrite)
    shutil.rmtree(cfg.npz_dir, ignore_errors=True)
    cfg.npz_dir.mkdir(parents=True)
    payloads = run_shots("build", build_one, shots, (cfg, merged, cfg.npz_dir, wall), workers)
    max_fail = float(cfg.quality.max_fail_fraction)
    kept, dropped = [], []
    for p in payloads:
        fail_frac = (p["n_slices"] - p["n_valid"]) / max(p["n_slices"], 1)
        if fail_frac > max_fail:
            (cfg.npz_dir / f"{int(p['shot'])}.npz").unlink(missing_ok=True)
            dropped.append({"shot": int(p["shot"]), "n_slices": int(p["n_slices"]),
                            "n_valid": int(p["n_valid"]),
                            "fail_fraction": round(float(fail_frac), 6)})
        else:
            kept.append(p)
    if not kept:
        raise StageError(f"build: all {len(payloads)} shot(s) exceeded max_fail_fraction={max_fail}")
    meta = build_meta(cfg, kept, provenance(cfg), dropped_shots=dropped)
    (cfg.npz_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"build: {meta['n_shots']} shots ({len(dropped)} dropped > {max_fail:.0%} fail), "
          f"{meta['total_slices']} slices, {meta['norm']['n_valid']} valid, "
          f"{meta['pf']['n_common']} common-valid -> {cfg.npz_dir}")
    return cfg.npz_dir
