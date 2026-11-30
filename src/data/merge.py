"""Merge: one selected shot's raw DCS scopes and GMAG signals on the native
GMAG_BND time grid -> ``MergedH5Gmag/<shot>.h5``.

The grid is the strictly increasing subsequence of ``targets/GMAG_BND_time``
inside the DCS span. Every consumed signal (DCS input scopes, PF scopes, Ip,
scalar nodes, geometry-point nodes, GMAG_GEOM, and GMAG_BND) is linearly
interpolated onto it.
"""
from __future__ import annotations

import pathlib
import shutil

import h5py
import numpy as np

from . import raw
from .common import StageError, check_absent, run_shots
from .select import selected_shots


def resample(grid, ts, values):
    """Interpolate ``values`` (``(n,)`` or ``(channels, n)``, sampled at
    ``ts``) onto ``grid``; NaN outside the source span.

    A non-monotonic ``ts`` is stably sorted and de-duplicated (first
    occurrence) before interpolation.
    """
    grid = np.asarray(grid, float)
    ts = np.asarray(ts, float)
    values = np.asarray(values, float)
    if np.any(np.diff(ts) <= 0):
        order = np.argsort(ts, kind="stable")
        ts, values = ts[order], values[..., order]
        first = np.r_[True, np.diff(ts) > 0]
        ts, values = ts[first], values[..., first]
    outside = (grid < ts[0]) | (grid > ts[-1])
    if values.ndim == 1:
        out = np.interp(grid, ts, values)
        out[outside] = np.nan
        return out
    out = np.empty((values.shape[0], grid.size))
    for c in range(values.shape[0]):
        row = np.interp(grid, ts, values[c])
        row[outside] = np.nan
        out[c] = row
    return out


def native_grid(bnd_time, dcs_time):
    """The GMAG_BND samples inside the DCS span whose step from the
    previous span sample is positive."""
    bnd_time = np.asarray(bnd_time, float).reshape(-1)
    dcs_time = np.asarray(dcs_time, float).reshape(-1)
    inside = np.where((bnd_time >= dcs_time.min()) & (bnd_time <= dcs_time.max()))[0]
    if inside.size < 2:
        raise ValueError("GMAG_BND and DCS time spans overlap in fewer than 2 samples")
    span = np.arange(int(inside[0]), int(inside[-1]) + 1)
    kept = span[np.r_[True, np.diff(bnd_time[span]) > 0]]
    if kept.size < 2:
        raise ValueError("GMAG_BND time axis is not increasing inside the DCS span")
    grid = bnd_time[kept]
    if np.any(np.diff(grid) <= 0):
        raise ValueError("GMAG_BND grid is not strictly increasing after span filtering")
    return grid


def merge_one(shot, cfg, out_dir):
    """Write ``<out_dir>/<shot>.h5``; a missing raw file raises naming it."""
    dcs_file = raw.dcs_path(cfg.dcs_dir, shot)
    gmag_file = raw.gmag_path(cfg.gmag_dir, shot)
    for path in (dcs_file, gmag_file):
        if not path.is_file():
            raise FileNotFoundError(f"shot {shot}: raw file missing: {path}")
    archive = raw.read_dcs(dcs_file, cfg.ip_scope)
    if archive.time is None or archive.time.size < 2:
        raise ValueError(f"shot {shot}: {dcs_file} has no {cfg.ip_scope} time axis")
    gmag = raw.read_gmag(gmag_file, cfg.gmag_signals())
    target = f"targets/{cfg.target.node}"
    if target not in gmag.signals:
        raise ValueError(f"shot {shot}: {gmag_file} has no usable {target} + {target}_time")
    grid = native_grid(gmag.signals[target][0], archive.time)
    ref, act = cfg.dcs_columns["ref"], cfg.dcs_columns["actual"]
    with h5py.File(pathlib.Path(out_dir) / f"{int(shot)}.h5", "w") as hf:
        for key, value in gmag.attrs.items():
            hf.attrs[key] = value
        hf.attrs["time_base"] = "ignitron"
        hf.attrs["grid_source"] = "gmag"
        hf.attrs["grid_n"] = grid.size
        hf.create_dataset("time", data=grid)
        for scope in cfg.dcs_scopes():
            values = archive.scopes.get(scope)
            if (values is None or values.shape[0] != archive.time.size
                    or values.shape[1] <= max(ref, act)):
                continue    # absent: its X column becomes NaN; a PF/Ip absence fails build
            both = resample(grid, archive.time, np.stack([values[:, ref], values[:, act]]))
            hf.create_dataset(f"dcs/{scope}/ref", data=both[0])
            hf.create_dataset(f"dcs/{scope}/actual", data=both[1])
        for name, (ts, values) in gmag.signals.items():
            hf.create_dataset(name, data=resample(grid, ts, values))
    return {"shot": int(shot), "grid_n": int(grid.size)}


def run_merge(cfg, workers=1, overwrite=False):
    """Merge every selected shot and publish ``cfg.merged_dir``."""
    shots = selected_shots(cfg.selection_dir)
    if not shots:
        raise StageError(f"merge: {cfg.selection_dir / 'shots.csv'} selects no shot")
    check_absent(cfg.merged_dir, "merge", overwrite)
    shutil.rmtree(cfg.merged_dir, ignore_errors=True)
    cfg.merged_dir.mkdir(parents=True)
    results = run_shots("merge", merge_one, shots, (cfg, cfg.merged_dir), workers)
    print(f"merge: {len(results)} shots, {sum(r['grid_n'] for r in results)} grid "
          f"samples -> {cfg.merged_dir}")
    return cfg.merged_dir
