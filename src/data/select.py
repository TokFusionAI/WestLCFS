"""Shot selection: per-shot gates and Ip flat-top detection over every raw
shot -> ``selection/shots.csv`` + ``selection/flat_top_segments.csv``.

A shot is selected when its GMAG_BND is non-zero and sampled faster than
``bnd_fs_min_hz``, its DCS record is ``ok`` (>= ``dcs_trunc_min`` samples),
and its Ip flat top is ``ok`` and longer than ``flat_top_min_s``.
"""
from __future__ import annotations

import csv
import math
import pathlib
import shutil
import warnings

import numpy as np

from . import raw
from .common import StageError, check_absent, run_shots

SHOT_COLUMNS = ("shot", "bnd_category", "bnd_fs_hz", "dcs_category",
                "dcs_n_samples", "dcs_fs_hz", "flat_top_flag", "ref_start_index",
                "ref_start_time", "n_segments", "flat_top_start", "flat_top_end",
                "total_flat_top_s", "ip_peak_ka", "status_pass", "flat_top_pass",
                "selected")
SEGMENT_COLUMNS = ("shot", "i_segment", "start", "end", "flag")


def plasma_window(ip_ref, thresh, eps):
    """``(i0, i1)`` bracketing every sample with ``ip_ref > thresh + eps``,
    widened by one sample each side; None when the reference never turns on."""
    ip_ref = np.asarray(ip_ref, float)
    on = np.where(ip_ref > thresh + eps)[0]
    if on.size == 0:
        return None
    return max(int(on[0]) - 1, 0), min(int(on[-1]) + 1, ip_ref.size - 1)


def flat_segments(t, ip_ref, i0, i1, flat_threshold, min_segment_s):
    """Absolute ``(start, end)`` index pairs of flat reference runs in
    ``[i0, i1]``: the slope, normalized by the window's median (the plateau),
    below ``flat_threshold``, lasting longer than ``min_segment_s``."""
    t = np.asarray(t, float)
    ip_ref = np.asarray(ip_ref, float)
    tw, rw = t[i0:i1 + 1], ip_ref[i0:i1 + 1]
    if tw.size < 3:
        return []
    plateau = float(np.median(rw))
    if plateau == 0:
        return []
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.diff(rw) / np.diff(tw) / plateau
    flat = np.where(np.abs(slope) < flat_threshold)[0]
    if flat.size == 0:
        return []
    breaks = np.where(np.diff(flat) != 1)[0]
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [flat.size - 1]))
    segments = []
    for s, e in zip(starts, ends):
        a, b = int(flat[s]), int(flat[e]) + 1
        if tw[b] - tw[a] > min_segment_s:
            segments.append((i0 + a, i0 + b))
    return segments


def refine_flat_top(t, ip_act, segments, q_pct, eps):
    """Per segment, the first and last time the measured Ip reaches the
    segment's ``q_pct`` percentile (minus ``eps``)."""
    t = np.asarray(t, float)
    ip_act = np.asarray(ip_act, float)
    tops = []
    for a, b in segments:
        seg, seg_t = ip_act[a:b + 1], t[a:b + 1]
        if seg.size == 0:
            continue
        q = np.percentile(seg, q_pct)
        hit = np.where(seg >= q - eps)[0]
        if hit.size == 0:
            continue
        tops.append((float(seg_t[hit[0]]), float(seg_t[hit[-1]])))
    return tops


def phase_segments(t, ref, i0, i1, tops):
    """Chronological ramp-up / flat-top / ramp-down tiling of the plasma window."""
    t = np.asarray(t, float)
    ref = np.asarray(ref, float)

    def gap_flag(start, end):
        a = int(np.searchsorted(t, start))
        b = int(np.searchsorted(t, end, "right")) - 1
        rise = ref[b] - ref[a] if b > a else 0.0
        return "ramp-up" if rise > 0 else "ramp-down"

    spans, cursor = [], float(t[i0])
    for start, end in tops:
        if start > cursor:
            spans.append((cursor, float(start), gap_flag(cursor, start)))
        spans.append((float(start), float(end), "flat-top"))
        cursor = float(end)
    if float(t[i1]) > cursor:
        spans.append((cursor, float(t[i1]), gap_flag(cursor, float(t[i1]))))
    return [{"i_segment": k, "start": s, "end": e, "flag": f}
            for k, (s, e, f) in enumerate(spans)]


def _no_flat_top(flag, ip_peak_ka=math.nan):
    return {"flag": flag, "ref_start_index": None, "ref_start_time": math.nan,
            "n_segments": None, "flat_top_start": math.nan, "flat_top_end": math.nan,
            "total_flat_top_s": math.nan, "ip_peak_ka": ip_peak_ka, "segments": []}


def flat_top(t, ref, act, selection):
    """The flat-top verdict of one shot's Ip reference/measured traces."""
    s = selection
    t, ref, act = (np.asarray(a, float).reshape(-1) for a in (t, ref, act))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        peak = float(np.nanmax(np.abs(act))) / 1e3 if act.size else 0.0
    window = plasma_window(ref, s.ref_thresh, s.ref_eps)
    if window is None:
        return _no_flat_top("no_ref", peak)
    i0, i1 = window
    result = dict(_no_flat_top("no_flat", peak), ref_start_index=i0,
                  ref_start_time=float(t[i0]), n_segments=0, total_flat_top_s=0.0)
    segments = flat_segments(t, ref, i0, i1, s.flat_threshold, s.min_segment_s)
    tops = refine_flat_top(t, act, segments, s.q_pct, s.q_eps)
    if not tops:
        return result
    return dict(result, flag="ok", n_segments=len(tops),
                flat_top_start=tops[0][0], flat_top_end=tops[-1][1],
                total_flat_top_s=float(sum(e - b for b, e in tops)),
                segments=phase_segments(t, ref, i0, i1, tops))


def dcs_status(time, trunc_min):
    """``(category, n_samples, fs_hz)`` of a DCS time axis."""
    if time is None:
        return "truncated", 0, math.nan
    n = int(time.size)
    if n < 2:
        return "truncated", n, math.nan
    steps = np.diff(time)
    steps = steps[steps > 0]
    fs = float(1.0 / np.median(steps)) if steps.size else math.nan
    return ("ok" if n >= trunc_min else "truncated"), n, fs


def select_one(shot, cfg):
    """One ``shots.csv`` row and the shot's phase segments. An unreadable
    or missing raw file is recorded as a category rather than raising."""
    s = cfg.selection
    gmag_file = raw.gmag_path(cfg.gmag_dir, shot)
    if gmag_file.is_file():
        bnd_category, bnd_fs = raw.gmag_status(gmag_file, cfg.target.node, s.fs_decimals)
    else:
        bnd_category, bnd_fs = "missing", math.nan
    dcs_category, n_samples, dcs_fs = "missing", 0, math.nan
    ft = _no_flat_top("unreadable")
    dcs_file = raw.dcs_path(cfg.dcs_dir, shot)
    if dcs_file.is_file():
        try:
            archive = raw.read_dcs(dcs_file, cfg.ip_scope)
        except Exception:  # noqa: BLE001 -- unreadable archive is recorded as corrupt
            dcs_category = "corrupt"
        else:
            dcs_category, n_samples, dcs_fs = dcs_status(archive.time, s.dcs_trunc_min)
            ip = archive.scopes.get(cfg.ip_scope)
            ref, act = cfg.dcs_columns["ref"], cfg.dcs_columns["actual"]
            if (archive.time is not None and ip is not None
                    and ip.shape[0] == archive.time.size and ip.shape[1] > max(ref, act)):
                ft = flat_top(archive.time, ip[:, ref], ip[:, act], s)
    status_pass = bool(bnd_category == "nonzero" and bnd_fs > s.bnd_fs_min_hz
                       and dcs_category == "ok")
    flat_top_pass = bool(ft["flag"] == "ok" and ft["total_flat_top_s"] > s.flat_top_min_s)
    row = {"shot": int(shot), "bnd_category": bnd_category, "bnd_fs_hz": bnd_fs,
           "dcs_category": dcs_category, "dcs_n_samples": n_samples, "dcs_fs_hz": dcs_fs,
           "flat_top_flag": ft["flag"], "ref_start_index": ft["ref_start_index"],
           "ref_start_time": ft["ref_start_time"], "n_segments": ft["n_segments"],
           "flat_top_start": ft["flat_top_start"], "flat_top_end": ft["flat_top_end"],
           "total_flat_top_s": ft["total_flat_top_s"], "ip_peak_ka": ft["ip_peak_ka"],
           "status_pass": status_pass, "flat_top_pass": flat_top_pass,
           "selected": status_pass and flat_top_pass}
    return row, [dict(seg, shot=int(shot)) for seg in ft["segments"]]


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (float, np.floating)):
        return "" if math.isnan(value) else repr(float(value))
    return str(value)


def _write_csv(path, columns, rows):
    with open(path, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_cell(row[c]) for c in columns])


def run_select(cfg, workers=1, overwrite=False):
    """Gate every raw shot and publish ``cfg.selection_dir``."""
    shots = raw.raw_shots(cfg.dcs_dir, cfg.gmag_dir)
    if not shots:
        raise StageError(f"select: no raw shots under {cfg.dcs_dir} or {cfg.gmag_dir}")
    check_absent(cfg.selection_dir, "select", overwrite)
    shutil.rmtree(cfg.selection_dir, ignore_errors=True)
    cfg.selection_dir.mkdir(parents=True)
    results = run_shots("select", select_one, shots, (cfg,), workers)
    _write_csv(cfg.selection_dir / "shots.csv", SHOT_COLUMNS, [row for row, _ in results])
    _write_csv(cfg.selection_dir / "flat_top_segments.csv", SEGMENT_COLUMNS,
               [seg for _, segments in results for seg in segments])
    n_selected = sum(row["selected"] for row, _ in results)
    print(f"select: {len(shots)} raw shots, {n_selected} selected -> {cfg.selection_dir}")
    return cfg.selection_dir


def selected_shots(selection_dir):
    """Ascending selected shots from ``<selection_dir>/shots.csv``."""
    path = pathlib.Path(selection_dir) / "shots.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found -- run `python prepare_data.py select` first")
    with open(path, newline="") as stream:
        return sorted(int(r["shot"]) for r in csv.DictReader(stream)
                      if r["selected"] == "True")
