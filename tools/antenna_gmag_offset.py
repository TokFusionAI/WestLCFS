"""Per-shot radial shift GMAG adds to the antenna-limiter position it reads
(GMAG_POSLPA), measured from GMAG's own contact points.

    python tools/antenna_gmag_offset.py [--out CSV] [--min-slices 20]

From shot 57633 onward, GMAG's outboard contact points sit 6-7 mm outside the
LPA position GMAG reads (``GMAG_POSLPA``). The front is placed with
``src.model.wall.gmag_base_shift`` (POSLPA, else IMAS). For every shot, real
GMAG contact points on limited slices nearer the antenna front than the fixed
wall give signed distances to the front (+ inside, - past it). The shot's
offset is minus their median (mm). Shots with fewer than ``--min-slices``
antenna contacts use the period rule (``PERIOD_OFFSET_MM`` from
``PERIOD_START`` onward except ``PERIOD_EXCEPT``, else 0).

Writes ``--out`` (default ``<datasets>/AntennaOffset/antenna_gmag_offset.csv``):
``shot, offset_mm, source (contacts|period), n_contacts, median_signed_mm``.
"""
import argparse
import csv
import pathlib
import sys

import numpy as np
from matplotlib.path import Path

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.config import load_data_config  # noqa: E402
from src.data.quality import load_wall  # noqa: E402
from src.model.data import point_targets  # noqa: E402
from src.model.wall import (  # noqa: E402
    ANTENNA_OFFSET_FILE, ANTENNA_RETRACTED, ANTENNA_VERTICES as NV, gmag_base_shift,
)

PERIOD_START = 57633
PERIOD_EXCEPT = (57653, 57654, 57655)
PERIOD_OFFSET_MM = 6.4


def segment_distance(p, poly):
    """``(n,)`` distance from points ``p`` (n, 2) to the open polyline ``poly``."""
    a, b = poly[:-1], poly[1:]
    ab = b - a
    u = np.clip(((p[:, None] - a) * ab).sum(-1) / (ab * ab).sum(-1), 0, 1)
    return np.linalg.norm(a + u[..., None] * ab - p[:, None], axis=-1).min(1)


def shot_contacts(npz_path, antenna_h5, wall):
    """Signed distances (m) of the shot's antenna contacts to the front."""
    with np.load(npz_path) as d:
        _, real = point_targets(d["xpoints"], d["contact"], d["bnd_RZ"])
        keep = d["valid"].astype(bool) & real[:, 2].astype(bool)
        p, t = np.asarray(d["contact"][keep], np.float64), np.asarray(d["time"][keep])
    if not len(p):
        return np.zeros(0)
    try:
        shift = gmag_base_shift(antenna_h5, t, wall)
    except OSError:
        shift = None
    shift = (np.full(len(t), ANTENNA_RETRACTED) if shift is None
             else np.asarray(shift, np.float64))
    d_wall = segment_distance(p, wall[NV:])
    signed = np.full(len(p), np.nan)
    for s in np.unique(shift):
        k = shift == s
        front = np.concatenate([wall[-1:], wall[:NV] + [s, 0], wall[NV:NV + 1]])
        d_ant = segment_distance(p[k], front)
        inside = Path(np.concatenate([wall[:NV] + [s, 0], wall[NV:]])).contains_points(p[k])
        signed[k] = np.where(d_ant < d_wall[k], np.where(inside, d_ant, -d_ant), np.nan)
    return signed[np.isfinite(signed)]


def period_offset(shot):
    return PERIOD_OFFSET_MM if shot >= PERIOD_START and shot not in PERIOD_EXCEPT else 0.0


def main(argv=None):
    cfg = load_data_config()
    ap = argparse.ArgumentParser(prog="antenna_gmag_offset.py", description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(cfg.datasets_dir / ANTENNA_OFFSET_FILE))
    ap.add_argument("--min-slices", type=int, default=20)
    args = ap.parse_args(argv)
    wall = load_wall(cfg.wall_file).astype(np.float64)
    antenna_dir = cfg.datasets_dir / "Antenna"
    rows = []
    for npz_path in sorted(cfg.npz_dir.glob("*.npz")):
        shot = int(npz_path.stem)
        signed = shot_contacts(npz_path, antenna_dir / f"{shot}.h5", wall) * 1e3
        med = float(np.median(signed)) if signed.size else float("nan")
        if signed.size >= args.min_slices:
            rows.append((shot, round(-med, 3), "contacts", signed.size, round(med, 3)))
        else:
            rows.append((shot, period_offset(shot), "period", signed.size,
                         round(med, 3) if signed.size else ""))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(("shot", "offset_mm", "source", "n_contacts", "median_signed_mm"))
        w.writerows(rows)
    off = np.array([r[1] for r in rows])
    src = np.array([r[2] for r in rows])
    print(f"wrote {out}: {len(rows)} shots, {np.sum(src == 'contacts')} from contacts, "
          f"{np.sum(src == 'period')} from the period rule; offset mm "
          f"p5/50/95 {np.percentile(off, [5, 50, 95]).round(2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
