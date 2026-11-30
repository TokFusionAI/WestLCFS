"""Pearson correlation between predicted and true plasma-shape quantities on
the test shots, pooled over every scored slice, for one or more runs and seeds.

    python tools/pearson.py RUN [RUN ...] [--seeds 0 1 2] [--npz DIR]
        [--label NAME ...] [--device auto|cpu|cuda] [--out CSV]
"""
import argparse
import csv
import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

N_RAYS = 64
LCFS = ("lcfs_radius", "lcfs_R", "lcfs_Z", "lcfs_radius_per_ray")
SHAPE = ("centroid_R", "centroid_Z", "minor_radius", "area", "elongation",
         "triangularity_upper", "triangularity_lower")
POINTS = ("xpoint_lower", "xpoint_upper", "contact")
POINT_KEYS = tuple(f"{p}_{c}" for p in POINTS for c in ("R", "Z"))
COLUMNS = ("run", "seed", "slices") + LCFS + SHAPE + POINT_KEYS + tuple(f"{p}_n" for p in POINTS)


def shape_parameters(contours):
    """``{name: (n,)}`` of closed contours ``(n, K, 2)`` m."""
    a = np.asarray(contours, np.float64)
    b = np.roll(a, -1, axis=1)
    cross = a[..., 0] * b[..., 1] - b[..., 0] * a[..., 1]
    area = 0.5 * cross.sum(1)
    cr = ((a[..., 0] + b[..., 0]) * cross).sum(1) / (6.0 * area)
    cz = ((a[..., 1] + b[..., 1]) * cross).sum(1) / (6.0 * area)
    rmin, rmax = a[..., 0].min(1), a[..., 0].max(1)
    width = np.maximum(rmax - rmin, 1e-12)
    rows = np.arange(len(a))
    r_top = a[rows, a[..., 1].argmax(1), 0]
    r_bot = a[rows, a[..., 1].argmin(1), 0]
    return {"centroid_R": cr, "centroid_Z": cz, "minor_radius": 0.5 * width,
            "area": np.abs(area), "elongation": (a[..., 1].max(1) - a[..., 1].min(1)) / width,
            "triangularity_upper": (cr - r_top) / (0.5 * width),
            "triangularity_lower": (cr - r_bot) / (0.5 * width)}


def ray_radii(contours, origin, n_rays=N_RAYS, device="cpu", chunk=2000):
    """``(n, n_rays)`` distance from ``origin`` (n, 2) to the closed contours
    (n, K, 2) along uniform-angle rays: the nearest crossing (NaN if none)."""
    import torch
    th = torch.arange(n_rays, dtype=torch.float64, device=device) * (2 * np.pi / n_rays)
    d = torch.stack([torch.cos(th), torch.sin(th)], -1)
    out = []
    for a in range(0, len(contours), chunk):
        c = torch.as_tensor(contours[a:a + chunk], dtype=torch.float64, device=device)
        o = torch.as_tensor(origin[a:a + chunk], dtype=torch.float64, device=device)
        v = c - o[:, None, :]
        e = torch.roll(c, -1, dims=1) - c
        dx, dy = d[None, :, None, 0], d[None, :, None, 1]
        ex, ey = e[:, None, :, 0], e[:, None, :, 1]
        vx, vy = v[:, None, :, 0], v[:, None, :, 1]
        den = dx * ey - dy * ex
        ok = den.abs() > 1e-12
        sden = torch.where(ok, den, torch.ones_like(den))
        t = (vx * ey - vy * ex) / sden
        u = (vx * dy - vy * dx) / sden
        hit = ok & (t > 0) & (u >= -1e-9) & (u < 1 + 1e-9)
        t = torch.where(hit, t, torch.full_like(t, float("inf"))).min(-1).values
        out.append(torch.where(torch.isfinite(t), t, torch.full_like(t, float("nan"))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, n_rays))


def pearson(x, y):
    """Pearson r of two 1-D arrays over finite pairs; NaN below 2 pairs."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 2:
        return float("nan")
    x, y = x - x.mean(), y - y.mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 0 else float("nan")


def measure(run, seed, device, npz=None, label=None):
    from src.model.artifact import load_artifact, model_config_of
    from src.model.config import experiment_parts_from_dict
    from src.model.geometry import lcfs_contour
    from src.model.predict import predict_artifact
    from src.model.split import load_split

    art = load_artifact(REPO_ROOT / "ProjDB" / "runs" / run / f"s{seed}" / "artifact.pt")
    cfg = model_config_of(art)
    split_ref, data, _eval, _run = experiment_parts_from_dict(art["config"]["experiment"])
    npz = pathlib.Path(npz) if npz else pathlib.Path(data.npz)
    split = load_split(split_ref, npz)
    preds, dataset = predict_artifact(art, [int(s) for s in split.test], npz, device=device)
    series = dict(dataset.series)
    n_lcfs = cfg.n_rho + 2
    pred_shape, true_shape = {k: [] for k in SHAPE}, {k: [] for k in SHAPE}
    pts = {k: ([], []) for k in POINT_KEYS}
    rays = ([], [], [])
    for shot, p in sorted(preds.items()):
        P = np.asarray(p.prediction, np.float64)
        with np.load(npz / f"{shot}.npz") as d:
            bnd = np.asarray(d["bnd_RZ"], np.float64)[p.row_index]
        pc = lcfs_contour(P, cfg.n_rho, cfg.lcfs_layout)
        ts = shape_parameters(bnd)
        for store, s in ((pred_shape, shape_parameters(pc)), (true_shape, ts)):
            for k in SHAPE:
                store[k].append(s[k])
        origin = np.stack([ts["centroid_R"], ts["centroid_Z"]], -1)
        rays[0].append(ray_radii(pc, origin, device=device))
        rays[1].append(ray_radii(bnd, origin, device=device))
        rays[2].append(origin)
        real = getattr(series[shot], "point_real", None)
        if real is None or not cfg.points:
            continue
        T = np.asarray(series[shot].target, np.float64)[p.row_index]
        real = np.asarray(real, bool)[p.row_index]
        for k, name in enumerate(cfg.points):
            m = real[:, k]
            c = n_lcfs + 2 * k
            for j, axis in enumerate("RZ"):
                pts[f"{name}_{axis}"][0].append(P[m, c + j])
                pts[f"{name}_{axis}"][1].append(T[m, c + j])
    cat = lambda v: np.concatenate(v) if v else np.zeros(0)  # noqa: E731
    row = {"run": label or run, "seed": seed, "slices": int(cat(true_shape["area"]).size)}
    rp, rt, o = (cat(v) for v in rays)
    th = np.arange(N_RAYS) * (2 * np.pi / N_RAYS)
    row["lcfs_radius"] = pearson(rp.ravel(), rt.ravel())
    row["lcfs_R"] = pearson((o[:, :1] + rp * np.cos(th)).ravel(), (o[:, :1] + rt * np.cos(th)).ravel())
    row["lcfs_Z"] = pearson((o[:, 1:] + rp * np.sin(th)).ravel(), (o[:, 1:] + rt * np.sin(th)).ravel())
    row["lcfs_radius_per_ray"] = float(np.nanmean([pearson(rp[:, j], rt[:, j]) for j in range(N_RAYS)]))
    for k in SHAPE:
        row[k] = pearson(cat(pred_shape[k]), cat(true_shape[k]))
    for k in POINT_KEYS:
        row[k] = pearson(cat(pts[k][0]), cat(pts[k][1]))
    for name in POINTS:
        row[f"{name}_n"] = int(cat(pts[f"{name}_R"][1]).size)
    return row


def parse_args(argv=None):
    from src.model.predict import DEVICE_CHOICES
    ap = argparse.ArgumentParser(prog="pearson.py", description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--npz", default=None, help="score every run on this NpzGeom directory")
    ap.add_argument("--label", nargs="+", default=None, help="row names, one per run")
    ap.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    ap.add_argument("--out", default=str(REPO_ROOT / "ProjDB" / "analysis" / "pearson.csv"))
    args = ap.parse_args(argv)
    if args.label and len(args.label) != len(args.runs):
        ap.error("--label needs one name per run")
    return args


def main(argv=None):
    from src.model.predict import resolve_device
    args = parse_args(argv)
    device = resolve_device(args.device)
    labels = args.label or args.runs
    rows = []
    for run, label in zip(args.runs, labels):
        for seed in args.seeds:
            rows.append(measure(run, seed, device, args.npz, label))
            r = rows[-1]
            print(f"{label:24s} s{seed}  " + "  ".join(
                f"{k} {r[k]:.4f}" for k in LCFS + SHAPE + POINT_KEYS if np.isfinite(r[k])), flush=True)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
