"""Decompose predicted contact-point error on true-limited slices:
normal-to-wall vs. along-wall (geodesic arc length), wall-band compliance,
and 4-region wall confusion (outboard antenna, upper, inboard, lower).
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.data.config import load_data_config  # noqa: E402
from src.data.quality import load_wall  # noqa: E402
from src.model.artifact import load_artifact, model_config_of  # noqa: E402
from src.model.config import ANTENNA_DIR, experiment_parts_from_dict  # noqa: E402
from src.model.geometry import gmag_parts, gmag_targets  # noqa: E402
from src.model.predict import DEVICE_CHOICES, predict_artifact, resolve_device  # noqa: E402
from src.model.split import load_split  # noqa: E402
from src.model.wall import ANTENNA_RETRACTED, ANTENNA_VERTICES, antenna_shift  # noqa: E402

REGIONS = ("outboard_ant", "upper", "inboard", "lower")


def segment_region(seg_idx):
    """Map NICE limiter segment index (0..163) to 4 physical regions:
    0: outboard_ant (0..25), 1: upper (26..74), 2: inboard (75..112), 3: lower (113..163).
    """
    r = np.full(seg_idx.shape, 3, dtype=np.int64)
    r[seg_idx < ANTENNA_VERTICES] = 0
    r[(seg_idx >= ANTENNA_VERTICES) & (seg_idx <= 74)] = 1
    r[(seg_idx >= 75) & (seg_idx <= 112)] = 2
    return r


@torch.no_grad()
def project_to_shifted_wall(pts, wall, shift, device="cuda", chunk=8192):
    """Project ``pts`` (N, 2) m onto each slice's shifted closed wall polygon.

    Returns ``(q (N, 2), dist_m (N,), seg_idx (N,), arc_pos_m (N,), perim_m (N,))``.
    """
    n = len(pts)
    q_out = np.empty((n, 2), np.float64)
    dist_out = np.empty(n, np.float64)
    seg_out = np.empty(n, np.int64)
    arc_out = np.empty(n, np.float64)
    perim_out = np.empty(n, np.float64)

    dev = torch.device(device)
    wall_t = torch.as_tensor(wall, dtype=torch.float32, device=dev)
    moves = torch.zeros(len(wall), dtype=torch.float32, device=dev)
    moves[:ANTENNA_VERTICES] = 1.0

    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        p = torch.as_tensor(pts[s:e], dtype=torch.float32, device=dev)
        sh = torch.as_tensor(shift[s:e], dtype=torch.float32, device=dev)
        wr = wall_t[:, 0][None, :] + sh[:, None] * moves[None, :]
        wz = wall_t[:, 1][None, :].expand_as(wr)
        br = torch.roll(wr, -1, dims=-1)
        bz = torch.roll(wz, -1, dims=-1)
        dr, dz = br - wr, bz - wz
        seg_len2 = dr * dr + dz * dz
        seg_len = torch.sqrt(seg_len2.clamp_min(1e-24))

        u = (((p[:, :1] - wr) * dr + (p[:, 1:2] - wz) * dz) / (seg_len2 + 1e-12)).clamp(0.0, 1.0)
        qr, qz = wr + u * dr, wz + u * dz
        d2 = (qr - p[:, :1]) ** 2 + (qz - p[:, 1:2]) ** 2
        k = d2.argmin(dim=-1)

        idx = torch.arange(e - s, device=dev)
        q_out[s:e, 0] = qr[idx, k].cpu().numpy()
        q_out[s:e, 1] = qz[idx, k].cpu().numpy()
        dist_out[s:e] = torch.sqrt(d2[idx, k].clamp_min(0.0)).cpu().numpy()
        seg_out[s:e] = k.cpu().numpy()

        cum = torch.cumsum(seg_len, dim=-1)
        cum_before = cum - seg_len
        arc_out[s:e] = (cum_before[idx, k] + u[idx, k] * seg_len[idx, k]).cpu().numpy()
        perim_out[s:e] = cum[:, -1].cpu().numpy()

    return q_out, dist_out, seg_out, arc_out, perim_out


def run_seed(run, seed, device, wall):
    art = load_artifact(REPO_ROOT / "ProjDB" / "runs" / run / f"s{seed}" / "artifact.pt")
    cfg = model_config_of(art)
    split_ref, data, _eval, _run = experiment_parts_from_dict(art["config"]["experiment"])
    split = load_split(split_ref, data.npz)
    preds, _dataset = predict_artifact(art, [int(s) for s in split.test], data.npz,
                                       device=device)
    ant_dir = pathlib.Path(data.projdb) / ANTENNA_DIR
    use_gmag_ant = cfg.antenna_input == "gmag"

    all_p_pred, all_p_true, all_shift, all_pred_lim = [], [], [], []
    for shot, p in sorted(preds.items()):
        P = np.asarray(p.prediction, np.float64)
        _radii, _pole, pred_cand, logits = gmag_parts(P, cfg.n_rho)
        pred_anchor = logits.argmax(1)

        with np.load(pathlib.Path(data.npz) / f"{shot}.npz") as d:
            bnd = np.asarray(d["bnd_RZ"], np.float64)[p.row_index]
            true_pole = np.asarray(d["pole"], np.float64)[p.row_index]
            xp = np.asarray(d["xpoints"], np.float64)[p.row_index]
            ct = np.asarray(d["contact"], np.float64)[p.row_index]
            t = np.asarray(d["time"], np.float64)[p.row_index]

        true_cand = np.stack([xp[:, 0:2], xp[:, 2:4], ct], axis=1)
        _r, true_anchor, ok = gmag_targets(bnd, true_pole, true_cand)
        lim = ok & (true_anchor == 2)
        if not lim.any():
            continue

        try:
            sh = antenna_shift(ant_dir / f"{int(shot)}.h5", t, wall, gmag=use_gmag_ant)
        except OSError:
            sh = None
        if sh is None:
            sh = np.full(len(t), ANTENNA_RETRACTED, np.float32)

        all_p_pred.append(pred_cand[lim, 2])
        all_p_true.append(ct[lim])
        all_shift.append(np.asarray(sh, np.float64)[lim])
        all_pred_lim.append(pred_anchor[lim] == 2)

    p_pred = np.concatenate(all_p_pred, axis=0)
    p_true = np.concatenate(all_p_true, axis=0)
    shift = np.concatenate(all_shift, axis=0)
    pred_lim = np.concatenate(all_pred_lim, axis=0)

    q_pred, dw_pred, seg_pred, arc_pred, perim = project_to_shifted_wall(
        p_pred, wall, shift, device=device)
    q_true, dw_true, seg_true, arc_true, _ = project_to_shifted_wall(
        p_true, wall, shift, device=device)

    err_total = np.linalg.norm(p_pred - p_true, axis=-1) * 1e3
    err_chord = np.linalg.norm(q_pred - q_true, axis=-1) * 1e3
    d_arc = np.abs(arc_pred - arc_true)
    err_arc = np.minimum(d_arc, perim - d_arc) * 1e3
    dw_pred_mm = dw_pred * 1e3
    dw_true_mm = dw_true * 1e3

    reg_true = segment_region(seg_true)
    reg_pred = segment_region(seg_pred)
    same_reg = reg_true == reg_pred
    conf = np.zeros((4, 4), np.int64)
    for t_r in range(4):
        for p_r in range(4):
            conf[t_r, p_r] = int(np.sum((reg_true == t_r) & (reg_pred == p_r)))

    def stats(arr):
        if len(arr) == 0:
            return (np.nan, np.nan, np.nan, np.nan)
        return (float(np.median(arr)), float(np.mean(arr)),
                float(np.percentile(arr, 90)), float(np.max(arr)))

    print(f"\n=== {run} / s{seed} (n_true_limited = {len(p_pred):,}, pred_limited = {pred_lim.sum():,} [{100*pred_lim.mean():.2f}%]) ===")
    for label, arr in [
        ("total |p_pred - p_true| (mm)", err_total),
        ("wall-chord |q_pred - q_true| (mm)", err_chord),
        ("along-wall arc length (mm)", err_arc),
        ("pred dist to wall (mm)", dw_pred_mm),
        ("true dist to wall (mm)", dw_true_mm),
    ]:
        med, mn, p90, mx = stats(arr)
        print(f"  {label:34s}: med={med:6.2f}  mean={mn:6.2f}  p90={p90:6.2f}  max={mx:6.2f}")

    gt5 = int((dw_pred_mm > 5.05).sum())
    print(f"  pred dist to wall > 5.05 mm       : {gt5:,} / {len(dw_pred_mm):,} ({100*gt5/len(dw_pred_mm):.4f}%)")
    print(f"  same wall region                  : {same_reg.sum():,} / {len(same_reg):,} ({100*same_reg.mean():.2f}%)")
    for tag, m in [("same-region", same_reg), ("cross-region", ~same_reg),
                   ("pred_anchor==contact", pred_lim), ("pred_anchor!=contact", ~pred_lim)]:
        if m.any():
            tm, tmn, tp90, _ = stats(err_total[m])
            am, amn, ap90, _ = stats(err_arc[m])
            print(f"    {tag:22s} (n={m.sum():7,}): total med/mean/p90 = {tm:6.1f}/{tmn:6.1f}/{tp90:6.1f} mm | arc = {am:6.1f}/{amn:6.1f}/{ap90:6.1f} mm")

    print("  Wall-region confusion (rows=true, cols=pred):")
    print("    " + " " * 14 + "".join(f"{r:>14s}" for r in REGIONS))
    for i, r in enumerate(REGIONS):
        print(f"    {r:14s}" + "".join(f"{conf[i, j]:14,d}" for j in range(4)))

    print("  Per-true-region breakdown:")
    for i, r in enumerate(REGIONS):
        m = reg_true == i
        if not m.any():
            continue
        tm, tmn, tp90, _ = stats(err_total[m])
        am, amn, ap90, _ = stats(err_arc[m])
        r_mae = float(np.mean(np.abs(p_pred[m, 0] - p_true[m, 0])) * 1e3)
        z_mae = float(np.mean(np.abs(p_pred[m, 1] - p_true[m, 1])) * 1e3)
        same_pct = 100.0 * float(same_reg[m].mean())
        print(f"    {r:14s} n={m.sum():7,} ({100*m.mean():5.1f}%) | same_reg={same_pct:5.1f}% | "
              f"total med/mean/p90={tm:5.1f}/{tmn:5.1f}/{tp90:5.1f} | arc={am:5.1f}/{amn:5.1f}/{ap90:5.1f} | "
              f"MAE R/Z={r_mae:5.1f}/{z_mae:5.1f} mm")

    return {
        "n": len(p_pred),
        "err_total_med": float(np.median(err_total)),
        "err_total_mean": float(np.mean(err_total)),
        "err_arc_med": float(np.median(err_arc)),
        "err_arc_mean": float(np.mean(err_arc)),
        "dw_pred_max": float(np.max(dw_pred_mm)),
        "same_reg_pct": 100.0 * float(same_reg.mean()),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default="wreg_13ch_ft_huber")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    args = ap.parse_args(argv)
    device = resolve_device(args.device)
    wall = load_wall(load_data_config().wall_file)
    rows = [run_seed(args.run, s, device, wall) for s in args.seeds]
    print("\n=== 3-seed summary ===")
    for k in ("err_total_med", "err_total_mean", "err_arc_med", "err_arc_mean", "dw_pred_max", "same_reg_pct"):
        vs = [r[k] for r in rows]
        print(f"  {k:16s}: mean={np.mean(vs):.2f}  ({', '.join(f'{v:.2f}' for v in vs)})")


if __name__ == "__main__":
    main()
