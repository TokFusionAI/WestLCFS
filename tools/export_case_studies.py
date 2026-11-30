"""Export per-slice predictions for representative held-out test discharges
(#58317 and #58412) used in Figure 4 (``results_case_studies.pdf``).

Usage:
    python tools/export_case_studies.py --device cuda
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.model.artifact import load_artifact, model_config_of  # noqa: E402
from src.model.geometry import gmag_parts, lcfs_contour  # noqa: E402
from src.model.metrics import _contour_geometry, point_to_closed_polyline  # noqa: E402
from src.model.predict import DEVICE_CHOICES, predict_artifact, resolve_device  # noqa: E402

DEFAULT_ARTIFACT = REPO_ROOT / "ProjDB/runs/wreg_13ch_ft_huber/s1/artifact.pt"
DEFAULT_NPZ = REPO_ROOT / "ProjDB/datasets/NpzGeom"
DEFAULT_OUT = REPO_ROOT / "ProjDB/analysis/case_study_preds.npz"
CASE_SHOTS = (58317, 58412)


def export_cases(artifact_path: pathlib.Path, npz_dir: pathlib.Path, out_npz: pathlib.Path,
                 device: str = "cpu", shots: tuple[int, ...] = CASE_SHOTS) -> None:
    art = load_artifact(artifact_path)
    cfg = model_config_of(art)
    preds, dataset = predict_artifact(art, shots, npz_dir, device=device)
    payload = {}
    for shot in shots:
        sp = preds[shot]
        rows = sp.row_index
        with np.load(npz_dir / f"{shot}.npz") as d:
            bnd_true = d["bnd_RZ"][rows].astype(np.float64)
            pole_true = d["pole"][rows].astype(np.float64)
            xp_true = d["xpoints"][rows].astype(np.float64)
            ct_true = d["contact"][rows].astype(np.float64)
            beli = d["S"][rows, 0].astype(np.float64)
        series = dict(dataset.series)[shot]
        shift = series.features[rows, -1].astype(np.float64)
        tgt = series.target[rows]
        _, _, _, tgt_onehot = gmag_parts(tgt, cfg.n_rho)
        anchor_true = tgt_onehot.argmax(-1).astype(np.int64)

        bnd_pred = lcfs_contour(sp.prediction, cfg.n_rho, layout=cfg.lcfs_layout)
        _radii_p, pole_p, cand_p, logits_p = gmag_parts(sp.prediction, cfg.n_rho)
        anchor_pred = logits_p.argmax(-1).astype(np.int64)

        n = len(rows)
        sym_mm = np.empty(n, dtype=np.float32)
        area_t = np.empty(n, dtype=np.float32)
        area_p = np.empty(n, dtype=np.float32)
        kappa_t = np.empty(n, dtype=np.float32)
        kappa_p = np.empty(n, dtype=np.float32)
        cent_t = np.empty((n, 2), dtype=np.float32)
        cent_p = np.empty((n, 2), dtype=np.float32)

        for i in range(n):
            d_pt = point_to_closed_polyline(bnd_pred[i], bnd_true[i]).mean()
            d_tp = point_to_closed_polyline(bnd_true[i], bnd_pred[i]).mean()
            sym_mm[i] = 0.5 * (d_pt + d_tp) * 1e3
            at, ct_c, kt, _, _ = _contour_geometry(bnd_true[i])
            ap, cp_c, kp, _, _ = _contour_geometry(bnd_pred[i])
            area_t[i], area_p[i] = at, ap
            kappa_t[i], kappa_p[i] = kt, kp
            cent_t[i], cent_p[i] = ct_c, cp_c

        p = f"s{shot}_"
        payload[p + "time"] = sp.timestamp.astype(np.float64)
        payload[p + "bnd_true"] = bnd_true.astype(np.float32)
        payload[p + "bnd_pred"] = bnd_pred.astype(np.float32)
        payload[p + "pole_true"] = pole_true.astype(np.float32)
        payload[p + "pole_pred"] = pole_p.astype(np.float32)
        payload[p + "xp_true"] = xp_true.astype(np.float32)
        payload[p + "ct_true"] = ct_true.astype(np.float32)
        payload[p + "cand_pred"] = cand_p.astype(np.float32)
        payload[p + "anchor_true"] = anchor_true
        payload[p + "anchor_pred"] = anchor_pred
        payload[p + "sym_mm"] = sym_mm
        payload[p + "area_true"] = area_t
        payload[p + "area_pred"] = area_p
        payload[p + "kappa_true"] = kappa_t
        payload[p + "kappa_pred"] = kappa_p
        payload[p + "cent_true"] = cent_t
        payload[p + "cent_pred"] = cent_p
        payload[p + "shift"] = shift.astype(np.float32)
        payload[p + "beli"] = beli.astype(np.float32)
        print(
            f"Shot #{shot}: n={n}, mean_sym={sym_mm.mean():.3f} mm, med_sym={np.median(sym_mm):.3f} mm, "
            f"anchor_acc={(anchor_pred == anchor_true).mean()*100:.2f}%"
        )
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **payload)
    print(f"Saved {out_npz}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    ap.add_argument("--npz", default=str(DEFAULT_NPZ))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    args = ap.parse_args(argv)
    device = resolve_device(args.device)
    export_cases(pathlib.Path(args.artifact), pathlib.Path(args.npz), pathlib.Path(args.out), device=device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
