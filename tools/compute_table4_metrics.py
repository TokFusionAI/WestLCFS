"""Compute Table 4 test-set singularity localization, 3-class active-anchor
classification, and equilibrium shape-parameter metrics across seeds 0, 1, 2
(and optionally cache per-slice predictions for Figures 5 and 6).

Usage:
    python tools/compute_table4_metrics.py --device cuda \
        --save-cache ProjDB/analysis/test_preds/wreg_13ch_ft_huber
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def shape_params(contours: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorized equilibrium shape parameters of closed contours (N, K, 2) in m."""
    pts = np.asarray(contours, np.float64)
    nxt = np.roll(pts, -1, axis=1)
    cross = pts[..., 0] * nxt[..., 1] - nxt[..., 0] * pts[..., 1]
    area = 0.5 * cross.sum(axis=1)
    cr = ((pts[..., 0] + nxt[..., 0]) * cross).sum(axis=1) / (6.0 * area)

    rmin, rmax = pts[..., 0].min(axis=1), pts[..., 0].max(axis=1)
    zmin, zmax = pts[..., 1].min(axis=1), pts[..., 1].max(axis=1)
    width = np.maximum(rmax - rmin, 1e-12)
    height = np.maximum(zmax - zmin, 1e-12)

    a_minor = 0.5 * width
    b_minor = 0.5 * height
    kappa = height / width

    rows = np.arange(len(pts))
    r_top = pts[rows, pts[..., 1].argmax(axis=1), 0]
    r_bot = pts[rows, pts[..., 1].argmin(axis=1), 0]

    delta_u = (cr - r_top) / a_minor
    delta_l = (cr - r_bot) / a_minor
    delta_avg = 0.5 * (delta_u + delta_l)

    r_geo = 0.5 * (rmax + rmin)
    delta_avg_geo = 0.5 * (((r_geo - r_top) / a_minor) + ((r_geo - r_bot) / a_minor))

    return {
        "a": a_minor,
        "b": b_minor,
        "kappa": kappa,
        "delta_avg": delta_avg,
        "delta_avg_geo": delta_avg_geo,
        "delta_u": delta_u,
        "delta_l": delta_l,
    }


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 2:
        return float("nan")
    x = x - x.mean()
    y = y - y.mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 0 else float("nan")


def summarize_param(
    pred_list: list[np.ndarray],
    true_list: list[np.ndarray],
    *,
    abs_scale: float = 1.0,
    min_abs_true: float = 1e-12,
) -> dict[str, float]:
    pred = np.concatenate(pred_list)
    true = np.concatenate(true_list)
    finite = np.isfinite(pred) & np.isfinite(true)

    abs_err_all = np.abs(pred[finite] - true[finite]) * abs_scale
    shot_maes = [
        float(np.mean(np.abs(p - t) * abs_scale))
        for p, t in zip(pred_list, true_list)
        if len(p) > 0
    ]

    mask = finite & (np.abs(true) > min_abs_true)
    rel_pct = 100.0 * np.abs(pred[mask] - true[mask]) / np.abs(true[mask])
    srel_pct = 100.0 * (pred[mask] - true[mask]) / np.abs(true[mask])

    return {
        "n_total": int(finite.sum()),
        "n_rel_masked": int(mask.sum()),
        "frac_rel_masked": float(mask.sum() / max(int(finite.sum()), 1)),
        "rel_mean_pct": float(rel_pct.mean()),
        "rel_std_pct": float(rel_pct.std(ddof=0)),
        "rel_median_pct": float(np.median(rel_pct)),
        "rel_p95_pct": float(np.percentile(rel_pct, 95)),
        "signed_rel_mean_pct": float(srel_pct.mean()),
        "signed_rel_std_pct": float(srel_pct.std(ddof=0)),
        "abs_mae": float(abs_err_all.mean()),
        "abs_std": float(abs_err_all.std(ddof=0)),
        "abs_median": float(np.median(abs_err_all)),
        "abs_shot_median_of_mae": float(np.median(shot_maes)),
        "pearson_r": pearson_r(pred[finite], true[finite]),
    }


def _score_per_shot(
    per_shot_iter,
    *,
    seed: int,
    n_shots: int,
    n_rho: int,
    lcfs_layout: str,
    points: tuple[str, ...],
    has_anchor: bool,
) -> dict:
    from src.model.geometry import lcfs_contour

    n_lcfs = int(n_rho) + 2
    k_pts = len(points)
    keys = ("a", "b", "kappa", "delta_avg", "delta_avg_geo", "delta_l", "delta_u")
    pred_lists = {k: [] for k in keys}
    true_lists = {k: [] for k in keys}

    anc_correct = 0
    anc_total = 0
    anc_cm = np.zeros((k_pts, k_pts), dtype=np.int64)
    pt_dists = {name: [] for name in points}

    for P, T, bnd, real_m in per_shot_iter:
        pc = lcfs_contour(P, n_rho, lcfs_layout)
        ps = shape_params(pc)
        ts = shape_params(bnd)
        for k in keys:
            pred_lists[k].append(ps[k])
            true_lists[k].append(ts[k])

        if has_anchor:
            said = P[:, n_lcfs + 2 * k_pts : n_lcfs + 3 * k_pts].argmax(axis=1)
            true_a = T[:, n_lcfs + 2 * k_pts : n_lcfs + 3 * k_pts].argmax(axis=1)
            anc_correct += int((said == true_a).sum())
            anc_total += int(len(true_a))
            np.add.at(anc_cm, (true_a, said), 1)

        if real_m is not None and points:
            for idx, name in enumerate(points):
                m = real_m[:, idx]
                if m.any():
                    c = slice(n_lcfs + 2 * idx, n_lcfs + 2 * idx + 2)
                    d_mm = np.linalg.norm(P[m, c] - T[m, c], axis=1) * 1e3
                    pt_dists[name].append(d_mm)

    metrics = {
        "a": summarize_param(pred_lists["a"], true_lists["a"], abs_scale=1000.0, min_abs_true=1e-12),
        "b": summarize_param(pred_lists["b"], true_lists["b"], abs_scale=1000.0, min_abs_true=1e-12),
        "kappa": summarize_param(pred_lists["kappa"], true_lists["kappa"], abs_scale=1.0, min_abs_true=1e-12),
        "delta_avg_0p05": summarize_param(
            pred_lists["delta_avg"], true_lists["delta_avg"], abs_scale=1.0, min_abs_true=0.05
        ),
        "delta_avg_0p10": summarize_param(
            pred_lists["delta_avg"], true_lists["delta_avg"], abs_scale=1.0, min_abs_true=0.10
        ),
        "delta_avg_geo_0p05": summarize_param(
            pred_lists["delta_avg_geo"], true_lists["delta_avg_geo"], abs_scale=1.0, min_abs_true=0.05
        ),
        "delta_l_0p05": summarize_param(
            pred_lists["delta_l"], true_lists["delta_l"], abs_scale=1.0, min_abs_true=0.05
        ),
        "delta_l_0p10": summarize_param(
            pred_lists["delta_l"], true_lists["delta_l"], abs_scale=1.0, min_abs_true=0.10
        ),
        "delta_u_0p05": summarize_param(
            pred_lists["delta_u"], true_lists["delta_u"], abs_scale=1.0, min_abs_true=0.05
        ),
        "delta_u_0p10": summarize_param(
            pred_lists["delta_u"], true_lists["delta_u"], abs_scale=1.0, min_abs_true=0.10
        ),
    }

    pts_summary = {}
    for name, arrs in pt_dists.items():
        if arrs:
            d = np.concatenate(arrs)
            pts_summary[name] = {
                "n": int(d.size),
                "mean_mm": float(d.mean()),
                "median_mm": float(np.median(d)),
                "hit10_pct": float(100.0 * (d <= 10.0).mean()),
            }

    anchor_cls = {}
    f1s, supports = [], []
    for idx, name in enumerate(points):
        tp = int(anc_cm[idx, idx])
        fp = int(anc_cm[:, idx].sum() - tp)
        fn = int(anc_cm[idx, :].sum() - tp)
        sup = tp + fn
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
        anchor_cls[name] = {
            "support": sup,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
        }
        f1s.append(f1)
        supports.append(sup)
    tot_sup = max(sum(supports), 1)
    anchor_macro_f1 = float(np.mean(f1s)) if f1s else float("nan")
    anchor_weighted_f1 = float(sum(f * s for f, s in zip(f1s, supports)) / tot_sup)

    return {
        "seed": seed,
        "n_shots": n_shots,
        "n_slices": anc_total,
        "anchor_acc_pct": float(100.0 * anc_correct / max(anc_total, 1)),
        "anchor_macro_f1": anchor_macro_f1,
        "anchor_weighted_f1": anchor_weighted_f1,
        "anchor_cm": anc_cm.tolist(),
        "anchor_classes": anchor_cls,
        "shape": metrics,
        "points": pts_summary,
    }


def evaluate_seed(
    run: str,
    seed: int,
    device: str,
    npz_override: str | None = None,
    save_cache: pathlib.Path | None = None,
) -> dict:
    from src.model.artifact import load_artifact, model_config_of
    from src.model.config import experiment_parts_from_dict
    from src.model.predict import predict_artifact
    from src.model.split import load_split

    art_path = REPO_ROOT / "ProjDB" / "runs" / run / f"s{seed}" / "artifact.pt"
    art = load_artifact(art_path)
    cfg = model_config_of(art)
    split_ref, data, _eval, _run = experiment_parts_from_dict(art["config"]["experiment"])
    npz_dir = pathlib.Path(npz_override) if npz_override else pathlib.Path(data.npz)
    split = load_split(split_ref, npz_dir)
    shots = [int(s) for s in split.test]

    preds, dataset = predict_artifact(art, shots, npz_dir, device=device)
    series = dict(dataset.series)
    points = tuple(cfg.points)

    shot_rows = []
    cache_P, cache_T, cache_bnd, cache_real, cache_time, cache_sid = [], [], [], [], [], []
    sorted_shots = sorted(preds)
    shot_offsets = [0]

    for shot in sorted_shots:
        p = preds[shot]
        P = np.asarray(p.prediction, np.float64)
        T = np.asarray(series[shot].target, np.float64)[p.row_index]
        with np.load(npz_dir / f"{shot}.npz") as d:
            bnd = np.asarray(d["bnd_RZ"], np.float64)[p.row_index]
        real = getattr(series[shot], "point_real", None)
        real_m = np.asarray(real, bool)[p.row_index] if (real is not None and points) else None
        shot_rows.append((P, T, bnd, real_m))
        if save_cache is not None:
            cache_P.append(P.astype(np.float32))
            shot_offsets.append(shot_offsets[-1] + len(P))
            if not (save_cache / "truth.npz").exists():
                cache_T.append(T.astype(np.float32))
                cache_bnd.append(bnd.astype(np.float32))
                cache_real.append(
                    real_m if real_m is not None else np.zeros((len(P), len(points)), dtype=bool)
                )
                cache_time.append(np.asarray(p.timestamp, np.float32))
                cache_sid.append(np.full(len(P), shot, dtype=np.int32))

    if save_cache is not None:
        save_cache.mkdir(parents=True, exist_ok=True)
        np.savez(save_cache / f"s{seed}.npz", pred=np.concatenate(cache_P, axis=0))
        if not (save_cache / "truth.npz").exists():
            np.savez(
                save_cache / "truth.npz",
                bnd_true=np.concatenate(cache_bnd, axis=0),
                target=np.concatenate(cache_T, axis=0),
                point_real=np.concatenate(cache_real, axis=0),
                time=np.concatenate(cache_time, axis=0),
                shot_id=np.concatenate(cache_sid, axis=0),
            )
        if not (save_cache / "meta.json").exists():
            with open(save_cache / "meta.json", "w") as f:
                json.dump(
                    {
                        "run": run,
                        "n_rho": int(cfg.n_rho),
                        "lcfs_layout": str(cfg.lcfs_layout),
                        "points": list(points),
                        "anchor": bool(cfg.anchor),
                        "shots": sorted_shots,
                        "shot_offsets": shot_offsets,
                        "n_slices": shot_offsets[-1],
                    },
                    f,
                    indent=2,
                )

    return _score_per_shot(
        shot_rows,
        seed=seed,
        n_shots=len(shots),
        n_rho=cfg.n_rho,
        lcfs_layout=cfg.lcfs_layout,
        points=points,
        has_anchor=bool(cfg.anchor),
    )


def evaluate_seed_from_cache(cache_dir: pathlib.Path, seed: int) -> dict:
    with open(cache_dir / "meta.json") as f:
        meta = json.load(f)
    offsets = meta["shot_offsets"]
    points = tuple(meta["points"])
    with np.load(cache_dir / "truth.npz") as tr, np.load(cache_dir / f"s{seed}.npz") as pr:
        P_all = np.asarray(pr["pred"], np.float64)
        T_all = np.asarray(tr["target"], np.float64)
        bnd_all = np.asarray(tr["bnd_true"], np.float64)
        real_all = np.asarray(tr["point_real"], bool)

    shot_rows = (
        (
            P_all[offsets[i] : offsets[i + 1]],
            T_all[offsets[i] : offsets[i + 1]],
            bnd_all[offsets[i] : offsets[i + 1]],
            real_all[offsets[i] : offsets[i + 1]] if points else None,
        )
        for i in range(len(meta["shots"]))
    )
    return _score_per_shot(
        shot_rows,
        seed=seed,
        n_shots=len(meta["shots"]),
        n_rho=int(meta["n_rho"]),
        lcfs_layout=str(meta["lcfs_layout"]),
        points=points,
        has_anchor=bool(meta["anchor"]),
    )


def aggregate_seeds(seed_results: list[dict]) -> dict:
    out = {"shape": {}, "points": {}, "anchor_classes": {}}
    ddof = 1 if len(seed_results) > 1 else 0
    anc = np.array([r["anchor_acc_pct"] for r in seed_results])
    out["anchor_acc_pct"] = {"mean": float(anc.mean()), "std": float(anc.std(ddof=ddof))}
    mf1 = np.array([r["anchor_macro_f1"] for r in seed_results])
    wf1 = np.array([r["anchor_weighted_f1"] for r in seed_results])
    out["anchor_macro_f1"] = {"mean": float(mf1.mean()), "std": float(mf1.std(ddof=ddof))}
    out["anchor_weighted_f1"] = {"mean": float(wf1.mean()), "std": float(wf1.std(ddof=ddof))}
    for name in seed_results[0]["anchor_classes"]:
        p = np.array([r["anchor_classes"][name]["precision"] for r in seed_results])
        rc = np.array([r["anchor_classes"][name]["recall"] for r in seed_results])
        f1 = np.array([r["anchor_classes"][name]["f1"] for r in seed_results])
        out["anchor_classes"][name] = {
            "support": seed_results[0]["anchor_classes"][name]["support"],
            "precision_mean": float(p.mean()),
            "precision_std": float(p.std(ddof=ddof)),
            "recall_mean": float(rc.mean()),
            "recall_std": float(rc.std(ddof=ddof)),
            "f1_mean": float(f1.mean()),
            "f1_std": float(f1.std(ddof=ddof)),
        }

    shape_keys = list(seed_results[0]["shape"].keys())
    for k in shape_keys:
        mus = np.array([r["shape"][k]["rel_mean_pct"] for r in seed_results])
        sigs = np.array([r["shape"][k]["rel_std_pct"] for r in seed_results])
        meds = np.array([r["shape"][k]["rel_median_pct"] for r in seed_results])
        p95s = np.array([r["shape"][k]["rel_p95_pct"] for r in seed_results])
        maes = np.array([r["shape"][k]["abs_mae"] for r in seed_results])
        medaes = np.array([r["shape"][k]["abs_median"] for r in seed_results])
        shot_meds = np.array([r["shape"][k]["abs_shot_median_of_mae"] for r in seed_results])
        rs = np.array([r["shape"][k]["pearson_r"] for r in seed_results])
        pooled_mu = float(mus.mean())
        pooled_var = float(np.mean(sigs ** 2 + (mus - pooled_mu) ** 2))
        pooled_std = float(np.sqrt(pooled_var))
        out["shape"][k] = {
            "n_total": seed_results[0]["shape"][k]["n_total"],
            "n_rel_masked": seed_results[0]["shape"][k]["n_rel_masked"],
            "frac_rel_masked": seed_results[0]["shape"][k]["frac_rel_masked"],
            "rel_pooled_mean_pct": pooled_mu,
            "rel_pooled_std_pct": pooled_std,
            "rel_seed_mean_of_mu_pct": float(mus.mean()),
            "rel_seed_std_of_mu_pct": float(mus.std(ddof=ddof)),
            "rel_seed_mean_of_sigma_pct": float(sigs.mean()),
            "rel_median_pct_mean": float(meds.mean()),
            "rel_p95_pct_mean": float(p95s.mean()),
            "abs_mae_mean": float(maes.mean()),
            "abs_mae_std": float(maes.std(ddof=ddof)),
            "abs_median_mean": float(medaes.mean()),
            "abs_median_std": float(medaes.std(ddof=ddof)),
            "abs_shot_median_mae_mean": float(shot_meds.mean()),
            "abs_shot_median_mae_std": float(shot_meds.std(ddof=ddof)),
            "pearson_r_mean": float(rs.mean()),
            "pearson_r_std": float(rs.std(ddof=ddof)),
        }

    for name in seed_results[0]["points"]:
        m = np.array([r["points"][name]["mean_mm"] for r in seed_results])
        med = np.array([r["points"][name]["median_mm"] for r in seed_results])
        h10 = np.array([r["points"][name]["hit10_pct"] for r in seed_results])
        out["points"][name] = {
            "n": seed_results[0]["points"][name]["n"],
            "mean_mm_mean": float(m.mean()),
            "mean_mm_std": float(m.std(ddof=ddof)),
            "median_mm_mean": float(med.mean()),
            "median_mm_std": float(med.std(ddof=ddof)),
            "hit10_pct_mean": float(h10.mean()),
            "hit10_pct_std": float(h10.std(ddof=ddof)),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="wreg_13ch_ft_huber")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--npz", default=str(REPO_ROOT / "ProjDB" / "datasets" / "NpzGeom"))
    ap.add_argument(
        "--out",
        default=str(REPO_ROOT / "ProjDB" / "analysis" / "table4_shape_metrics.json"),
    )
    ap.add_argument(
        "--save-cache",
        default=None,
        help="Optional directory to save raw per-slice test predictions and ground truth.",
    )
    ap.add_argument(
        "--from-cache",
        default=None,
        help="Optional cache directory to compute metrics on CPU without model inference.",
    )
    args = ap.parse_args()

    save_cache = pathlib.Path(args.save_cache) if args.save_cache else None
    from_cache = pathlib.Path(args.from_cache) if args.from_cache else None

    if from_cache is None:
        from src.model.predict import resolve_device
        device = resolve_device(args.device)
    else:
        device = "cpu"

    seed_results = []
    for seed in args.seeds:
        if from_cache is not None:
            res = evaluate_seed_from_cache(from_cache, seed)
        else:
            res = evaluate_seed(args.run, seed, device, args.npz, save_cache=save_cache)
        seed_results.append(res)
        print(f"=== Seed {seed} (n_slices={res['n_slices']}, anchor_acc={res['anchor_acc_pct']:.3f}%) ===", flush=True)
        for k, v in res["shape"].items():
            print(
                f"  {k:20s} | rel={v['rel_mean_pct']:.3f} +/- {v['rel_std_pct']:.3f}% "
                f"(med={v['rel_median_pct']:.3f}%, frac={v['frac_rel_masked']:.4f}) | "
                f"abs_mae={v['abs_mae']:.4f}, abs_med={v['abs_median']:.4f}, "
                f"shot_med_mae={v['abs_shot_median_of_mae']:.4f} | r={v['pearson_r']:.4f}",
                flush=True,
            )

    agg = aggregate_seeds(seed_results)
    print("\n=== 3-Seed Aggregated Summary ===", flush=True)
    print(
        f"3-class anchor accuracy: {agg['anchor_acc_pct']['mean']:.3f} +/- {agg['anchor_acc_pct']['std']:.3f}% | "
        f"macro F1: {agg['anchor_macro_f1']['mean']:.4f} +/- {agg['anchor_macro_f1']['std']:.4f} | "
        f"weighted F1: {agg['anchor_weighted_f1']['mean']:.4f} +/- {agg['anchor_weighted_f1']['std']:.4f}",
        flush=True,
    )
    for name, v in agg["anchor_classes"].items():
        print(
            f"  anchor[{name:12s}] (n={v['support']}) | "
            f"P={v['precision_mean']:.4f}+/-{v['precision_std']:.4f}, "
            f"R={v['recall_mean']:.4f}+/-{v['recall_std']:.4f}, "
            f"F1={v['f1_mean']:.4f}+/-{v['f1_std']:.4f}",
            flush=True,
        )
    for name, v in agg["points"].items():
        print(
            f"  {name:20s} (n={v['n']}) | mean={v['mean_mm_mean']:.2f}+/-{v['mean_mm_std']:.2f} mm, "
            f"med={v['median_mm_mean']:.2f}+/-{v['median_mm_std']:.2f} mm, "
            f"hit10={v['hit10_pct_mean']:.2f}+/-{v['hit10_pct_std']:.2f}%",
            flush=True,
        )

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"run": args.run, "seeds": seed_results, "aggregate": agg}, f, indent=2)
    print(f"\nWrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
