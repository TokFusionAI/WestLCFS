"""Summarize paper tables (Tables 2, 4, 5, A1, B1), discretization floor,
and 13-ch vs 12-ch per-shot improvement count from saved ProjDB outputs.

Gracefully skips any table whose input files have not been generated yet.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

BENCHMARK_RUNS = (
    ("360-ray (geom)", "ray360_geom_13ch_ft_huber"),
    ("360-ray (pole)", "ray360_pole_13ch_ft_huber"),
    ("Snapshot ResMLP", "wreg_13ch_mlp_ft_huber"),
    ("Causal LSTM", "wreg_13ch_lstm_ft_huber"),
    ("Causal Transformer (ours)", "wreg_13ch_ft_huber"),
)

ABLATION_RUNS = (
    ("Uncon.", "MSE", "No", "uncon_12ch_mse"),
    ("Uncon.", "MSE", "Yes", "uncon_13ch_mse"),
    ("Uncon.", "Huber", "No", "uncon_12ch_huber"),
    ("Uncon.", "Huber", "Yes", "uncon_13ch_huber"),
    ("Uncon.", "MSE->Huber", "No", "uncon_12ch_ft_huber"),
    ("Uncon.", "MSE->Huber", "Yes", "uncon_13ch_ft_huber"),
    ("5 mm snap", "MSE", "No", "snap5_12ch_mse"),
    ("5 mm snap", "MSE", "Yes", "snap5_13ch_mse"),
    ("5 mm snap", "Huber", "No", "snap5_12ch_huber"),
    ("5 mm snap", "Huber", "Yes", "snap5_13ch_huber"),
    ("5 mm snap", "MSE->Huber", "No", "snap5_12ch_ft_huber"),
    ("5 mm snap", "MSE->Huber", "Yes", "snap5_13ch_ft_huber"),
    ("4-region", "MSE", "No", "wreg_12ch_mse"),
    ("4-region", "MSE", "Yes", "wreg_13ch_mse"),
    ("4-region", "Huber", "No", "wreg_12ch_huber"),
    ("4-region", "Huber", "Yes", "wreg_13ch_huber"),
    ("4-region", "MSE->Huber", "No", "wreg_12ch_ft_huber"),
    ("4-region", "MSE->Huber", "Yes", "wreg_13ch_ft_huber"),
)


def _read_per_shot(path: pathlib.Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _eval_seed_stats(per_shot_path: pathlib.Path) -> dict | None:
    if not per_shot_path.is_file():
        return None
    rows = _read_per_shot(per_shot_path)
    ms = np.array([float(r["mean_symmetric_mm"]) for r in rows])
    p95 = np.array([float(r["p95_mm"]) for r in rows])
    fl = np.array([float(r["floor_mean_symmetric_mm"]) for r in rows])
    out = {
        "med": float(np.median(ms)),
        "mean": float(ms.mean()),
        "p95": float(p95.mean()),
        "max": float(ms.max()),
        "floor_mean": float(fl.mean()),
    }
    if "xpoint_lower_mm" in rows[0]:
        n = np.array([int(r["xpoint_lower_n"]) for r in rows])
        v = np.array([float(r["xpoint_lower_mm"]) for r in rows])
        h = np.array([float(r["xpoint_lower_hit10"]) for r in rows])
        m = n > 0
        out["xpoint_lower_mm"] = float((v[m] * n[m]).sum() / n[m].sum())
        out["xpoint_lower_hit10"] = float(100.0 * (h[m] * n[m]).sum() / n[m].sum())
    if "anchor_acc" in rows[0]:
        n = np.array([int(r["n_slices"]) for r in rows])
        a = np.array([float(r["anchor_acc"]) for r in rows])
        out["anc_acc"] = float(100.0 * (a * n).sum() / n.sum())
    return out


def _parse_contact_breakdown(txt_path: pathlib.Path) -> dict[int, dict]:
    if not txt_path.is_file():
        return {}
    text = txt_path.read_text()
    blocks = re.split(r"=== .+ / s(\d+) ", text)
    out = {}
    for i in range(1, len(blocks), 2):
        seed = int(blocks[i])
        body = blocks[i + 1]
        m_tot = re.search(r"total \|p_pred - p_true\| \(mm\)\s*:\s*med=\s*([\d.]+)\s+mean=\s*([\d.]+)", body)
        m_wall = re.search(r"pred dist to wall \(mm\)\s*:\s*med=\s*[\d.]+\s+mean=\s*[\d.]+\s+p90=\s*[\d.]+\s+max=\s*([\d.]+)", body)
        m_same = re.search(r"same wall region\s*:\s*[\d,]+\s*/\s*[\d,]+\s*\(([\d.]+)%\)", body)
        out[seed] = {
            "ct_med": float(m_tot.group(1)) if m_tot else float("nan"),
            "ct_mean": float(m_tot.group(2)) if m_tot else float("nan"),
            "wall_max": float(m_wall.group(1)) if m_wall else float("nan"),
            "same_reg": float(m_same.group(1)) if m_same else float("nan"),
        }
    return out


def _load_pearson(csv_path: pathlib.Path) -> dict[int, dict]:
    if not csv_path.is_file():
        return {}
    with open(csv_path, newline="") as f:
        return {int(r["seed"]): r for r in csv.DictReader(f)}


def _collect_run_summary(projdb: pathlib.Path, run: str, seeds: tuple[int, ...] = (0, 1, 2)) -> dict | None:
    seed_stats = []
    for s in seeds:
        st = _eval_seed_stats(projdb / "eval" / run / f"s{s}" / "per_shot.csv")
        if st is None:
            return None
        seed_stats.append(st)
    pearson = _load_pearson(projdb / "analysis" / f"pearson_{run}.csv")
    contact = _parse_contact_breakdown(projdb / "analysis" / f"contact_breakdown_{run}.txt")
    ddof = 1 if len(seeds) > 1 else 0

    def agg(vals):
        arr = np.asarray(vals, dtype=np.float64)
        return float(arr.mean()), float(arr.std(ddof=ddof))

    res = {}
    for k in ("med", "mean", "p95", "max", "floor_mean"):
        res[f"{k}_mean"], res[f"{k}_std"] = agg([x[k] for x in seed_stats])
    if all("xpoint_lower_mm" in x for x in seed_stats):
        res["xl_mm"], _ = agg([x["xpoint_lower_mm"] for x in seed_stats])
        res["xl_hit10"], _ = agg([x["xpoint_lower_hit10"] for x in seed_stats])
    if all("anc_acc" in x for x in seed_stats):
        res["anc_acc"], _ = agg([x["anc_acc"] for x in seed_stats])
    if all(s in pearson for s in seeds):
        res["area_r"], _ = agg([float(pearson[s]["area"]) for s in seeds])
        res["lcfs_radius_r"], _ = agg([float(pearson[s]["lcfs_radius"]) for s in seeds])
    if all(s in contact for s in seeds):
        for k in ("ct_med", "ct_mean", "same_reg", "wall_max"):
            res[k], _ = agg([contact[s][k] for s in seeds])
    return res


def summarize_table2(projdb: pathlib.Path) -> None:
    meta_path = projdb / "datasets" / "NpzGeom" / "meta.json"
    if not meta_path.is_file():
        print("[Table 2] skipped (missing datasets/NpzGeom/meta.json)")
        return
    meta = json.loads(meta_path.read_text())
    print("\n=== Table 2: Quality Filters (S0-S8) ===")
    print(f"Kept shots: {meta['n_shots']} | Total slices: {meta['total_slices']:,} | Valid slices: {meta['norm']['n_valid']:,}")
    print(f"Dropped shots (>30% fail): {[d['shot'] for d in meta['filters'].get('dropped_shots', [])]}")
    for code, cnt in meta["filters"]["rejected_by_first_failure"].items():
        print(f"  {code.upper()}: {cnt:,}")


def summarize_table4(projdb: pathlib.Path) -> None:
    t4_path = projdb / "analysis" / "table4_shape_metrics.json"
    if not t4_path.is_file():
        print("\n[Table 4] skipped (missing analysis/table4_shape_metrics.json)")
        return
    d = json.loads(t4_path.read_text())
    agg = d["aggregate"]
    print("\n=== Table 4: Singularity & Anchor Metrics (3-seed mean) ===")
    print(f"  3-class anchor acc: {agg['anchor_acc_pct']['mean']:.2f}% | macro F1: {agg['anchor_macro_f1']['mean']:.4f} | weighted F1: {agg['anchor_weighted_f1']['mean']:.4f}")
    for name in ("xpoint_lower", "xpoint_upper", "contact"):
        p = agg["points"][name]
        c = agg["anchor_classes"][name]
        print(f"  {name:14s} (n={p['n']:,}): mean={p['mean_mm_mean']:.2f} mm, med={p['median_mm_mean']:.2f} mm, <10mm={p['hit10_pct_mean']:.1f}%, recall={100*c['recall_mean']:.2f}%, F1={c['f1_mean']:.4f}")


def summarize_table5(projdb: pathlib.Path) -> None:
    lat_path = projdb / "analysis" / "inference_latency_trt_h200.json"
    if not lat_path.is_file():
        print("\n[Table 5] skipped (missing analysis/inference_latency_trt_h200.json)")
        return
    d = json.loads(lat_path.read_text())
    print(f"\n=== Table 5: Inference Latency ({d.get('device', 'GPU')}) ===")
    for e in d["results"]:
        if e["status"] != "ok":
            continue
        if e["backend"] in ("eager", "tensorrt", "tensorrt_cudagraph") and e["precision"] in ("fp32", "fp16"):
            print(f"  {e['scenario']:15s} {e['backend']:20s} {e['precision']:4s} | med={e['wall_median_ms']:.3f} ms, p99={e['wall_p99_ms']:.3f} ms, d_sym={e['lcfs_sym_mean_mm']:.4f} mm")


def summarize_table_a1(projdb: pathlib.Path, out_dir: pathlib.Path) -> None:
    rows = []
    for label, run in BENCHMARK_RUNS:
        s = _collect_run_summary(projdb, run)
        if s is not None:
            rows.append((label, run, s))
    if not rows:
        print("\n[Table A1] skipped (no benchmark evals found)")
        return
    print("\n=== Table A1: Comparative Benchmarks (3-seed mean +/- std) ===")
    for label, run, s in rows:
        anc = f"{s['anc_acc']:.2f}%" if "anc_acc" in s else "--"
        area_r = f"{s['area_r']:.3f}" if "area_r" in s else "--"
        print(
            f"  {label:28s} | med={s['med_mean']:.2f}+/-{s['med_std']:.2f} | "
            f"mean={s['mean_mean']:.2f}+/-{s['mean_std']:.2f} | "
            f"p95={s['p95_mean']:.2f}+/-{s['p95_std']:.2f} | "
            f"max={s['max_mean']:.2f}+/-{s['max_std']:.2f} | "
            f"area_r={area_r} | xl={s.get('xl_mm', float('nan')):.2f}/{s.get('xl_hit10', float('nan')):.1f}% | anc={anc}"
        )
    out_csv = out_dir / "table_a1_benchmark.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "run", "med_mean", "med_std", "mean_mean", "mean_std",
                    "p95_mean", "p95_std", "max_mean", "max_std", "area_r",
                    "xpoint_lower_mm", "xpoint_lower_hit10", "anc_acc", "floor_mean"])
        for label, run, s in rows:
            w.writerow([label, run, s["med_mean"], s["med_std"], s["mean_mean"], s["mean_std"],
                        s["p95_mean"], s["p95_std"], s["max_mean"], s["max_std"],
                        s.get("area_r", ""), s.get("xl_mm", ""), s.get("xl_hit10", ""),
                        s.get("anc_acc", ""), s["floor_mean"]])


def summarize_table_b1(projdb: pathlib.Path, out_dir: pathlib.Path) -> None:
    rows = []
    for head, loss, beli, run in ABLATION_RUNS:
        s = _collect_run_summary(projdb, run)
        if s is not None:
            rows.append((head, loss, beli, run, s))
    if not rows:
        print("\n[Table B1] skipped (no ablation evals found)")
        return
    print("\n=== Table B1: 3x3x2 Factorial Ablation (3-seed mean) ===")
    for head, loss, beli, run, s in rows:
        print(
            f"  {head:10s} {loss:10s} beli={beli:3s} | "
            f"med/mean={s['med_mean']:.2f}/{s['mean_mean']:.2f} | "
            f"p95/max={s['p95_mean']:.2f}/{s['max_mean']:.2f} | "
            f"area_r={s.get('area_r', float('nan')):.3f} | "
            f"ct={s.get('ct_med', float('nan')):.2f}/{s.get('ct_mean', float('nan')):.2f} | "
            f"same_reg={s.get('same_reg', float('nan')):.1f}% | "
            f"wall_max={s.get('wall_max', float('nan')):.1f}"
        )
    # 13ch vs 12ch win count on final 4-region two-stage model
    p13 = [projdb / "eval" / "wreg_13ch_ft_huber" / f"s{k}" / "per_shot.csv" for k in (0, 1, 2)]
    p12 = [projdb / "eval" / "wreg_12ch_ft_huber" / f"s{k}" / "per_shot.csv" for k in (0, 1, 2)]
    if all(p.is_file() for p in p13 + p12):
        m13 = np.mean([[float(r["mean_symmetric_mm"]) for r in _read_per_shot(p)] for p in p13], axis=0)
        m12 = np.mean([[float(r["mean_symmetric_mm"]) for r in _read_per_shot(p)] for p in p12], axis=0)
        wins = int((m13 < m12).sum())
        print(f"\n  13ch vs 12ch per-shot wins (3-seed mean): {wins}/{len(m13)} ({100*wins/len(m13):.1f}%)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--projdb", default=str(REPO_ROOT / "ProjDB"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "ProjDB" / "analysis"))
    args = ap.parse_args()
    projdb = pathlib.Path(args.projdb)
    out_dir = pathlib.Path(args.out_dir)

    summarize_table2(projdb)
    summarize_table4(projdb)
    summarize_table5(projdb)
    summarize_table_a1(projdb, out_dir)
    summarize_table_b1(projdb, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
