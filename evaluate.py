"""Evaluation: artifact -> per-shot native metrics, report, optional figure,
optional pairing against a baseline per-shot CSV. Outputs only under ProjDB.
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing
import pathlib
import shutil

import numpy as np

from src.model.artifact import load_artifact, model_config_of
from src.model.config import (
    ConfigError, check_run_name, experiment_parts_from_dict, load_experiment,
)
from src.model.geometry import POINT_NAMES, lcfs_contour, uniform_theta
from src.model.metrics import METRIC_COLUMNS, floor_shot, paired_bootstrap, score_shot
from src.model.predict import DEVICE_CHOICES, predict_artifact, resolve_device
from src.model.split import SplitError, load_split

CSV_COLUMNS = ("shot", "n_slices") + METRIC_COLUMNS + ("floor_mean_symmetric_mm",)
HIT_MM, SIDE_R = 10.0, 2.4


def point_columns_for(points):
    """Per-point columns added to ``per_shot.csv``."""
    cols = tuple(c for n in points for c in (f"{n}_mm", f"{n}_hit10", f"{n}_n"))
    cols += ("contact_side_acc",) if "contact" in points else ()
    return cols


def point_errors(prediction, truth, real, n_lcfs, points=POINT_NAMES):
    """Per configured point ``{name}_mm``, ``{name}_hit10``, ``{name}_n``,
    plus ``contact_side_acc`` for the contact point."""
    row = {}
    P, T = np.asarray(prediction, float), np.asarray(truth, float)
    for k, name in enumerate(points):
        c = slice(n_lcfs + 2 * k, n_lcfs + 2 * k + 2)
        p, t = P[real[:, k], c], T[real[:, k], c]
        d = np.linalg.norm(p - t, axis=1) * 1e3
        row[f"{name}_mm"] = float(d.mean()) if d.size else float("nan")
        row[f"{name}_hit10"] = float((d <= HIT_MM).mean()) if d.size else float("nan")
        row[f"{name}_n"] = int(d.size)
        if name == "contact":
            row["contact_side_acc"] = (float(((p[:, 0] < SIDE_R) == (t[:, 0] < SIDE_R)).mean())
                                       if d.size else float("nan"))
    return row


def read_baseline(path, shots):
    with open(path, newline="") as stream:
        table = {int(r["shot"]): float(r["mean_symmetric_mm"])
                 for r in csv.DictReader(stream)}
    missing = [s for s in shots if s not in table]
    if missing:
        raise ValueError(f"baseline {path} is missing test shot(s) {missing}")
    return {s: table[s] for s in shots}


def _fmt(x):
    return format(x, ".17g") if isinstance(x, float) else str(x)


def _score_task(task):
    (shot, prediction, truth, bnd, theta, target_mean, target_std, real, points,
     layout) = task
    n_lcfs = len(theta) + 2
    try:
        pc = tc = None
        if layout == "gmag":
            pc = lcfs_contour(prediction, len(theta), layout)
            tc = lcfs_contour(truth, len(theta), layout)
        row, per_slice = score_shot(prediction[:, :n_lcfs], truth[:, :n_lcfs], bnd,
                                    theta, target_mean[:n_lcfs], target_std[:n_lcfs], pc)
        row["floor_mean_symmetric_mm"] = floor_shot(
            truth[:, :n_lcfs], bnd, theta, tc)["mean_symmetric_mm"]
        if layout == "gmag":
            k = len(points)
            said = prediction[:, n_lcfs + 2 * k:n_lcfs + 3 * k].argmax(1)
            true = truth[:, n_lcfs + 2 * k:n_lcfs + 3 * k].argmax(1)
            row["anchor_acc"] = float((said == true).mean()) if len(true) else float("nan")
        if real is not None:
            row.update(point_errors(prediction, truth, real, n_lcfs, points))
    except Exception as exc:
        try:
            named = type(exc)(f"shot {shot}: {exc}")
        except Exception:
            named = RuntimeError(f"shot {shot}: {type(exc).__name__}: {exc}")
        raise named from exc
    row["shot"] = shot
    return row, per_slice


def _score_tasks(preds, series, npz_dir, theta, norm, points=(), layout="uniform"):
    for shot in sorted(preds):
        p = preds[shot]
        with np.load(pathlib.Path(npz_dir) / f"{shot}.npz") as d:
            bnd = np.asarray(d["bnd_RZ"], np.float64)[p.row_index]
        real = getattr(series[shot], "point_real", None)
        yield (shot, p.prediction, series[shot].target[p.row_index], bnd, theta,
               np.asarray(norm["target_mean"]), np.asarray(norm["target_std"]),
               None if real is None else real[p.row_index], tuple(points),
               layout)


def score_shots(preds, series, npz_dir, theta, norm, workers=1, points=(),
                layout="uniform"):
    """``[(row, per_slice_mm)]`` in ascending shot order."""
    tasks = _score_tasks(preds, series, npz_dir, theta, norm, points, layout)
    if workers == 1 or len(preds) < 2:
        return [_score_task(task) for task in tasks]
    context = multiprocessing.get_context("spawn")
    with context.Pool(processes=min(workers, len(preds))) as pool:
        return list(pool.imap(_score_task, tasks))


def evaluate_artifact(artifact_path, *, split, npz_dir, eval_cfg, out_dir,
                      baseline_csv=None, overwrite=False, figures=False, shots=None,
                      device="cpu", workers=1):
    if int(workers) < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    out_dir = pathlib.Path(out_dir)
    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"{out_dir} already exists (pass --overwrite to replace)")
        shutil.rmtree(out_dir)
    art = load_artifact(artifact_path)
    cfg = model_config_of(art)
    shots = [int(s) for s in (split.test if shots is None else shots)]
    baseline = None if baseline_csv is None else read_baseline(baseline_csv, shots)
    preds, dataset = predict_artifact(art, shots, npz_dir, device=device)
    theta = uniform_theta(cfg.n_rho)
    series = dict(dataset.series)
    rows = [row for row, _per_slice in score_shots(
        preds, series, npz_dir, theta, art["normalization"], int(workers), cfg.points,
        cfg.lcfs_layout)]
    columns = (CSV_COLUMNS + point_columns_for(cfg.points)
               + (("anchor_acc",) if cfg.anchor else ()))
    out_dir.mkdir(parents=True)
    with open(out_dir / "per_shot.csv", "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_fmt(row[c]) for c in columns])
    paired = None
    if baseline is not None:
        diffs = np.array([r["mean_symmetric_mm"] - baseline[r["shot"]] for r in rows])
        paired = (paired_bootstrap(diffs, eval_cfg.bootstrap_resamples,
                                   eval_cfg.bootstrap_seed),
                  int((diffs < 0).sum()), int((diffs > 0).sum()))
    _write_report(out_dir / "report.md", artifact_path, art, cfg, rows, paired,
                  baseline_csv, device)
    if figures:
        _write_figure(out_dir / "figures" / "per_shot_mean_symmetric.png",
                      rows, baseline)
    return out_dir


def _write_report(path, artifact_path, art, cfg, rows, paired, baseline_csv, device):
    ms = np.array([r["mean_symmetric_mm"] for r in rows])
    fl = np.array([r["floor_mean_symmetric_mm"] for r in rows])
    lines = [
        f"# Evaluation — {cfg.name}", "",
        f"- **Artifact:** `{artifact_path}`",
        f"- **Source:** {art['provenance']['source']}",
        f"- **Seeds behind these numbers:** 1 (seed {art['config']['seed']})",
        f"- **n_rho / context:** {cfg.n_rho} / {cfg.context}",
        f"- **Test shots:** {len(rows)}",
        f"- **Device:** {device}", "",
        "## Mean-symmetric distance (mm)", "",
        "| median | mean | min | max | floor median | floor mean |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {np.median(ms):.4f} | {ms.mean():.4f} | {ms.min():.4f} | {ms.max():.4f} "
        f"| {np.median(fl):.4f} | {fl.mean():.4f} |", "",
        "Floors are reported beside model error and never subtracted.", ""]
    if cfg.anchor:
        n = np.array([r["n_slices"] for r in rows])
        acc = np.array([r["anchor_acc"] for r in rows])
        lines += [f"- **Anchor (ray-0 point) class accuracy:** {100 * (acc * n).sum() / n.sum():.2f}% "
                  "of scored slices (lower X-point / upper X-point / contact)", ""]
    if cfg.points:
        contact = "contact" in cfg.points
        lines += [f"## Real X-points{' and contact point' if contact else ''} (mm)", "",
                  "Distance between predicted and true point, over the slices where "
                  "the true point is real (on the LCFS"
                  + ("; the contact point only in limiter configuration" if contact else "")
                  + ").", "",
                  f"| point | real slices | shots | pooled mean | median of shot means "
                  f"| within {HIT_MM:g} mm |",
                  "|---|---:|---:|---:|---:|---:|"]

        def pooled(column, n, has):
            v = np.array([r[column] for r in rows])
            return float((v[has] * n[has]).sum() / n[has].sum()) if has.any() else float("nan")

        for name in cfg.points:
            n = np.array([r[f"{name}_n"] for r in rows])
            m = np.array([r[f"{name}_mm"] for r in rows])
            has = n > 0
            median = float(np.median(m[has])) if has.any() else float("nan")
            lines.append(f"| {name} | {int(n.sum())} | {int(has.sum())} "
                         f"| {pooled(f'{name}_mm', n, has):.3f} | {median:.3f} "
                         f"| {100 * pooled(f'{name}_hit10', n, has):.1f}% |")
        lines.append("")
        if "contact" in cfg.points:
            n = np.array([r["contact_n"] for r in rows])
            lines += [f"- **Contact on the right side** (inboard vs outboard of "
                      f"R = {SIDE_R:g} m): {100 * pooled('contact_side_acc', n, n > 0):.1f}% "
                      "of real contact slices", ""]
    if paired is not None:
        (median, lo, hi), improved, worsened = paired
        lines += ["## Paired against baseline", "",
                  f"- **Baseline:** `{baseline_csv}`",
                  f"- **Paired median Δ (run − baseline):** {median:+.4f} mm, "
                  f"95% CI [{lo:+.4f}, {hi:+.4f}]",
                  f"- **Shots improved / worsened:** {improved} / {worsened}", ""]
    path.write_text("\n".join(lines))


def _write_figure(path, rows, baseline):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    ms = np.array([r["mean_symmetric_mm"] for r in rows])
    fig, ax = plt.subplots(figsize=(5, 4))
    if baseline is None:
        ax.hist(ms, bins=20)
        ax.set_xlabel("per-shot mean-symmetric distance (mm)")
        ax.set_ylabel("shots")
    else:
        b = np.array([baseline[r["shot"]] for r in rows])
        ax.scatter(b, ms, s=10)
        lim = [0, max(b.max(), ms.max()) * 1.05]
        ax.plot(lim, lim, lw=0.8)
        ax.set_xlabel("baseline (mm)")
        ax.set_ylabel("this run (mm)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="evaluate.py",
                                 description="Evaluate one artifact on the test shots.")
    ap.add_argument("artifact")
    ap.add_argument("--experiment",
                    help="experiment YAML (path relative to the repository root) "
                         "whose split, data and eval replace the ones stored in "
                         "the artifact")
    ap.add_argument("--run-name",
                    help="eval directory name under ProjDB/eval; defaults to a "
                         "trained artifact's run name")
    ap.add_argument("--baseline", help="per-shot CSV with shot,mean_symmetric_mm")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--device", choices=DEVICE_CHOICES, default="auto",
                    help="where the model runs: auto (default) is cuda when CUDA "
                         "is available, else cpu")
    ap.add_argument("--workers", type=int, default=1,
                    help="processes scoring the shots (default 1)")
    args = ap.parse_args(argv)
    if args.workers < 1:
        ap.error(f"--workers must be >= 1, got {args.workers}")
    try:
        args.device = resolve_device(args.device)
    except ValueError as exc:
        ap.error(f"--device {args.device}: {exc}")
    if args.run_name is not None:
        try:
            check_run_name(args.run_name, "--run-name")
        except ConfigError as exc:
            ap.error(str(exc))
    return args, ap


def main(argv=None):
    args, parser = parse_args(argv)
    error = parser.error
    art = load_artifact(args.artifact)
    stored = art["config"]["experiment"]
    if args.experiment:
        exp = load_experiment(args.experiment)
        split_ref, data, eval_cfg = exp.split, exp.data, exp.eval
        run_name = args.run_name or str(stored["run_name"])
    else:
        try:
            split_ref, data, eval_cfg, run_name = experiment_parts_from_dict(stored)
        except ConfigError as exc:
            error(f"{args.artifact}: {exc}")
        if not split_ref.path.exists():
            error(f"the split stored in the artifact, {split_ref.path}, does not "
                     "exist; pass --experiment <experiment YAML>")
        run_name = args.run_name or run_name
    split = load_split(split_ref, data.npz)
    trained_on = art["provenance"]["split_sha256"]
    if split.sha256 != trained_on:
        raise SplitError(
            f"{split.path}: SHA-256 {split.sha256} is not the split this "
            f"artifact was trained on (provenance split_sha256 {trained_on})")
    out = evaluate_artifact(
        args.artifact, split=split, npz_dir=data.npz, eval_cfg=eval_cfg,
        out_dir=data.projdb / "eval" / run_name / f"s{art['config']['seed']}",
        baseline_csv=args.baseline, overwrite=args.overwrite,
        figures=args.figures, device=args.device, workers=args.workers)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
