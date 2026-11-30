"""Plot Figure 5 (``results_mae_vs_true_8panel.pdf``): binned MAE vs
ground-truth value for eight equilibrium geometry and shaping parameters,
overlaid on a right-axis log histogram of test time-slice counts.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.model.geometry import lcfs_contour  # noqa: E402
from tools.compute_table4_metrics import shape_params  # noqa: E402

DEFAULT_CACHE_DIR = REPO_ROOT / "ProjDB/analysis/test_preds/wreg_13ch_ft_huber"
SVG_DIR = REPO_ROOT / "ProjDB/figures/case_study"
PDF_DIR = REPO_ROOT / "ProjDB/paper/figs"
QA_DIR = REPO_ROOT / "ProjDB/analysis/figure_qa"

FIG_WIDTH_IN = 183.0 / 25.4
FIG_HEIGHT_IN = 98.0 / 25.4
RASTER_DPI = 600

INK = "black"
MAE_COLOR = "blue"
MAE_REF_COLOR = "red"
HIST_FILL = "lightblue"
HIST_EDGE = "black"

MAE_LW = 0.8
MAE_MS = 1.6
MAE_REF_LW = 0.85
MAE_REF_ALPHA = 0.85
HIST_EDGE_LW = 0.3
HIST_ALPHA = 1.0


def _contour_position_and_area(contours: np.ndarray) -> dict[str, np.ndarray]:
    """Shoelace centroid (R_geom, Z_geom) in m and cross-sectional area |A| in m^2."""
    pts = np.asarray(contours, np.float64)
    nxt = np.roll(pts, -1, axis=1)
    cross = pts[..., 0] * nxt[..., 1] - nxt[..., 0] * pts[..., 1]
    area = 0.5 * cross.sum(axis=1)
    cr = ((pts[..., 0] + nxt[..., 0]) * cross).sum(axis=1) / (6.0 * area)
    cz = ((pts[..., 1] + nxt[..., 1]) * cross).sum(axis=1) / (6.0 * area)
    return {"R_geom": cr, "Z_geom": cz, "area": np.abs(area)}


def _check_panel_alignment(
    fig,
    *,
    axes,
    panel_ids,
    row_groups,
    column_groups,
    json_out: pathlib.Path,
    tolerance_pt: float = 1.5,
) -> None:
    fig.canvas.draw()
    w_pt, h_pt = (float(v) * 72.0 for v in fig.get_size_inches())
    boxes = {}
    for ax, pid in zip(axes, panel_ids):
        p = ax.get_position(original=False)
        boxes[pid] = {
            "left": float(p.x0 * w_pt),
            "bottom": float(p.y0 * h_pt),
            "right": float(p.x1 * w_pt),
            "top": float(p.y1 * h_pt),
            "width": float((p.x1 - p.x0) * w_pt),
            "height": float((p.y1 - p.y0) * h_pt),
        }
    for grp in row_groups:
        tops = [boxes[i]["top"] for i in grp]
        bots = [boxes[i]["bottom"] for i in grp]
        hs = [boxes[i]["height"] for i in grp]
        ws = [boxes[i]["width"] for i in grp]
        assert max(tops) - min(tops) <= tolerance_pt, f"Row {grp} top mismatch"
        assert max(bots) - min(bots) <= tolerance_pt, f"Row {grp} bottom mismatch"
        assert max(hs) - min(hs) <= tolerance_pt, f"Row {grp} height mismatch"
        assert max(ws) - min(ws) <= tolerance_pt, f"Row {grp} width mismatch"
    for grp in column_groups:
        lefts = [boxes[i]["left"] for i in grp]
        rights = [boxes[i]["right"] for i in grp]
        assert max(lefts) - min(lefts) <= tolerance_pt, f"Col {grp} left mismatch"
        assert max(rights) - min(rights) <= tolerance_pt, f"Col {grp} right mismatch"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump({"verdict": "PASS", "tolerance_pt": tolerance_pt, "boxes_pt": boxes}, f, indent=2)


def apply_nature_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.5,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "legend.frameon": False,
        }
    )


def _nice_mae_ytop(y_peak: float) -> float:
    target = max(y_peak * 1.48, 1e-6)
    exp = math.floor(math.log10(target))
    mant = target / (10.0 ** exp)
    for m in (1.0, 1.2, 1.4, 1.6, 2.0, 2.4, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        if m >= mant:
            return m * (10.0 ** exp)
    return 10.0 * (10.0 ** exp)


def _add_outside_panel_label(ax, label: str) -> None:
    offset = ScaledTranslation(0.0 / 72.0, 3.0 / 72.0, ax.figure.dpi_scale_trans)
    ax.text(
        0.0,
        1.0,
        label,
        transform=ax.transAxes + offset,
        ha="left",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color=INK,
    )


def _panel_catalog() -> dict[str, dict]:
    return {
        "R_geom": {
            "name": "R_geom",
            "xlabel": r"$R_{\mathrm{geom}}$ (m)",
            "escale": 1000.0,
            "unit_str": " mm",
            "fmt": ".2f",
            "xlim": (2.28, 2.52),
            "xticks": [2.30, 2.40, 2.50],
        },
        "Z_geom": {
            "name": "Z_geom",
            "xlabel": r"$Z_{\mathrm{geom}}$ (m)",
            "escale": 1000.0,
            "unit_str": " mm",
            "fmt": ".2f",
            "xlim": (-0.042, 0.038),
            "xticks": [-0.03, 0.00, 0.03],
        },
        "a": {
            "name": "a",
            "xlabel": r"$a$ (m)",
            "escale": 1000.0,
            "unit_str": " mm",
            "fmt": ".2f",
            "xlim": (0.44, 0.56),
            "xticks": [0.45, 0.50, 0.55],
        },
        "b": {
            "name": "b",
            "xlabel": r"$b$ (m)",
            "escale": 1000.0,
            "unit_str": " mm",
            "fmt": ".2f",
            "xlim": (0.43, 0.68),
            "xticks": [0.45, 0.55, 0.65],
        },
        "area": {
            "name": "A",
            "xlabel": r"$A$ (m²)",
            "escale": 1.0,
            "unit_str": " m²",
            "fmt": ".4f",
            "xlim": (0.62, 1.04),
            "xticks": [0.65, 0.85, 1.00],
        },
        "kappa": {
            "name": "κ",
            "xlabel": r"$\kappa$",
            "escale": 1.0,
            "unit_str": "",
            "fmt": ".4f",
            "xlim": (0.92, 1.40),
            "xticks": [0.95, 1.15, 1.35],
        },
        "delta_l": {
            "name": "δ_l",
            "xlabel": r"$\delta_{l}$",
            "escale": 1.0,
            "unit_str": "",
            "fmt": ".4f",
            "xlim": (-0.08, 0.62),
            "xticks": [0.0, 0.3, 0.6],
        },
        "delta_u": {
            "name": "δ_u",
            "xlabel": r"$\delta_{u}$",
            "escale": 1.0,
            "unit_str": "",
            "fmt": ".4f",
            "xlim": (-0.10, 0.60),
            "xticks": [0.0, 0.3, 0.6],
        },
    }


def render_8panel(pred_dict: dict[str, np.ndarray], true_dict: dict[str, np.ndarray]) -> None:
    catalog = _panel_catalog()
    layout = [
        {"id": "a", "key": "R_geom", "grid": (0, 0), "ylabel": "MAE (mm)"},
        {"id": "b", "key": "Z_geom", "grid": (0, 1)},
        {"id": "c", "key": "a", "grid": (0, 2)},
        {"id": "d", "key": "b", "grid": (0, 3), "show_right": True},
        {"id": "e", "key": "area", "grid": (1, 0), "ylabel": "MAE (m²)"},
        {"id": "f", "key": "kappa", "grid": (1, 1), "ylabel": "MAE"},
        {"id": "g", "key": "delta_l", "grid": (1, 2)},
        {"id": "h", "key": "delta_u", "grid": (1, 3), "show_right": True},
    ]
    out_stem = "results_mae_vs_true_8panel"

    fig = plt.figure(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN))
    gs = GridSpec(
        2,
        4,
        figure=fig,
        left=0.075,
        right=0.910,
        top=0.835,
        bottom=0.145,
        wspace=0.45,
        hspace=0.56,
    )

    n_bins = 20
    min_count = 200
    primary_axes = []
    panel_ids = []

    for item in layout:
        pid = item["id"]
        key = item["key"]
        sp = catalog[key]

        ax = fig.add_subplot(gs[item["grid"]])
        ax2 = ax.twinx()
        primary_axes.append(ax)
        panel_ids.append(pid)

        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.spines["top"].set_visible(False)
        ax2.spines["top"].set_visible(False)

        t = true_dict[key]
        err = np.abs(pred_dict[key] - t) * sp["escale"]
        mae_all = float(err.mean())
        med_all = float(np.median(err))

        x_lo, x_hi = sp["xlim"]
        edges = np.linspace(x_lo, x_hi, n_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bw = float(edges[1] - edges[0])

        counts, _ = np.histogram(t, bins=edges)
        bin_idx = np.digitize(t, edges) - 1

        bx, bmae = [], []
        for i in range(n_bins):
            if counts[i] >= min_count:
                m = bin_idx == i
                bx.append(centers[i])
                bmae.append(float(err[m].mean()))
        bx = np.asarray(bx)
        bmae = np.asarray(bmae)

        counts_pos = np.maximum(counts, 1)
        ax2.bar(
            centers,
            counts_pos,
            width=bw,
            color=HIST_FILL,
            edgecolor=HIST_EDGE,
            linewidth=HIST_EDGE_LW,
            alpha=HIST_ALPHA,
            zorder=1,
        )
        ax2.set_yscale("log")
        ax2.set_ylim(2e2, 3e7)
        ax2.set_yticks([1e3, 1e5])
        ax2.set_yticklabels(["10³", "10⁵"])
        ax2.tick_params(axis="y", which="minor", right=False)
        show_right = bool(item.get("show_right", False))
        ax2.spines["right"].set_visible(show_right)
        ax2.tick_params(
            axis="y",
            which="major",
            direction="out",
            length=2.8,
            width=0.65,
            labelsize=7.0,
            colors=INK,
            labelright=show_right,
            right=show_right,
        )
        if show_right:
            ax2.set_ylabel("No. of time slices", fontsize=7.5, color=INK, labelpad=3.5)
        else:
            ax2.set_yticklabels([])

        ax.axhline(
            mae_all,
            color=MAE_REF_COLOR,
            linestyle="--",
            linewidth=MAE_REF_LW,
            alpha=MAE_REF_ALPHA,
            zorder=2,
        )
        ax.plot(
            bx,
            bmae,
            color=MAE_COLOR,
            linewidth=MAE_LW,
            marker="o",
            markersize=MAE_MS,
            markerfacecolor=MAE_COLOR,
            markeredgecolor=MAE_COLOR,
            zorder=3,
        )

        y_top = _nice_mae_ytop(float(bmae.max()))
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(0.0, y_top)
        ax.set_xticks(sp["xticks"])
        ax.set_yticks([0.0, 0.5 * y_top, y_top])
        if sp["fmt"] == ".4f" and y_top < 0.06:
            ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
        elif sp["fmt"] == ".4f":
            ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2f"))
        else:
            ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.0f" if y_top >= 10 else "%.1f"))

        ax.tick_params(axis="x", direction="out", length=2.8, width=0.65, labelsize=7.0, colors=INK)
        ax.tick_params(
            axis="y", direction="out", length=2.8, width=0.65, left=True, right=False, labelsize=7.0, colors=INK
        )
        ax.spines["right"].set_visible(False)
        ax.set_xlabel(sp["xlabel"], fontsize=7.5, labelpad=2.0, color=INK)
        if "ylabel" in item:
            ax.set_ylabel(item["ylabel"], fontsize=7.5, labelpad=3.0, color=INK)

        _add_outside_panel_label(ax, pid)

        fmt = sp["fmt"]
        u = sp["unit_str"]
        ann = f"MAE: {mae_all:{fmt}}{u}\nMed: {med_all:{fmt}}{u}"
        ax.text(
            0.96,
            0.95,
            ann,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=6.5,
            linespacing=1.25,
            color=INK,
            zorder=5,
        )

    handles = [
        Line2D(
            [0],
            [0],
            color=MAE_COLOR,
            linewidth=MAE_LW,
            marker="o",
            markersize=MAE_MS,
            markerfacecolor=MAE_COLOR,
            markeredgecolor=MAE_COLOR,
            label="Binned MAE",
        ),
        Line2D(
            [0],
            [0],
            color=MAE_REF_COLOR,
            linestyle="--",
            linewidth=MAE_REF_LW,
            alpha=MAE_REF_ALPHA,
            label="Overall MAE",
        ),
        Patch(
            facecolor=HIST_FILL,
            edgecolor=HIST_EDGE,
            linewidth=HIST_EDGE_LW,
            alpha=HIST_ALPHA,
            label="No. of time slices",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.495, 0.985),
        ncol=3,
        frameon=False,
        fontsize=7.5,
        handlelength=1.8,
        columnspacing=1.6,
    )

    QA_DIR.mkdir(parents=True, exist_ok=True)
    SVG_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    _check_panel_alignment(
        fig,
        axes=primary_axes,
        panel_ids=panel_ids,
        row_groups=[["a", "b", "c", "d"], ["e", "f", "g", "h"]],
        column_groups=[["a", "e"], ["b", "f"], ["c", "g"], ["d", "h"]],
        json_out=QA_DIR / f"{out_stem}.alignment.json",
        tolerance_pt=1.5,
    )

    svg_path = SVG_DIR / f"{out_stem}.svg"
    pdf_path = PDF_DIR / f"{out_stem}.pdf"
    png_path = QA_DIR / f"{out_stem}.png"

    fig.savefig(svg_path)
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=RASTER_DPI)
    plt.close(fig)

    print(f"Wrote {svg_path}")
    print(f"Wrote {pdf_path}")
    print(f"Wrote {png_path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    args = ap.parse_args(argv)

    apply_nature_rc()
    cache_dir = pathlib.Path(args.cache_dir)
    with open(cache_dir / "meta.json") as f:
        meta = json.load(f)
    with np.load(cache_dir / "truth.npz") as tr, np.load(cache_dir / "s1.npz") as pr:
        bnd = tr["bnd_true"].astype(np.float64)
        p1 = pr["pred"].astype(np.float64)

    pc = lcfs_contour(p1, int(meta["n_rho"]), str(meta["lcfs_layout"]))
    pred_dict = {**shape_params(pc), **_contour_position_and_area(pc)}
    true_dict = {**shape_params(bnd), **_contour_position_and_area(bnd)}
    render_8panel(pred_dict, true_dict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
