"""Generate Figure 4 (``results_case_studies.{svg,pdf}``):
  - Top row (a)-(d): 2D poloidal cross-sections of ground-truth vs predicted
    32-point LCFS contours on held-out test discharges (#58317 and #58412).
  - Bottom row (e)-(f): Full-discharge temporal evolution of symmetric LCFS
    distance and elongation kappa.
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
WALL_PATH = REPO_ROOT / "configs/west_geom/nice/limiter.txt"
CASE_NPZ = REPO_ROOT / "ProjDB/analysis/case_study_preds.npz"
FIG_DIR = REPO_ROOT / "ProjDB/figures/case_study"
PAPER_FIGS = REPO_ROOT / "ProjDB/paper/figs"

ANTENNA_VERTICES = 26

INK = "#111111"
GRAY_MID = "#888888"
GRAY_LIGHT = "#e5e7eb"
SCI_BLUE = "#1f4e79"
SCI_RUST = "#b84a14"
SCI_RED = "#a61c1c"


def load_wall(path: pathlib.Path) -> np.ndarray:
    with open(path) as f:
        n = int(f.readline().strip())
        pts = [tuple(map(float, line.split()[:2])) for line in f if line.strip()]
    return np.asarray(pts[:n], dtype=np.float64)


def shifted_wall(wall: np.ndarray, shift: float) -> np.ndarray:
    w = wall.copy()
    w[:ANTENNA_VERTICES, 0] += float(shift)
    return w


def setup_academic_rc():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.edgecolor": INK,
        "axes.linewidth": 0.78,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 0.68,
        "ytick.major.width": 0.68,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def draw_poloidal(ax, d, wall, shot: int, t_target: float, title: str,
                  show_ylabel: bool = False):
    p = f"s{shot}_"
    t = d[p + "time"]
    idx = int(np.argmin(np.abs(t - t_target)))
    t_act = float(t[idx])
    bt = d[p + "bnd_true"][idx]
    bp = d[p + "bnd_pred"][idx]
    at = int(d[p + "anchor_true"][idx])
    ap = int(d[p + "anchor_pred"][idx])
    err = float(d[p + "sym_mm"][idx])
    sh = float(d[p + "shift"][idx])

    w = shifted_wall(wall, sh)
    w_cl = np.vstack([w, w[:1]])
    ax.plot(w_cl[:, 0], w_cl[:, 1], color="#666666", lw=1.0, zorder=1, label="First wall")
    ax.plot(w[:ANTENNA_VERTICES, 0], w[:ANTENNA_VERTICES, 1], color=SCI_RUST, lw=1.2, zorder=2)

    bt_cl = np.vstack([bt, bt[:1]])
    bp_cl = np.vstack([bp, bp[:1]])
    ax.plot(bt_cl[:, 0], bt_cl[:, 1], color="#5fa8d3", lw=4.2, alpha=0.50,
            solid_joinstyle="round", solid_capstyle="round", zorder=3, label="Truth LCFS")
    ax.plot(bp_cl[:, 0], bp_cl[:, 1], color="#c0392b", lw=0.95, marker="o", ms=3.0,
            mfc="#c0392b", mec="none", markevery=slice(0, len(bp)), alpha=0.82,
            zorder=4, label="Predicted LCFS")

    ax.plot(bt[0, 0], bt[0, 1], "o", ms=5.0, mfc="white", mec=INK, mew=1.1, zorder=5,
            label="Truth anchor")
    ax.plot(bp[0, 0], bp[0, 1], "x", ms=5.6, mew=1.45, color=SCI_RED, zorder=6,
            label="Pred. anchor")

    ax.set_xlim(1.75, 3.18)
    ax.set_ylim(-0.92, 0.92)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([2.0, 2.5, 3.0])
    ax.set_yticks([-0.8, 0.0, 0.8])
    ax.tick_params(labelsize=7.1)
    ax.set_xlabel(r"$R\ (\mathrm{m})$", fontsize=7.8, labelpad=2.0)
    if show_ylabel:
        ax.set_ylabel(r"$Z\ (\mathrm{m})$", fontsize=7.8, labelpad=2.0)
    else:
        ax.set_yticklabels([])

    regime_names = {0: "LSN", 1: "USN", 2: "Lim"}
    info = f"$t = {t_act:.2f}\\ \\mathrm{{s}}$\n$d_{{\\mathrm{{sym}}}} = {err:.2f}\\ \\mathrm{{mm}}$"
    if at != ap:
        info += f"\n({regime_names[at]}$\\to${regime_names[ap]})"
    ax.text(2.47, 0.00, info, fontsize=6.9, color=INK,
            ha="center", va="center",
            bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.85),
            zorder=7)
    ax.set_title(title, fontsize=8.0, fontweight="bold", pad=5)


def shade_regimes(ax, t, anchor_true):
    colors = {0: "#b8d8f8", 1: "#f9c6c6", 2: "#bce5cb"}
    change = np.flatnonzero(np.diff(anchor_true) != 0) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(t)]])
    for s, e in zip(starts, ends):
        a = int(anchor_true[s])
        ax.axvspan(t[s], t[e - 1], color=colors[a], alpha=0.48, lw=0, zorder=0)


def draw_time_panel(fig, subgs, d, shot: int, marks: list[float], panel_label: str):
    p = f"s{shot}_"
    t = d[p + "time"]
    err = d[p + "sym_mm"]
    at = d[p + "anchor_true"]

    step = 3 if len(t) > 6000 else 1
    ts = t[::step]
    errs = err[::step]

    inner = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=subgs, hspace=0.10,
                                             height_ratios=[1.0, 1.05])
    ax_top = fig.add_subplot(inner[0])
    ax_bot = fig.add_subplot(inner[1], sharex=ax_top)

    shade_regimes(ax_top, t, at)
    shade_regimes(ax_bot, t, at)

    ax_top.plot(ts, errs, color=SCI_BLUE, lw=0.85, zorder=3)
    ax_top.axhline(10.0, color=GRAY_MID, lw=0.7, ls=":", zorder=2)
    for tm in marks:
        ax_top.axvline(tm, color=SCI_RED, lw=0.85, ls="--", zorder=4)
        ax_bot.axvline(tm, color=SCI_RED, lw=0.85, ls="--", zorder=4)

    ymax_err = 18.0 if shot == 58317 else 26.0
    ax_top.set_ylim(0, ymax_err)
    ax_top.set_ylabel(r"$d_{\mathrm{sym}}\ (\mathrm{mm})$", fontsize=7.8)
    ax_top.tick_params(labelsize=7.0, labelbottom=False)
    ax_top.grid(axis="y", color=GRAY_LIGHT, lw=0.5, zorder=1)
    ax_top.set_title(panel_label, fontsize=8.3, fontweight="bold", pad=5)

    handles = [Patch(fc="#bce5cb", ec="#3d9966", lw=0.6, label="Limited"),
               Patch(fc="#b8d8f8", ec="#3b82d6", lw=0.6, label="LSN")]
    if (at == 1).any():
        handles.append(Patch(fc="#f9c6c6", ec="#dc5555", lw=0.6, label="USN"))
    ax_top.legend(handles=handles, loc="upper right", ncol=len(handles),
                  frameon=True, facecolor="white", edgecolor="#cccccc",
                  fontsize=6.3, handlelength=1.0, columnspacing=0.7, borderpad=0.25)

    kt = d[p + "kappa_true"][::step]
    kp = d[p + "kappa_pred"][::step]
    ax_bot.plot(ts, kt, color=INK, lw=1.15, label=r"Truth $\kappa$", zorder=3)
    ax_bot.plot(ts, kp, color="#c0392b", lw=1.05, ls="--", label=r"Pred. $\kappa$", zorder=4)
    ax_bot.set_ylabel(r"Elongation $\kappa$", fontsize=7.8)
    ax_bot.set_ylim(0.90, 1.45)
    ax_bot.legend(loc="lower center", ncol=2, frameon=True, facecolor="white",
                  edgecolor="#cccccc", fontsize=6.5, handlelength=1.5)

    ax_bot.set_xlabel(r"Discharge time $t\ (\mathrm{s})$", fontsize=7.8, labelpad=2.5)
    ax_bot.set_xlim(t[0], t[-1])
    ax_bot.tick_params(labelsize=7.0)
    ax_bot.grid(axis="y", color=GRAY_LIGHT, lw=0.5, zorder=1)


def plot_case_studies(preds_npz: pathlib.Path = CASE_NPZ, preview_png: pathlib.Path | None = None):
    setup_academic_rc()
    wall = load_wall(WALL_PATH)
    d = np.load(preds_npz)

    fig = plt.figure(figsize=(10.2, 6.45))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.05, 1.05], hspace=0.40)

    top_gs = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.14)
    specs = [
        (58317, 1.50,  "(a) #58317 Limited ramp-up", True),
        (58317, 13.21, "(b) #58317 LSN flat-top",    False),
        (58412, 4.30,  "(c) #58412 USN flat-top",    False),
        (58412, 7.508, "(d) #58412 LSN transition",  False),
    ]
    top_axes = []
    for i, (shot, t_s, title, show_y) in enumerate(specs):
        ax = fig.add_subplot(top_gs[i])
        draw_poloidal(ax, d, wall, shot, t_s, title, show_ylabel=show_y)
        top_axes.append(ax)

    handles, labels = top_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.51, 0.503),
               ncol=5, frameon=True, facecolor="white", edgecolor="#cccccc",
               fontsize=7.2, handlelength=1.8, columnspacing=1.3, borderpad=0.32)

    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.22)
    m58317 = float(d["s58317_sym_mm"].mean())
    m58412 = float(d["s58412_sym_mm"].mean())
    draw_time_panel(
        fig, bot_gs[0], d, 58317, [1.50, 13.21],
        rf"(e) Discharge #58317 (mean $d_{{\mathrm{{sym}}}}$ {m58317:.2f}\ \mathrm{{mm}})",
    )
    draw_time_panel(
        fig, bot_gs[1], d, 58412, [4.30, 7.508],
        rf"(f) Multi-topology discharge #58412 (mean $d_{{\mathrm{{sym}}}}$ {m58412:.2f}\ \mathrm{{mm}})",
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    for out in (FIG_DIR / "results_case_studies.svg",
                FIG_DIR / "results_case_studies.pdf",
                PAPER_FIGS / "results_case_studies.pdf"):
        fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["pdftoppm", "-png", "-r", "200", "-singlefile",
             str(PAPER_FIGS / "results_case_studies.pdf"), str(preview_png.with_suffix(""))],
            check=True,
        )
    print(f"Wrote {PAPER_FIGS / 'results_case_studies.pdf'}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preds", default=str(CASE_NPZ))
    ap.add_argument("--preview", default=None)
    args = ap.parse_args(argv)
    plot_case_studies(pathlib.Path(args.preds), pathlib.Path(args.preview) if args.preview else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
