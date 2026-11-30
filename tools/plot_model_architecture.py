"""Generate Figure 3 (``model_architecture.{svg,pdf}``) in IOP/APS physics-journal style:
STIX serif typography, thin monochrome structural lines, real physical axes,
and muted scientific colors for waveforms, movable antenna shift, 4-region
WEST first wall, and 32-point LCFS contour.

Usage:
    python tools/plot_model_architecture.py
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

import h5py
import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import FancyArrowPatch, Rectangle
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.model.config import ANTENNA_DIR  # noqa: E402
from src.model.contact_snap import NICE_REGION_SLICES  # noqa: E402
from src.model.wall import antenna_shift  # noqa: E402

WALL_PATH = REPO_ROOT / "configs/west_geom/nice/limiter.txt"
SHOT_ID = 57353
SHOT_T_MIN = 0.0
SHOT_T_MAX = 12.62
GHOST_T_START = 3.8
GHOST_T_END = 6.3
WIN_T_START = 5.4
WIN_T_END = 7.9
DEFAULT_NPZ_DIR = REPO_ROOT / "ProjDB/datasets/NpzGeom"
DEFAULT_MERGED_DIR = REPO_ROOT / "ProjDB/datasets/MergedH5Gmag"
DEFAULT_ANT_DIR = REPO_ROOT / "ProjDB" / ANTENNA_DIR
PF_COIL_NAMES = ("IBb", "IBh", "IDb", "IDh", "IEb", "IEh", "IFb", "IFh", "IXb", "IXh")
OUT_SVG = REPO_ROOT / "ProjDB/figures/workflow/model_architecture.svg"
OUT_PDF = REPO_ROOT / "ProjDB/figures/workflow/model_architecture.pdf"
PAPER_PDF = REPO_ROOT / "ProjDB/paper/figs/model_architecture.pdf"

INK = "#111111"
GRAY_DARK = "#444444"
GRAY_MID = "#888888"
GRAY_LIGHT = "#e5e7eb"

SCI_BLUE = "#1f4e79"
SCI_BLUE_LIGHT = "#9ecae1"
SCI_RUST = "#b84a14"
SCI_GREEN = "#2c6e49"
SCI_PURPLE = "#5b4b8a"
SCI_RED = "#a61c1c"


def load_wall(path: pathlib.Path) -> np.ndarray:
    with open(path) as f:
        n = int(f.readline().strip())
        pts = [tuple(map(float, line.split()[:2])) for line in f if line.strip()]
    return np.asarray(pts[:n], dtype=np.float64)


def load_example_data(
    path: pathlib.Path,
    merged_path: pathlib.Path,
    ant_path: pathlib.Path,
    wall: np.ndarray,
    t_i: float = WIN_T_END,
):
    with h5py.File(merged_path, "r") as f:
        t_all = f["time"][:].astype(np.float64)
        idx_full = np.flatnonzero(t_all >= 0.0)
        idx_plot = np.unique(np.concatenate([idx_full[::6], idx_full[-1:]]))
        tw = t_all[idx_plot]
        pf = np.column_stack(
            [f[f"dcs/{name}_scope/actual"][:][idx_plot] for name in PF_COIL_NAMES]
        ).astype(np.float64) / 1e3
        ip = f["dcs/Ip_scope/ref"][:][idx_plot].astype(np.float64) / 1e3
        beli = f["inputs/GMAG_SHAF"][1, idx_plot].astype(np.float64) / 1e3
        ant = antenna_shift(ant_path, tw, wall, gmag=True).astype(np.float64) * 1e3

    with np.load(path) as d:
        t = d["time"].astype(np.float64)
        valid = d["valid"].astype(bool)
        idx_v = np.flatnonzero(valid)
        j = idx_v[np.argmin(np.abs(t[idx_v] - t_i))]
        bnd = d["bnd_RZ"][j].astype(np.float64)
        pole = d["pole"][j].astype(np.float64)
        ant_ti_m = float(antenna_shift(ant_path, np.array([t[j]]), wall, gmag=True)[0])
    return tw, pf, ip, beli, ant, bnd, pole, ant_ti_m


def to_fig_box(ax_main, x0, y0, w, h):
    xlim = ax_main.get_xlim()
    ylim = ax_main.get_ylim()
    pos = ax_main.get_position()
    fx = pos.x0 + (x0 - xlim[0]) / (xlim[1] - xlim[0]) * pos.width
    fy = pos.y0 + (y0 - ylim[0]) / (ylim[1] - ylim[0]) * pos.height
    fw = w / (xlim[1] - xlim[0]) * pos.width
    fh = h / (ylim[1] - ylim[0]) * pos.height
    return [fx, fy, fw, fh]


def box(ax, x, y, w, h, fc="none", ec=INK, lw=0.85, ls="-", zorder=2):
    patch = Rectangle(
        (x, y), w, h,
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def stacked_back_edge(ax, x, y, w, h, dx, dy, prev_dx=0.0, prev_dy=0.0, ec=GRAY_DARK, lw=0.75, zorder=1):
    pts_x = [x + w + prev_dx, x + w + dx, x + w + dx, x + dx, x + dx]
    pts_y = [y + h - dy, y + h - dy, y - dy, y - dy, y - prev_dy]
    ax.plot(pts_x, pts_y, color=ec, lw=lw, solid_capstyle="butt", solid_joinstyle="miter", zorder=zorder)


def arrow(ax, p0, p1, color=INK, lw=0.95, ls="-", ms=9.5, zorder=5):
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle="-|>,head_length=0.50,head_width=0.26",
        color=color, linewidth=lw, linestyle=ls, mutation_scale=ms,
        zorder=zorder, shrinkA=0, shrinkB=0,
    )
    ax.add_patch(arr)
    return arr


def ortho_arrow(ax, pts, color=INK, lw=0.95, ls="-", ms=9.5, zorder=5):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls,
                solid_capstyle="butt", solid_joinstyle="miter", zorder=zorder)
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, ms=ms, zorder=zorder)


def draw_input_waveforms(fig, ax_main, tw, pf, ip, beli, ant):
    def _fmt_minus(s: str) -> str:
        return s.replace("-", "\u2212")

    pf_range = _fmt_minus(f"{pf.min():.1f}..{pf.max():.1f} kA")
    ip_range = f"{ip.min():.0f}..{ip.max():.0f} kA"
    beli_range = f"{beli.min():.2f}..{beli.max():.2f}"
    ant_range = _fmt_minus(f"{ant.min():+.1f}..{ant.max():+.1f} mm")
    strips = [
        (2.38, 0.58, "Coil currents (10)", pf_range, SCI_BLUE, "pf"),
        (1.82, 0.50, r"$I_{\mathrm{p,ref}}$ (1)", ip_range, INK, "ip"),
        (1.26, 0.50, r"$\beta_{\mathrm{p}} + l_{\mathrm{i}}/2$ (1)", beli_range, SCI_GREEN, "beli"),
        (0.70, 0.50, r"$\Delta R_{\mathrm{ant}}$ (1)", ant_range, SCI_RUST, "ant"),
    ]
    pf_order = np.argsort(np.max(np.abs(pf), axis=0))
    pf_cols = [
        "#9ecae1", "#8ab9d9", "#77a8d0", "#6598c6", "#5387bc",
        "#4277b0", "#3267a2", "#255990", "#1a4778", "#0f2f54",
    ]
    for idx_s, (sy, sh, label, rng_txt, col, kind) in enumerate(strips):
        sax = fig.add_axes(to_fig_box(ax_main, 0.22, sy, 2.26, sh), zorder=5)
        sax.set_facecolor("white")

        if kind == "pf":
            lo, hi = float(np.nanmin(pf)), float(np.nanmax(pf))
            span = max(hi - lo, 1e-6)
            for rank, c_i in enumerate(pf_order):
                lw = 0.88 if rank >= 8 else 0.68
                sax.plot(tw, pf[:, c_i], color=pf_cols[rank], lw=lw, zorder=2 + 0.05 * rank)
            sax.set_ylim(lo - 0.14 * span, hi + 0.96 * span)
        elif kind == "ip":
            lo, hi = float(np.nanmin(ip)), float(np.nanmax(ip))
            span = max(hi - lo, 1e-6)
            sax.plot(tw, ip, color=col, lw=1.05, zorder=3)
            sax.set_ylim(lo - 0.14 * span, hi + 1.02 * span)
        elif kind == "beli":
            lo, hi = float(np.nanmin(beli)), float(np.nanmax(beli))
            span = max(hi - lo, 1e-6)
            sax.plot(tw, beli, color=col, lw=1.05, zorder=3)
            sax.set_ylim(lo - 0.14 * span, hi + 1.02 * span)
        elif kind == "ant":
            lo, hi = float(np.nanmin(ant)), float(np.nanmax(ant))
            span = max(hi - lo, 1e-6)
            sax.plot(tw, ant, color=col, lw=1.15, zorder=3)
            sax.set_ylim(lo - 0.22 * span, hi + 1.08 * span)

        sax.axvspan(GHOST_T_START, GHOST_T_END, color=SCI_BLUE, alpha=0.04, lw=0, zorder=1)
        sax.axvline(GHOST_T_START, color="#7aa0c4", lw=0.65, ls=":", zorder=3)
        sax.axvline(GHOST_T_END, color="#7aa0c4", lw=0.65, ls=":", zorder=3)

        sax.axvspan(WIN_T_START, WIN_T_END, color=SCI_BLUE, alpha=0.14, lw=0, zorder=1.5)
        sax.axvline(WIN_T_START, color=SCI_BLUE, lw=0.85, ls="--", zorder=4)
        sax.axvline(WIN_T_END, color=SCI_RED, lw=0.95, ls="--", zorder=4)

        sax.text(0.028, 0.90, label, transform=sax.transAxes,
                 fontsize=7.3, color=INK, ha="left", va="top",
                 bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.45), zorder=6)
        sax.text(0.975, 0.89, rng_txt, transform=sax.transAxes,
                 fontsize=5.8, color=GRAY_DARK, ha="right", va="top",
                 bbox=dict(fc="white", ec="none", alpha=0.82, pad=0.35), zorder=6)

        sax.set_xlim(SHOT_T_MIN, SHOT_T_MAX)
        sax.set_yticks([])
        sax.tick_params(axis="x", which="both", direction="in", top=True,
                        length=2.8, width=0.65, labelsize=7.1, pad=2.5)
        sax.set_xticks([0, 4, 8, 12])
        if idx_s < len(strips) - 1:
            sax.set_xticklabels([])
        else:
            sax.set_xticklabels(["0", "4", "8", "12"])
            sax.set_xlabel(r"Discharge time $t\ (\mathrm{s})$",
                           fontsize=7.4, color=INK, labelpad=2.5)
            pts_t = tw[20:-20:65]
            ylo, yhi = sax.get_ylim()
            sax.plot(pts_t, np.full_like(pts_t, ylo + 0.045 * (yhi - ylo)), "|",
                     ms=3.0, mew=0.6, color=GRAY_MID, zorder=3)

        for sp in sax.spines.values():
            sp.set_edgecolor(INK)
            sp.set_linewidth(0.75)

    def _t_to_x(t_val: float) -> float:
        return 0.22 + (t_val - SHOT_T_MIN) / (SHOT_T_MAX - SHOT_T_MIN) * 2.26

    gx0, gx1 = _t_to_x(GHOST_T_START), _t_to_x(GHOST_T_END)
    wx0, wx1 = _t_to_x(WIN_T_START), _t_to_x(WIN_T_END)
    w_top = 2.96
    w_bot = 0.70

    ax_main.plot([gx0, gx0], [w_bot, w_top], color="#7aa0c4", lw=0.65, ls=":", zorder=6)
    ax_main.plot([gx1, gx1], [w_bot, w_top], color="#7aa0c4", lw=0.65, ls=":", zorder=6)
    ax_main.plot([gx0, gx1], [w_top + 0.012, w_top + 0.012], color="#7aa0c4", lw=0.70, ls=":", zorder=6)
    ax_main.plot([gx0, gx1], [w_bot - 0.012, w_bot - 0.012], color="#7aa0c4", lw=0.70, ls=":", zorder=6)

    ax_main.plot([wx0, wx0], [w_bot, w_top], color=SCI_BLUE, lw=0.85, ls="--", zorder=7)
    ax_main.plot([wx1, wx1], [w_bot, w_top], color=SCI_RED, lw=0.95, ls="--", zorder=7)
    ax_main.plot([wx0, wx1], [w_top + 0.016, w_top + 0.016], color=SCI_BLUE, lw=1.10, zorder=7)
    ax_main.plot([wx0, wx1], [w_bot - 0.016, w_bot - 0.016], color=SCI_BLUE, lw=1.10, zorder=7)

    wy_bar = 3.07
    ghost_slide = FancyArrowPatch(
        (0.5 * (gx0 + gx1) - 0.06, wy_bar), (wx0 - 0.02, wy_bar),
        arrowstyle="-|>,head_length=0.35,head_width=0.20",
        color="#7aa0c4", linewidth=0.80, linestyle="--", mutation_scale=8.0, zorder=8, shrinkA=0, shrinkB=0,
    )
    ax_main.add_patch(ghost_slide)
    span_arr = FancyArrowPatch(
        (wx0, wy_bar), (wx1, wy_bar),
        arrowstyle="<|-|>,head_length=0.36,head_width=0.20",
        color=SCI_BLUE, linewidth=0.88, mutation_scale=8.2, zorder=8, shrinkA=0, shrinkB=0,
    )
    ax_main.add_patch(span_arr)
    ax_main.text(
        0.5 * (gx0 + wx1) + 0.04, wy_bar + 0.11,
        r"Movable window (512 steps)",
        fontsize=6.8, fontweight="bold", color=SCI_BLUE, ha="center", va="center", zorder=8,
    )
    slide_arr = FancyArrowPatch(
        (wx1 + 0.02, wy_bar), (wx1 + 0.24, wy_bar),
        arrowstyle="-|>,head_length=0.38,head_width=0.20",
        color=SCI_RED, linewidth=0.90, mutation_scale=8.2, zorder=8, shrinkA=0, shrinkB=0,
    )
    ax_main.add_patch(slide_arr)
    ax_main.text(
        wx1 + 0.28, wy_bar, r"$t_i$",
        fontsize=7.2, fontweight="bold", color=SCI_RED, ha="left", va="center", zorder=8,
    )


def draw_causal_mask_icon(fig, ax_main, bbox_data):
    max_ax = fig.add_axes(to_fig_box(ax_main, *bbox_data), zorder=7)
    n = 8
    grid = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if 0 <= i - j <= 3:
                grid[i, j] = 1.0
            elif j > i:
                grid[i, j] = 0.0
            else:
                grid[i, j] = 0.25
    cmap = matplotlib.colors.ListedColormap(["white", "#d9dde2", SCI_BLUE])
    norm = matplotlib.colors.BoundaryNorm([-0.1, 0.1, 0.5, 1.1], cmap.N)
    max_ax.imshow(grid, cmap=cmap, norm=norm, aspect="equal")
    max_ax.set_xticks([])
    max_ax.set_yticks([])
    for sp in max_ax.spines.values():
        sp.set_edgecolor(INK)
        sp.set_linewidth(0.65)


def draw_west_output(fig, ax_main, wall, bnd, pole, ant_shift_m: float = -0.09):
    oax = fig.add_axes(to_fig_box(ax_main, 8.06, 0.70, 1.98, 2.36), zorder=5)
    oax.set_facecolor("white")

    closed_w = np.vstack([wall, wall[:1]])
    oax.plot(closed_w[:, 0], closed_w[:, 1], color="#d1d5db", lw=0.65, zorder=1)
    reg_cfg = [
        (0, SCI_RUST,   "Antenna", (3.08,  0.04), "left"),
        (1, SCI_BLUE,   "Upper",   (2.50,  0.90), "center"),
        (2, SCI_PURPLE, "Inboard", (1.80,  0.05), "right"),
        (3, SCI_GREEN,  "Lower",   (2.62, -0.92), "center"),
    ]
    for r, col, lab, lpos, ha in reg_cfg:
        lo, hi = NICE_REGION_SLICES[r]
        seg = wall[lo:hi]
        oax.plot(seg[:, 0], seg[:, 1], color=col, lw=1.75, solid_capstyle="round", zorder=2)
        oax.text(lpos[0], lpos[1], lab, color=col, fontsize=6.6,
                 ha=ha, va="center", zorder=6)

    ant_s = wall[0:26].copy()
    ant_s[:, 0] += ant_shift_m
    oax.plot(ant_s[:, 0], ant_s[:, 1], color=SCI_RUST, lw=0.95, ls="--", zorder=2)

    for k in range(1, len(bnd)):
        oax.plot([pole[0], bnd[k, 0]], [pole[1], bnd[k, 1]],
                 color=SCI_BLUE_LIGHT, lw=0.5, zorder=2)
    oax.plot([pole[0], bnd[0, 0]], [pole[1], bnd[0, 1]],
             color=SCI_RUST, lw=1.15, ls="--", zorder=3)
    closed_b = np.vstack([bnd, bnd[:1]])
    oax.plot(closed_b[:, 0], closed_b[:, 1], color=SCI_BLUE, lw=1.35, zorder=4)
    oax.plot(bnd[1:, 0], bnd[1:, 1], "o", ms=1.8, color=INK, zorder=5)
    oax.plot(*pole, "+", ms=6.2, mew=1.3, color=SCI_RED, zorder=6)
    oax.plot(*bnd[0], "x", ms=5.8, mew=1.5, color=SCI_RUST, zorder=6)

    oax.text(pole[0] + 0.04, pole[1] + 0.14, r"$(R_{\mathrm{p}}, Z_{\mathrm{p}})$",
             fontsize=6.8, color=SCI_RED, ha="center", zorder=7)
    oax.annotate(
        "anchor\n(ray 0)", xy=(bnd[0, 0] - 0.02, bnd[0, 1] - 0.02),
        xytext=(1.58, -0.78),
        fontsize=6.4, color=SCI_RUST, ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=SCI_RUST, lw=0.75, mutation_scale=6.5),
        zorder=7,
    )

    oax.set_xlim(1.24, 3.72)
    oax.set_ylim(-1.10, 1.08)
    oax.set_aspect("equal", adjustable="box")
    oax.set_xticks([1.5, 2.5, 3.5])
    oax.set_yticks([-0.8, 0.0, 0.8])
    oax.yaxis.tick_right()
    oax.yaxis.set_label_position("right")
    oax.tick_params(direction="in", top=True, left=True, right=True,
                    length=2.8, width=0.65, labelsize=6.9, pad=2.5)
    oax.set_xlabel(r"$R\ (\mathrm{m})$", fontsize=7.6, color=INK, labelpad=2.5)
    oax.set_ylabel(r"$Z\ (\mathrm{m})$", fontsize=7.6, color=INK, labelpad=2.5)
    for sp in oax.spines.values():
        sp.set_edgecolor(INK)
        sp.set_linewidth(0.75)


def plot_architecture(
    npz_dir: pathlib.Path = DEFAULT_NPZ_DIR,
    merged_dir: pathlib.Path = DEFAULT_MERGED_DIR,
    ant_dir: pathlib.Path = DEFAULT_ANT_DIR,
    out_svg: pathlib.Path = OUT_SVG,
    out_pdf: pathlib.Path = OUT_PDF,
    paper_pdf: pathlib.Path = PAPER_PDF,
    preview_png: pathlib.Path | None = None,
):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "svg.fonttype": "none",
    })

    wall = load_wall(WALL_PATH)
    tw, pf, ip, beli, ant, bnd, pole, ant_ti_m = load_example_data(
        npz_dir / f"{SHOT_ID}.npz",
        merged_dir / f"{SHOT_ID}.h5",
        ant_dir / f"{SHOT_ID}.h5",
        wall,
    )

    fig = plt.figure(figsize=(10.5, 3.75))
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.75)
    ax.axis("off")

    headers = [
        (1.35, r"(a) External inputs (13 ch)"),
        (4.12, r"(b) Causal Transformer"),
        (6.62, r"(c) Output heads (42 ch)"),
        (9.05, r"(d) Reconstructed LCFS"),
    ]
    for hx, title in headers:
        ax.text(hx, 3.58, title, fontsize=9.2, fontweight="bold",
                color=INK, ha="center", va="center")

    draw_input_waveforms(fig, ax, tw, pf, ip, beli, ant)

    stacked_back_edge(ax, 2.94, 0.70, 2.24, 2.48, dx=0.12, dy=0.12, prev_dx=0.06, prev_dy=0.06, ec=GRAY_MID, lw=0.65, zorder=1)
    stacked_back_edge(ax, 2.94, 0.70, 2.24, 2.48, dx=0.06, dy=0.06, ec=GRAY_DARK, lw=0.75, zorder=1)
    box(ax, 2.94, 0.70, 2.24, 2.48, fc="none", ec=INK, lw=0.95, zorder=2)

    ax.text(4.06, 2.95, r"6-Layer Pre-LayerNorm Transformer", fontsize=7.8,
            fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.text(4.06, 2.72, r"$d_{\mathrm{model}}=256,\; 8\ \mathrm{heads},\; d_{\mathrm{FFN}}=1024$",
            fontsize=7.3, color=GRAY_DARK, ha="center", va="center", zorder=4)

    box(ax, 3.08, 1.92, 1.96, 0.62, fc="none", ec=INK, lw=0.75, zorder=3)
    ax.text(4.06, 2.36, "Time-aware RoPE", fontsize=8.0, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    ax.text(4.06, 2.11, r"$\phi_{i,m}=\tau_i\,\omega_m$ (variable rate)",
            fontsize=7.3, color=GRAY_DARK, ha="center", va="center", zorder=4)

    box(ax, 3.08, 1.12, 1.96, 0.66, fc="none", ec=INK, lw=0.75, zorder=3)
    ax.text(3.76, 1.56, "Causal attention", fontsize=8.0, fontweight="bold",
            color=INK, ha="center", va="center", zorder=4)
    ax.text(3.76, 1.31, r"512 steps ($T_{\mathrm{ctx}} \approx 1.05\ \mathrm{s}$)",
            fontsize=6.7, color=GRAY_DARK, ha="center", va="center", zorder=4)
    draw_causal_mask_icon(fig, ax, (4.48, 1.21, 0.46, 0.48))

    ax.text(4.06, 0.88, r"Hidden state $\mathbf{h}_i \in \mathbb{R}^{256}$",
            fontsize=7.6, color=INK, ha="center", va="center", zorder=4)

    arrow(ax, (2.50, 1.94), (2.94, 1.94), color=INK, lw=1.0)
    ax.text(2.72, 2.09, r"$\mathbf{x}_i, \tau_i$", fontsize=7.6, color=INK,
            ha="center", va="center")

    box(ax, 5.62, 1.96, 2.00, 1.22, fc="none", ec=INK, lw=0.90, zorder=2)
    ax.text(6.62, 2.98, "Linear head (40 ch)", fontsize=8.2,
            fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.plot([5.72, 7.52], [2.83, 2.83], color=GRAY_LIGHT, lw=0.7, zorder=3)
    lin_items = [
        (2.67, r"$\cdot$ 31 ray radii ($r_1, \dots, r_{31}$)"),
        (2.46, r"$\cdot$ Polar origin $(R_{\mathrm{p}}, Z_{\mathrm{p}})$"),
        (2.25, r"$\cdot$ Candidate X-points $(X_l, X_u)$"),
        (2.06, r"$\cdot$ Anchor logits $\mathbf{z}^{\mathrm{anc}}$ (3)"),
    ]
    for iy, txt in lin_items:
        ax.text(5.72, iy, txt, fontsize=7.2, color=INK, ha="left", va="center", zorder=4)

    box(ax, 5.62, 0.70, 2.00, 1.08, fc="none", ec=INK, lw=0.95, zorder=2)
    ax.text(6.62, 1.60, "4-Region wall head (2 ch)", fontsize=8.1,
            fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.plot([5.72, 7.52], [1.46, 1.46], color="#d1d5db", lw=0.7, zorder=3)
    wall_items = [
        (1.30, r"$\cdot$ 4 regions + arc lengths $s_r$"),
        (1.09, r"$\cdot$ Shifted antenna $+\Delta R_{\mathrm{ant}}(t)$"),
        (0.86, r"$\cdot$ Exact wall contact ($0.00\ \mathrm{mm}$)"),
    ]
    for iy, txt in wall_items:
        ax.text(5.72, iy, txt, fontsize=7.15,
                color=SCI_GREEN if "0.00" in txt else INK,
                fontweight="bold" if "0.00" in txt else "normal",
                ha="left", va="center", zorder=4)

    ortho_arrow(ax, [(5.18, 1.94), (5.40, 1.94), (5.40, 2.57), (5.62, 2.57)],
                color=INK, lw=0.95)
    ortho_arrow(ax, [(5.40, 1.94), (5.40, 1.24), (5.62, 1.24)],
                color=INK, lw=0.95)

    ortho_arrow(
        ax,
        [(0.22, 0.95), (0.06, 0.95), (0.06, 0.14), (6.62, 0.14), (6.62, 0.70)],
        color=SCI_RUST, lw=0.95, ls="--", zorder=5,
    )
    ax.text(3.75, 0.24, r"Real-time $\Delta R_{\mathrm{ant}}(t)$ (movable outboard antenna)",
            fontsize=7.3, color=SCI_RUST, ha="center", va="center",
            bbox=dict(fc="white", ec="none", pad=1.0), zorder=6)

    ax.text(9.05, 3.38, r"32-ray polar grid ($\Delta\theta=11.25^\circ$) & 4 wall regions",
            fontsize=7.1, style="italic", color=GRAY_DARK, ha="center", va="center")
    draw_west_output(fig, ax, wall, bnd, pole, ant_shift_m=ant_ti_m)

    box(ax, 7.98, 0.08, 2.18, 0.28, fc="none", ec=GRAY_DARK, lw=0.70, ls="--", zorder=2)
    ax.text(9.07, 0.22, r"Loss: $(R,Z)$ MSE $\to$ Huber + Chamfer",
            fontsize=7.0, color=GRAY_DARK, ha="center", va="center", zorder=4)

    ortho_arrow(ax, [(7.62, 2.57), (7.84, 2.57), (7.84, 2.02), (8.06, 2.02)],
                color=INK, lw=0.95)
    ortho_arrow(ax, [(7.62, 1.24), (7.84, 1.24), (7.84, 1.72), (8.06, 1.72)],
                color=INK, lw=0.95)

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    paper_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(paper_pdf, format="pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["pdftoppm", "-png", "-r", "220", "-singlefile", str(paper_pdf), str(preview_png.with_suffix(""))],
            check=True,
        )
    print(f"Wrote:\n  {out_svg}\n  {out_pdf}\n  {paper_pdf}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--npz-dir", default=str(DEFAULT_NPZ_DIR))
    ap.add_argument("--merged-dir", default=str(DEFAULT_MERGED_DIR))
    ap.add_argument("--ant-dir", default=str(DEFAULT_ANT_DIR))
    ap.add_argument("--out-svg", default=str(OUT_SVG))
    ap.add_argument("--out-pdf", default=str(OUT_PDF))
    ap.add_argument("--paper-pdf", default=str(PAPER_PDF))
    ap.add_argument("--preview", default=None, help="Optional PNG preview path")
    args = ap.parse_args(argv)
    plot_architecture(
        npz_dir=pathlib.Path(args.npz_dir),
        merged_dir=pathlib.Path(args.merged_dir),
        ant_dir=pathlib.Path(args.ant_dir),
        out_svg=pathlib.Path(args.out_svg),
        out_pdf=pathlib.Path(args.out_pdf),
        paper_pdf=pathlib.Path(args.paper_pdf),
        preview_png=pathlib.Path(args.preview) if args.preview else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
