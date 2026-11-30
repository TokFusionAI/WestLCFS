"""Plot Train / Validation / Test distributions of magnetic configurations
(Diverted vs. Limited, LSN vs. USN) and 4-region limiter contact locations
across WEST Campaign C7 (Figure 1: ``split_topology_distribution.pdf``).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.model.contact_snap import ANTENNA_VERTICES, NICE_REGION_SLICES  # noqa: E402
from src.model.data import _gmag_parts, antenna_feature  # noqa: E402

SPLIT_PATH = REPO_ROOT / "configs/split_c7.json"
NPZ_DIR = REPO_ROOT / "ProjDB/datasets/NpzGeom"
WALL_PATH = REPO_ROOT / "configs/west_geom/nice/limiter.txt"

CACHE_JSON = REPO_ROOT / "ProjDB/analysis/split_topology_distribution.json"
SVG_DIR = REPO_ROOT / "ProjDB/figures/case_study"
PDF_DIR = REPO_ROOT / "ProjDB/paper/figs"
QA_DIR = REPO_ROOT / "ProjDB/analysis/figure_qa"

SPLITS = ("train", "validation", "test")
SPLIT_LABELS = {"train": "Train", "validation": "Validation", "test": "Test"}
SPLIT_COLORS = {"train": "tab:blue", "validation": "tab:green", "test": "tab:orange"}

REGION_ORDER = (
    ("Inboard bumper", "inboard_bumper", 2, "forestgreen"),
    ("Lower limiter", "lower_limiter", 3, "navy"),
    ("Upper limiter", "upper_limiter", 1, "purple"),
    ("Outboard antenna", "outboard_antenna", 0, "darkorange"),
)
REGION_JSON_KEYS = {0: "outboard_antenna", 1: "upper_limiter", 2: "inboard_bumper", 3: "lower_limiter"}


def load_wall(path: pathlib.Path) -> np.ndarray:
    with open(path) as f:
        n = int(f.readline().strip())
        pts = [tuple(map(float, line.split()[:2])) for line in f if line.strip()]
    return np.asarray(pts[:n], dtype=np.float64)


def shifted_wall(wall: np.ndarray, shift: float) -> np.ndarray:
    w = wall.copy()
    w[:ANTENNA_VERTICES, 0] += float(shift)
    return w


def _assign_regions_for_wall(pts: np.ndarray, wall_shifted: np.ndarray) -> np.ndarray:
    dists = []
    n_w = len(wall_shifted)
    for lo, hi in NICE_REGION_SLICES:
        seg = np.vstack([wall_shifted[lo:hi], wall_shifted[:1]]) if hi == n_w else wall_shifted[lo:hi]
        a = seg[:-1]
        b = seg[1:]
        ab = b - a
        ab2 = np.maximum((ab * ab).sum(axis=-1), 1e-12)
        p = pts[:, None, :]
        u = np.clip(((p - a) * ab).sum(axis=-1) / ab2, 0.0, 1.0)
        q = a + u[..., None] * ab
        d = np.linalg.norm(p - q, axis=-1).min(axis=-1)
        dists.append(d)
    return np.argmin(np.stack(dists, axis=-1), axis=-1)


def compute_stats(split_path: pathlib.Path = SPLIT_PATH, npz_dir: pathlib.Path = NPZ_DIR) -> dict:
    split = json.loads(split_path.read_text())
    base_wall = load_wall(WALL_PATH)

    out = {"splits": {}}
    for sp_name in SPLITS:
        shots = [int(s) for s in split[sp_name]]
        topo_counts = np.zeros(3, dtype=np.int64)
        reg_counts = np.zeros(4, dtype=np.int64)
        total_slices = 0

        for shot in shots:
            npz_path = npz_dir / f"{shot}.npz"
            with np.load(npz_path) as d:
                keep = np.asarray(d["common_valid"], dtype=bool)
                time_arr = np.asarray(d["time"], dtype=np.float64)
            _radii, anchor, _ok, _pole, bnd, _xp, _ct = _gmag_parts(npz_path)
            anc_v = anchor[keep]
            total_slices += int(anc_v.size)
            for c in range(3):
                topo_counts[c] += int((anc_v == c).sum())

            lim_mask = keep & (anchor == 2)
            if lim_mask.any():
                pts_lim = np.asarray(bnd[lim_mask, 0], dtype=np.float64)
                t_lim = time_arr[lim_mask]
                sh = antenna_feature(npz_path, t_lim, gmag=True)[:, 0].astype(np.float64)
                sh_q = np.round(sh, 5)
                for sv in np.unique(sh_q):
                    sub = sh_q == sv
                    w_sh = shifted_wall(base_wall, float(sv))
                    regs = _assign_regions_for_wall(pts_lim[sub], w_sh)
                    for r in range(4):
                        reg_counts[r] += int((regs == r).sum())

        lim_total = int(topo_counts[2])
        topo_dict = {
            "LSN": int(topo_counts[0]),
            "USN": int(topo_counts[1]),
            "Limited": int(topo_counts[2]),
        }
        topo_pct = {k: (100.0 * v / max(total_slices, 1)) for k, v in topo_dict.items()}
        reg_dict = {REGION_JSON_KEYS[r]: int(reg_counts[r]) for r in range(4)}
        reg_pct = {k: (100.0 * v / max(lim_total, 1)) for k, v in reg_dict.items()}

        out["splits"][sp_name] = {
            "n_shots": len(shots),
            "total_slices": total_slices,
            "limited_slices": lim_total,
            "topology_counts": topo_dict,
            "topology_pct": topo_pct,
            "region_counts": reg_dict,
            "region_pct": reg_pct,
        }

    CACHE_JSON.parent.mkdir(parents=True, exist_ok=True)
    CACHE_JSON.write_text(json.dumps(out, indent=2))
    print(f"Wrote {CACHE_JSON}")
    return out


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.edgecolor": "black",
            "axes.linewidth": 0.78,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _fmt_pct(v: float) -> str:
    return f"{v:.1f}%" if v >= 10.0 else f"{v:.2f}%"


def _draw_west_wall_key(ax, base_wall: np.ndarray) -> None:
    w = shifted_wall(base_wall, 0.0045)
    n_w = len(w)
    w_cl = np.vstack([w, w[:1]])
    ax.plot(w_cl[:, 0], w_cl[:, 1], color="lightgray", lw=0.8, zorder=1)
    for _label, _key, r_idx, col in REGION_ORDER:
        lo, hi = NICE_REGION_SLICES[r_idx]
        seg = np.vstack([w[lo:hi], w[:1]]) if hi == n_w else w[lo:hi]
        ax.plot(seg[:, 0], seg[:, 1], color=col, lw=2.3, solid_capstyle="round", zorder=3)

    ax.text(2.45, 0.86, "Upper\nlimiter", color="purple", fontsize=6.8, fontweight="bold", ha="center", va="bottom")
    ax.text(2.45, -0.86, "Lower\nlimiter", color="navy", fontsize=6.8, fontweight="bold", ha="center", va="top")
    ax.text(1.97, 0.00, "Inboard\nbumper", color="forestgreen", fontsize=6.5, fontweight="bold", ha="left", va="center")
    ax.text(2.93, 0.00, "Outboard\nantenna", color="darkorange", fontsize=6.5, fontweight="bold", ha="right", va="center")

    ax.set_xlim(1.75, 3.22)
    ax.set_ylim(-1.14, 1.14)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([2.0, 2.5, 3.0])
    ax.set_yticks([-0.8, 0.0, 0.8])
    ax.tick_params(labelsize=7.2, direction="in", top=True, right=True)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    ax.set_xlabel(r"$R$ (m)", fontsize=8.0, labelpad=2.0)
    ax.set_ylabel(r"$Z$ (m)", fontsize=8.0, labelpad=2.0)
    ax.set_title("(c) WEST first-wall regions", fontsize=8.8, fontweight="bold", pad=8.0)


def plot_split_topology(stats: dict) -> None:
    """Plot 100% Stacked Bar (Diverted[LSN+USN] vs Limited) + Limited 4-region bars + WEST wall key."""
    _setup_rc()
    base_wall = load_wall(WALL_PATH)
    fig, (ax1, ax2, ax3) = plt.subplots(
        1,
        3,
        figsize=(12.4, 4.15),
        gridspec_kw={"width_ratios": [1.35, 1.40, 0.90], "wspace": 0.42},
    )

    y_pos = np.arange(len(SPLITS))[::-1]
    bar_h = 0.50
    lsn_vals = [stats["splits"][s]["topology_pct"]["LSN"] for s in SPLITS]
    usn_vals = [stats["splits"][s]["topology_pct"]["USN"] for s in SPLITS]
    lim_vals = [stats["splits"][s]["topology_pct"]["Limited"] for s in SPLITS]
    div_vals = [l + u for l, u in zip(lsn_vals, usn_vals)]

    ax1.barh(y_pos, lsn_vals, height=bar_h, color="steelblue", edgecolor="black", lw=0.5, label="Diverted: LSN")
    ax1.barh(
        y_pos,
        usn_vals,
        left=lsn_vals,
        height=bar_h,
        color="crimson",
        edgecolor="black",
        lw=0.5,
        label="Diverted: USN",
    )
    ax1.barh(
        y_pos,
        lim_vals,
        left=div_vals,
        height=bar_h,
        color="sandybrown",
        edgecolor="black",
        lw=0.5,
        label="Limited (wall contact)",
    )

    for y, lsn, usn, lim, div in zip(y_pos, lsn_vals, usn_vals, lim_vals, div_vals):
        ax1.text(lsn * 0.5, y, f"LSN\n{lsn:.1f}%", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
        ax1.plot([0.5, div - 0.5], [y + bar_h * 0.5 + 0.06, y + bar_h * 0.5 + 0.06], color="steelblue", lw=1.0)
        ax1.text(
            div * 0.5,
            y + bar_h * 0.5 + 0.09,
            f"Diverted: {div:.1f}%  (USN: {usn:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="black",
        )
        if lim >= 12.0:
            ax1.text(div + lim * 0.5, y, f"Lim.\n{lim:.1f}%", ha="center", va="center", color="black", fontsize=7.3, fontweight="bold")
        else:
            ax1.text(div + lim * 0.5, y, f"{lim:.1f}%", ha="center", va="center", color="black", fontsize=6.8, fontweight="bold")

    ylabels_a = [
        f"{SPLIT_LABELS[s]}\n({stats['splits'][s]['n_shots']} shots,\n{stats['splits'][s]['total_slices']/1e6:.2f}M)"
        for s in SPLITS
    ]
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ylabels_a, fontsize=7.6)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(-0.55, 2.75)
    ax1.set_xlabel("Share of valid time slices (%)", fontsize=8.2)
    ax1.set_title("(a) Diverted (LSN + USN) vs. Limited", fontsize=8.8, fontweight="bold", pad=8.0)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=7.2, handlelength=1.2, columnspacing=0.9)
    ax1.tick_params(axis="x", labelsize=7.5)

    y_reg = np.arange(len(REGION_ORDER))[::-1]
    bh = 0.24
    offsets = (bh, 0.0, -bh)
    for sp_name, dy in zip(SPLITS, offsets):
        sd = stats["splits"][sp_name]
        vals = [sd["region_pct"][r_key] for _, r_key, _, _ in REGION_ORDER]
        bars = ax2.barh(
            y_reg + dy,
            vals,
            height=bh,
            color=SPLIT_COLORS[sp_name],
            edgecolor="black",
            lw=0.45,
            alpha=0.90,
            label=SPLIT_LABELS[sp_name],
            zorder=3,
        )
        for rect, v in zip(bars, vals):
            ax2.text(
                v + 1.2,
                rect.get_y() + rect.get_height() / 2.0,
                _fmt_pct(v),
                ha="left",
                va="center",
                fontsize=6.8,
                color="black",
            )

    ax2.set_yticks(y_reg)
    ax2.set_yticklabels([lbl.replace(" ", "\n") for lbl, _, _, _ in REGION_ORDER], fontsize=7.8, fontweight="bold")
    for tick_lbl, (_, _, _, col) in zip(ax2.get_yticklabels(), REGION_ORDER):
        tick_lbl.set_color(col)
    ax2.set_xlim(0, 86)
    ax2.set_xlabel("Share of limited slices (%)", fontsize=8.2)
    ax2.set_title("(b) Limited wall-contact locations", fontsize=8.8, fontweight="bold", pad=8.0)
    ax2.grid(axis="x", color="lightgray", linestyle="--", lw=0.6, zorder=0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=3, frameon=False, fontsize=7.5, handlelength=1.2)
    ax2.tick_params(axis="x", labelsize=7.5)

    _draw_west_wall_key(ax3, base_wall)

    fig.subplots_adjust(left=0.095, right=0.985, top=0.88, bottom=0.22)
    _save(fig, "split_topology_distribution")


def _save(fig, stem: str) -> None:
    SVG_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    svg_p = SVG_DIR / f"{stem}.svg"
    pdf_p = PDF_DIR / f"{stem}.pdf"
    png_p = QA_DIR / f"{stem}.png"
    fig.savefig(svg_p, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Wrote {svg_p}")
    print(f"Wrote {pdf_p}")
    print(f"Wrote {png_p}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from-cache", action="store_true", help="Reuse cached JSON stats")
    ap.add_argument("--split", default=str(SPLIT_PATH))
    ap.add_argument("--npz", default=str(NPZ_DIR))
    args = ap.parse_args()

    if args.from_cache and CACHE_JSON.exists():
        stats = json.loads(CACHE_JSON.read_text())
    else:
        stats = compute_stats(pathlib.Path(args.split), pathlib.Path(args.npz))

    plot_split_topology(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
