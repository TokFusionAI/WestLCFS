"""Plot Figure 6 (``wall_contact_cases.{svg,pdf}``): four representative
cross-chamber wall-contact flip cases among ambiguous limited test slices.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.model.data import antenna_feature  # noqa: E402
from src.model.geometry import lcfs_contour  # noqa: E402
from src.model.metrics import point_to_closed_polyline  # noqa: E402
from tools.plot_case_studies import (  # noqa: E402
    ANTENNA_VERTICES,
    INK,
    SCI_RED,
    SCI_RUST,
    load_wall,
    setup_academic_rc,
    shifted_wall,
)

DEFAULT_CACHE_DIR = REPO_ROOT / "ProjDB/analysis/test_preds/wreg_13ch_ft_huber"
DEFAULT_NPZ_DIR = REPO_ROOT / "ProjDB/datasets/NpzGeom"
WALL_PATH = REPO_ROOT / "configs/west_geom/nice/limiter.txt"
SVG_OUT = REPO_ROOT / "ProjDB/figures/case_study/wall_contact_cases.svg"
PDF_OUT = REPO_ROOT / "ProjDB/paper/figs/wall_contact_cases.pdf"
PNG_OUT = REPO_ROOT / "ProjDB/analysis/figure_qa/wall_contact_cases.png"


def _draw_case(
    ax,
    wall: np.ndarray,
    bt: np.ndarray,
    bp: np.ndarray,
    ct_t: np.ndarray,
    ct_p: np.ndarray,
    shift_m: float,
    t_act: float,
    flip_label: str,
    contact_err_mm: float,
    dsym_mm: float,
    title: str,
    show_ylabel: bool,
) -> None:
    w = shifted_wall(wall, shift_m)
    w_cl = np.vstack([w, w[:1]])
    ax.plot(w_cl[:, 0], w_cl[:, 1], color="#666666", lw=1.0, zorder=1, label="First wall")
    ax.plot(
        w[:ANTENNA_VERTICES, 0],
        w[:ANTENNA_VERTICES, 1],
        color=SCI_RUST,
        lw=1.2,
        zorder=2,
        label="Outboard antenna",
    )

    bt_cl = np.vstack([bt, bt[:1]])
    bp_cl = np.vstack([bp, bp[:1]])
    ax.plot(
        bt_cl[:, 0],
        bt_cl[:, 1],
        color="#5fa8d3",
        lw=4.2,
        alpha=0.50,
        solid_joinstyle="round",
        solid_capstyle="round",
        zorder=3,
        label="Truth LCFS",
    )
    ax.plot(
        bp_cl[:, 0],
        bp_cl[:, 1],
        color="#c0392b",
        lw=0.95,
        marker="o",
        ms=2.8,
        mfc="#c0392b",
        mec="none",
        alpha=0.82,
        zorder=4,
        label="Predicted LCFS",
    )

    ax.plot(
        ct_t[0],
        ct_t[1],
        marker="o",
        ms=5.0,
        mfc="white",
        mec=INK,
        mew=1.1,
        ls="none",
        zorder=5,
        label="Truth contact",
    )
    ax.plot(
        ct_p[0],
        ct_p[1],
        marker="x",
        ms=5.6,
        mew=1.45,
        color=SCI_RED,
        ls="none",
        zorder=6,
        label="Pred. contact",
    )

    ax.set_xlim(1.75, 3.18)
    ax.set_ylim(-0.92, 0.92)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([2.0, 2.5, 3.0])
    ax.set_yticks([-0.8, 0.0, 0.8])
    ax.tick_params(labelsize=7.1, labelleft=show_ylabel)
    ax.set_xlabel(r"$R\ (\mathrm{m})$", fontsize=7.8, labelpad=2.0)
    if show_ylabel:
        ax.set_ylabel(r"$Z\ (\mathrm{m})$", fontsize=7.8, labelpad=2.0)

    info = (
        f"$t = {t_act:.2f}\\ \\mathrm{{s}}$\n"
        f"{flip_label}\n"
        f"$\\Delta c = {contact_err_mm:,.0f}\\ \\mathrm{{mm}}$\n"
        f"$d_{{\\mathrm{{sym}}}} = {dsym_mm:.2f}\\ \\mathrm{{mm}}$"
    )
    ax.text(
        2.47,
        0.00,
        info,
        fontsize=6.8,
        color=INK,
        ha="center",
        va="center",
        linespacing=1.24,
        bbox=dict(fc="white", ec="none", pad=1.4, alpha=0.90),
        zorder=7,
    )
    ax.set_title(title, fontsize=7.9, fontweight="bold", pad=5.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--npz-dir", default=str(DEFAULT_NPZ_DIR))
    args = ap.parse_args(argv)

    setup_academic_rc()
    cache_dir = pathlib.Path(args.cache_dir)
    npz_dir = pathlib.Path(args.npz_dir)

    wall = load_wall(WALL_PATH)
    truth = np.load(cache_dir / "truth.npz")
    s1 = np.load(cache_dir / "s1.npz")

    tgt = truth["target"]
    pred = s1["pred"]
    shot_id = truth["shot_id"]
    time = truth["time"]
    bnd_true = truth["bnd_true"]

    cases = [
        ("a", 1336318, r"Upper$\to$Lower", r"(a) #58415 Flip: Upper$\to$Lower"),
        ("b", 1367145, r"Lower$\to$Upper", r"(b) #58508 Flip: Lower$\to$Upper"),
        ("c", 45358, r"Antenna$\to$Inboard", r"(c) #58296 Flip: Ant.$\to$Inboard"),
        ("d", 328920, r"Inboard$\to$Antenna", r"(d) #58317 Flip: Inboard$\to$Ant."),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(10.2, 3.25), gridspec_kw={"wspace": 0.14})
    for col, (pid, gidx, flip_label, title) in enumerate(cases):
        shot = int(shot_id[gidx])
        t_act = float(time[gidx])
        at_val = int(tgt[gidx, -3:].argmax())
        ap_val = int(pred[gidx, -3:].argmax())
        if at_val != 2 or ap_val != 2:
            raise RuntimeError(f"Expected both anchor=Lim at idx={gidx}, got {at_val}->{ap_val}")

        bt = np.asarray(bnd_true[gidx], dtype=np.float64)
        bp = lcfs_contour(pred[gidx : gidx + 1].astype(np.float64), 31, layout="gmag")[0]
        ct_t = np.asarray(tgt[gidx, 37:39], dtype=np.float64)
        ct_p = np.asarray(pred[gidx, 37:39], dtype=np.float64)
        contact_err_mm = float(np.linalg.norm(ct_p - ct_t) * 1e3)
        d1 = point_to_closed_polyline(bp, bt).mean()
        d2 = point_to_closed_polyline(bt, bp).mean()
        dsym_mm = float(0.5 * (d1 + d2) * 1e3)

        sh = float(antenna_feature(npz_dir / f"{shot}.npz", np.array([t_act], dtype=np.float64), gmag=True)[0, 0])
        print(
            f"Panel ({pid}): shot=#{shot} t={t_act:.3f}s {flip_label} "
            f"contact_err={contact_err_mm:.1f}mm d_sym={dsym_mm:.2f}mm shift={sh*1e3:.2f}mm"
        )

        _draw_case(
            ax=axes[col],
            wall=wall,
            bt=bt,
            bp=bp,
            ct_t=ct_t,
            ct_p=ct_p,
            shift_m=sh,
            t_act=t_act,
            flip_label=flip_label,
            contact_err_mm=contact_err_mm,
            dsym_mm=dsym_mm,
            title=title,
            show_ylabel=(col == 0),
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.99),
        ncol=6,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=6.9,
        handlelength=1.6,
        columnspacing=1.0,
        borderpad=0.30,
    )
    fig.subplots_adjust(left=0.06, right=0.99, top=0.81, bottom=0.145)

    for p in (SVG_OUT, PDF_OUT, PNG_OUT):
        p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SVG_OUT, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(PDF_OUT, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(PNG_OUT, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Wrote {SVG_OUT}")
    print(f"Wrote {PDF_OUT}")
    print(f"Wrote {PNG_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
