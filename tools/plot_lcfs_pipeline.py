"""Generate Figure 2 (``lcfs_pipeline_shot58296_t20.000.{svg,pdf}``):
anchor-indexed 32-ray LCFS parameterization workflow on WEST discharge #58296
at t = 20.000 s.

Reads directly from ``NpzGeom/<shot>.npz`` and ``GMagH5/<shot>.h5`` (no model
checkpoint required), renders the three component panels cleanly, joins them
left-to-right with arrows, and converts the combined SVG to PDF via
``rsvg-convert``.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.config import load_data_config  # noqa: E402
from src.model.geometry import ANCHOR_TOL_M, radii_from_polyline, uniform_theta  # noqa: E402

NICE_GEOM = REPO_ROOT / "configs" / "west_geom" / "nice"
ANCHOR_LABELS = ("lower X-point", "upper X-point", "contact point")
WALL_MARGIN = 0.05
XPOINT_TOL = 0.01

LW = 1.2
OUTER_SURFACE = dict(color="0.25", lw=LW)
INNER_SURFACE = dict(color="0.6", lw=LW)
LIMITER = dict(color="#9467bd", lw=LW)
PASSIVE = dict(color="0.45", lw=0.8)
IN_VESSEL_HANDLES = [
    Line2D([], [], label="limiter", **LIMITER),
    Line2D([], [], label="passive structures", **PASSIVE),
]

PLASMA_CMAP = LinearSegmentedColormap.from_list(
    "plasma_hot", plt.get_cmap("hot")(np.linspace(0.08, 1.0, 256))
)
PLASMA_HANDLE = Patch(fc=plt.get_cmap("hot")(0.55), ec="none", label="plasma")
PLASMA_FALLOFF = 1.8

ROOT_RE = re.compile(r"<svg\b[^>]*>", re.S)
SIZE_RE = re.compile(r'\b(width|height)="([\d.]+)(pt|px)?"')
ID_RE = re.compile(r'\bid="([^"]+)"')


def _closed(a: np.ndarray) -> np.ndarray:
    return np.vstack([a, a[:1]])


def _rows(path: pathlib.Path) -> list[list[float]]:
    return [
        [float(v) for v in line.split()]
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def _outlines(rows: list[list[float]], count: int):
    out = []
    for _ in range(count):
        n = int(rows[0][0])
        out.append(np.array([r[:2] for r in rows[1 : n + 1]]))
        rows = rows[n + 1 :]
    return out, rows


def load_nice_machine(geom: pathlib.Path = NICE_GEOM) -> dict:
    v_rows = _rows(geom / "vessel.txt")
    v_flat, _ = _outlines(v_rows[1:], 2 * int(v_rows[0][0]))
    l_rows = _rows(geom / "limiter.txt")
    p_rows = _rows(geom / "passive_structure.txt")
    return {
        "limiter": np.array([r[:2] for r in l_rows[1 : int(l_rows[0][0]) + 1]]),
        "vessel": list(zip(v_flat[0::2], v_flat[1::2])),
        "passive": _outlines(p_rows[1:], int(p_rows[0][0]))[0],
    }


def _nearest_xpoints(gmag_h5: pathlib.Path, t_target: float) -> np.ndarray:
    with h5py.File(gmag_h5, "r") as h5:
        posx = h5["inputs/GMAG_POSX"][:].astype(np.float64) / 1000.0
        t = h5["inputs/GMAG_POSX_time"][:].astype(np.float64).reshape(-1)
    order = np.argsort(t, kind="stable")
    t_px, posx = t[order], posx[:, order]
    if t_px.size == 0:
        return np.full(4, np.nan)
    if t_px.size == 1:
        return posx[:, 0]
    idx = int(np.clip(np.searchsorted(t_px, t_target), 1, len(t_px) - 1))
    take_left = abs(t_px[idx - 1] - t_target) < abs(t_px[idx] - t_target)
    return posx[:, idx - 1 if take_left else idx]


def _actual_xpoints(xp_row: np.ndarray, bnd: np.ndarray) -> np.ndarray:
    pts = np.asarray(xp_row, np.float64).reshape(2, 2)
    d = np.linalg.norm(pts[:, None] - bnd[None], axis=2).min(1)
    return pts[d <= XPOINT_TOL]


def load_slice(npz_dir: pathlib.Path, gmag_dir: pathlib.Path, shot: int, time: float) -> dict:
    with np.load(npz_dir / f"{shot}.npz") as d:
        t_all, valid = d["time"], d["valid"]
        idx = np.flatnonzero(valid)
        j = idx[np.argmin(np.abs(t_all[idx] - time))]
        t_act = float(t_all[j])
        bnd = np.asarray(d["bnd_RZ"][j], float)
        centre = np.asarray(d["center"][j], float)
        pole = np.asarray(d["pole"][j], float)
        xp = np.asarray(d["xpoints"][j], float)
        ct = np.asarray(d["contact"][j], float)
        cand = np.stack([xp[0:2], xp[2:4], ct], axis=0)
        d0 = np.linalg.norm(cand - bnd[0], axis=-1)
        anchor_name = ANCHOR_LABELS[int(np.argmin(d0))] if (np.isfinite(d0).any() and d0.min() <= ANCHOR_TOL_M) else "anchor"
    xp_raw = _nearest_xpoints(gmag_dir / f"{shot}.h5", t_act)
    return {
        "shot": shot,
        "t": t_act,
        "bnd": bnd,
        "centre": centre,
        "pole": pole,
        "xp": _actual_xpoints(xp_raw, bnd),
        "anchor_name": anchor_name,
    }


def _fill_plasma(ax, contour: np.ndarray, centre: np.ndarray) -> None:
    lo, hi = contour.min(axis=0), contour.max(axis=0)
    theta = uniform_theta(1440)
    r_edge = radii_from_polyline(contour, centre, theta)
    R, Z = np.meshgrid(np.linspace(lo[0], hi[0], 400), np.linspace(lo[1], hi[1], 400))
    ang = np.mod(np.arctan2(Z - centre[1], R - centre[0]), 2 * np.pi)
    rho = np.hypot(R - centre[0], Z - centre[1]) / np.interp(
        ang, np.r_[theta, 2 * np.pi], np.r_[r_edge, r_edge[0]]
    )
    glow = np.clip(1 - rho ** 2, 0, 1) ** PLASMA_FALLOFF
    image = ax.imshow(
        glow,
        extent=(lo[0], hi[0], lo[1], hi[1]),
        origin="lower",
        cmap=PLASMA_CMAP,
        vmin=0,
        vmax=1,
        interpolation="bilinear",
        zorder=0.5,
        aspect="auto",
    )
    patch = Polygon(contour, closed=True, fc="none", ec="none", transform=ax.transData)
    ax.add_patch(patch)
    image.set_clip_path(patch)


def _draw_full_vessel(snap: dict, machine: dict, out: pathlib.Path) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 5.6))
    for ps in machine["passive"]:
        c = _closed(ps)
        ax.plot(c[:, 0], c[:, 1], zorder=1, **PASSIVE)
    c_lim = _closed(machine["limiter"])
    ax.plot(c_lim[:, 0], c_lim[:, 1], zorder=1, **LIMITER)

    outer, inner = machine["vessel"][0]
    walls = [
        (outer, OUTER_SURFACE["color"], "vessel, outer surface"),
        (inner, INNER_SURFACE["color"], "vessel, inner surface"),
    ]
    for contour, colour, label in walls:
        c = _closed(contour)
        ax.plot(c[:, 0], c[:, 1], color=colour, lw=1.2, zorder=1, label=label)

    _fill_plasma(ax, snap["bnd"], snap["centre"])
    b = _closed(snap["bnd"])
    ax.plot(b[:, 0], b[:, 1], color="k", lw=1.6, label="LCFS")
    xp = snap["xp"]
    if len(xp):
        ax.plot(xp[:, 0], xp[:, 1], ls="none", marker="x", ms=9, mew=2.0, color="#1f77b4", label="X-points")
    ax.plot(*snap["centre"], ls="none", marker="+", ms=11, mew=2.0, color="k", label="plasma geometry center")

    every = np.vstack([w for w, _c, _l in walls])
    ax.set_xlim(every[:, 0].min() - WALL_MARGIN, every[:, 0].max() + WALL_MARGIN)
    ax.set_ylim(every[:, 1].min() - WALL_MARGIN, every[:, 1].max() + WALL_MARGIN)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("R (m)")
    ax.set_ylabel("Z (m)")
    handles = ax.get_legend_handles_labels()[0] + [PLASMA_HANDLE] + IN_VESSEL_HANDLES
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7, borderaxespad=0)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _draw_zoom_lcfs(snap: dict, out: pathlib.Path) -> None:
    fig, ax = plt.subplots(figsize=(4.4, 5.6))
    _fill_plasma(ax, snap["bnd"], snap["centre"])
    b = _closed(snap["bnd"])
    ax.plot(b[:, 0], b[:, 1], color="k", lw=1.6, label="LCFS")
    xp = snap["xp"]
    if len(xp):
        ax.plot(xp[:, 0], xp[:, 1], ls="none", marker="x", ms=9, mew=2.0, color="#1f77b4", zorder=5, label="X-points")
    ax.set_xlim(snap["bnd"][:, 0].min() - WALL_MARGIN, snap["bnd"][:, 0].max() + WALL_MARGIN)
    ax.set_ylim(snap["bnd"][:, 1].min() - WALL_MARGIN, snap["bnd"][:, 1].max() + WALL_MARGIN)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("R (m)")
    ax.set_ylabel("Z (m)")
    handles = ax.get_legend_handles_labels()[0] + [PLASMA_HANDLE]
    ax.legend(handles=handles, loc="upper right", fontsize=8, frameon=False)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _draw_gmag_discretization(snap: dict, out: pathlib.Path) -> None:
    bnd, pole, anchor_name = snap["bnd"], snap["pole"], snap["anchor_name"]

    def draw_pts(ax):
        b = _closed(bnd)
        ax.plot(b[:, 0], b[:, 1], color="0.6", lw=0.9, zorder=1)
        ax.plot(bnd[1:, 0], bnd[1:, 1], "o", ms=4, color="k", zorder=3, label="GMAG_BND points 1–31")
        ax.plot(*bnd[0], "x", ms=8, mew=2.0, color="#1f77b4", zorder=5, label=f"point 0: {anchor_name}")
        ax.plot(*pole, "+", ms=12, mew=2, color="crimson", zorder=4, label="GMAG_EXTREM pole ($R_p, Z_p$)")

    def setup_rz(ax, pts, margin=0.06):
        ax.set_xlim(pts[:, 0].min() - margin, pts[:, 0].max() + margin)
        ax.set_ylim(pts[:, 1].min() - margin, pts[:, 1].max() + margin)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("R (m)")
        ax.set_ylabel("Z (m)")

    fig = plt.figure(figsize=(9.6, 5.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.22], hspace=0.38, wspace=0.28)

    ax0 = fig.add_subplot(gs[0, 0])
    draw_pts(ax0)
    setup_rz(ax0, np.vstack([bnd, pole]))
    ax0.set_title("GMAG_BND: 32 boundary points", fontsize=10)
    ax0.legend(loc="center", bbox_to_anchor=(0.5, 0.62), fontsize=6.2, framealpha=0.9)

    ax1 = fig.add_subplot(gs[0, 1])
    draw_pts(ax1)
    for k in range(1, len(bnd)):
        bold = k % 8 == 0
        ax1.plot(
            [pole[0], bnd[k, 0]],
            [pole[1], bnd[k, 1]],
            color="#2b5797" if bold else "#9ecae1",
            lw=1.1 if bold else 0.7,
            zorder=2 if bold else 0,
        )
    ax1.plot([pole[0], bnd[0, 0]], [pole[1], bnd[0, 1]], color="#d95f02", lw=1.4, ls="--", zorder=2)

    labels = []
    for k, text, col in (
        (0, "k=0\n(anchor)", "#d95f02"),
        (8, "k=8 (+90°)", "#2b5797"),
        (16, "k=16 (+180°)", "#2b5797"),
        (24, "k=24 (+270°)", "#2b5797"),
    ):
        v = bnd[k] - pole
        u = v / np.linalg.norm(v)
        offset = 0.08 + 0.07 * abs(u[0]) if k != 0 else 0.11
        pos = bnd[k] + offset * u
        labels.append(pos)
        ax1.text(
            *pos,
            text,
            fontsize=6.3,
            color=col,
            ha="center",
            va="center",
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.88),
        )
    setup_rz(ax1, np.vstack([bnd, pole] + labels), margin=0.09)
    x0, x1 = ax1.get_xlim()
    ax1.set_xlim(x0 - 0.10, x1 + 0.10)
    ax1.set_title(
        "32 rays from the pole, Δθ = 11.25°\n"
        r"ray 0 through anchor; $r_1\dots r_{31}$ to GMAG_BND",
        fontsize=9.8,
    )

    sx = fig.add_subplot(gs[1, :])
    groups = [
        (
            "31 radii (Δθ = 11.25°)",
            "#2b5797",
            [
                ("$r_1$", "#c6dbef", 1.15),
                ("$r_2$", "#c6dbef", 1.15),
                ("$r_3$", "#c6dbef", 1.15),
                ("······", None, 1.5),
                ("$r_{30}$", "#c6dbef", 1.25),
                ("$r_{31}$", "#c6dbef", 1.25),
            ],
        ),
        ("pole (2)", "crimson", [("$R_p$", "#fcbba1", 1.25), ("$Z_p$", "#fcbba1", 1.25)]),
        (
            "candidates: $X_l, X_u, C$ (6)",
            "#238b45",
            [
                ("$R_{X_l}$", "#c7e9c0", 1.35),
                ("$Z_{X_l}$", "#c7e9c0", 1.35),
                ("$R_{X_u}$", "#c7e9c0", 1.35),
                ("$Z_{X_u}$", "#c7e9c0", 1.35),
                ("$R_c$", "#c7e9c0", 1.25),
                ("$Z_c$", "#c7e9c0", 1.25),
            ],
        ),
        (
            "anchor (3)",
            "#6a51a3",
            [("$a_l$", "#dadaeb", 1.15), ("$a_u$", "#dadaeb", 1.15), ("$a_c$", "#dadaeb", 1.15)],
        ),
    ]
    x = 0.0
    for g_label, g_color, cells in groups:
        gx0 = x
        for label, fc, w in cells:
            if fc is not None:
                sx.add_patch(plt.Rectangle((x, 0), w, 1, fc=fc, ec="k", lw=0.8))
            sx.text(x + w / 2, 0.5, label, ha="center", va="center", fontsize=8.5)
            x += w
        sx.annotate(
            "",
            xy=(gx0 + 0.06, -0.25),
            xytext=(x - 0.06, -0.25),
            arrowprops=dict(arrowstyle="<->", lw=0.8, color=g_color),
        )
        sx.text((gx0 + x) / 2, -0.52, g_label, ha="center", va="top", fontsize=7.8, color=g_color)
    sx.set_xlim(-0.15, x + 0.15)
    sx.set_ylim(-1.15, 1.08)
    sx.set_aspect("equal")
    sx.axis("off")
    sx.set_title("target vector: 42 channels (31 radii + 2 pole + 6 candidates + 3 anchor)", fontsize=9)

    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _read_svg(path: pathlib.Path, prefix: str) -> tuple[float, float, str]:
    text = path.read_text()
    text = text[text.index("<svg") :]
    root = ROOT_RE.match(text).group(0)
    size = {k: float(v) for k, v, _unit in SIZE_RE.findall(root)}
    for old in set(ID_RE.findall(text)):
        new = f"{prefix}{old}"
        text = re.sub(rf'\bid="{re.escape(old)}"', f'id="{new}"', text)
        text = re.sub(rf'#{re.escape(old)}(?=["\)])', f"#{new}", text)
    return size["width"], size["height"], text


def _combine_svg(inputs: list[pathlib.Path], out: pathlib.Path, gap: float = 60.0, pad: float = 6.0, labels=("", "VacTH")) -> None:
    figs = [_read_svg(p, f"f{i}_") for i, p in enumerate(inputs)]
    height = max(h for _w, h, _b in figs) + 2 * pad
    width = sum(w for w, _h, _b in figs) + gap * (len(figs) - 1) + 2 * pad
    parts, x = [], pad
    for i, (w, h, body) in enumerate(figs):
        y = (height - h) / 2
        body = ROOT_RE.sub(
            lambda m: SIZE_RE.sub("", m.group(0)).replace(
                "<svg", f'<svg x="{x:.3f}" y="{y:.3f}" width="{w}" height="{h}"', 1
            ),
            body,
            count=1,
        )
        parts.append(body)
        x += w
        if i < len(figs) - 1:
            x0, x1, yc = x + 0.18 * gap, x + 0.82 * gap, height / 2
            xh, half, head, half_head = x1 - 16.0, 9.0, 16.0, 18.0
            pts = [(x0, yc - half), (xh, yc - half), (xh, yc - half_head), (x1, yc),
                   (xh, yc + half_head), (xh, yc + half), (x0, yc + half)]
            parts.append('<polygon fill="#c8c8c8" points="' + " ".join(f"{px:.2f},{py:.2f}" for px, py in pts) + '"/>')
            if i < len(labels) and labels[i]:
                lbl = labels[i].replace("&", "&amp;").replace("<", "&lt;")
                parts.append(
                    f'<text x="{x + 0.5 * gap:.2f}" y="{yc - 24:.2f}" '
                    f'font-family="Arial, Helvetica, sans-serif" font-size="11" '
                    f'fill="#222222" text-anchor="middle">{lbl}</text>'
                )
            x += gap
    svg = (
        '<?xml version="1.0" encoding="utf-8" standalone="no"?>\n'
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'xmlns:xlink="http://www.w3.org/1999/xlink" version="1.1" '
        f'width="{width:.3f}pt" height="{height:.3f}pt" '
        f'viewBox="0 0 {width:.3f} {height:.3f}">\n'
        '<rect width="100%" height="100%" fill="white"/>\n'
        + "\n".join(parts)
        + "\n</svg>\n"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg)


def main(argv=None) -> int:
    data_cfg = load_data_config()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shot", type=int, default=58296)
    ap.add_argument("--time", type=float, default=20.0)
    ap.add_argument("--npz", default=str(data_cfg.npz_dir))
    ap.add_argument("--gmag-dir", default=str(data_cfg.gmag_dir))
    ap.add_argument("--out-svg", default=None)
    ap.add_argument("--out-pdf", default=None)
    args = ap.parse_args(argv)

    snap = load_slice(pathlib.Path(args.npz), pathlib.Path(args.gmag_dir), args.shot, args.time)
    stem = f"lcfs_pipeline_shot{args.shot}_t{snap['t']:.3f}"
    out_svg = pathlib.Path(args.out_svg) if args.out_svg else REPO_ROOT / "ProjDB/figures/workflow/pipeline" / f"{stem}.svg"
    out_pdf = pathlib.Path(args.out_pdf) if args.out_pdf else REPO_ROOT / "ProjDB/paper/figs" / f"{stem}.pdf"

    machine = load_nice_machine()
    with tempfile.TemporaryDirectory(prefix="lcfs_pipe_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        p0 = tmp_dir / "panel0_vessel.svg"
        p1 = tmp_dir / "panel1_zoom.svg"
        p2 = tmp_dir / "panel2_gmag.svg"
        _draw_full_vessel(snap, machine, p0)
        _draw_zoom_lcfs(snap, p1)
        _draw_gmag_discretization(snap, p2)
        _combine_svg([p0, p1, p2], out_svg, gap=60.0, labels=("", "VacTH"))

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(out_pdf), str(out_svg)], check=True)
    print(f"Wrote {out_svg}")
    print(f"Wrote {out_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
