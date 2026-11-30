"""Boundary geometry: uniform angle grids, ray-cast radii, and
anchor-indexed 32-ray GMAG contour reconstruction.
"""
import numpy as np

N_CENTER = 2
POINT_NAMES = ("xpoint_lower", "xpoint_upper", "contact")
N_POINT_COLS = 2 * len(POINT_NAMES)


def uniform_theta(n_rho):
    """Uniform angle grid [0, 2π) with ``n_rho`` samples (endpoint excluded)."""
    n = int(n_rho)
    if n < 4:
        raise ValueError(f"n_rho must be >= 4, got {n}")
    return np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)


def n_out_for(n_rho, points=(), anchor=False):
    """Target width: ``n_rho`` radii + 2 centre/pole columns + 2 columns per
    configured point, plus one anchor logit per point when ``anchor`` is True."""
    return int(n_rho) + N_CENTER + (3 if anchor else 2) * len(points)


def point_columns(n_rho, points, name):
    """The two output columns, (R, Z), of point ``name`` among ``points``."""
    start = int(n_rho) + N_CENTER + 2 * tuple(points).index(name)
    return slice(start, start + 2)


def radii_from_polyline(bnd, center, theta):
    """Ray-cast radii of a closed polyline about ``center`` at each angle.

    The smallest positive ray parameter ``t`` with edge parameter ``u`` in
    ``[-1e-9, 1+1e-9]`` is the radius. A non-finite input, or any angle with
    no hit (non-star-shaped slice), returns an all-NaN row.
    """
    bnd = np.asarray(bnd, float)
    c = np.asarray(center, float)
    th = np.asarray(theta, float)
    if not (np.isfinite(bnd).all() and np.isfinite(c).all()
            and np.isfinite(th).all()):
        return np.full(th.shape, np.nan)
    d = np.stack([np.cos(th), np.sin(th)], axis=1)          # (K, 2)
    dx, dy = d[:, None, 0], d[:, None, 1]
    a = bnd[None, :, :]
    e = np.roll(bnd, -1, axis=0) - bnd                      # edge vectors
    ex, ey = e[..., 0], e[..., 1]                           # (1, N)
    ax, ay = a[..., 0], a[..., 1]
    vx, vy = ax - c[0], ay - c[1]
    denom = dx * ey - dy * ex                               # cross(d, e)
    t_num = vx * ey - vy * ex                               # cross(v, e)
    u_num = vx * dy - vy * dx                               # cross(v, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(np.abs(denom) > 1e-12, t_num / denom, np.inf)
        u = np.where(np.abs(denom) > 1e-12, u_num / denom, np.inf)
    hit = np.isfinite(t) & (t > 0) & (u >= -1e-9) & (u < 1 + 1e-9)
    t = np.where(hit, t, np.inf)
    radii = t.min(axis=1)
    if not np.isfinite(radii).all():
        return np.full(th.shape, np.nan)
    return radii


def uniform_contour(radii, centre, theta):
    """``(n, K, 2)`` absolute closed contour from uniform-angle radii
    ``(n, K)`` and the absolute polar centre ``(n, 2)``, in metres."""
    radii = np.asarray(radii, float)
    centre = np.asarray(centre, float)
    theta = np.asarray(theta, float).reshape(-1)
    R = centre[:, 0:1] + radii * np.cos(theta)
    Z = centre[:, 1:2] + radii * np.sin(theta)
    return np.stack([R, Z], axis=-1)


# ── Anchor-indexed 32-ray polar grid (lcfs_layout "gmag") ───────────────
N_GMAG = 32
GMAG_N_RHO = N_GMAG - 1
GMAG_STEP = 2.0 * np.pi / N_GMAG
GMAG_GRID_TOL_DEG = 1.0     # largest |angle - k * 11.25 deg| a slice may have
ANCHOR_TOL_M = 0.002        # anchor candidate within this of GMAG_BND point 0


def gmag_targets(bnd, pole, candidates):
    """``(radii (nt, 31), anchor (nt,) int, ok (nt,) bool)`` from GMAG_BND
    ``bnd`` (nt, 32, 2), the pole (nt, 2) and the candidate points
    (nt, 3, 2) in ``POINT_NAMES`` order (NaN where absent)."""
    bnd = np.asarray(bnd, np.float64)
    pole = np.asarray(pole, np.float64)
    cand = np.asarray(candidates, np.float64)
    v = bnd - pole[:, None, :]
    with np.errstate(invalid="ignore"):
        a = np.unwrap(np.arctan2(v[..., 1], v[..., 0]), axis=1)
        dev = np.degrees(np.abs(a - a[:, :1] - np.arange(N_GMAG) * GMAG_STEP)).max(1)
        d0 = np.linalg.norm(cand - bnd[:, None, 0, :], axis=-1)       # (nt, 3)
    d0 = np.nan_to_num(d0, nan=np.inf)
    near = d0 <= ANCHOR_TOL_M
    anchor = np.where(near.any(1), near.argmax(1), d0.argmin(1))
    ok = (near.any(1) & (dev <= GMAG_GRID_TOL_DEG) & np.isfinite(pole).all(1)
          & (pole != 0).any(1) & np.isfinite(bnd).all((1, 2)))
    radii = np.linalg.norm(v[:, 1:], axis=-1)
    return radii, anchor, ok


def gmag_contour(radii, pole, p0):
    """``(n, 32, 2)`` GMAG polygon: ``p0`` (n, 2), then ``pole + r_k`` at
    ``theta0 + k * GMAG_STEP``, theta0 the angle of ``p0`` from the pole."""
    radii, pole, p0 = (np.asarray(x, np.float64) for x in (radii, pole, p0))
    th = (np.arctan2(p0[:, 1] - pole[:, 1], p0[:, 0] - pole[:, 0])[:, None]
          + np.arange(1, N_GMAG) * GMAG_STEP)
    rest = pole[:, None, :] + radii[..., None] * np.stack([np.cos(th), np.sin(th)], -1)
    return np.concatenate([p0[:, None, :], rest], axis=1)


def gmag_parts(P, n_rho=GMAG_N_RHO):
    """``(radii, pole, candidates (n, 3, 2), anchor logits (n, 3))`` of
    physical gmag rows ``P`` (n_rho + 2 + 6 + 3 columns)."""
    P = np.asarray(P, np.float64)
    n = int(n_rho) + N_CENTER
    k = len(POINT_NAMES)
    return (P[:, :n_rho], P[:, n_rho:n], P[:, n:n + 2 * k].reshape(-1, k, 2),
            P[:, n + 2 * k:n + 3 * k])


def lcfs_contour(P, n_rho, layout="uniform"):
    """``(n, K, 2)`` absolute contour of physical rows ``P`` (prediction or
    target): ``uniform_contour`` on the uniform grid, else the GMAG polygon
    with point 0 the candidate of the largest anchor column."""
    P = np.asarray(P, np.float64)
    if layout in ("uniform", "uniform_pole"):
        return uniform_contour(P[:, :n_rho], P[:, n_rho:n_rho + N_CENTER],
                               uniform_theta(n_rho))
    radii, pole, cand, logits = gmag_parts(P, n_rho)
    p0 = cand[np.arange(len(P)), logits.argmax(1)]
    return gmag_contour(radii, pole, p0)
