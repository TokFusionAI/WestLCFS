"""Slice quality criteria S0-S8 for one shot's GMAG_BND boundary.

  S0 in the discharge   ignitron time >= 0
  S1 finite & sane      all (R, Z) finite, not all zero, every edge > min_edge_cm
  S2 inside the vessel  every vertex within wall_tol_cm of the vessel, and
                        R span > r_span_min (evaluated where S0 and S1 hold)
  S3 center enclosed    winding number about (Rgeom, Zgeom) is +-1
  S4 simply connected   theta about the centre advances strictly one way
  S5 convexity          |shoelace area| / convex-hull area in
                        [convex_min, 1 + convex_eps] (where S0 and S1 hold)
  S6 contact on limiter a limited slice's real GMAG contact point (on the
                        LCFS) is at most contact_gap_mm inside the
                        nearer of the fixed wall and the antenna front
  S7 sustained upper    a slice with a real upper X-point (on the LCFS)
     single null        belongs to an upper single-null episode (gaps of at
                        most usn_gap_s bridged) that lasts at least
                        usn_min_s or lies within usn_near_s of one lasting
                        usn_sustained_s, and whose upper X-point is real on
                        at least usn_min_duty of its slices
  S8 X-points inside    no real X-point (lower or upper, on the LCFS) lies
     the wall           more than xpoint_wall_mm outside the shifted wall
"""
from __future__ import annotations

import dataclasses
import pathlib
import warnings

import numpy as np
from scipy.spatial import ConvexHull, QhullError


@dataclasses.dataclass(frozen=True)
class Criterion:
    code: str
    title: str
    detail: str
    requires: tuple


CRITERIA = (
    Criterion("s0", "in the discharge",
              "ignitron time >= 0; before the shot fires there is no plasma", ()),
    Criterion("s1", "finite & non-degenerate",
              "all (R,Z) finite, not all-zero, no duplicated vertex", ()),
    Criterion("s2", "inside the vessel",
              "every vertex within tolerance of the WEST vessel contour, and big enough",
              ("s0", "s1")),
    Criterion("s3", "center enclosed",
              "winding of the vertex loop about (Rgeom, Zgeom) is +-1; a sentinel or "
              "absent center lands outside and fails here", ()),
    Criterion("s4", "simply connected",
              "theta about the center advances strictly one way, so r(theta) is "
              "single-valued and the curve cannot self-intersect", ()),
    Criterion("s5", "convexity",
              "area/hull ratio within [convex_min, 1]; below rejects notches, above "
              "rejects self-crossing boundaries", ("s0", "s1")),
    Criterion("s6", "contact on a limiter",
              "a limited slice's GMAG contact point (GMAG_BND point 0) lies at most "
              "contact_gap_mm in front of the nearer of the fixed wall and the "
              "GMAG antenna front; slices without one pass", ()),
    Criterion("s7", "sustained upper single null",
              "a slice whose real upper X-point lies on the LCFS belongs to an "
              "upper single-null episode (gaps up to usn_gap_s bridged) of at "
              "least usn_min_s, or within usn_near_s of one of usn_sustained_s, "
              "with the upper X-point real on at least usn_min_duty of it; "
              "slices without one pass", ()),
    Criterion("s8", "X-points inside the wall",
              "no real X-point (lower or upper, within 1 cm of the LCFS) lies more "
              "than xpoint_wall_mm outside the fixed wall and the GMAG antenna "
              "front; slices without a real X-point pass", ()),
)
CODES = tuple(c.code for c in CRITERIA)
PREREQUISITES = tuple(code for code in CODES
                      if any(code in c.requires for c in CRITERIA))
EXCLUSIVE = tuple(code for code in CODES if code not in PREREQUISITES)
NOTE = ("'fail'/'only' arrays are 1-based criterion indices (0 = kept); "
        "'flags' bit i set = criterion i passes, order-free")


@dataclasses.dataclass(frozen=True)
class Verdict:
    passed: dict        # code -> (nt,) bool; S2/S5 only asserted where S0 and S1 hold
    keep: np.ndarray    # (nt,) bool, every criterion passes
    fail: np.ndarray    # (nt,) int8, 1-based first failing criterion, 0 = kept
    only: np.ndarray    # (nt,) int8, the criterion that alone rejects, 0 = none or several
    flags: np.ndarray   # (nt,) uint16, bit i set = criterion i passes


ANTENNA_VERTICES = 26     # the wall's first vertices are the movable antenna limiter
CONTACT_ON_LCFS_M = 0.01  # a real X-point lies within 10 mm of the LCFS
ANCHOR_TOL_M = 0.002      # point-0 candidate match tolerance


def load_wall(path):
    """``(V, 2)`` R-Z vertices of a contour file: ``#`` comments, a header
    row whose first value is ``count``, then ``count`` rows of ``R Z`` in metres."""
    rows = [line.split() for line in pathlib.Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    n = int(round(float(rows[0][0])))
    points = np.array([[float(x) for x in row] for row in rows[1:n + 1]], float)
    if points.shape != (n, 2):
        raise ValueError(f"{path}: header says {n} points, found {points.shape[0]}")
    return points


def boundary_grid(bnd, n_points):
    """``(n_points, 2, nt)`` view of a ``(2 * n_points, nt)`` interleaved boundary."""
    a = np.asarray(bnd, float)
    if a.ndim != 2 or a.shape[0] != 2 * n_points:
        raise ValueError(f"expected a ({2 * n_points}, nt) boundary, got {a.shape}")
    return a.reshape(n_points, 2, -1)


def wall_outside_cm(R, Z, wall):
    """``(nt,)`` largest outward excursion past ``wall`` in cm, 0 where every
    vertex is inside (even-odd rule)."""
    wR, wZ = wall[:, 0], wall[:, 1]
    crossings = np.zeros(R.shape, np.int32)
    dmin = np.full(R.shape, np.inf)
    for i in range(wall.shape[0]):
        j = (i + 1) % wall.shape[0]
        aR, aZ, bR, bZ = wR[i], wZ[i], wR[j], wZ[j]
        if bZ != aZ:
            straddle = (aZ > Z) != (bZ > Z)
            xcross = (bR - aR) * (Z - aZ) / (bZ - aZ) + aR
            crossings += straddle & (R < xcross)
        eR, eZ = bR - aR, bZ - aZ
        L2 = max(eR * eR + eZ * eZ, 1e-18)
        tt = np.clip(((R - aR) * eR + (Z - aZ) * eZ) / L2, 0.0, 1.0)
        np.minimum(dmin, np.hypot(R - (aR + tt * eR), Z - (aZ + tt * eZ)), out=dmin)
    return np.max(np.where(crossings % 2 == 1, 0.0, dmin), axis=0) * 100


def convexity(R, Z):
    """|shoelace area| / convex-hull area of one closed polygon; NaN when
    qhull rejects it (degenerate)."""
    try:
        hull = ConvexHull(np.c_[R, Z])
    except (QhullError, ValueError):
        return np.nan
    area = abs(0.5 * np.sum(R * np.roll(Z, -1) - np.roll(R, -1) * Z))
    return area / hull.volume


def _segment_distance(p, a, b):
    """``(n,)`` distance from points ``p`` (n, 2) to the open polylines with
    segments ``a -> b`` (n, m, 2) or (m, 2)."""
    ab = b - a
    u = np.clip(((p[:, None] - a) * ab).sum(-1) / (ab * ab).sum(-1), 0.0, 1.0)
    return np.linalg.norm(a + u[..., None] * ab - p[:, None], axis=-1).min(1)


def contact_gap(contact, xpoints, R, Z, shift, wall):
    """``(nt,)`` signed distance (m) of each slice's real GMAG contact point
    to the nearer limiter -- the fixed wall or the shifted antenna front --
    positive in front (plasma side), negative behind; NaN where not limited."""
    from matplotlib.path import Path
    contact = np.asarray(contact, float)
    xpoints = np.asarray(xpoints, float)
    shift = np.asarray(shift, float).reshape(-1)
    nt = contact.shape[0]
    gap = np.full(nt, np.nan)
    p0 = np.stack([R[0], Z[0]], -1)
    cand = np.stack([xpoints[:, 0:2], xpoints[:, 2:4], contact], axis=1)
    nonzero = np.isfinite(cand).all(-1) & (cand != 0).any(-1)
    with np.errstate(invalid="ignore"):
        d0 = np.where(nonzero, np.linalg.norm(cand - p0[:, None, :], axis=-1), np.inf)
    near = d0 <= ANCHOR_TOL_M
    limited = near[:, 2] & ~near[:, 0] & ~near[:, 1]
    real = limited & np.isfinite(shift)
    idx = np.flatnonzero(real)
    if not idx.size:
        return gap
    w = np.asarray(wall, float)
    nv = ANTENNA_VERTICES
    p, s = contact[idx], shift[idx]
    fixed = w[nv:]
    d_wall = _segment_distance(p, fixed[:-1], fixed[1:])
    front = np.concatenate([np.broadcast_to(w[-1:], (idx.size, 1, 2)),
                            w[None, :nv] + np.stack([s, np.zeros_like(s)], -1)[:, None],
                            np.broadcast_to(w[nv:nv + 1], (idx.size, 1, 2))], axis=1)
    d_front = _segment_distance(p, front[:, :-1], front[:, 1:])
    inside = np.empty(idx.size, bool)
    for value in np.unique(s):
        k = s == value
        poly = np.concatenate([w[:nv] + [value, 0.0], w[nv:]])
        inside[k] = Path(poly).contains_points(p[k])
    d = np.minimum(d_wall, d_front)
    gap[idx] = np.where(inside, d, -d)
    return gap


def upper_xpoint_real(xpoints, R, Z):
    """``(nt,)`` bool: the GMAG upper X-point is non-zero and on the LCFS."""
    return xpoint_real(xpoints, R, Z, slot=1)


def xpoint_real(xpoints, R, Z, slot):
    """``(nt,)`` bool: GMAG X-point ``slot`` (0 lower, 1 upper) is real --
    non-zero and within ``CONTACT_ON_LCFS_M`` of the slice's LCFS."""
    xp = np.asarray(xpoints, float)[:, 2 * slot:2 * slot + 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        bnd = np.stack([R.T, Z.T], -1)
        on = _segment_distance(xp, bnd, np.roll(bnd, -1, axis=1)) <= CONTACT_ON_LCFS_M
    return on & np.isfinite(xp).all(1) & (xp != 0).any(1)


def short_episodes(mask, time, min_s, gap_s, near_s=0.0, sustained_s=np.inf,
                   min_duty=0.0):
    """``(nt,)`` bool: the ``mask`` slices of transient episodes."""
    mask = np.asarray(mask, bool)
    time = np.asarray(time, float)
    if not mask.any():
        return np.zeros_like(mask)
    dt = float(np.median(np.diff(time))) if time.size > 1 else 0.0
    idx = np.flatnonzero(mask)
    breaks = np.flatnonzero(time[idx[1:]] - time[idx[:-1]] - dt > gap_s + 1e-9) + 1
    runs = np.split(idx, breaks)
    span = [time[r[-1]] - time[r[0]] + dt for r in runs]
    sustained = [(time[r[0]], time[r[-1]]) for r, d in zip(runs, span) if d >= sustained_s]
    out = np.zeros_like(mask)
    for run, d in zip(runs, span):
        t0, t1 = time[run[0]], time[run[-1]]
        near = any(t0 - b <= near_s + 1e-9 and a - t1 <= near_s + 1e-9 for a, b in sustained)
        duty = run.size / (run[-1] - run[0] + 1)
        if (d < min_s and not near) or duty < min_duty:
            out[run] = True
    return out


def outside_wall(points, shift, wall):
    """``(n,)`` signed distance (m) of ``points`` (n, 2) to the shifted
    limiter polygon, positive outside it, negative inside."""
    from matplotlib.path import Path
    p = np.asarray(points, float)
    s = np.asarray(shift, float).reshape(-1)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p).all(1) & np.isfinite(s)
    w = np.asarray(wall, float)
    for value in np.unique(s[ok]):
        k = np.flatnonzero(ok & (s == value))
        poly = np.concatenate([w[:ANTENNA_VERTICES] + [value, 0.0], w[ANTENNA_VERTICES:]])
        d = _segment_distance(p[k], poly, np.roll(poly, -1, axis=0))
        out[k] = np.where(Path(poly).contains_points(p[k]), -d, d)
    return out


def xpoint_excursion(xpoints, R, Z, shift, wall):
    """``(nt,)`` the largest ``outside_wall`` distance (m) of the slice's real
    X-points; NaN where it has none."""
    xp = np.asarray(xpoints, float)
    nt = xp.shape[0]
    shift = np.broadcast_to(np.asarray(shift, float).reshape(-1), (nt,))
    worst = np.full(nt, np.nan)
    for slot in (0, 1):
        real = xpoint_real(xp, R, Z, slot)
        idx = np.flatnonzero(real)
        if idx.size:
            d = outside_wall(xp[idx, 2 * slot:2 * slot + 2], shift[idx], wall)
            worst[idx] = np.fmax(worst[idx], d)
    return worst


def evaluate(bnd, center, time, thresholds, wall, n_points=32, contact=None,
             xpoints=None, antenna_shift=None):
    """S0-S8 over every slice of one shot."""
    g = boundary_grid(bnd, n_points)
    R, Z = g[:, 0, :], g[:, 1, :]
    nt = R.shape[1]
    center = np.asarray(center, float)
    time = np.asarray(time, float).reshape(-1)
    if center.shape != (2, nt):
        raise ValueError(f"center must be (2, {nt}), got {center.shape}")
    if time.shape != (nt,):
        raise ValueError(f"time must be ({nt},), got {time.shape}")
    q = thresholds
    passed = {}
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        edge = np.hypot(np.roll(R, -1, 0) - R, np.roll(Z, -1, 0) - Z)
        min_edge_cm = np.nanmin(edge, axis=0) * 100
        r_span = np.nanmax(R, axis=0) - np.nanmin(R, axis=0)
        n_nonfinite = np.sum(~np.isfinite(g), axis=(0, 1))
        allzero = ~np.any(g != 0, axis=(0, 1))
        theta = np.arctan2(Z - center[1], R - center[0])
        step = (np.diff(np.r_[theta, theta[:1]], axis=0) + np.pi) % (2 * np.pi) - np.pi
        winding = np.sum(step, axis=0) / (2 * np.pi)
        monotonic = np.all(step > 0, axis=0) | np.all(step < 0, axis=0)

        passed["s0"] = time >= 0.0
        passed["s1"] = (n_nonfinite == 0) & ~allzero & (min_edge_cm > q.min_edge_cm)
        gate = passed["s0"] & passed["s1"]
        gated = np.flatnonzero(gate)
        outside_cm = np.full(nt, np.nan)
        ratio = np.full(nt, np.nan)
        if gated.size:
            outside_cm[gated] = wall_outside_cm(R[:, gated], Z[:, gated], wall)
            for j in gated:
                ratio[j] = convexity(R[:, j], Z[:, j])
        passed["s2"] = (outside_cm <= q.wall_tol_cm) & (r_span > q.r_span_min) & gate
        passed["s3"] = (np.isfinite(center).all(axis=0)
                        & (np.abs(np.abs(winding) - 1.0) < q.winding_tol))
        passed["s4"] = monotonic
        passed["s5"] = (ratio >= q.convex_min) & (ratio <= 1.0 + q.convex_eps) & gate
        passed["s6"] = np.ones(nt, bool)
        if contact is not None:
            gap = contact_gap(contact, xpoints, R, Z, antenna_shift, wall)
            passed["s6"] = ~(gap > q.contact_gap_mm * 1e-3)
        passed["s7"] = np.ones(nt, bool)
        if xpoints is not None:
            passed["s7"] = ~short_episodes(upper_xpoint_real(xpoints, R, Z), time,
                                           q.usn_min_s, q.usn_gap_s, q.usn_near_s,
                                           q.usn_sustained_s, q.usn_min_duty)
        passed["s8"] = np.ones(nt, bool)
        if xpoints is not None:
            shift = (np.zeros(nt) if antenna_shift is None
                     else np.asarray(antenna_shift, float).reshape(-1))
            passed["s8"] = ~(xpoint_excursion(xpoints, R, Z, shift, wall)
                             > q.xpoint_wall_mm * 1e-3)
    return _verdict(passed, nt)


def _verdict(passed, nt):
    keep = np.ones(nt, bool)
    for code in CODES:
        keep &= passed[code]
    fail = np.zeros(nt, np.int8)
    for index in range(len(CODES), 0, -1):
        fail[~passed[CODES[index - 1]]] = index
    base = np.ones(nt, bool)
    for code in PREREQUISITES:
        base &= passed[code]
    alone = {}
    for code in EXCLUSIVE:
        mask = base & ~passed[code]
        for other in EXCLUSIVE:
            if other != code:
                mask &= passed[other]
        alone[code] = mask
    for position, code in enumerate(CODES):
        if code in PREREQUISITES:
            mask = ~passed[code]
            for earlier in CODES[:position]:
                mask &= passed[earlier]
            alone[code] = mask
    only = np.zeros(nt, np.int8)
    for index, code in enumerate(CODES, start=1):
        only[alone[code]] = index
    flags = np.zeros(nt, np.uint16)
    for bit, code in enumerate(CODES):
        flags |= passed[code].astype(np.uint16) << bit
    return Verdict(passed=passed, keep=keep, fail=fail, only=only, flags=flags)


def first_failure_counts(verdict):
    """``{code: slices whose first failing criterion is code}``."""
    return {code: int(np.sum(verdict.fail == index))
            for index, code in enumerate(CODES, start=1)}
