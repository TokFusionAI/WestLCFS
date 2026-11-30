"""Native closed-contour distance/geometry metrics, CCC, per-shot scoring,
and paired bootstrap.
"""
import numpy as np

from .geometry import uniform_contour

_WIDTH_EPS = 1e-12

SLICE_MEAN_KEYS = ("mean_symmetric_mm", "chamfer_rms_mm", "area_abs_m2",
                   "centroid_mm", "elongation_abs",
                   "triangularity_upper_abs", "triangularity_lower_abs")

METRIC_COLUMNS = (
    "mean_symmetric_mm", "p95_mm", "chamfer_rms_mm", "hausdorff_mm",
    "area_abs_m2", "centroid_mm", "elongation_abs",
    "triangularity_upper_abs", "triangularity_lower_abs",
    "ccc", "radii_mse", "centre_mse")


def point_to_closed_polyline(points, contour):
    """Euclidean distance from each point to a closed polyline (N, 2) in input units."""
    p = np.asarray(points, float)
    a = np.asarray(contour, float)
    b = np.roll(a, -1, axis=0)
    ab = b - a
    den = np.maximum((ab * ab).sum(1), 1e-24)
    ap = p[:, None, :] - a[None, :, :]
    u = np.clip(
        (ap * ab[None, :, :]).sum(2) / den[None, :],
        0.0, 1.0)
    nearest = a[None, :, :] + u[:, :, None] * ab[None, :, :]
    return np.sqrt(
        ((p[:, None, :] - nearest) ** 2).sum(2)
    ).min(1)


def _shoelace_area_centroid(contour):
    """(signed_area, centroid (R, Z)) of a closed polyline via the shoelace formula."""
    a = np.asarray(contour, float)
    b = np.roll(a, -1, axis=0)
    cross = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]
    area = 0.5 * cross.sum()
    centroid = np.array([
        ((a[:, 0] + b[:, 0]) * cross).sum() / (6.0 * area),
        ((a[:, 1] + b[:, 1]) * cross).sum() / (6.0 * area),
    ])
    return area, centroid


def _contour_geometry(contour):
    """(enclosed_area, centroid, kappa, delta_upper, delta_lower) of one closed contour."""
    a = np.asarray(contour, float)
    area, centroid = _shoelace_area_centroid(a)
    width = np.maximum(a[:, 0].max() - a[:, 0].min(), _WIDTH_EPS)
    kappa = (a[:, 1].max() - a[:, 1].min()) / width
    half_width = 0.5 * width
    delta_u = (centroid[0] - a[np.argmax(a[:, 1]), 0]) / half_width
    delta_l = (centroid[0] - a[np.argmin(a[:, 1]), 0]) / half_width
    return abs(area), centroid, kappa, delta_u, delta_l


def native_contour_metrics(pred, true):
    """Bidirectional contour-distance and geometry-error metrics per slice."""
    pred = np.asarray(pred, float)
    true = np.asarray(true, float)
    if pred.ndim == 2:
        pred = pred[None]
    if true.ndim == 2:
        true = true[None]
    if len(pred) != len(true):
        raise ValueError(
            f"pred/true batch mismatch: {len(pred)} vs {len(true)}")
    keys = ("mean_symmetric_mm", "p95_mm", "chamfer_rms_mm", "hausdorff_mm",
            "area_abs_m2", "centroid_mm", "elongation_abs",
            "triangularity_upper_abs", "triangularity_lower_abs")
    out = {k: np.zeros(len(pred)) for k in keys}
    for i, (pc, tc) in enumerate(zip(pred, true)):
        d_pt = point_to_closed_polyline(pc, tc)
        d_tp = point_to_closed_polyline(tc, pc)
        combined = np.concatenate([d_pt, d_tp])
        out["mean_symmetric_mm"][i] = 500.0 * (d_pt.mean() + d_tp.mean())
        out["p95_mm"][i] = 1000.0 * np.percentile(combined, 95)
        out["chamfer_rms_mm"][i] = 1000.0 * np.sqrt(
            0.5 * ((d_pt ** 2).mean() + (d_tp ** 2).mean()))
        out["hausdorff_mm"][i] = 1000.0 * combined.max()
        (area_p, c_p, kap_p, du_p, dl_p) = _contour_geometry(pc)
        (area_t, c_t, kap_t, du_t, dl_t) = _contour_geometry(tc)
        out["area_abs_m2"][i] = abs(area_p - area_t)
        out["centroid_mm"][i] = 1000.0 * np.linalg.norm(c_p - c_t)
        out["elongation_abs"][i] = abs(kap_p - kap_t)
        out["triangularity_upper_abs"][i] = abs(du_p - du_t)
        out["triangularity_lower_abs"][i] = abs(dl_p - dl_t)
    return out


def ccc(y_pred, y_true, mask=None):
    """Lin's concordance correlation coefficient pooled over the given pairs."""
    yp = np.asarray(y_pred, float)
    yt = np.asarray(y_true, float)
    if mask is not None:
        m = np.asarray(mask, bool)
        yp, yt = yp[m], yt[m]
    yp, yt = yp.reshape(-1), yt.reshape(-1)
    if yp.size < 2:
        return float("nan")
    mx, my = yp.mean(), yt.mean()
    sxy = float(((yp - mx) * (yt - my)).mean())
    denom = float(yp.var() + yt.var() + (mx - my) ** 2)
    return float(2.0 * sxy / denom) if denom > 0 else float("nan")


def pooled_distances(pred_contours, true_contours):
    """``(n, 2*N)`` bidirectional vertex-to-polyline distances in metres."""
    pred = np.asarray(pred_contours, float)
    true = np.asarray(true_contours, float)
    out = np.empty((len(pred), pred.shape[1] + true.shape[1]))
    for i, (pc, tc) in enumerate(zip(pred, true)):
        out[i, :pred.shape[1]] = point_to_closed_polyline(pc, tc)
        out[i, pred.shape[1]:] = point_to_closed_polyline(tc, pc)
    return out


def aggregate_shot(metrics, pooled):
    """Aggregate per-slice metrics and pooled distances into a per-shot dict."""
    row = {k: float(np.asarray(metrics[k]).mean()) for k in SLICE_MEAN_KEYS}
    row["p95_mm"] = 1000.0 * float(np.percentile(pooled, 95))
    row["hausdorff_mm"] = float(np.asarray(metrics["hausdorff_mm"]).max())
    return row


def standardize(T, mean, std):
    """``(T - mean) / std`` with float64 arithmetic."""
    return (np.asarray(T, float) - np.asarray(mean, float)) / np.asarray(std, float)


def score_shot(P, T, bnd, theta, target_mean, target_std, contour=None):
    """Score one shot against ``bnd`` (GMAG_BND) and return ``(row, per_slice_mm)``."""
    P = np.asarray(P, float)
    T = np.asarray(T, float)
    n_rho = P.shape[1] - 2
    if T.shape != P.shape or (contour is None and len(theta) != n_rho):
        raise ValueError(f"score_shot: P {P.shape}, T {T.shape} and "
                         f"{len(theta)} angles are inconsistent")
    pr, pc = P[:, :n_rho], P[:, n_rho:]
    tr = T[:, :n_rho]
    pred_c = uniform_contour(pr, pc, theta) if contour is None else contour
    metrics = native_contour_metrics(pred_c, bnd)
    row = aggregate_shot(metrics, pooled_distances(pred_c, bnd))
    row["n_slices"] = int(len(P))
    row["ccc"] = float(ccc(pr, tr))
    zs_p = standardize(P, target_mean, target_std)
    zs_t = standardize(T, target_mean, target_std)
    row["radii_mse"] = float(
        ((zs_p[:, :n_rho] - zs_t[:, :n_rho]) ** 2).mean(axis=1).mean())
    row["centre_mse"] = float(
        ((zs_p[:, n_rho:] - zs_t[:, n_rho:]) ** 2).mean(axis=1).mean())
    return row, np.asarray(metrics["mean_symmetric_mm"])


def floor_shot(T, bnd, theta, contour=None):
    """Discretization floor of ``T`` relative to ``bnd``."""
    T = np.asarray(T, float)
    n_rho = T.shape[1] - 2
    rec = uniform_contour(T[:, :n_rho], T[:, n_rho:], theta) if contour is None else contour
    metrics = native_contour_metrics(rec, bnd)
    row = aggregate_shot(metrics, pooled_distances(rec, bnd))
    row["n_slices"] = int(len(T))
    return row


def paired_bootstrap(diffs, resamples=10_000, seed=20_260_820):
    """Percentile bootstrap of the median: ``(median, 2.5th, 97.5th)``."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), (resamples, len(diffs)))
    draws = np.median(np.asarray(diffs)[idx], axis=1)
    return (float(np.median(diffs)),
            float(np.quantile(draws, 0.025)),
            float(np.quantile(draws, 0.975)))
