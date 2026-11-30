"""Inference: run a trained artifact over scored windows and gather
destandardized per-shot predictions.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch

from .artifact import model_config_of
from .context import context_level, layer_attention_mask
from .data import ContextDataset, pad_context_collate
from .model import build_model


@dataclasses.dataclass(frozen=True)
class ShotPrediction:
    """One shot's destandardized predictions on exactly the scored rows."""
    shot: int
    row_index: np.ndarray        # int64 native rows, strictly increasing
    timestamp: np.ndarray        # float64 native time at those rows
    prediction: np.ndarray       # float32 (n, n_out) absolute metres


def _new_gather(series):
    return {"expected": np.flatnonzero(series.score_valid),
            "time": np.asarray(series.time, np.float64),
            "row_index": [], "prediction": []}


def initialize_shot_gathers(dataset, shots):
    """One gather per requested shot, seeded with expected common-valid rows."""
    present = {int(shot) for shot, _series in dataset.series}
    absent = sorted({int(s) for s in shots} - present)
    if absent:
        raise RuntimeError(
            f"shots {absent} produced no scored window -- absent from the "
            "target dataset or empty after the join")
    return {int(shot): _new_gather(series)
            for shot, series in dataset.series}


def append_scored_block(gathered, dataset, item_index, pred):
    """Append one window's scored block to its shot's gather."""
    series_index, window = dataset.index[item_index]
    shot, series = dataset.series[series_index]
    ws, we = window.window_start, window.window_end
    pred = np.asarray(pred)
    if pred.shape[0] != we - ws:
        raise RuntimeError(
            f"shot {shot}: prediction block has {pred.shape[0]} rows but the "
            f"stored window is {we - ws} rows long")
    loss = series.score_valid[ws:we].copy()
    loss[:window.block_start - ws] = False
    local = np.flatnonzero(loss)
    rows = (ws + local).astype(np.int64)
    if local.size and (rows[0] < window.block_start
                       or rows[-1] >= window.block_end):
        raise RuntimeError(
            f"shot {shot}: scored rows fall outside the stored scored block "
            f"[{window.block_start}, {window.block_end})")
    gathered[int(shot)]["row_index"].append(rows)
    gathered[int(shot)]["prediction"].append(pred[local])


def finalize_shot_gathers(gathered, target_mean, target_std):
    """Destandardize and assert the per-shot row-index contract."""
    out = {}
    for shot, gather in gathered.items():
        if not gather["row_index"]:
            raise RuntimeError(f"shot {shot}: no scored rows were gathered")
        rows = np.concatenate(gather["row_index"]).astype(np.int64)
        if rows.size == 0:
            raise RuntimeError(
                f"shot {shot}: no scored rows -- every row is unscored")
        standardized = np.concatenate(gather["prediction"], axis=0)
        if rows.size != standardized.shape[0]:
            raise RuntimeError(
                f"shot {shot}: {rows.size} row indices vs "
                f"{standardized.shape[0]} predictions")
        if not np.all(np.diff(rows) > 0):
            raise RuntimeError(
                f"shot {shot}: gathered row indices must be strictly "
                "increasing and unique -- scored blocks overlapped or "
                "duplicated rows")
        if not np.array_equal(rows, gather["expected"]):
            missing = np.setdiff1d(gather["expected"], rows)
            raise RuntimeError(
                f"shot {shot}: gathered {rows.size} rows but the "
                f"common-valid rows are {gather['expected'].size} (missing "
                f"{missing.size}) -- the gather and the score mask disagree")
        prediction = (standardized.astype(np.float64)
                      * np.asarray(target_std, np.float64)
                      + np.asarray(target_mean, np.float64)
                      ).astype(np.float32)
        out[int(shot)] = ShotPrediction(
            int(shot), rows, gather["time"][rows].astype(np.float64),
            prediction)
    return out


def predict(model, dataset, context_seconds, depth, target_mean, target_std,
            device="cpu"):
    device = torch.device(device)
    model = model.to(device).eval()
    shots = [shot for shot, _series in dataset.series]
    gathered = initialize_shot_gathers(dataset, shots)
    with torch.no_grad():
        for item_index in range(len(dataset)):
            batch = pad_context_collate([dataset[item_index]])
            attention = layer_attention_mask(
                batch.time.to(device), batch.history_valid.to(device),
                batch.real.to(device), context_seconds, int(depth))
            pred = model(batch.features.to(device), batch.position.to(device),
                         attn_mask=attention)[0].cpu().numpy()
            append_scored_block(gathered, dataset, item_index, pred)
    return finalize_shot_gathers(gathered, target_mean, target_std)


DEVICE_CHOICES = ("auto", "cpu", "cuda")


def resolve_device(requested):
    """Resolve ``--device`` (auto -> cuda when available, else cpu)."""
    if requested not in DEVICE_CHOICES:
        raise ValueError(f"device must be one of {list(DEVICE_CHOICES)}, "
                         f"got {requested!r}")
    available = torch.cuda.is_available()
    if requested == "auto":
        return "cuda" if available else "cpu"
    if requested == "cuda" and not available:
        raise ValueError("device 'cuda' was requested but CUDA is not available "
                         "on this machine; use 'cpu' or 'auto'")
    return requested


def predict_artifact(art, shots, npz_dir, device="cpu"):
    cfg = model_config_of(art)
    context = context_level(cfg.context)
    norm = art["normalization"]
    dataset = ContextDataset(
        npz_dir, shots, context, norm["feature_mean"], norm["feature_std"],
        norm["target_mean"], norm["target_std"],
        n_rho=cfg.n_rho, score_block=cfg.score_block, points=cfg.points,
        antenna_input=cfg.antenna_input, layout=cfg.lcfs_layout,
        beli_input=cfg.beli_input)
    model = build_model(cfg)
    model.load_state_dict(art["weights"])
    return predict(model, dataset, context.seconds, cfg.arch.depth,
                   norm["target_mean"], norm["target_std"], device), dataset
