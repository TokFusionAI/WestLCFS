"""Artifact serialization and schema validation (``westbdry.artifact/1``)."""
from __future__ import annotations

import hashlib
import math
import pathlib
import pickle

import numpy as np
import torch

from .config import model_config_from_dict
from .geometry import n_out_for

SCHEMA = "westbdry.artifact/1"
NORMALIZATION_KEYS = ("feature_mean", "feature_std", "target_mean", "target_std")
TRAINING_KEYS = ("best_epoch", "stop_epoch", "epochs_completed", "best_val_mse")
PROVENANCE_KEYS = ("model_config_sha256", "experiment_config_sha256",
                   "split_sha256", "source")
EXPERIMENT_KEYS = ("name", "run_name", "model", "seeds", "train", "split",
                   "data", "eval")
NUMPY_SAFE_GLOBALS = (np._core.multiarray._reconstruct, np.ndarray, np.dtype,
                      np.dtypes.Float32DType)


class ArtifactError(ValueError):
    """An artifact violates the schema."""


def state_dict_sha256(state):
    h = hashlib.sha256()
    for key, tensor in state.items():
        h.update(key.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def save_artifact(path, *, model_state, normalization, model_config,
                  experiment_config, seed, training, provenance,
                  overwrite=False):
    path = pathlib.Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists")
    _require(str(path), normalization, NORMALIZATION_KEYS, "normalization")
    _require(str(path), training, TRAINING_KEYS, "training")
    art = {
        "schema": SCHEMA,
        "weights": {k: v.detach().cpu() for k, v in model_state.items()},
        "normalization": {k: np.asarray(normalization[k], np.float32)
                          for k in NORMALIZATION_KEYS},
        "config": {"model": dict(model_config),
                   "experiment": experiment_config, "seed": int(seed)},
        "training": {k: training[k] for k in TRAINING_KEYS},
        "provenance": dict(provenance),
    }
    validate(art, where=str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(art, path)
    return path


def load_artifact(path):
    """Load and validate an artifact with weights-only safe unpickling."""
    path = pathlib.Path(path)
    try:
        with torch.serialization.safe_globals(list(NUMPY_SAFE_GLOBALS)):
            art = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise ArtifactError(
            f"{path}: refused by the weights-only loader ({_unpickling_reason(exc)}) "
            f"-- not a {SCHEMA} artifact") from exc
    validate(art, where=str(path))
    return art


def _unpickling_reason(exc):
    marker = "WeightsUnpickler error:"
    for line in str(exc).splitlines():
        if marker in line:
            return line.split(marker, 1)[1].strip().split(". ")[0]
    return str(exc).strip().splitlines()[0] if str(exc).strip() else repr(exc)


def _require(where, mapping, keys, label):
    if not isinstance(mapping, dict):
        raise ArtifactError(f"{where}: {label} must be a mapping")
    missing = [k for k in keys if k not in mapping]
    if missing:
        raise ArtifactError(f"{where}: {label} is missing {missing}")


def model_config_of(art):
    d = dict(art["config"]["model"])
    name = d.pop("name", "artifact")
    return model_config_from_dict(d, name)


def validate(art, where="artifact"):
    if not isinstance(art, dict) or art.get("schema") != SCHEMA:
        raise ArtifactError(f"{where}: not a {SCHEMA} artifact")
    _require(where, art, ("weights", "normalization", "config", "training",
                          "provenance"), "artifact")
    _require(where, art["normalization"], NORMALIZATION_KEYS, "normalization")
    _require(where, art["config"], ("model", "experiment", "seed"), "config")
    _require(where, art["training"], TRAINING_KEYS, "training")
    _require(where, art["provenance"], PROVENANCE_KEYS, "provenance")
    source = str(art["provenance"]["source"])
    if source != "trained":
        raise ArtifactError(
            f"{where}: provenance source must be 'trained', got {source!r}")
    _require(where, art["config"]["experiment"], EXPERIMENT_KEYS,
             "config.experiment")
    try:
        cfg = model_config_of(art)
    except ValueError as exc:
        raise ArtifactError(f"{where}: {exc}") from exc
    n_out = n_out_for(cfg.n_rho, cfg.points, cfg.anchor)
    out_w = art["weights"].get("out.weight")
    rows = None if out_w is None else int(out_w.shape[0])
    if rows != n_out:
        raise ArtifactError(
            f"{where}: out.weight has {rows} rows, expected {n_out}")
    for k in ("target_mean", "target_std"):
        if len(art["normalization"][k]) != n_out:
            raise ArtifactError(f"{where}: {k} has length "
                                f"{len(art['normalization'][k])}, expected {n_out}")
    for k in ("feature_mean", "feature_std"):
        if len(art["normalization"][k]) != cfg.inputs:
            raise ArtifactError(f"{where}: {k} has length "
                                f"{len(art['normalization'][k])}, expected {cfg.inputs}")
    if not math.isfinite(float(art["training"]["best_val_mse"])):
        raise ArtifactError(f"{where}: best_val_mse is not finite")
    return cfg
