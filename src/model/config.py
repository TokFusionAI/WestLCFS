"""Model and experiment configuration: YAML loading, one-level ``inherit``
resolution, strict validation, and path resolution against the repository root.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import pathlib
import re

import yaml

from .context import context_level
from .geometry import GMAG_N_RHO, POINT_NAMES

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL_KEYS = ("arch", "context", "inputs", "n_rho", "score_block")
OPTIONAL_MODEL_KEYS = ("points", "antenna_input", "lcfs_layout",
                       "contact_wall_band_mm", "contact_head", "beli_input", "backbone")
CONTACT_HEADS = ("", "wall_regions")
BACKBONES = ("transformer", "mlp", "lstm")
ARCH_KEYS = ("d_model", "depth", "dropout", "ffn", "heads", "pe")
TRAIN_KEYS = ("effective_global_batch", "microbatch_per_rank", "optimizer",
              "lr", "weight_decay", "warmup", "epochs", "patience",
              "gradient_clip")
OPTIONAL_TRAIN_KEYS = ("point_loss_weight", "lcfs_loss_weight", "point_weights",
                       "lcfs_loss_space", "anchor_loss_weight", "chamfer_loss_weight",
                       "huber_delta_mm", "gmag_loss_form")
GMAG_TRAIN_KEYS = ("anchor_loss_weight", "chamfer_loss_weight", "huber_delta_mm",
                   "gmag_loss_form")
GMAG_LOSS_FORMS = ("huber", "mse")
LCFS_LOSS_SPACES = ("radius", "points", "points_huber")
ANTENNA_DIR = "datasets/Antenna"
ANTENNA_INPUT_MODES = ("gmag",)
LCFS_LAYOUTS = ("uniform", "uniform_pole", "gmag")
POINT_TRAIN_KEYS = OPTIONAL_TRAIN_KEYS[:3]
EXPERIMENT_KEYS = ("model", "seeds", "train", "split", "data", "eval",
                   "run_name")
REQUIRED_EXPERIMENT_KEYS = ("model", "seeds", "train", "split", "data", "eval")
RUN_NAME_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._-]*"


class ConfigError(ValueError):
    """A model or experiment config is malformed."""


@dataclasses.dataclass(frozen=True)
class Arch:
    d_model: int
    heads: int
    depth: int
    ffn: int
    dropout: float
    pe: str


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    name: str
    n_rho: int
    context: str
    inputs: int
    score_block: int
    arch: Arch
    points: tuple = ()
    antenna_input: bool | str = False
    lcfs_layout: str = "uniform"
    contact_wall_band_mm: float = 0.0
    contact_head: str = ""
    beli_input: bool = False
    backbone: str = "transformer"

    @property
    def anchor(self):
        """A gmag model ends its output with one anchor logit per point."""
        return self.lcfs_layout == "gmag"

    def to_dict(self):
        d = dataclasses.asdict(self)
        if not self.points:
            d.pop("points")
        elif tuple(self.points) == POINT_NAMES:
            d["points"] = True
        else:
            d["points"] = list(self.points)
        if not self.antenna_input:
            d.pop("antenna_input")
        if self.lcfs_layout == "uniform":
            d.pop("lcfs_layout")
        if not self.contact_wall_band_mm:
            d.pop("contact_wall_band_mm")
        if not self.contact_head:
            d.pop("contact_head")
        if not self.beli_input:
            d.pop("beli_input")
        if self.backbone == "transformer":
            d.pop("backbone")
        return d


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    effective_global_batch: int
    microbatch_per_rank: int
    optimizer: str
    lr: float
    weight_decay: float
    warmup: int
    epochs: int
    patience: int
    gradient_clip: float
    point_loss_weight: float = 1.0
    lcfs_loss_weight: float = 1.0
    point_weights: tuple = (1.0, 1.0, 1.0)
    lcfs_loss_space: str = "radius"
    anchor_loss_weight: float = 1.0
    chamfer_loss_weight: float = 0.2
    huber_delta_mm: float = 5.0
    gmag_loss_form: str = "huber"


@dataclasses.dataclass(frozen=True)
class SplitRef:
    path: pathlib.Path
    sha256: str


@dataclasses.dataclass(frozen=True)
class DataConfig:
    projdb: pathlib.Path
    npz: pathlib.Path


@dataclasses.dataclass(frozen=True)
class EvalConfig:
    bootstrap_resamples: int
    bootstrap_seed: int


@dataclasses.dataclass(frozen=True)
class ExperimentConfig:
    name: str
    run_name: str
    model: ModelConfig
    seeds: tuple
    train: TrainConfig
    split: SplitRef
    data: DataConfig
    eval: EvalConfig

    def to_dict(self):
        d = json.loads(json.dumps(dataclasses.asdict(self), default=str))
        d["model"] = self.model.to_dict()
        if not self.model.points:
            for key in POINT_TRAIN_KEYS:
                d["train"].pop(key)
        if self.train.lcfs_loss_space == "radius":
            d["train"].pop("lcfs_loss_space")
        if not self.model.anchor:
            if self.train.lcfs_loss_space == "points_huber":
                d["train"].pop("anchor_loss_weight")
                d["train"].pop("gmag_loss_form")
                if self.train.huber_delta_mm == 5.0:
                    d["train"].pop("huber_delta_mm")
            else:
                for key in GMAG_TRAIN_KEYS:
                    d["train"].pop(key)
        else:
            if self.train.huber_delta_mm == 5.0:
                d["train"].pop("huber_delta_mm")
            if self.train.gmag_loss_form == "huber":
                d["train"].pop("gmag_loss_form")
        return d


def _read_yaml(path):
    path = pathlib.Path(path)
    try:
        data = yaml.safe_load(path.read_text())
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def _merge(base, override):
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _resolve(path, repo_root):
    p = pathlib.Path(path)
    return p if p.is_absolute() else pathlib.Path(repo_root) / p


def _model_path(name_or_path, repo_root):
    s = str(name_or_path)
    if "/" in s or s.endswith((".yml", ".yaml")):
        return _resolve(s, repo_root)
    return pathlib.Path(repo_root) / "configs" / "model" / f"{s}.yml"


def _check_keys(where, data, allowed, required=()):
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: must be a mapping")
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}")
    missing = [k for k in required if k not in data]
    if missing:
        raise ConfigError(f"{where}: missing keys {missing}")


def check_run_name(value, where="run_name"):
    """Return ``value`` if it is a valid run name, else raise ConfigError."""
    if not (isinstance(value, str) and re.fullmatch(RUN_NAME_PATTERN, value)):
        raise ConfigError(f"{where} {value!r} must be a string matching "
                          f"^{RUN_NAME_PATTERN}$ (one directory name under "
                          "ProjDB/runs and ProjDB/eval)")
    return value


def parse_points(value, where):
    """``true`` -> every point, ``false`` -> none, a list -> those points in
    ``POINT_NAMES`` order."""
    if value is True:
        return POINT_NAMES
    if value is False:
        return ()
    if (not isinstance(value, list) or not value
            or not all(isinstance(v, str) for v in value)):
        raise ConfigError(f"{where}: points must be true, false or a non-empty "
                          f"list of {list(POINT_NAMES)}, got {value!r}")
    unknown = sorted(set(value) - set(POINT_NAMES))
    if unknown or len(set(value)) != len(value):
        raise ConfigError(f"{where}: points {value!r} must name each of "
                          f"{list(POINT_NAMES)} at most once (unknown: {unknown})")
    return tuple(p for p in POINT_NAMES if p in value)


def model_config_from_dict(data, name):
    """Validate a fully resolved model mapping (no ``inherit``)."""
    where = f"model config {name!r}"
    _check_keys(where, data, MODEL_KEYS + OPTIONAL_MODEL_KEYS, MODEL_KEYS)
    points = parse_points(data.get("points", False), where)
    antenna_input = data.get("antenna_input", False)
    if not (isinstance(antenna_input, bool) or antenna_input in ANTENNA_INPUT_MODES):
        raise ConfigError(f"{where}: antenna_input must be true, false or one of "
                          f"{list(ANTENNA_INPUT_MODES)}, got {antenna_input!r}")
    lcfs_layout = data.get("lcfs_layout", "uniform")
    if lcfs_layout not in LCFS_LAYOUTS:
        raise ConfigError(f"{where}: lcfs_layout must be one of {list(LCFS_LAYOUTS)}, "
                          f"got {lcfs_layout!r}")
    if lcfs_layout == "gmag":
        if points != POINT_NAMES:
            raise ConfigError(f"{where}: lcfs_layout gmag needs points: true (the three "
                              "anchor candidates)")
        if int(data["n_rho"]) != GMAG_N_RHO:
            raise ConfigError(f"{where}: lcfs_layout gmag needs n_rho: {GMAG_N_RHO} "
                              "(rays 1-31; ray 0 is the anchor point)")
    band = data.get("contact_wall_band_mm", 0.0)
    if isinstance(band, bool) or not isinstance(band, (int, float)) or band < 0:
        raise ConfigError(f"{where}: contact_wall_band_mm must be a number >= 0, got {band!r}")
    if band and (lcfs_layout != "gmag" or antenna_input != "gmag"):
        raise ConfigError(f"{where}: contact_wall_band_mm needs lcfs_layout gmag and "
                          "antenna_input gmag")
    contact_head = str(data.get("contact_head", ""))
    if contact_head not in CONTACT_HEADS:
        raise ConfigError(f"{where}: contact_head must be one of {list(CONTACT_HEADS)}, "
                          f"got {contact_head!r}")
    if contact_head and (lcfs_layout != "gmag" or antenna_input != "gmag"):
        raise ConfigError(f"{where}: contact_head needs lcfs_layout gmag and antenna_input gmag")
    if contact_head and band:
        raise ConfigError(f"{where}: contact_head replaces contact_wall_band_mm; set contact_wall_band_mm to 0")
    beli_input = data.get("beli_input", False)
    if not isinstance(beli_input, bool):
        raise ConfigError(f"{where}: beli_input must be true or false, got {beli_input!r}")
    backbone = data.get("backbone", "transformer")
    if backbone not in BACKBONES:
        raise ConfigError(f"{where}: backbone must be one of {BACKBONES}, got {backbone!r}")
    arch = data["arch"]
    _check_keys(f"{where} arch", arch, ARCH_KEYS, ARCH_KEYS)
    try:
        context_level(data["context"])
    except ValueError as exc:
        raise ConfigError(f"{where}: {exc}") from exc
    cfg = ModelConfig(
        name=str(name), n_rho=int(data["n_rho"]), context=str(data["context"]),
        inputs=int(data["inputs"]), score_block=int(data["score_block"]),
        arch=Arch(d_model=int(arch["d_model"]), heads=int(arch["heads"]),
                  depth=int(arch["depth"]), ffn=int(arch["ffn"]),
                  dropout=float(arch["dropout"]), pe=str(arch["pe"])),
        points=points,
        antenna_input=antenna_input, lcfs_layout=lcfs_layout,
        contact_wall_band_mm=float(band), contact_head=contact_head,
        beli_input=beli_input, backbone=backbone)
    if cfg.n_rho < 4:
        raise ConfigError(f"{where}: n_rho must be >= 4, got {cfg.n_rho}")
    n_inputs = 11 + int(bool(beli_input)) + int(bool(antenna_input))
    if cfg.inputs != n_inputs:
        raise ConfigError(
            f"{where}: inputs must be {n_inputs} (pf_actual(10) + ip_ref"
            f"{' + beli' if beli_input else ''}"
            f"{' + antenna shift' if antenna_input else ''})")
    if cfg.score_block <= 0:
        raise ConfigError(f"{where}: score_block must be positive")
    if cfg.arch.d_model <= 0 or cfg.arch.depth <= 0 or cfg.arch.ffn <= 0:
        raise ConfigError(f"{where}: d_model, depth, ffn must be positive, got {cfg.arch}")
    if cfg.backbone == "transformer":
        if cfg.arch.pe != "rope_time":
            raise ConfigError(f"{where}: pe must be 'rope_time', got {cfg.arch.pe!r}")
        if cfg.arch.d_model % cfg.arch.heads:
            raise ConfigError(f"{where}: d_model {cfg.arch.d_model} is not "
                              f"divisible by heads {cfg.arch.heads}")
    return cfg


def load_model_config(name_or_path, repo_root=REPO_ROOT):
    path = _model_path(name_or_path, repo_root)
    raw = _read_yaml(path)
    parent_name = raw.pop("inherit", None)
    if parent_name is not None:
        parent_path = _model_path(parent_name, repo_root)
        parent = _read_yaml(parent_path)
        if "inherit" in parent:
            raise ConfigError(
                f"{path}: parent {parent_path.name} itself uses 'inherit' -- "
                "only one level of inheritance is allowed")
        _check_keys(f"model config {path.stem!r}", raw, MODEL_KEYS + OPTIONAL_MODEL_KEYS)
        if "arch" in raw:
            _check_keys(f"model config {path.stem!r} arch", raw["arch"], ARCH_KEYS)
        raw = _merge(parent, raw)
    return model_config_from_dict(raw, path.stem)


def load_experiment(path, repo_root=REPO_ROOT):
    path = _resolve(path, repo_root)
    raw = _read_yaml(path)
    where = f"experiment {path.name}"
    _check_keys(where, raw, EXPERIMENT_KEYS, REQUIRED_EXPERIMENT_KEYS)
    model = load_model_config(raw["model"], repo_root)
    seeds = raw["seeds"]
    if (not isinstance(seeds, list) or not seeds
            or not all(isinstance(s, int) and s >= 0 for s in seeds)):
        raise ConfigError(
            f"{where}: seeds must be a non-empty list of non-negative integers")
    if len(set(seeds)) != len(seeds):
        raise ConfigError(f"{where}: duplicate seeds {seeds} -- a repeated "
                          "seed would overwrite its own run")
    train = raw["train"]
    _check_keys(f"{where} train", train, TRAIN_KEYS + OPTIONAL_TRAIN_KEYS, TRAIN_KEYS)
    if not model.points:
        stray = [k for k in POINT_TRAIN_KEYS if k in train]
        if stray:
            raise ConfigError(f"{where}: train keys {stray} apply only to a points "
                              f"model, but {model.name!r} has no points")
    point_loss_weight = float(train.get("point_loss_weight", 1.0))
    lcfs_loss_weight = float(train.get("lcfs_loss_weight", 1.0))
    for key, value in (("point_loss_weight", point_loss_weight),
                       ("lcfs_loss_weight", lcfs_loss_weight)):
        if not value >= 0:
            raise ConfigError(f"{where}: train.{key} must be >= 0")
    pw = train.get("point_weights", {})
    _check_keys(f"{where} train.point_weights", pw, model.points)
    point_weights = tuple(float(pw.get(k, 1.0)) for k in model.points)
    if any(not w >= 0 for w in point_weights) or (model.points and not any(point_weights)):
        raise ConfigError(f"{where}: train.point_weights must be >= 0, not all 0")
    if lcfs_loss_weight == 0 and point_loss_weight == 0:
        raise ConfigError(f"{where}: lcfs_loss_weight and point_loss_weight are both 0")
    lcfs_loss_space = str(train.get("lcfs_loss_space", "radius"))
    if lcfs_loss_space not in LCFS_LOSS_SPACES:
        raise ConfigError(f"{where}: train.lcfs_loss_space must be one of {LCFS_LOSS_SPACES}")
    gmag_w = {k: float(train.get(k, v)) for k, v in
              (("anchor_loss_weight", 1.0), ("chamfer_loss_weight", 0.2),
               ("huber_delta_mm", 5.0))}
    gmag_loss_form = str(train.get("gmag_loss_form", "huber"))
    if gmag_loss_form not in GMAG_LOSS_FORMS:
        raise ConfigError(f"{where}: train.gmag_loss_form must be one of {GMAG_LOSS_FORMS}")
    gmag_w["gmag_loss_form"] = gmag_loss_form
    if model.anchor:
        if any(not w >= 0 for k, w in gmag_w.items() if k != "gmag_loss_form"):
            raise ConfigError(f"{where}: train.anchor_loss_weight and chamfer_loss_weight must be >= 0")
        if not gmag_w["huber_delta_mm"] > 0:
            raise ConfigError(f"{where}: train.huber_delta_mm must be > 0")
        if lcfs_loss_space != "radius":
            raise ConfigError(f"{where}: an lcfs_layout gmag model uses GmagLoss; lcfs_loss_space does not apply")
    else:
        if lcfs_loss_space == "points_huber":
            stray = [k for k in ("anchor_loss_weight", "gmag_loss_form") if k in train]
            if stray:
                raise ConfigError(
                    f"{where}: train keys {stray} apply only to an lcfs_layout gmag model")
            if not gmag_w["chamfer_loss_weight"] >= 0:
                raise ConfigError(f"{where}: train.chamfer_loss_weight must be >= 0")
            if not gmag_w["huber_delta_mm"] > 0:
                raise ConfigError(f"{where}: train.huber_delta_mm must be > 0")
        else:
            stray = [k for k in GMAG_TRAIN_KEYS if k in train]
            if stray:
                raise ConfigError(f"{where}: train keys {stray} apply only to an lcfs_layout "
                                  f"gmag model")
    if train["optimizer"] != "adamw":
        raise ConfigError(f"{where}: optimizer must be 'adamw'")
    split = raw["split"]
    _check_keys(f"{where} split", split, ("path", "sha256"), ("path", "sha256"))
    sha = str(split["sha256"])
    if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ConfigError(f"{where}: split.sha256 must be 64 lowercase hex characters")
    data = raw["data"]
    _check_keys(f"{where} data", data, ("projdb", "npz"), ("projdb", "npz"))
    ev = raw["eval"]
    _check_keys(f"{where} eval", ev, ("bootstrap_resamples", "bootstrap_seed"),
                ("bootstrap_resamples", "bootstrap_seed"))
    run_name = check_run_name(
        raw.get("run_name", path.stem),
        f"{where}: run_name" if "run_name" in raw
        else f"{where}: run_name (from the file name)")
    projdb = _resolve(data["projdb"], repo_root)
    return ExperimentConfig(
        name=path.stem, run_name=run_name,
        model=model, seeds=tuple(seeds),
        train=TrainConfig(
            effective_global_batch=int(train["effective_global_batch"]),
            microbatch_per_rank=int(train["microbatch_per_rank"]),
            optimizer=str(train["optimizer"]), lr=float(train["lr"]),
            weight_decay=float(train["weight_decay"]),
            warmup=int(train["warmup"]), epochs=int(train["epochs"]),
            patience=int(train["patience"]),
            gradient_clip=float(train["gradient_clip"]),
            point_loss_weight=point_loss_weight, lcfs_loss_weight=lcfs_loss_weight,
            point_weights=point_weights, lcfs_loss_space=lcfs_loss_space,
            **gmag_w),
        split=SplitRef(path=_resolve(split["path"], repo_root), sha256=sha),
        data=DataConfig(projdb=projdb, npz=projdb / data["npz"]),
        eval=EvalConfig(bootstrap_resamples=int(ev["bootstrap_resamples"]),
                        bootstrap_seed=int(ev["bootstrap_seed"])))


def experiment_parts_from_dict(d):
    """``(SplitRef, DataConfig, EvalConfig, run_name)`` from an
    ``ExperimentConfig.to_dict()`` mapping."""
    stored = d["data"]
    split = SplitRef(path=pathlib.Path(d["split"]["path"]),
                     sha256=str(d["split"]["sha256"]))
    data = DataConfig(projdb=pathlib.Path(stored["projdb"]),
                      npz=pathlib.Path(stored["npz"]))
    ev = EvalConfig(bootstrap_resamples=int(d["eval"]["bootstrap_resamples"]),
                    bootstrap_seed=int(d["eval"]["bootstrap_seed"]))
    return split, data, ev, str(d["run_name"])


def config_sha256(mapping):
    payload = json.dumps(mapping, sort_keys=True, separators=(",", ":"),
                         default=str)
    return hashlib.sha256(payload.encode()).hexdigest()
