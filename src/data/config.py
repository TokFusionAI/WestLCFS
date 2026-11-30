"""Strict loader for ``configs/data.yml``.

Unknown and missing keys raise ``DataConfigError`` naming the file and dotted key.
Relative paths resolve against the repository root.
"""
from __future__ import annotations

import dataclasses
import hashlib
import pathlib

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "data.yml"
COLUMNS = ("actual", "ref")

PATHS = {"dcs_dir": str, "gmag_dir": str, "datasets_dir": str, "wall_file": str}
DCS_COLUMNS = {"ref": int, "actual": int}
SELECTION = {"bnd_fs_min_hz": float, "fs_decimals": int, "dcs_trunc_min": int,
             "ref_thresh": float, "ref_eps": float, "flat_threshold": float,
             "min_segment_s": float, "q_pct": float, "q_eps": float,
             "flat_top_min_s": float}
QUALITY = {"convex_min": float, "convex_eps": float, "wall_tol_cm": float,
           "r_span_min": float, "min_edge_cm": float, "winding_tol": float,
           "contact_gap_mm": float, "usn_min_s": float, "usn_gap_s": float,
           "usn_near_s": float, "usn_sustained_s": float, "usn_min_duty": float,
           "xpoint_wall_mm": float, "max_fail_fraction": float}
TARGET = {"node": str, "n_points": int, "n_angles": int, "center_node": str,
          "center_channels": "ints", "center_scale": float}
INPUT = {"name": str, "column": str, "scopes": "names"}
TIME_PE = {"pairs": int, "base": float}
PF = {"scopes": "names", "ip_scope": str}
SCALAR = {"name": str, "node": str, "channel": int, "scale": float}
POINT = {"name": str, "node": str, "channels": "ints", "scale": float}
NORM = {"std_floor": float}
TOP = {"paths": PATHS, "dcs_columns": DCS_COLUMNS, "selection": SELECTION,
       "quality": QUALITY, "target": TARGET, "inputs": [INPUT],
       "time_pe": TIME_PE, "pf": PF, "scalars": [SCALAR], "points": [POINT],
       "norm": NORM}


class DataConfigError(ValueError):
    """configs/data.yml is malformed; the message names the file and the key."""


@dataclasses.dataclass(frozen=True)
class Selection:
    bnd_fs_min_hz: float
    fs_decimals: int
    dcs_trunc_min: int
    ref_thresh: float
    ref_eps: float
    flat_threshold: float
    min_segment_s: float
    q_pct: float
    q_eps: float
    flat_top_min_s: float


@dataclasses.dataclass(frozen=True)
class Quality:
    convex_min: float
    convex_eps: float
    wall_tol_cm: float
    r_span_min: float
    min_edge_cm: float
    winding_tol: float
    contact_gap_mm: float
    usn_min_s: float
    usn_gap_s: float
    usn_near_s: float
    usn_sustained_s: float
    usn_min_duty: float
    xpoint_wall_mm: float
    max_fail_fraction: float


@dataclasses.dataclass(frozen=True)
class Target:
    node: str
    n_points: int
    n_angles: int
    center_node: str
    center_channels: tuple
    center_scale: float


@dataclasses.dataclass(frozen=True)
class InputGroup:
    name: str
    column: str
    scopes: tuple


@dataclasses.dataclass(frozen=True)
class Scalar:
    name: str
    node: str
    channel: int
    scale: float


@dataclasses.dataclass(frozen=True)
class Point:
    name: str
    node: str
    channels: tuple
    scale: float


@dataclasses.dataclass(frozen=True)
class PrepConfig:
    path: pathlib.Path
    sha256: str
    dcs_dir: pathlib.Path
    gmag_dir: pathlib.Path
    datasets_dir: pathlib.Path
    wall_file: pathlib.Path
    dcs_columns: dict
    selection: Selection
    quality: Quality
    target: Target
    inputs: tuple
    time_pe_pairs: int
    time_pe_base: float
    pf_scopes: tuple
    ip_scope: str
    scalars: tuple
    points: tuple
    norm_std_floor: float

    @property
    def selection_dir(self):
        return self.datasets_dir / "selection"

    @property
    def merged_dir(self):
        return self.datasets_dir / "MergedH5Gmag"

    @property
    def npz_dir(self):
        return self.datasets_dir / "NpzGeom"

    def dcs_scopes(self):
        """Every DCS scope the build consumes, in first-use order."""
        ordered = [s for g in self.inputs for s in g.scopes]
        ordered += list(self.pf_scopes) + [self.ip_scope]
        return tuple(dict.fromkeys(ordered))

    def gmag_signals(self):
        """Every GMAG dataset the merge carries."""
        ordered = [f"targets/{self.target.node}", f"inputs/{self.target.center_node}"]
        ordered += [f"inputs/{s.node}" for s in self.scalars]
        ordered += [f"inputs/{p.node}" for p in self.points]
        return tuple(dict.fromkeys(ordered))


def _join(prefix, key):
    return f"{prefix}.{key}" if prefix else key


def _convert(path, key, value, spec):
    if isinstance(spec, dict):
        if not isinstance(value, dict):
            raise DataConfigError(f"{path}: {key or 'top level'} must be a mapping")
        for k in value:
            if k not in spec:
                raise DataConfigError(f"{path}: unknown key {_join(key, k)}")
        for k in spec:
            if k not in value:
                raise DataConfigError(f"{path}: missing key {_join(key, k)}")
        return {k: _convert(path, _join(key, k), value[k], s) for k, s in spec.items()}
    if isinstance(spec, list):
        if not isinstance(value, list) or not value:
            raise DataConfigError(f"{path}: {key} must be a non-empty list")
        return [_convert(path, f"{key}[{i}]", v, spec[0]) for i, v in enumerate(value)]
    if spec is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise DataConfigError(f"{path}: {key} must be a number, got {value!r}")
        return float(value)
    if spec is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise DataConfigError(f"{path}: {key} must be an integer, got {value!r}")
        return value
    if spec is str:
        if not isinstance(value, str) or not value:
            raise DataConfigError(f"{path}: {key} must be a non-empty string, got {value!r}")
        return value
    if spec == "names":
        if (not isinstance(value, list) or not value
                or not all(isinstance(v, str) and v for v in value)):
            raise DataConfigError(f"{path}: {key} must be a non-empty list of names")
        return tuple(value)
    if spec == "ints":
        if (not isinstance(value, list) or not value
                or not all(isinstance(v, int) and not isinstance(v, bool) for v in value)):
            raise DataConfigError(f"{path}: {key} must be a non-empty list of integers")
        return tuple(value)
    raise AssertionError(f"unknown schema entry {spec!r}")


def load_data_config(path=DEFAULT_CONFIG, repo_root=REPO_ROOT):
    """Load and validate ``configs/data.yml`` (or ``path``)."""
    repo_root = pathlib.Path(repo_root)
    path = pathlib.Path(path)
    if not path.is_absolute():
        path = repo_root / path
    try:
        payload = path.read_bytes()
    except FileNotFoundError as exc:
        raise DataConfigError(f"{path}: data config not found") from exc
    try:
        raw = yaml.safe_load(payload)
    except yaml.YAMLError as exc:
        raise DataConfigError(f"{path}: not valid YAML: {exc}") from exc
    d = _convert(path, "", raw, TOP)
    for i, group in enumerate(d["inputs"]):
        if group["column"] not in COLUMNS:
            raise DataConfigError(f"{path}: inputs[{i}].column must be one of "
                                  f"{list(COLUMNS)}, got {group['column']!r}")
    names = [p["name"] for p in d["points"]]
    if len(set(names)) != len(names):
        raise DataConfigError(f"{path}: points: duplicate names {names}")
    names = [g["name"] for g in d["inputs"]]
    if len(set(names)) != len(names):
        raise DataConfigError(f"{path}: inputs: duplicate names {names}")
    if len(d["target"]["center_channels"]) != 2:
        raise DataConfigError(f"{path}: target.center_channels must name exactly "
                              "2 channels (Rgeom, Zgeom)")

    def resolve(p):
        p = pathlib.Path(p)
        return p if p.is_absolute() else repo_root / p

    return PrepConfig(
        path=path, sha256=hashlib.sha256(payload).hexdigest(),
        dcs_dir=resolve(d["paths"]["dcs_dir"]),
        gmag_dir=resolve(d["paths"]["gmag_dir"]),
        datasets_dir=resolve(d["paths"]["datasets_dir"]),
        wall_file=resolve(d["paths"]["wall_file"]),
        dcs_columns=dict(d["dcs_columns"]),
        selection=Selection(**d["selection"]),
        quality=Quality(**d["quality"]),
        target=Target(**d["target"]),
        inputs=tuple(InputGroup(**g) for g in d["inputs"]),
        time_pe_pairs=d["time_pe"]["pairs"], time_pe_base=d["time_pe"]["base"],
        pf_scopes=d["pf"]["scopes"], ip_scope=d["pf"]["ip_scope"],
        scalars=tuple(Scalar(**s) for s in d["scalars"]),
        points=tuple(Point(**p) for p in d["points"]),
        norm_std_floor=d["norm"]["std_floor"])
