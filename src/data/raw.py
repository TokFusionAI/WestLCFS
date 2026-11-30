"""Raw WEST archive readers.

* DCS archives ``DCS_archive_<shot>.mat`` (``scipy.io.loadmat``): one struct
  per ``*_scope`` with ``time`` and ``signals.values`` (n_samples, 4);
  column 0 is the reference, column 3 the measured value. ``Ip_scope.time``
  is the shared DCS axis (ignitron clock in DCSHeating).
* GMAG equilibria ``<shot>.h5`` (``h5py``): ``inputs/<node>`` and
  ``targets/<node>`` datasets, ``(channels, n)`` or ``(n,)``, each with a
  ``<node>_time`` companion.
"""
from __future__ import annotations

import dataclasses
import math
import pathlib
import re

import h5py
import numpy as np
from scipy.io import loadmat

DCS_PATTERN = re.compile(r"DCS_archive_(\d+)\.mat")
GMAG_PATTERN = re.compile(r"(\d+)\.h5")


def dcs_path(dcs_dir, shot):
    return pathlib.Path(dcs_dir) / f"DCS_archive_{int(shot)}.mat"


def gmag_path(gmag_dir, shot):
    return pathlib.Path(gmag_dir) / f"{int(shot)}.h5"


def raw_shots(dcs_dir, gmag_dir):
    """Ascending shot numbers with a file in either raw directory."""
    shots = set()
    for directory, pattern in ((dcs_dir, DCS_PATTERN), (gmag_dir, GMAG_PATTERN)):
        for path in pathlib.Path(directory).iterdir():
            match = pattern.fullmatch(path.name)
            if match:
                shots.add(int(match.group(1)))
    return sorted(shots)


@dataclasses.dataclass(frozen=True)
class DcsArchive:
    time: np.ndarray | None     # ``<time_scope>.time`` float64 (n,); None when absent
    scopes: dict                # scope -> float64 values, 2-D (n_samples, n_columns)


def read_dcs(path, time_scope):
    """Read one DCS archive; an unreadable file raises.

    A scope whose ``signals.values`` is not a 2-D numeric matrix, or whose row
    count does not match ``<time_scope>.time``, is omitted.
    """
    data = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    time = None
    carrier = data.get(time_scope)
    if carrier is not None:
        try:
            time = np.asarray(carrier.time, dtype=float).reshape(-1)
        except (AttributeError, TypeError, ValueError):
            time = None
    scopes = {}
    for name, obj in data.items():
        if name.startswith("__") or not name.endswith("_scope"):
            continue
        try:
            values = np.asarray(obj.signals.values, dtype=float)
        except (AttributeError, TypeError, ValueError):
            continue
        if values.ndim == 2 and time is not None and values.shape[0] == time.size:
            scopes[name] = values
    return DcsArchive(time, scopes)


def sample_frequency(times, decimals):
    """1 / median of the finite positive steps, rounded to ``decimals``;
    NaN without positive finite steps."""
    steps = np.diff(times)
    steps = steps[np.isfinite(steps)]
    steps = steps[steps > 0]
    if steps.size == 0:
        return math.nan
    return float(np.round(1 / np.median(steps), decimals=decimals))


def gmag_status(path, target, decimals):
    """``(category, rate_hz)`` of ``targets/<target>`` in one GMAG file.

    category: ``nonzero`` | ``allzero`` | ``absent`` | ``corrupt``. The rate
    needs ``targets/<target>`` and its ``_time`` with >= 2 samples, else NaN.
    """
    key = f"targets/{target}"
    try:
        handle = h5py.File(path, "r")
    except OSError:
        return "corrupt", math.nan
    with handle as hf:
        try:
            if key not in hf:
                category = "absent"
            else:
                category = "nonzero" if np.any(hf[key][:] != 0) else "allzero"
        except Exception:  # noqa: BLE001 -- damaged table counts as corrupt
            category = "corrupt"
        try:
            times = (hf[f"{key}_time"][:]
                     if key in hf and f"{key}_time" in hf else None)
        except Exception:  # noqa: BLE001 -- same: no rate from a damaged file
            times = None
    if times is None or times.size < 2:
        return category, math.nan
    return category, sample_frequency(times, decimals)


@dataclasses.dataclass(frozen=True)
class GmagFile:
    attrs: dict
    signals: dict       # "<group>/<node>" -> (time float64 (n,), values float64 (..., n))


def read_gmag(path, names):
    """Read the named ``<group>/<node>`` datasets with their ``_time``
    companions. A dataset without a companion, with fewer than 2 samples,
    or whose last axis does not match its time axis is left out."""
    signals = {}
    with h5py.File(path, "r") as hf:
        attrs = dict(hf.attrs)
        for name in names:
            time_name = f"{name}_time"
            if name not in hf or time_name not in hf:
                continue
            times = np.asarray(hf[time_name][:], float).reshape(-1)
            values = np.asarray(hf[name][:], float)
            if times.size < 2 or values.shape[-1] != times.size:
                continue
            signals[name] = (times, values)
    return GmagFile(attrs, signals)
