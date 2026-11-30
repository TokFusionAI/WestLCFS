"""Frozen chronological split manifest loader and SHA-256 verification."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib


class SplitError(ValueError):
    """The split manifest or the datasets it names are inconsistent."""


@dataclasses.dataclass(frozen=True)
class Split:
    train: tuple
    validation: tuple
    test: tuple
    path: pathlib.Path
    sha256: str


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(ref, npz_dir):
    path = pathlib.Path(ref.path)
    actual = sha256_file(path)
    if actual != ref.sha256:
        raise SplitError(
            f"{path}: SHA-256 {actual} does not match the pinned {ref.sha256}")
    manifest = json.loads(path.read_text())
    roles = {}
    for role in ("train", "validation", "test"):
        if role not in manifest:
            raise SplitError(f"{path}: missing role list {role!r}")
        roles[role] = tuple(int(x) for x in manifest[role])
    npz_dir = pathlib.Path(npz_dir)
    for role, shots in roles.items():
        missing = [s for s in shots if not (npz_dir / f"{s}.npz").is_file()]
        if missing:
            raise SplitError(
                f"{path}: {len(missing)} {role} shot(s) missing from {npz_dir}: "
                f"{missing[:10]}" + (" ..." if len(missing) > 10 else ""))
    return Split(roles["train"], roles["validation"], roles["test"], path, actual)
