"""Data preparation: raw WEST DCS archives + GMAG equilibria -> the merged
NpzGeom files the model reads.

    python prepare_data.py select   # gates + Ip flat top -> ProjDB/datasets/selection/
    python prepare_data.py merge    # selected shots      -> ProjDB/datasets/MergedH5Gmag/
    python prepare_data.py build    # merged shots        -> ProjDB/datasets/NpzGeom/ + meta.json
    python prepare_data.py all      # the three, in order

Every knob is in configs/data.yml. Each stage writes straight into its output
directory; an existing one is replaced only with --overwrite. Full runs belong
on a compute node.
"""
from __future__ import annotations

import argparse
import dataclasses
import pathlib
import sys

from src.data.build import run_build
from src.data.common import StageError, check_absent
from src.data.config import REPO_ROOT, DataConfigError, load_data_config
from src.data.merge import run_merge
from src.data.select import run_select

STAGES = {"select": run_select, "merge": run_merge, "build": run_build}


def _output(cfg, stage):
    return {"select": cfg.selection_dir, "merge": cfg.merged_dir, "build": cfg.npz_dir}[stage]


def prepare(cfg, stages, workers=1, overwrite=False):
    """Run ``stages`` in order. Every requested output is checked first, so
    ``all`` without ``--overwrite`` refuses before re-running anything."""
    for stage in stages:
        check_absent(_output(cfg, stage), stage, overwrite)
    return [STAGES[stage](cfg, workers=workers, overwrite=overwrite) for stage in stages]


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="prepare_data.py",
        description="Rebuild the NpzGeom data set from the raw WEST files "
                    "(knobs: configs/data.yml).")
    ap.add_argument("stage", choices=("select", "merge", "build", "all"))
    ap.add_argument("--workers", type=int, default=1,
                    help="worker processes (default 1; one per core on a compute node)")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace existing output directories")
    ap.add_argument("--datasets-dir",
                    help="write selection/, MergedH5Gmag/ and NpzGeom/ under this "
                         "directory (relative to the repository root) instead of "
                         "paths.datasets_dir")
    args = ap.parse_args(argv)
    if args.workers < 1:
        ap.error("--workers must be >= 1")
    try:
        cfg = load_data_config()
    except DataConfigError as exc:
        ap.error(str(exc))
    if args.datasets_dir:
        target = pathlib.Path(args.datasets_dir)
        cfg = dataclasses.replace(
            cfg, datasets_dir=target if target.is_absolute() else REPO_ROOT / target)
    stages = ("select", "merge", "build") if args.stage == "all" else (args.stage,)
    try:
        for path in prepare(cfg, stages, args.workers, args.overwrite):
            print(f"published {path}")
    except (StageError, FileExistsError, FileNotFoundError) as exc:
        print(f"prepare_data.py: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
