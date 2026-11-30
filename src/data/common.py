"""Shared helpers for data preparation stages: ordered process pool and
existing-output check."""
from __future__ import annotations

import concurrent.futures
import dataclasses
import multiprocessing
import pathlib


class StageError(RuntimeError):
    """A preparation stage failed for at least one shot; nothing was published."""


@dataclasses.dataclass(frozen=True)
class _Failure:
    shot: int
    message: str


def _run_one(job):
    fn, shot, args = job
    try:
        return fn(shot, *args)
    except Exception as exc:  # noqa: BLE001 -- re-raised as a StageError naming the shot
        return _Failure(shot, f"{type(exc).__name__}: {exc}")


def run_shots(stage, fn, shots, args=(), workers=1):
    """``[fn(shot, *args) for shot in sorted(shots)]`` on ``workers``
    processes, results in ascending shot order.

    Every shot runs; if any failed, StageError names the stage and the
    first failed shot. ``workers > 1`` uses a ``spawn`` pool.
    """
    jobs = [(fn, s, tuple(args)) for s in sorted(int(s) for s in shots)]
    if int(workers) <= 1:
        results = [_run_one(job) for job in jobs]
    else:
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
                max_workers=int(workers), mp_context=context) as pool:
            results = list(pool.map(_run_one, jobs, chunksize=1))
    failed = [r for r in results if isinstance(r, _Failure)]
    if failed:
        first = failed[0]
        more = (f" ({len(failed) - 1} more failed shot(s): "
                f"{[f.shot for f in failed[1:6]]})" if len(failed) > 1 else "")
        raise StageError(f"{stage}: shot {first.shot} failed: {first.message}{more}")
    return results


def check_absent(final, stage, overwrite):
    """Refuse to touch an existing output directory unless ``overwrite``."""
    if pathlib.Path(final).exists() and not overwrite:
        raise FileExistsError(
            f"{stage}: {final} already exists (pass --overwrite to replace it)")
