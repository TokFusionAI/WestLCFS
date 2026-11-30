"""Run all post-training evaluations for a 3-seed experiment run:
per-seed ``evaluate.py``, ``tools/pearson.py``, and (for 32-ray GMAG models)
``tools/contact_error_breakdown.py``.
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
NPZ_DIR = REPO_ROOT / "ProjDB" / "datasets" / "NpzGeom"
sys.path.insert(0, str(REPO_ROOT))


def main(argv=None):
    from src.model.artifact import load_artifact, model_config_of

    ap = argparse.ArgumentParser(prog="eval_run.py", description=__doc__.split("\n")[0])
    ap.add_argument("run_name")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    run = args.run_name
    is_gmag = False
    for s in args.seeds:
        art_path = REPO_ROOT / "ProjDB" / "runs" / run / f"s{s}" / "artifact.pt"
        art = load_artifact(art_path)
        cfg = model_config_of(art)
        is_gmag = cfg.lcfs_layout == "gmag"
        csv_path = REPO_ROOT / "ProjDB" / "eval" / run / f"s{s}" / "per_shot.csv"
        if not csv_path.is_file():
            cmd = [sys.executable, str(REPO_ROOT / "evaluate.py"), str(art_path),
                   "--device", args.device, "--workers", str(args.workers)]
            print(f"[eval_run] running: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    pearson_csv = REPO_ROOT / "ProjDB" / "analysis" / f"pearson_{run}.csv"
    pearson_csv.parent.mkdir(parents=True, exist_ok=True)
    if not pearson_csv.is_file():
        cmd = [sys.executable, str(REPO_ROOT / "tools" / "pearson.py"), run,
               "--seeds", *[str(s) for s in args.seeds],
               "--npz", str(NPZ_DIR), "--device", args.device,
               "--out", str(pearson_csv)]
        print(f"[eval_run] running: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    if is_gmag:
        brk_txt = REPO_ROOT / "ProjDB" / "analysis" / f"contact_breakdown_{run}.txt"
        done = brk_txt.is_file() and "=== 3-seed summary ===" in brk_txt.read_text()
        if not done:
            cmd = [sys.executable, str(REPO_ROOT / "tools" / "contact_error_breakdown.py"),
                   "--run", run, "--seeds", *[str(s) for s in args.seeds],
                   "--device", args.device]
            print(f"[eval_run] running: {' '.join(cmd)}", flush=True)
            res = subprocess.run(cmd, cwd=REPO_ROOT, check=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            brk_txt.write_text(res.stdout)
            marker = "=== 3-seed summary ==="
            if marker in res.stdout:
                print(res.stdout[res.stdout.index(marker):], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
