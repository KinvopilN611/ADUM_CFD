from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import argparse
import csv
import json
import logging
import subprocess
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)
logging.disable(logging.INFO)

import numpy as np

logging.getLogger().setLevel(logging.WARNING)

SCRIPT = Path(__file__).resolve().with_name("dry_run_bo.py")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare uninterrupted and resumed BO proposals")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=Path("results/dry_run/resume_check"))
    parser.add_argument("--n-iter", type=int, default=12)
    return parser.parse_args()


def run_dry_run(out_dir: Path, seed: int, n_iter: int, *extra: str) -> None:
    command = [
        sys.executable,
        str(SCRIPT),
        "--seed",
        str(seed),
        "--out-dir",
        str(out_dir),
        "--n-iter",
        str(n_iter),
        *extra,
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    (out_dir / "process.log").write_text(
        result.stdout + result.stderr, encoding="utf-8"
    )
    if result.returncode:
        raise RuntimeError(
            f"dry_run_bo.py exited {result.returncode}; see {out_dir / 'process.log'}"
        )


def read_proposals(path: Path) -> dict[int, np.ndarray]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return {
            int(row["iteration"]): np.asarray(
                json.loads(row["chosen_x"]), dtype=float
            )
            for row in csv.DictReader(handle)
        }


def main() -> int:
    args = parse_args()
    if args.n_iter < 8:
        raise ValueError("--n-iter must be at least 8 to compare resumed proposals.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    uninterrupted_dir = args.out_dir / "uninterrupted"
    resumed_dir = args.out_dir / "resumed"
    uninterrupted_dir.mkdir(parents=True, exist_ok=True)
    resumed_dir.mkdir(parents=True, exist_ok=True)
    run_dry_run(uninterrupted_dir, args.seed, args.n_iter)
    run_dry_run(resumed_dir, args.seed, args.n_iter, "--stop-after", "7")
    run_dry_run(resumed_dir, args.seed, args.n_iter, "--resume")

    full = read_proposals(uninterrupted_dir / f"bo_seed_{args.seed}.csv")
    resumed = read_proposals(resumed_dir / f"bo_seed_{args.seed}.csv")
    differences = [
        float(np.max(np.abs(full[i] - resumed[i])))
        for i in range(8, args.n_iter + 1)
    ]
    maximum = max(differences, default=0.0)
    passed = maximum <= 1e-8
    lines = [
        f"{'PASS' if passed else 'FAIL'} resume_proposals seed={args.seed} compared_iterations=8-{args.n_iter}",
        f"max_absolute_difference={maximum:.12g}",
        "per_iteration_max_absolute_difference="
        + ",".join(f"{8 + index}:{value:.12g}" for index, value in enumerate(differences)),
    ]
    summary = "\n".join(lines[:30])
    (args.out_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
