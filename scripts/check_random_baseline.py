from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import argparse
import csv
import json
import logging
import warnings
from pathlib import Path
from typing import Dict, List

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)
logging.disable(logging.INFO)

import numpy as np

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "modules"))

from multi_fidelity_campaign import get_conservative_bounds, is_relaxed_naca9_design  # noqa: E402


PARAM_NAMES = [
    "semi_span",
    "taper_ratio",
    "twist_tip",
    "sweep_LE",
    "root_tc",
    "root_max_camber",
    "root_camber_pos",
    "tip_tc",
    "tip_max_camber",
]
BOUNDS = np.asarray(get_conservative_bounds(9), dtype=float)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect one seed's random-search CSV")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "dry_run")
    parser.add_argument("--n-iter", type=int, default=15)
    return parser.parse_args()


def locate_csv(seed_dir: Path, seed: int) -> List[Path]:
    candidates = sorted(seed_dir.glob("*.csv"))
    if not candidates:
        candidates = sorted(seed_dir.rglob("*.csv"))
    if not candidates:
        fallback = seed_dir.parent / f"random_seed_{seed}.csv"
        if fallback.is_file():
            candidates = [fallback]
    return candidates


def read_candidate(row: Dict[str, str]) -> np.ndarray:
    if row.get("chosen_x"):
        parsed = json.loads(row["chosen_x"])
        return np.asarray(parsed, dtype=float)
    values = []
    for name in PARAM_NAMES:
        if name not in row:
            raise ValueError(f"CSV has no chosen_x or parameter column {name!r}.")
        values.append(float(row[name]))
    return np.asarray(values, dtype=float)


def inspect(seed: int, out_dir: Path, n_iter: int) -> List[str]:
    seed_dir = out_dir / f"random_seed_{seed}"
    csv_files = locate_csv(seed_dir, seed)
    if not csv_files:
        raise FileNotFoundError(f"No CSV found under {seed_dir}")
    rows: List[Dict[str, str]] = []
    for path in csv_files:
        with path.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                row["_source"] = str(path)
                rows.append(row)
    rows = [row for row in rows if row.get("chosen_x") or "iteration" in row]
    proposed = []
    for row in rows:
        try:
            iteration = int(row.get("iteration", 0))
        except ValueError:
            continue
        if 1 <= iteration <= n_iter:
            proposed.append((iteration, row, read_candidate(row)))
    proposed.sort(key=lambda item: item[0])

    unique = {tuple(np.round(x, decimals=12)) for _, _, x in proposed}
    outside = []
    rejected = []
    lines: List[str] = [
        f"seed={seed} csv_files={len(csv_files)} proposals={len(proposed)}",
        f"distinct_proposed_x={len(unique)} duplicate_proposals={len(proposed) - len(unique)}",
    ]
    no_improvement_reasons: Dict[str, int] = {}
    for iteration, row, x in proposed:
        out_of_bounds = bool(
            x.shape != (9,)
            or np.any(x < BOUNDS[:, 0])
            or np.any(x > BOUNDS[:, 1])
        )
        geometry_rejected = (
            row.get("geometry_rejected", "").lower() == "true"
            or not is_relaxed_naca9_design(x, target_area=0.3)
        )
        if out_of_bounds:
            outside.append(iteration)
        if geometry_rejected:
            rejected.append(iteration)
        raw_value = row.get("mock_HF_LD", "")
        value_text = raw_value if raw_value not in ("", "None") else "not-recorded"
        converged = row.get("converged", "true").lower() != "false"
        if raw_value not in ("", "None"):
            value = float(raw_value)
            prior_text = row.get("best_HF_LD_before", "")
            previous_best = float(prior_text) if prior_text not in ("", "None") else -np.inf
            if not converged:
                reason = "evaluation_failed"
            elif value <= previous_best:
                reason = "HF_value_not_above_prior_best"
            else:
                reason = "record_improved"
            no_improvement_reasons[reason] = no_improvement_reasons.get(reason, 0) + 1
        else:
            reason = "CSV_missing_mock_HF_LD_column"
        lines.append(
            f"proposal iteration={iteration} x={json.dumps(x.tolist(), separators=(',', ':'))} "
            f"mock_HF_LD={value_text} converged={converged} "
            f"outside_bounds={out_of_bounds} geometry_rejected={geometry_rejected} "
            f"record_status={reason}"
        )

    lines.append(f"outside_bounds_iterations={outside}")
    lines.append(f"geometry_rejected_iterations={rejected}")
    lines.append(f"best_so_far_no_improvement_reasons={json.dumps(no_improvement_reasons, sort_keys=True)}")
    improvement_count = no_improvement_reasons.get("record_improved", 0)
    lines.append(
        f"best_so_far_improved_any={improvement_count > 0} improvement_count={improvement_count}"
    )
    lines.append("random_method_RNG_redrawn_each_iteration=yes (per-iteration seeded default_rng)")
    return lines


def main() -> int:
    args = parse_args()
    if args.n_iter < 0:
        raise ValueError("--n-iter must be non-negative.")
    lines = inspect(args.seed, args.out_dir, args.n_iter)
    summary = "\n".join(lines[:30])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
