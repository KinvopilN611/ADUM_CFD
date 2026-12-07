from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import argparse
import csv
import logging
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)
logging.disable(logging.INFO)

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate scenario/method dry-run CSV summaries")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=Path("results/dry_run/v2"))
    parser.add_argument("--n-iter", type=int, default=15)
    return parser.parse_args()


def read_runs(root: Path) -> Dict[Tuple[str, str, int], List[Dict[str, str]]]:
    runs: Dict[Tuple[str, str, int], List[Dict[str, str]]] = {}
    for path in sorted(root.glob("*/*/seed_*.csv")):
        with path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            continue
        scenario = rows[0].get("scenario") or path.parent.parent.name
        method = rows[0].get("method") or path.parent.name
        seed_text = rows[0].get("seed") or path.stem.split("_")[-1]
        try:
            seed = int(seed_text)
        except ValueError:
            continue
        runs[(scenario, method, seed)] = rows
    return runs


def at_budget(rows: List[Dict[str, str]], budget: int) -> float | None:
    matching = [
        row for row in rows
        if row.get("hf_budget_used") and int(row["hf_budget_used"]) == budget
        and row.get("regret") not in ("", "None")
    ]
    if not matching:
        return None
    return float(matching[-1]["regret"])


def end_rho(rows: List[Dict[str, str]]) -> float | None:
    candidates = [
        row for row in rows
        if row.get("rho") not in ("", "None")
    ]
    if not candidates:
        return None
    last = max(candidates, key=lambda row: int(row.get("hf_budget_used", 0)))
    return float(last["rho"])


def active_fraction(rows: List[Dict[str, str]]) -> float:
    bo_rows = [row for row in rows if int(row.get("iteration", 0)) > 0]
    if not bo_rows:
        return 0.0
    active = sum(row.get("cokriging_active", "").lower() == "true" for row in bo_rows)
    return active / len(bo_rows)


def build_summary(root: Path) -> List[str]:
    runs = read_runs(root)
    headers = [
        "scenario | method | seeds | regret@10 mean±std | regret@20 mean±std | regret@30 mean±std | mean_end_rho | mean_cokriging_active_fraction"
    ]
    summaries = []
    for scenario in ("easy", "realistic", "adversarial"):
        for method in ("cokriging", "hf_only", "random"):
            group = [
                rows for (run_scenario, run_method, seed), rows in runs.items()
                if run_scenario == scenario and run_method == method and 1 <= seed <= 5
            ]
            stats = []
            for budget in (10, 20, 30):
                values = [value for rows in group if (value := at_budget(rows, budget)) is not None]
                if values:
                    stats.append(f"{np.mean(values):.6g}±{np.std(values):.6g}")
                else:
                    stats.append("NA")
            rhos = [value for rows in group if (value := end_rho(rows)) is not None]
            fractions = [active_fraction(rows) for rows in group]
            rho_text = f"{np.mean(rhos):.6g}" if rhos else "NA"
            fraction_text = f"{np.mean(fractions):.6g}" if fractions else "NA"
            summaries.append(
                f"{scenario} | {method} | {len(group)} | {stats[0]} | {stats[1]} | {stats[2]} | "
                f"{rho_text} | {fraction_text}"
            )
    return headers + summaries


def main() -> int:
    args = parse_args()
    lines = build_summary(args.out_dir)
    summary = "\n".join(lines[:30])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
