from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import argparse
import csv
import logging
import math
import statistics
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize paired v2 regret differences")
    parser.add_argument("--input-dir", type=Path, default=Path("results") / "dry_run" / "v2")
    parser.add_argument("--out-dir", type=Path, default=Path("results") / "dry_run" / "v2" / "paired")
    parser.add_argument("--seed", type=int, default=1, help="First seed to include")
    parser.add_argument("--n-iter", type=int, default=15, help="Maximum BO iteration included")
    parser.add_argument("--last-seed", type=int, default=20)
    return parser.parse_args()


def read_run(root: Path, scenario: str, method: str, seed: int):
    path = root / scenario / method / f"seed_{seed}.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row.get("scenario") != scenario or row.get("method") != method or row.get("seed") != str(seed):
            raise ValueError(f"CSV identity mismatch in {path}")
    return rows


def regret_at(rows, budget):
    matching = [r for r in rows if int(r["hf_budget_used"]) == budget]
    if len(matching) > 1:
        raise ValueError(f"Duplicate budget {budget} in input CSV")
    if not matching or matching[0]["regret"] in ("", "None"):
        return None
    result = float(matching[0]["regret"])
    if not math.isfinite(result):
        raise ValueError("Non-finite regret in input CSV")
    return result


def main() -> int:
    args = parse_args()
    if args.seed < 0 or args.n_iter < 0 or args.last_seed < args.seed:
        raise ValueError("Invalid seed range or iteration limit")
    seeds = range(args.seed, args.last_seed + 1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / "paired_differences.csv"
    lines = [
        "Regret=max(0,(estimated noise-free box optimum - best noisy HF)/max(abs(optimum),1e-12)); optimum is differential-evolution estimated.",
        "difference=method-hf_only; negative is better; SE uses sample standard deviation; NA means insufficient data.",
    ]
    with output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if handle.tell() == 0:
            writer.writerow(["scenario", "budget", "method", "seed", "difference"])
        for scenario in ("realistic", "adversarial"):
            runs = {
                (method, seed): [
                    row for row in read_run(args.input_dir, scenario, method, seed)
                    if int(row["iteration"]) <= args.n_iter
                ]
                for method in ("cokriging", "hf_only", "cokriging_guarded")
                for seed in seeds
            }
            for budget in (20, 30):
                guarded_rows = [
                    row for seed in seeds for row in runs["cokriging_guarded", seed]
                    if int(row["iteration"]) > 0 and int(row["hf_budget_used"]) <= budget
                ]
                fallback_count = sum(r.get("surrogate_used") == "hf_only" for r in guarded_rows)
                fallback = f"{fallback_count}/{len(guarded_rows)}" if guarded_rows else "NA"
                for method in ("cokriging", "cokriging_guarded"):
                    pairs = []
                    missing = []
                    for seed in seeds:
                        reference = regret_at(runs["hf_only", seed], budget)
                        value = regret_at(runs[method, seed], budget)
                        if reference is None or value is None:
                            missing.append(seed)
                            continue
                        difference = value - reference
                        pairs.append((seed, difference))
                        writer.writerow([scenario, budget, method, seed, difference])
                    handle.flush()
                    values = [value for _, value in pairs]
                    mean = f"{statistics.mean(values):.6g}" if values else "NA"
                    se = f"{statistics.stdev(values) / math.sqrt(len(values)):.6g}" if len(values) > 1 else "NA"
                    per_seed = ",".join(f"{seed}:{value:.6g}" for seed, value in pairs) or "NA"
                    lines.append(
                        f"{scenario} budget={budget} {method}: pairs={per_seed}; mean={mean}; SE={se}; "
                        f"better={sum(value < 0 for value in values)}/{len(values)}; "
                        f"guard_fallback={fallback}; missing={missing}"
                    )
    summary = "\n".join(lines)
    (args.out_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
