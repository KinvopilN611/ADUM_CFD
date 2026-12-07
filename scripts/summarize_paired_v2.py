from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import argparse
import csv
import logging
import math
import re
import sys
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)
logging.disable(logging.INFO)

import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from dry_run_bo_v2 import from_unit, hf_noise_free  # noqa: E402


SCENARIOS = ("realistic", "adversarial")
METHODS = ("cokriging", "hf_only", "cokriging_guarded", "random")
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261123
SEED_FILE_RE = re.compile(r"^seed_(\d+)\.csv$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strictly validate and summarize paired v2 dry-run CSV results"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("results") / "dry_run" / "v2",
    )
    return parser.parse_args()


def finite_float(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def read_csv(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        rows = list(reader)
    return header, rows


def print_raw_csv_sample(root: Path) -> None:
    files = sorted(root.glob("*/*/seed_*.csv"))
    if not files:
        print("RAW_CSV_HEADER=no_csv_found")
        print("RAW_CSV_FIRST_ROW=no_csv_found")
        return
    path = files[0]
    with path.open("r", newline="", encoding="utf-8") as handle:
        first_lines = [next(handle, "").rstrip("\r\n") for _ in range(2)]
    print(f"RAW_CSV_PATH={path}")
    print("RAW_CSV_HEADER=" + first_lines[0])
    print("RAW_CSV_FIRST_ROW=" + (first_lines[1] if len(first_lines) > 1 else ""))


def row_budget(row: Dict[str, str]) -> int | None:
    try:
        return int(row["hf_budget_used"])
    except (KeyError, TypeError, ValueError):
        return None


def row_iteration(row: Dict[str, str]) -> int | None:
    try:
        return int(row["iteration"])
    except (KeyError, TypeError, ValueError):
        return None


def derive_true_optimum(
    scenario: str,
) -> float | None:
    if scenario not in ("easy", "realistic", "adversarial"):
        return None
    seed = 8400 + ("easy", "realistic", "adversarial").index(scenario)
    result = differential_evolution(
        lambda unit_x: -hf_noise_free(from_unit(unit_x), scenario),
        bounds=[(0.0, 1.0)] * 9,
        seed=seed,
        maxiter=80,
        popsize=10,
        tol=1e-7,
        polish=True,
        updating="immediate",
        workers=1,
    )
    return float(hf_noise_free(from_unit(result.x), scenario))


def regret_at(
    rows: List[Dict[str, str]],
    budget: int,
    true_optimum: float | None,
) -> float | None:
    matching = [row for row in rows if row_budget(row) == budget]
    if not matching:
        return None
    row = matching[-1]
    best = finite_float(row.get("best_HF_so_far"))
    if best is not None and true_optimum is not None:
        return float(true_optimum - best)
    return None


def final_regret(
    rows: List[Dict[str, str]],
    true_optimum: float | None,
) -> float | None:
    if not rows:
        return None
    last = max(rows, key=lambda row: row_budget(row) or -1)
    return regret_at(rows, row_budget(last) or -1, true_optimum)


def bootstrap_ci(
    differences: Sequence[float],
    resamples: int,
    seed: int,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(differences, dtype=float)
    if len(values) == 0:
        return math.nan, math.nan
    indexes = rng.integers(0, len(values), size=(resamples, len(values)))
    means = values[indexes].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def wilcoxon_p(differences: Sequence[float]) -> float | None:
    if len(differences) < 6:
        return None
    values = np.asarray(differences, dtype=float)
    if np.all(values == 0.0):
        return 1.0
    try:
        return float(wilcoxon(values, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        return None


def paired_statistics(
    scenario: str,
    method1: str,
    method2: str,
    seed_limit: Iterable[int],
    runs: Dict[Tuple[str, str, int], List[Dict[str, str]]],
    budget: int,
    true_optimum: float | None,
) -> Dict[str, object] | None:
    pairs: List[Tuple[int, float]] = []
    for seed in seed_limit:
        rows1 = runs.get((scenario, method1, seed))
        rows2 = runs.get((scenario, method2, seed))
        if rows1 is None or rows2 is None:
            continue
        value1 = regret_at(rows1, budget, true_optimum)
        value2 = regret_at(rows2, budget, true_optimum)
        if value1 is None or value2 is None:
            continue
        pairs.append((seed, value1 - value2))
    if not pairs:
        return None
    differences = np.asarray([difference for _seed, difference in pairs], dtype=float)
    n = len(differences)
    mean = float(np.mean(differences))
    std = float(np.std(differences, ddof=1)) if n >= 2 else 0.0
    ci_low, ci_high = bootstrap_ci(
        differences.tolist(),
        BOOTSTRAP_RESAMPLES,
        BOOTSTRAP_SEED,
    )
    m1_wins = int(np.sum(differences < 0.0))
    m2_wins = int(np.sum(differences > 0.0))
    ties = int(np.sum(differences == 0.0))
    return {
        "n": n,
        "seeds": [seed for seed, _difference in pairs],
        "differences": [float(difference) for _seed, difference in pairs],
        "mean": mean,
        "std": std,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "method1_wins": m1_wins,
        "method2_wins": m2_wins,
        "ties": ties,
        "wilcoxon_p": wilcoxon_p(differences.tolist()),
    }


def mean_n_failed(
    scenario: str,
    method: str,
    runs: Dict[Tuple[str, str, int], List[Dict[str, str]]],
) -> float | None:
    values: List[float] = []
    for (run_scenario, run_method, _seed), rows in runs.items():
        if run_scenario != scenario or run_method != method or not rows:
            continue
        last = max(rows, key=lambda row: row_budget(row) or -1)
        value = finite_float(last.get("n_failed"))
        if value is not None:
            values.append(value)
    return float(np.mean(values)) if values else None


def guard_fallback_fraction(
    root: Path,
    scenario: str,
    runs: Dict[Tuple[str, str, int], List[Dict[str, str]]],
    has_guard_column: bool,
) -> Tuple[int, int, int, int, float]:
    guarded_files_read = len(list(root.glob(f"{scenario}/cokriging_guarded/seed_*.csv")))
    guarded_file_count = 0
    fallback_count = 0
    bo_row_count = 0
    for (run_scenario, run_method, _seed), rows in runs.items():
        if run_scenario != scenario or run_method != "cokriging_guarded":
            continue
        guarded_file_count += 1
        for row in rows:
            iteration = row_iteration(row)
            if iteration is not None and iteration > 0:
                bo_row_count += 1
                if not has_guard_column:
                    continue
                surrogate = (row.get("surrogate_used") or "").strip().lower()
                if surrogate == "hf_only":
                    fallback_count += 1
    fraction = fallback_count / bo_row_count if bo_row_count else 0.0
    return (
        guarded_files_read,
        guarded_file_count,
        fallback_count,
        bo_row_count,
        fraction,
    )


def paired_seeds(
    scenario: str,
    method1: str,
    method2: str,
    allowed_seeds: Sequence[int],
    runs: Dict[Tuple[str, str, int], List[Dict[str, str]]],
) -> Tuple[List[int], List[int]]:
    paired: List[int] = []
    excluded: List[int] = []
    for seed in allowed_seeds:
        if (scenario, method1, seed) in runs and (scenario, method2, seed) in runs:
            paired.append(seed)
        else:
            excluded.append(seed)
    return paired, excluded


def first_bo_seed_values(
    runs: Dict[Tuple[str, str, int], List[Dict[str, str]]],
    scenario: str,
) -> Tuple[bool, List[Tuple[int, float | None]]]:
    has_column = False
    values: List[Tuple[int, float | None]] = []
    for (run_scenario, run_method, seed), rows in runs.items():
        if run_scenario != scenario or run_method != "cokriging_guarded":
            continue
        first_bo = [
            row for row in rows
            if (row_iteration(row) is not None and row_iteration(row) > 0)
        ]
        if not first_bo:
            continue
        first_bo.sort(key=lambda row: row_iteration(row) or 0)
        row = first_bo[0]
        if "spearman_lf_hf" in row:
            has_column = True
        values.append((seed, finite_float(row.get("spearman_lf_hf"))))
    values.sort(key=lambda item: item[0])
    return has_column, values


def print_comparison(
    label: str,
    budget: int,
    scenario: str,
    method1: str,
    method2: str,
    stats: Dict[str, object] | None,
) -> List[str]:
    if stats is None:
        return [
            f"{label} | scenario={scenario} budget={budget} | NA n=0 "
            "(no strictly paired valid seeds)"
        ]
    if scenario == "easy":
        wilcoxon_text = "not_requested"
    elif stats["wilcoxon_p"] is None:
        wilcoxon_text = "NA"
    else:
        wilcoxon_text = f"{stats['wilcoxon_p']:.6g}"
    per_seed = ",".join(
        f"{seed}:{difference:.6g}"
        for seed, difference in zip(stats["seeds"], stats["differences"])
    )
    return [
        (
            f"{label} | scenario={scenario} budget={budget} n={stats['n']} "
            f"mean_diff={stats['mean']:.6g} "
            f"sd_diff={stats['std']:.6g} "
            f"CI95=[{stats['ci_low']:.6g},{stats['ci_high']:.6g}] "
            f"{method1}_wins={stats['method1_wins']} "
            f"{method2}_wins={stats['method2_wins']} ties={stats['ties']} "
            f"Wilcoxon_p={wilcoxon_text}"
        ),
        f"  per_seed={per_seed}",
    ]


def main() -> int:
    args = parse_args()
    root = args.root
    print_raw_csv_sample(root)

    if not root.is_dir():
        print(f"ROOT_NOT_FOUND={root}")
        print(f"VALIDATION_PATH={root}/<scenario>/<method>/seed_<n>.csv")
        print("EXCLUDED=none")
        print("No statistics can be produced.")
        print("summary_paired.csv=not_written")
        return 1

    runs: Dict[Tuple[str, str, int], List[Dict[str, str]]] = {}
    excluded: List[Tuple[Path, int, str]] = []
    headers: Dict[Tuple[str, str], set[str]] = {}
    files = sorted(root.glob("*/*/seed_*.csv"))

    required = {
        "hf_budget_used",
        "n_failed",
        "n_HF",
        "best_HF_so_far",
        "regret",
    }

    for path in files:
        relative = path.relative_to(root)
        parts = relative.parts
        if len(parts) != 3:
            continue
        scenario, method, filename = parts
        match = SEED_FILE_RE.match(filename)
        if match is None:
            continue
        seed = int(match.group(1))
        try:
            header, rows = read_csv(path)
        except (OSError, csv.Error) as exc:
            excluded.append((path, -1, f"read_error={exc}"))
            continue
        if len(rows) != 30:
            excluded.append((path, len(rows), "expected exactly 30 data rows"))
            continue
        missing = sorted(required.difference(header))
        if missing:
            excluded.append(
                (path, len(rows), "missing required columns: " + ",".join(missing))
            )
            continue
        key = (scenario, method, seed)
        runs[key] = rows
        headers.setdefault((scenario, method), set()).update(header)

    print("VALIDATION:")
    if excluded:
        for path, row_count, reason in excluded:
            print(f"EXCLUDED path={path} row_count={row_count} reason={reason}")
    else:
        print("EXCLUDED=none")

    if not runs:
        print("No valid CSV runs remain.")
        print("summary_paired.csv=not_written")
        return 1

    print("PAIRED DIFFERENCE HEADER:")
    print(
        "sign_convention=difference=method1_regret-method2_regret;"
        "negative=method1_better"
    )

    summary_rows: List[Dict[str, object]] = []
    comparison_specs: List[Tuple[str, str, str, Iterable[int]]] = [
        ("A cokriging_vs_hf_only", "cokriging", "hf_only", range(1, 21)),
        ("B guarded_vs_hf_only", "cokriging_guarded", "hf_only", range(6, 21)),
        ("C guarded_vs_cokriging", "cokriging_guarded", "cokriging", range(6, 21)),
        ("D hf_only_vs_random", "hf_only", "random", range(1, 6)),
        ("D cokriging_vs_random", "cokriging", "random", range(1, 6)),
    ]

    print("PAIRED COMPARISONS:")
    for scenario in ("easy", "realistic", "adversarial"):
        true_optimum = derive_true_optimum(scenario)
        optimum_text = "NA" if true_optimum is None else f"{true_optimum:.10g}"
        print(f"scenario={scenario} true_noise_free_optimum={optimum_text}")
        if scenario == "easy":
            scenario_comparisons = [
                ("A cokriging_vs_hf_only", "cokriging", "hf_only", range(1, 6)),
                ("D hf_only_vs_random", "hf_only", "random", range(1, 6)),
                ("D cokriging_vs_random", "cokriging", "random", range(1, 6)),
            ]
        elif scenario in ("realistic", "adversarial"):
            scenario_comparisons = [
                ("A cokriging_vs_hf_only", "cokriging", "hf_only", range(1, 21)),
                ("B guarded_vs_hf_only", "cokriging_guarded", "hf_only", range(6, 21)),
                ("C guarded_vs_cokriging", "cokriging_guarded", "cokriging", range(6, 21)),
                ("D hf_only_vs_random", "hf_only", "random", range(1, 6)),
                ("D cokriging_vs_random", "cokriging", "random", range(1, 6)),
                ("D20 hf_only_vs_random", "hf_only", "random", range(1, 21)),
                ("D20 cokriging_vs_random", "cokriging", "random", range(1, 21)),
            ]
        else:
            scenario_comparisons = []
        for comparison_label, method1, method2, seeds in scenario_comparisons:
            seed_list = list(seeds)
            if comparison_label.startswith("D20"):
                paired_seeds_list, excluded_seeds = paired_seeds(
                    scenario,
                    method1,
                    method2,
                    seed_list,
                    runs,
                )
                print(
                    f"{comparison_label} | scenario={scenario} "
                    f"n={len(paired_seeds_list)} "
                    f"paired_seeds={','.join(map(str, paired_seeds_list)) or 'none'} "
                    f"excluded_seeds={','.join(map(str, excluded_seeds)) or 'none'}"
                )
            else:
                paired_seeds_list = seed_list
            for budget in (20, 30):
                stats = paired_statistics(
                    scenario,
                    method1,
                    method2,
                    paired_seeds_list,
                    runs,
                    budget,
                    true_optimum,
                )
                for line in print_comparison(
                    comparison_label,
                    budget,
                    scenario,
                    method1,
                    method2,
                    stats,
                ):
                    print(line)
                if stats is not None:
                    summary_rows.append({
                        "scenario": scenario,
                        "comparison": comparison_label,
                        "budget": budget,
                        "method1": method1,
                        "method2": method2,
                        "n": stats["n"],
                        "mean_difference": stats["mean"],
                        "std_difference": stats["std"],
                        "ci95_low": stats["ci_low"],
                        "ci95_high": stats["ci_high"],
                        "method1_wins": stats["method1_wins"],
                        "method2_wins": stats["method2_wins"],
                        "ties": stats["ties"],
                        "wilcoxon_p": (
                            "" if stats["wilcoxon_p"] is None
                            else stats["wilcoxon_p"]
                        ),
                        "true_optimum": (
                            "" if true_optimum is None else true_optimum
                        ),
                    })

    print("PER-METHOD MEAN n_failed:")
    for scenario in ("easy", "realistic", "adversarial"):
        for method in METHODS:
            mean_failed = mean_n_failed(scenario, method, runs)
            mean_text = "NA" if mean_failed is None else f"{mean_failed:.6g}"
            print(f"{scenario} | {method} | mean_n_failed={mean_text}")

    has_guard_column = any(
        "surrogate_used" in header_set
        for (scenario, method), header_set in headers.items()
        if scenario in SCENARIOS and method == "cokriging_guarded"
    )
    print("GUARD FALLBACK:")
    for scenario in ("realistic", "adversarial"):
        (
            guarded_files_present,
            guarded_files_valid,
            fallback_count,
            bo_denominator,
            fraction,
        ) = guard_fallback_fraction(
            root,
            scenario,
            runs,
            has_guard_column,
        )
        print(
            f"{scenario} | cokriging_guarded | "
            f"guard_csv_files_present={guarded_files_present} "
            f"guard_csv_files_valid={guarded_files_valid} "
            f"guard_fallback_count={fallback_count} "
            f"guard_BO_denominator={bo_denominator} "
            f"guard_fallback_fraction={fraction:.6g}"
        )
        if not has_guard_column:
            print(f"{scenario} | no guard column")

    print("INITIAL HF-LF SPEARMAN FROM FIRST BO ROW:")
    for scenario in ("easy", "realistic", "adversarial"):
        found, seed_values = first_bo_seed_values(runs, scenario)
        if not found:
            print(f"{scenario} | no spearman_lf_hf guard column")
        else:
            finite_values = [
                value for _seed, value in seed_values if value is not None
            ]
            if not finite_values:
                distribution_text = "n=0 mean=NA min=NA max=NA fraction_below_0=NA"
            else:
                values_array = np.asarray(finite_values, dtype=float)
                distribution_text = (
                    f"n={len(finite_values)} "
                    f"mean={float(np.mean(values_array)):.6g} "
                    f"min={float(np.min(values_array)):.6g} "
                    f"max={float(np.max(values_array)):.6g} "
                    f"fraction_below_0={float(np.mean(values_array < 0.0)):.6g}"
                )
            print(
                f"{scenario} | "
                f"{distribution_text} "
                f"first_BO_row_values="
                + ",".join(
                    f"{seed}:{value:.6g}" if value is not None else f"{seed}:NA"
                    for seed, value in seed_values
                )
            )

    output_path = root / "summary_paired.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "scenario",
        "comparison",
        "budget",
        "method1",
        "method2",
        "n",
        "mean_difference",
        "std_difference",
        "ci95_low",
        "ci95_high",
        "method1_wins",
        "method2_wins",
        "ties",
        "wilcoxon_p",
        "true_optimum",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)
    print(f"summary_paired.csv={output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
