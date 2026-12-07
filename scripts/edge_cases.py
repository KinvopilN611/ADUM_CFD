from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import argparse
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

from CFD_machine_learning import CoKrigingSurrogate, WingOptimizer  # noqa: E402
from multi_fidelity_campaign import (  # noqa: E402
    FIDELITY_HIGH,
    FIDELITY_LOW,
    MultiFidelityCampaign,
    get_conservative_bounds,
)

logging.getLogger().setLevel(logging.WARNING)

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


class FailingEvaluator:
    target_area = 0.3

    def evaluate(self, x, fidelity):
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local Bayesian optimization edge-case checks")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "dry_run" / "edge_cases")
    parser.add_argument("--n-iter", type=int, default=3)
    return parser.parse_args()


def gate_check(seed: int, n_high: int, x_low: np.ndarray, y_low: np.ndarray) -> str:
    CoKrigingSurrogate.RHO_GRID_N = 20
    surrogate = CoKrigingSurrogate("L_D_max")
    surrogate.gp_low.n_restarts_optimizer = 1
    surrogate.add_low_fidelity(x_low, y_low)
    if n_high:
        rng = np.random.default_rng(seed + n_high)
        x_high = rng.uniform(
            np.asarray([b[0] for b in get_conservative_bounds(9)]),
            np.asarray([b[1] for b in get_conservative_bounds(9)]),
            size=(n_high, 9),
        )
        y_high = np.sin(x_high[:, 0]) + 0.1 * rng.normal(size=n_high)
        surrogate.add_high_fidelity(x_high, y_high)
        if n_high >= CoKrigingSurrogate.MIN_HF_FOR_COKRIGING:
            surrogate._ensure_gp_delta()
            surrogate.gp_delta.n_restarts_optimizer = 0
    surrogate.fit()
    mean, std = surrogate.predict(np.asarray(x_low[:1]), return_std=True)
    if mean.size != 1 or std.size != 1 or not np.isfinite(mean[0]) or not np.isfinite(std[0]):
        raise AssertionError(f"Prediction invalid with n_HF={n_high}.")
    expected_active = n_high >= CoKrigingSurrogate.MIN_HF_FOR_COKRIGING
    if surrogate.cokriging_active != expected_active:
        raise AssertionError(
            f"n_HF={n_high}: expected active={expected_active}, got {surrogate.cokriging_active}"
        )
    return "co_kriging" if surrogate.cokriging_active else "LF_direct_inflated_uncertainty"


def old_checkpoint_check(out_dir: Path, seed: int) -> str:
    checkpoint = out_dir / f"old_checkpoint_seed_{seed}.json"
    checkpoint.write_text(
        json.dumps({"data_version": "archived-old-version"}),
        encoding="utf-8",
    )
    bounds = get_conservative_bounds(9)
    optimizer = WingOptimizer(bounds, PARAM_NAMES, metrics=["L_D_max"])
    campaign = MultiFidelityCampaign(
        optimizer,
        FailingEvaluator(),
        param_bounds=bounds,
        param_names=PARAM_NAMES,
    )
    try:
        campaign.load_checkpoint(checkpoint)
    except ValueError as exc:
        message = str(exc)
        if "Refusing checkpoint with data_version" not in message:
            raise
        return message
    raise AssertionError("Archived checkpoint was not rejected.")


def three_failures_check(seed: int, n_iter: int) -> str:
    bounds = get_conservative_bounds(9)
    optimizer = WingOptimizer(bounds, PARAM_NAMES, metrics=["L_D_max"])
    optimizer.surrogates["L_D_max"].gp_low.n_restarts_optimizer = 1
    campaign = MultiFidelityCampaign(
        optimizer,
        FailingEvaluator(),
        n_hf_total=5,
        param_bounds=bounds,
        param_names=PARAM_NAMES,
    )
    rng = np.random.default_rng(seed)
    x_low = rng.uniform(np.asarray(bounds)[:, 0], np.asarray(bounds)[:, 1], size=(12, 9))
    y_low = np.sin(x_low[:, 0]) + x_low[:, 4]
    optimizer.add_observations(x_low, {"L_D_max": y_low}, fidelity=FIDELITY_LOW)
    fixed_candidate = np.asarray([
        0.5 * (bounds[0][0] + bounds[0][1]),
        0.50,
        -3.0,
        0.0,
        0.14,
        0.025,
        0.40,
        0.11,
        0.02,
    ])
    proposed = 0

    def deterministic_proposal(*args, **kwargs):
        nonlocal proposed
        candidate = fixed_candidate.copy()
        candidate[0] += proposed * 0.02 * (bounds[0][1] - bounds[0][0])
        proposed += 1
        return candidate

    optimizer.suggest_next_sample = deterministic_proposal
    campaign.save_checkpoint = lambda: None
    failed_results = 0
    for iteration in range(min(n_iter, 3)):
        if campaign.run_iteration(iteration, target_area=0.3) is None:
            failed_results += 1
    if failed_results != min(n_iter, 3) or campaign.n_hf_completed != 0:
        raise AssertionError(
            f"Expected {min(n_iter, 3)} failed iterations and no HF observations; "
            f"got failures={failed_results}, n_HF={campaign.n_hf_completed}."
        )
    return (
        f"iterations={failed_results} n_HF={campaign.n_hf_completed} "
        f"failed_X={len(campaign.failed_X)}"
    )


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    CoKrigingSurrogate.RHO_GRID_N = 40
    bounds = get_conservative_bounds(9)
    rng = np.random.default_rng(args.seed)
    x_low = rng.uniform(
        np.asarray(bounds)[:, 0],
        np.asarray(bounds)[:, 1],
        size=(24, 9),
    )
    y_low = np.sin(x_low[:, 0]) + x_low[:, 4] + 0.1 * rng.normal(size=len(x_low))
    results: List[str] = []
    try:
        old_message = old_checkpoint_check(args.out_dir, args.seed)
        results.append(f"PASS old_checkpoint_rejected message={old_message}")
    except Exception as exc:
        results.append(f"FAIL old_checkpoint_rejected error={type(exc).__name__}: {exc}")

    for n_high in (0, 1, 4, 5):
        try:
            predictor = gate_check(args.seed, n_high, x_low, y_low)
            results.append(f"PASS gate n_HF={n_high} predictor={predictor}")
        except Exception as exc:
            results.append(f"FAIL gate n_HF={n_high} error={type(exc).__name__}: {exc}")

    try:
        failure_summary = three_failures_check(args.seed, args.n_iter)
        results.append(f"PASS all_HF_failures {failure_summary}")
    except Exception as exc:
        results.append(f"FAIL all_HF_failures error={type(exc).__name__}: {exc}")

    summary = "\n".join(results[:30])
    (args.out_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return 0 if all(line.startswith("PASS") for line in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
