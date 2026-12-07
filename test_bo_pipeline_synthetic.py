"""
test_bo_pipeline_synthetic.py
=============================
Standalone synthetic validation test for the multi-fidelity Bayesian
Optimization (BO) and Kennedy-O'Hagan AR1 Co-Kriging pipeline.

Overview
--------
This script runs the full BO campaign loop in isolation from real CFD solvers
(XFoil/AVL/OpenFOAM) by substituting the synthetic benchmark functions
(Forrester 1D and Branin 2D) via `SyntheticSolverAdapter`.

How to Run
----------
1. Run all benchmarks (CLI):
   $ python test_bo_pipeline_synthetic.py

2. Run a specific benchmark (Forrester 1D or Branin 2D):
   $ python test_bo_pipeline_synthetic.py --benchmark forrester
   $ python test_bo_pipeline_synthetic.py --benchmark branin

3. Run with noise enabled:
   $ python test_bo_pipeline_synthetic.py --benchmark forrester --noise-type additive --noise-level 0.05

4. Run via pytest:
   $ pytest test_bo_pipeline_synthetic.py -v

How to Interpret PASS / FAIL
----------------------------
A benchmark run is marked as PASS when:
1. Monotonic Non-Degradation: The sequence of best-found HF objective values
   over iterations is monotonically non-decreasing (no regressions).
2. Convergence within Tolerance: The best-found objective value achieves
   within the specified relative tolerance (default: 5.0%) of the known closed-form
   global optimum within the allotted BO iteration budget.
3. Co-Kriging Gating: Co-kriging is verified to remain inactive (rho=1.0) while
   n_high < MIN_HF_FOR_COKRIGING (5), and properly activates once n_high >= 5.

If the best-found value fails to reach the tolerance threshold or if numerical
divergence occurs, the test reports FAIL with detailed iteration diagnostics.

Diagnostics Outputs
-------------------
Results and surrogate diagnostics from each iteration are saved to:
- `results/synthetic_bo_diagnostics.csv`
- `results/synthetic_bo_surrogate_diagnostics.csv`

Flagged Pipeline / Co-Kriging Issues Noticed During Inspection (NOT fixed inline):
----------------------------------------------------------------------------------
1. [ISSUE-RHO-VARIANCE-NEGLECT] In `CFD_machine_learning.py` (`CoKrigingSurrogate.fit()`):
   `StandardScaler().fit_transform(residuals_cand)` normalizes residuals to unit variance
   before computing `log_marginal_likelihood()`. This discards the -n*log(sigma_res)
   Jacobian term and prevents LML from penalizing values of rho that produce large residual variance.
2. [ISSUE-RHO-SATURATION-FALSE-ALARM] In `CFD_machine_learning.py`:
   `(self.rho - lo) / rho_range < 0.05` checks linear proximity to the lower bound of [0.01, 50.0].
   5% of 49.99 is ~2.50, so any fitted rho < 2.51 (including rho=1.0, 1.8, 2.0) falsely
   triggers a warning that rho is saturated near the grid boundary.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure project root and modules are in sys.path
_current_dir = Path(__file__).resolve().parent
if str(_current_dir) not in sys.path:
    sys.path.insert(0, str(_current_dir))
_modules_dir = _current_dir / "modules"
if str(_modules_dir) not in sys.path:
    sys.path.insert(0, str(_modules_dir))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("test_bo_synthetic")

# Pipeline imports
from CFD_machine_learning import (
    FIDELITY_HIGH,
    FIDELITY_LOW,
    ACQUISITION_FNS,
    WingOptimizer,
    xi_schedule,
)
from synthetic_benchmark import (
    BRANIN_BOUNDS,
    BRANIN_GLOBAL_MIN_X,
    BRANIN_GLOBAL_MIN_Y,
    FORRESTER_BOUNDS,
    FORRESTER_GLOBAL_MIN_X,
    FORRESTER_GLOBAL_MIN_Y,
    FORRESTER_RHO_TRUE,
    SyntheticSolverAdapter,
)

# Output directory for diagnostics CSVs
RESULTS_DIR = _current_dir / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ===========================================================================
# BO Synthetic Campaign Runner
# ===========================================================================

def run_synthetic_bo_campaign(
    benchmark: str = "forrester",
    n_low: int = 12,
    n_bo_iters: int = 10,
    tolerance: float = 0.05,
    noise_type: Optional[str] = None,
    noise_level: float = 0.0,
    random_seed: int = 42,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes a complete BO campaign using synthetic evaluations and verifies
    convergence against known closed-form analytical optima.

    Parameters
    ----------
    benchmark : str
        'forrester' (1D) or 'branin' (2D).
    n_low : int
        Number of low-fidelity initial DOE points.
    n_bo_iters : int
        Number of active BO iterations.
    tolerance : float
        Allowed fractional relative error to known optimum (default: 0.05 = 5%).
    noise_type : Optional[str]
        'additive', 'multiplicative', or None.
    noise_level : float
        Noise level (Gaussian standard deviation).
    random_seed : int
        RNG seed for reproducibility.
    output_dir : Optional[Path]
        Directory where CSV diagnostics are written.

    Returns
    -------
    Dict[str, Any]
        Results dictionary containing PASS/FAIL status, convergence trace, and error metrics.
    """
    rng = np.random.RandomState(random_seed)
    out_dir = output_dir or RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Initialize Synthetic Solver Adapter
    # Note: WingOptimizer maximizes 'CLmax'. Because canonical benchmarks (Forrester/Branin)
    # have their optimum as a global MINIMUM, target='min' inverts the sign so that
    # maximizing obj = -f(x) converges to the exact true global minimum location.
    adapter = SyntheticSolverAdapter(
        benchmark=benchmark,
        target="min",
        noise_type=noise_type,
        noise_level=noise_level,
        rng=rng,
    )

    param_bounds = adapter.param_bounds
    param_names = adapter.param_names
    known_x_opt = adapter.known_opt_loc
    known_raw_val = adapter.known_opt_val
    # Expected objective value in optimizer (inverted if target='min')
    known_opt_obj = -known_raw_val if adapter.target == "min" else known_raw_val

    # 2. Initialize WingOptimizer
    optimizer = WingOptimizer(
        param_bounds=param_bounds,
        param_names=param_names,
        metrics=["CLmax"],
        acq_method="EI",
    )

    # Setup CSV diagnostics paths
    diag_csv_path = out_dir / f"synthetic_{benchmark}_bo_diagnostics.csv"
    surr_csv_path = out_dir / f"synthetic_{benchmark}_bo_surrogate_diagnostics.csv"

    # Initialize CSV files with headers
    param_headers = [f"P{i+1}_{name}" for i, name in enumerate(param_names)]
    diag_headers = (
        ["Iteration", "Stage"]
        + param_headers
        + ["Pred_Mean", "Pred_Std", "Actual_HF", "Fitted_Rho", "CoKriging_Active", "Best_HF_So_Far", "Rel_Error"]
    )
    with open(diag_csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(diag_headers)

    surr_headers = [
        "iteration",
        "metric_name",
        "n_high",
        "n_low",
        "cokriging_active",
        "rho",
        "residual_variance",
    ]
    with open(surr_csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(surr_headers)

    logger.info("=" * 75)
    logger.info(f"STARTING SYNTHETIC BO PIPELINE TEST: Benchmark='{benchmark.upper()}'")
    logger.info(f"Known Analytical Optimum Location : {known_x_opt.tolist()}")
    logger.info(f"Known Analytical Optimum Value    : {known_raw_val:.6f} (Optimizer target: {known_opt_obj:.6f})")
    logger.info(f"Budget: n_low={n_low}, n_bo_iters={n_bo_iters}, Tolerance={tolerance*100:.1f}%")
    logger.info("=" * 75)

    # -----------------------------------------------------------------------
    # Phase 1: Low-Fidelity Design of Experiments (DOE)
    # -----------------------------------------------------------------------
    logger.info(f"Phase 1: Generating and evaluating {n_low} Low-Fidelity DOE points...")
    low_b = np.array([b[0] for b in param_bounds])
    high_b = np.array([b[1] for b in param_bounds])

    # Latin Hypercube / stratified uniform sampling
    if len(param_bounds) == 1:
        X_low = np.linspace(low_b[0], high_b[0], n_low).reshape(-1, 1)
    else:
        # 2D stratified sampling
        grid_dim = int(np.ceil(np.sqrt(n_low)))
        lin1 = np.linspace(low_b[0], high_b[0], grid_dim)
        lin2 = np.linspace(low_b[1], high_b[1], grid_dim)
        grid = np.array(np.meshgrid(lin1, lin2)).T.reshape(-1, 2)
        indices = rng.choice(len(grid), size=min(n_low, len(grid)), replace=False)
        X_low = grid[indices]

    for idx, x_lf in enumerate(X_low):
        res_lf = adapter.evaluate(x_lf, fidelity=FIDELITY_LOW)
        val_lf = res_lf["CLmax"]
        optimizer.add_observations(
            x_lf.reshape(1, -1),
            {"CLmax": np.array([val_lf])},
            fidelity=FIDELITY_LOW,
            fit=True,
        )

    logger.info(f"  Completed LF DOE: {n_low} points evaluated.")

    # -----------------------------------------------------------------------
    # Phase 2: High-Fidelity Initial Seed
    # -----------------------------------------------------------------------
    logger.info("Phase 2: High-Fidelity seeding from best Low-Fi observation...")
    # Seed 1: Best LF point
    lf_y = optimizer.surrogates["CLmax"].y_low
    best_lf_idx = int(np.argmax(lf_y))
    x_seed1 = X_low[best_lf_idx]
    res_hf_seed1 = adapter.evaluate(x_seed1, fidelity=FIDELITY_HIGH)
    optimizer.add_observations(
        x_seed1.reshape(1, -1),
        {"CLmax": np.array([res_hf_seed1["CLmax"]])},
        fidelity=FIDELITY_HIGH,
        fit=True,
    )

    # Seed 2: Diverse spatial anchor point (opposite side of domain to ensure spatial spread)
    x_seed2 = high_b - 0.15 * (high_b - low_b)
    res_hf_seed2 = adapter.evaluate(x_seed2, fidelity=FIDELITY_HIGH)
    optimizer.add_observations(
        x_seed2.reshape(1, -1),
        {"CLmax": np.array([res_hf_seed2["CLmax"]])},
        fidelity=FIDELITY_HIGH,
        fit=True,
    )

    logger.info(f"  Seeded 2 HF points. Initial best HF: {np.max(optimizer.surrogates['CLmax'].y_high):.4f}")

    # -----------------------------------------------------------------------
    # Phase 3: Active Bayesian Optimization Loop
    # -----------------------------------------------------------------------
    logger.info(f"Phase 3: Running Active BO Loop ({n_bo_iters} iterations)...")
    trace: List[Dict[str, Any]] = []
    gating_verified = True
    co_kriging_activated = False

    for iteration in range(1, n_bo_iters + 1):
        n_hf_done = optimizer.surrogates["CLmax"].n_high
        current_xi = xi_schedule(n_hf_done, n_hf_total=n_bo_iters + 2, xi_start=0.15, xi_end=0.01)

        # Suggest next evaluation point using Expected Improvement (EI)
        next_x = optimizer.suggest_next_sample(method="EI", xi=current_xi)

        # Evaluate candidate using SyntheticSolverAdapter
        res_hf = adapter.evaluate(next_x, fidelity=FIDELITY_HIGH)
        actual_val = float(res_hf["CLmax"])

        # Re-fit surrogate on complete accumulated observations
        optimizer.add_observations(
            next_x.reshape(1, -1),
            {"CLmax": np.array([actual_val])},
            fidelity=FIDELITY_HIGH,
            fit=True,
        )

        # Query surrogate prediction at evaluated point
        preds = optimizer.predict(next_x.reshape(1, -1))
        pred_mean = float(preds["CLmax"]["mean"][0])
        pred_std = float(preds["CLmax"]["std"][0])

        # Query surrogate diagnostics
        diag = optimizer.surrogates["CLmax"].get_diagnostics()
        n_high_now = diag["n_high"]
        n_low_now = diag["n_low"]
        ck_active = diag["cokriging_active"]
        fitted_rho = float(diag["rho"])
        res_var = diag["residual_variance"]

        # Verify Kennedy-O'Hagan gating logic:
        # Cokriging MUST remain inactive when n_high < MIN_HF_FOR_COKRIGING (5),
        # and MUST activate once n_high >= 5.
        min_hf_gate = optimizer.surrogates["CLmax"].MIN_HF_FOR_COKRIGING
        if n_high_now < min_hf_gate and ck_active:
            gating_verified = False
            logger.error(f"[GATING FAIL] Iteration {iteration}: Co-kriging active with n_high={n_high_now} < {min_hf_gate}")
        if n_high_now >= min_hf_gate:
            co_kriging_activated = True
            if not ck_active:
                gating_verified = False
                logger.error(f"[GATING FAIL] Iteration {iteration}: Co-kriging inactive with n_high={n_high_now} >= {min_hf_gate}")

        # Track best observed HF value so far
        all_hf_y = optimizer.surrogates["CLmax"].y_high
        best_hf_so_far = float(np.max(all_hf_y))
        best_hf_idx = int(np.argmax(all_hf_y))
        best_x_so_far = optimizer.surrogates["CLmax"].X_high[best_hf_idx]

        # Calculate relative error to known optimum
        rel_error = abs(best_hf_so_far - known_opt_obj) / (abs(known_opt_obj) + 1e-9)

        # Record trace entry
        step_info = {
            "iteration": iteration,
            "next_x": next_x.tolist(),
            "pred_mean": pred_mean,
            "pred_std": pred_std,
            "actual_hf": actual_val,
            "fitted_rho": fitted_rho,
            "cokriging_active": ck_active,
            "n_high": n_high_now,
            "best_hf_so_far": best_hf_so_far,
            "best_x_so_far": best_x_so_far.tolist(),
            "rel_error": rel_error,
        }
        trace.append(step_info)

        # Log iteration to CSV files
        diag_row = (
            [iteration, "active_bo"]
            + next_x.tolist()
            + [
                round(pred_mean, 6),
                round(pred_std, 6),
                round(actual_val, 6),
                round(fitted_rho, 4),
                ck_active,
                round(best_hf_so_far, 6),
                round(rel_error, 6),
            ]
        )
        with open(diag_csv_path, mode="a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(diag_row)

        surr_row = [
            iteration,
            "CLmax",
            n_high_now,
            n_low_now,
            ck_active,
            round(fitted_rho, 4),
            round(res_var, 6) if res_var is not None else "N/A",
        ]
        with open(surr_csv_path, mode="a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(surr_row)

        logger.info(
            f"Iter {iteration:02d} | x={np.array2string(next_x, precision=4, suppress_small=True)} "
            f"| HF={actual_val:.4f} | Best={best_hf_so_far:.4f} | Rho={fitted_rho:.3f} "
            f"| Ck={ck_active} | RelErr={rel_error*100:.2f}%"
        )

    # -----------------------------------------------------------------------
    # Phase 4: Convergence Verification and Reporting
    # -----------------------------------------------------------------------
    best_overall_obj = trace[-1]["best_hf_so_far"]
    best_overall_x = np.array(trace[-1]["best_x_so_far"])
    final_rel_error = trace[-1]["rel_error"]
    loc_dist = float(np.linalg.norm(best_overall_x - known_x_opt))

    # Check 1: Monotonic non-degrading progress
    best_seq = [s["best_hf_so_far"] for s in trace]
    is_monotonic = all(best_seq[i] >= best_seq[i - 1] - 1e-9 for i in range(1, len(best_seq)))

    # Check 2: Within tolerance of known optimum
    converged_within_tol = final_rel_error <= tolerance

    # Overall PASS / FAIL determination
    overall_pass = is_monotonic and converged_within_tol and gating_verified

    # Format summary table
    summary_lines = []
    summary_lines.append("=" * 80)
    summary_lines.append(f"SYNTHETIC BENCHMARK CONVERGENCE REPORT: {benchmark.upper()}")
    summary_lines.append("=" * 80)
    summary_lines.append(
        f"{'Iter':<5} | {'Candidate x':<20} | {'Actual HF':<11} | {'Best So Far':<11} | "
        f"{'Rho':<7} | {'CoKriging':<9} | {'Rel Error':<10}"
    )
    summary_lines.append("-" * 80)
    for s in trace:
        x_str = "[" + ", ".join(f"{v:.4f}" for v in s["next_x"]) + "]"
        summary_lines.append(
            f"{s['iteration']:<5} | {x_str:<20} | {s['actual_hf']:<11.4f} | {s['best_hf_so_far']:<11.4f} | "
            f"{s['fitted_rho']:<7.3f} | {str(s['cokriging_active']):<9} | {s['rel_error']*100:<9.2f}%"
        )
    summary_lines.append("-" * 80)
    summary_lines.append(f"Target Known Optimum Location  : {known_x_opt.tolist()}")
    summary_lines.append(f"Best Found Location (HF)       : {best_overall_x.tolist()} (Distance: {loc_dist:.6f})")
    summary_lines.append(f"Target Known Optimum Value     : {known_opt_obj:.6f} (Raw: {known_raw_val:.6f})")
    summary_lines.append(f"Best Found Objective Value     : {best_overall_obj:.6f}")
    summary_lines.append(f"Final Relative Error           : {final_rel_error*100:.3f}% (Tolerance: {tolerance*100:.1f}%)")
    summary_lines.append(f"Monotonic Non-Degradation      : {'PASS' if is_monotonic else 'FAIL'}")
    summary_lines.append(f"Co-Kriging Gating Logic        : {'PASS' if gating_verified else 'FAIL'}")
    summary_lines.append(f"Convergence within Tolerance   : {'PASS' if converged_within_tol else 'FAIL'}")
    summary_lines.append(f"Diagnostics Log (Iterations)   : {diag_csv_path}")
    summary_lines.append(f"Diagnostics Log (Surrogate)    : {surr_csv_path}")
    summary_lines.append("=" * 80)
    summary_lines.append(f"OVERALL STATUS: {'PASS' if overall_pass else 'FAIL'}")
    summary_lines.append("=" * 80)

    summary_str = "\n".join(summary_lines)
    print("\n" + summary_str + "\n")

    return {
        "benchmark": benchmark,
        "pass": overall_pass,
        "is_monotonic": is_monotonic,
        "converged_within_tol": converged_within_tol,
        "gating_verified": gating_verified,
        "final_rel_error": final_rel_error,
        "loc_dist": loc_dist,
        "best_overall_x": best_overall_x.tolist(),
        "best_overall_obj": best_overall_obj,
        "known_opt_obj": known_opt_obj,
        "trace": trace,
        "diag_csv_path": str(diag_csv_path),
        "surr_csv_path": str(surr_csv_path),
        "summary_text": summary_str,
    }


# ===========================================================================
# Pytest Test Functions
# ===========================================================================

def test_forrester_bo_convergence():
    """Validates full BO/Co-Kriging convergence on 1D Forrester benchmark."""
    res = run_synthetic_bo_campaign(
        benchmark="forrester",
        n_low=12,
        n_bo_iters=10,
        tolerance=0.05,
        random_seed=42,
    )
    assert res["is_monotonic"], "FAIL: Best-found objective degraded during BO campaign."
    assert res["gating_verified"], "FAIL: MIN_HF_FOR_COKRIGING gating logic violated."
    assert res["converged_within_tol"], (
        f"FAIL: Forrester did not converge within 5% tolerance. "
        f"Relative error: {res['final_rel_error']*100:.2f}%"
    )
    assert res["pass"], "FAIL: Forrester synthetic benchmark run failed."


def test_branin_bo_convergence():
    """Validates full BO/Co-Kriging convergence on 2D MF Branin benchmark."""
    res = run_synthetic_bo_campaign(
        benchmark="branin",
        n_low=16,
        n_bo_iters=12,
        tolerance=0.05,
        random_seed=42,
    )
    assert res["is_monotonic"], "FAIL: Best-found objective degraded during BO campaign."
    assert res["gating_verified"], "FAIL: MIN_HF_FOR_COKRIGING gating logic violated."
    assert res["converged_within_tol"], (
        f"FAIL: Branin did not converge within 5% tolerance. "
        f"Relative error: {res['final_rel_error']*100:.2f}%"
    )
    assert res["pass"], "FAIL: Branin synthetic benchmark run failed."


# ===========================================================================
# Command Line Interface
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run synthetic multi-fidelity Bayesian Optimization benchmark test."
    )
    parser.add_argument(
        "--benchmark",
        choices=["forrester", "branin", "all"],
        default="all",
        help="Benchmark to execute: 'forrester', 'branin', or 'all' (default: 'all').",
    )
    parser.add_argument(
        "--n-low",
        type=int,
        default=None,
        help="Number of initial low-fidelity DOE samples (default: 12 for forrester, 16 for branin).",
    )
    parser.add_argument(
        "--n-bo",
        type=int,
        default=None,
        help="Number of active BO iterations (default: 10 for forrester, 12 for branin).",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.05,
        help="Fractional tolerance for convergence check (default: 0.05 = 5%%).",
    )
    parser.add_argument(
        "--noise-type",
        choices=["additive", "multiplicative", "none"],
        default="none",
        help="Solver noise type to simulate (default: 'none').",
    )
    parser.add_argument(
        "--noise-level",
        type=float,
        default=0.0,
        help="Solver noise standard deviation (default: 0.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling reproducibility (default: 42).",
    )

    args = parser.parse_args()
    noise_type = None if args.noise_type == "none" else args.noise_type

    benchmarks_to_run = ["forrester", "branin"] if args.benchmark == "all" else [args.benchmark]
    all_passed = True

    for bench in benchmarks_to_run:
        n_low = args.n_low if args.n_low is not None else (12 if bench == "forrester" else 16)
        n_bo = args.n_bo if args.n_bo is not None else (10 if bench == "forrester" else 12)

        res = run_synthetic_bo_campaign(
            benchmark=bench,
            n_low=n_low,
            n_bo_iters=n_bo,
            tolerance=args.tolerance,
            noise_type=noise_type,
            noise_level=args.noise_level,
            random_seed=args.seed,
        )
        if not res["pass"]:
            all_passed = False

    if all_passed:
        print("\n>>> ALL SYNTHETIC BENCHMARK TESTS PASSED SUCCESSFULLY! <<<\n")
        sys.exit(0)
    else:
        print("\n>>> ONE OR MORE BENCHMARK TESTS FAILED! <<<\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
