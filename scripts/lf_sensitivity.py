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
from typing import List, Tuple

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)
logging.disable(logging.INFO)

import numpy as np
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "modules"))

from avl_integration.avl_runner import AVLRunner  # noqa: E402
from lf_evaluator import LowFidelityEvaluator, XFoilConfig  # noqa: E402
from multi_fidelity_campaign import (  # noqa: E402
    AVL_PATH as CAMPAIGN_AVL_PATH,
    XFOIL_CONFIG,
    build_wing_from_vector,
    get_conservative_bounds,
)
from binary_paths import BinaryResolutionError, resolve_avl_path, resolve_xfoil_path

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
BASELINE = np.asarray([0.9, 0.5, -3.0, 2.0, 0.12, 0.02, 0.30, 0.10, 0.01])
BOUNDS = np.asarray(get_conservative_bounds(9), dtype=float)
HF_REFERENCE = {"Cl": 0.18450, "Cd": 0.011139, "L_D": 16.56}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze existing LF data and evaluate baseline once")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "dry_run")
    parser.add_argument("--n-iter", type=int, default=15)
    parser.add_argument("--skip-baseline-eval", action="store_true")
    return parser.parse_args()


def read_valid_data(csv_file: Path, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if not csv_file.is_file():
        raise FileNotFoundError(f"LF data CSV not found: {csv_file}")
    inputs = []
    outputs = []
    with csv_file.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("seed") not in (None, "", str(seed)):
                continue
            if row.get("converged", "true").lower() != "true":
                continue
            try:
                y = float(row["L_D"])
                x = [float(row[name]) for name in PARAM_NAMES]
            except (KeyError, TypeError, ValueError):
                continue
            if np.isfinite(y) and np.all(np.isfinite(x)):
                inputs.append(x)
                outputs.append(y)
    if len(outputs) < 10:
        raise RuntimeError(f"Only {len(outputs)} valid rows; need at least 10 for 5-fold analysis.")
    return np.asarray(inputs, dtype=float), np.asarray(outputs, dtype=float)


def fit_gp(x: np.ndarray, y: np.ndarray, seed: int) -> Tuple[GaussianProcessRegressor, StandardScaler]:
    x_scaler = StandardScaler()
    x_scaled = x_scaler.fit_transform(x)
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(length_scale=np.ones(9), length_scale_bounds=(0.05, 20.0), nu=2.5)
        + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e-1))
    )
    gp = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=1,
        random_state=seed,
    )
    gp.fit(x_scaled, y)
    return gp, x_scaler


def gp_first_order_sensitivity(
    gp: GaussianProcessRegressor,
    x_scaler: StandardScaler,
    x: np.ndarray,
    grid_size: int = 25,
) -> np.ndarray:
    overall_prediction = gp.predict(x_scaler.transform(x))
    total_variance = float(np.var(overall_prediction))
    if total_variance <= 0.0:
        return np.zeros(x.shape[1], dtype=float)
    sensitivities = []
    for dimension in range(x.shape[1]):
        grid = np.linspace(float(np.min(x[:, dimension])), float(np.max(x[:, dimension])), grid_size)
        partial_mean = []
        for value in grid:
            conditional = x.copy()
            conditional[:, dimension] = value
            partial_mean.append(float(np.mean(gp.predict(x_scaler.transform(conditional)))))
        sensitivities.append(float(np.var(partial_mean) / total_variance))
    return np.asarray(sensitivities, dtype=float)


def baseline_eval(out_dir: Path) -> str:
    try:
        avl_path = resolve_avl_path(str(CAMPAIGN_AVL_PATH))
        xfoil_path = resolve_xfoil_path(str(XFOIL_CONFIG["binary_path"]))
    except BinaryResolutionError as exc:
        raise RuntimeError(f"Local LF executable missing: {exc}") from exc
    runner = AVLRunner(
        avl_path=avl_path,
        work_dir=str(out_dir / "sensitivity_avl_temp"),
        keep_files=False,
    )
    xfoil_config = dict(XFOIL_CONFIG)
    xfoil_config["objective_aoa_deg"] = 4.0
    xfoil_config["binary_path"] = xfoil_path
    evaluator = LowFidelityEvaluator(
        runner,
        XFoilConfig(**xfoil_config),
    )
    result = evaluator.evaluate(build_wing_from_vector(BASELINE, target_area=0.3), v_inf=20.0)
    if result is None:
        return "baseline_LF_result=failed (evaluator returned None)"
    return (
        f"baseline_LF_AoA_deg=4.0 Cl={result.CL} Cd={result.CD} "
        f"L_D={result.CL_CD} HF_reference_Cl={HF_REFERENCE['Cl']} "
        f"HF_reference_Cd={HF_REFERENCE['Cd']} HF_reference_L_D={HF_REFERENCE['L_D']}"
    )


def analyze(args: argparse.Namespace) -> List[str]:
    x, y = read_valid_data(args.out_dir / "lf_4deg.csv", args.seed)
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    x_standard = x_scaler.fit_transform(x)
    y_standard = y_scaler.fit_transform(y.reshape(-1, 1)).ravel()
    linear = LinearRegression().fit(x_standard, y_standard)
    linear_r2 = float(r2_score(y_standard, linear.predict(x_standard)))

    gp, gp_x_scaler = fit_gp(x, y, args.seed)
    sensitivity = gp_first_order_sensitivity(gp, gp_x_scaler, x)
    ranking = np.argsort(sensitivity)[::-1]
    lines = [
        f"seed={args.seed} valid_rows={len(y)}",
        f"standardized_linear_training_R2={linear_r2:.10f}",
        "standardized_linear_coefficients="
        + ",".join(f"{name}:{coef:.10f}" for name, coef in zip(PARAM_NAMES, linear.coef_)),
        "rank | parameter | GP_first_order_sensitivity",
    ]
    for rank, index in enumerate(ranking, start=1):
        lines.append(f"{rank:>4} | {PARAM_NAMES[index]} | {sensitivity[index]:.10f}")
    if not args.skip_baseline_eval:
        lines.append(baseline_eval(args.out_dir))
    else:
        lines.append(
            f"baseline_LF_evaluation=skipped HF_reference_Cl={HF_REFERENCE['Cl']} "
            f"HF_reference_Cd={HF_REFERENCE['Cd']} HF_reference_L_D={HF_REFERENCE['L_D']}"
        )
    return lines


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lines = analyze(args)
    summary = "\n".join(lines[:30])
    (args.out_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
