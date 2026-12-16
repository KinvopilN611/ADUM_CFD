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
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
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
    is_relaxed_naca9_design,
)
from binary_paths import BinaryResolutionError, resolve_avl_path, resolve_xfoil_path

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
N_POINTS = 60
BATCH_SIZE = 10
AOA_DEG = 4.0
VELOCITY = 20.0
BOUNDS = np.asarray(get_conservative_bounds(n_params=9), dtype=float)
AVL_PATH = Path(CAMPAIGN_AVL_PATH)
XFOIL_PATH = Path(XFOIL_CONFIG["binary_path"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate/analyze 60 local LF LHS designs")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "dry_run")
    parser.add_argument("--n-iter", type=int, default=15)
    parser.add_argument("--analyze", action="store_true")
    return parser.parse_args()


def make_evaluator(out_dir: Path) -> LowFidelityEvaluator:
    try:
        avl_path = resolve_avl_path(str(AVL_PATH))
    except BinaryResolutionError as exc:
        raise RuntimeError(f"Real LF cannot run locally: {exc}") from exc
    try:
        xfoil_path = resolve_xfoil_path(str(XFOIL_PATH))
    except BinaryResolutionError as exc:
        raise RuntimeError(f"Real LF cannot run locally: {exc}") from exc
    runner = AVLRunner(
        avl_path=avl_path,
        work_dir=str(out_dir / "avl_temp"),
        keep_files=False,
    )
    config = XFoilConfig(
        binary_path=xfoil_path,
        reynolds=500_000.0,
        aoa_start=-2.0,
        aoa_stop=20.0,
        aoa_step=0.5,
        timeout_sec=30,
        objective_aoa_deg=AOA_DEG,
    )
    return LowFidelityEvaluator(runner, config)


def csv_path(out_dir: Path) -> Path:
    return out_dir / "lf_4deg.csv"


def read_existing(path: Path, seed: int) -> set[str]:
    if not path.is_file():
        return set()
    with path.open("r", newline="", encoding="utf-8") as handle:
        return {
            row["sample_id"]
            for row in csv.DictReader(handle)
            if row.get("seed") == str(seed)
        }


def evaluate_batch(seed: int, out_dir: Path) -> None:
    path = csv_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    evaluator = make_evaluator(out_dir)
    unit = qmc.LatinHypercube(d=9, seed=seed).random(N_POINTS)
    points = BOUNDS[:, 0] + unit * (BOUNDS[:, 1] - BOUNDS[:, 0])
    existing_ids = read_existing(path, seed)
    fields = [
        "seed", "sample_id", *PARAM_NAMES, "AoA_deg", "velocity_m_s",
        "L_D", "CL", "CD", "converged", "geometry_rejected", "failure_reason",
    ]
    file_exists = path.is_file()
    pending = [
        (index, point)
        for index, point in enumerate(points)
        if f"{seed}:{index}" not in existing_ids
    ]
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not file_exists:
            writer.writeheader()
            handle.flush()
        for batch_start in range(0, len(pending), BATCH_SIZE):
            batch = pending[batch_start:batch_start + BATCH_SIZE]
            for index, point in batch:
                rejected = not is_relaxed_naca9_design(point, target_area=0.3)
                cl = cd = ld = ""
                converged = False
                reason = ""
                if rejected:
                    reason = "geometry_gate_rejected"
                else:
                    wing = build_wing_from_vector(point, target_area=0.3)
                    result = evaluator.evaluate(wing, v_inf=VELOCITY)
                    if result is None:
                        reason = "lf_evaluator_returned_none"
                    else:
                        cl = "" if result.CL is None else float(result.CL)
                        cd = "" if result.CD is None else float(result.CD)
                        ld = "" if result.CL_CD is None else float(result.CL_CD)
                        converged = bool(
                            not result.unconverged
                            and result.CL_CD is not None
                            and np.isfinite(result.CL_CD)
                            and result.CL_CD > 0
                        )
                        if not converged:
                            reason = "lf_objective_invalid_or_unconverged"
                row = {
                    "seed": seed,
                    "sample_id": f"{seed}:{index}",
                    **{name: float(value) for name, value in zip(PARAM_NAMES, point)},
                    "AoA_deg": AOA_DEG,
                    "velocity_m_s": VELOCITY,
                    "L_D": ld,
                    "CL": cl,
                    "CD": cd,
                    "converged": converged,
                    "geometry_rejected": rejected,
                    "failure_reason": reason,
                }
                writer.writerow(row)
            handle.flush()
            os.fsync(handle.fileno())


def load_seed_rows(path: Path, seed: int) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"LF data CSV not found: {path}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row.get("seed") == str(seed)]


def analyze(seed: int, out_dir: Path) -> List[str]:
    path = csv_path(out_dir)
    rows = load_seed_rows(path, seed)
    if len(rows) < N_POINTS:
        raise RuntimeError(f"Expected 60 rows for seed {seed}, found {len(rows)}.")
    valid = [
        row for row in rows
        if row["converged"].lower() == "true"
        and row["L_D"] not in ("", "nan", "None")
        and np.isfinite(float(row["L_D"]))
    ]
    failed = [row for row in rows if row not in valid]
    reasons: Dict[str, int] = {}
    for row in failed:
        reason = row.get("failure_reason") or "unspecified"
        reasons[reason] = reasons.get(reason, 0) + 1
    rejected = sum(row["geometry_rejected"].lower() == "true" for row in rows)
    values = np.asarray([float(row["L_D"]) for row in valid], dtype=float)
    if len(values) < 5:
        raise RuntimeError(f"Need at least five valid LF results for 5-fold CV; found {len(values)}.")

    x = np.asarray([[float(row[name]) for name in PARAM_NAMES] for row in valid], dtype=float)
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(length_scale=np.ones(9), length_scale_bounds=(0.05, 20.0), nu=2.5)
        + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e-1))
    )
    model = make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=1,
            random_state=seed,
        ),
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    predictions = cross_val_predict(model, x, values, cv=cv)
    rmse = float(np.sqrt(mean_squared_error(values, predictions)))
    r2 = float(r2_score(values, predictions))
    model.fit(x, values)
    gp = model.named_steps["gaussianprocessregressor"]
    scales = np.asarray(gp.kernel_.k1.k2.length_scale, dtype=float)
    irrelevant = [name for name, value in zip(PARAM_NAMES, scales) if value >= 10.0]
    lines = [
        f"seed={seed} rows={len(rows)} valid={len(valid)}",
        f"L_D_min={float(np.min(values)):.10f} median={float(np.median(values)):.10f} max={float(np.max(values)):.10f}",
        f"failure_count={len(failed)} failure_reasons={json.dumps(reasons, sort_keys=True)}",
        f"geometry_gate_rejected={rejected} fraction={rejected / N_POINTS:.10f}",
        f"cv_5fold_rmse={rmse:.10f} cv_5fold_r2={r2:.10f}",
        "lengthscales=" + ",".join(f"{name}:{value:.10f}" for name, value in zip(PARAM_NAMES, scales)),
        f"irrelevant_dimensions={','.join(irrelevant) if irrelevant else 'none'} (threshold lengthscale>=10)",
        f"csv={path}",
    ]
    return lines


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.analyze:
        evaluate_batch(args.seed, args.out_dir)
    lines = analyze(args.seed, args.out_dir) if args.analyze else [
        f"seed={args.seed} evaluated_or_resumed=60",
        f"csv={csv_path(args.out_dir)}",
    ]
    summary = "\n".join(lines[:30])
    (args.out_dir / "summary.txt").write_text(
        summary + "\n", encoding="utf-8"
    )
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
