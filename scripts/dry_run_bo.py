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
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)
logging.disable(logging.INFO)

import numpy as np
from scipy.stats import qmc

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "modules"))

from CFD_machine_learning import (  # noqa: E402
    ACQUISITION_FNS,
    CoKrigingSurrogate,
    FIDELITY_HIGH,
    FIDELITY_LOW,
    WingOptimizer,
)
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
INITIAL_HF = 15
OBJECTIVE_AOA_DEG = 4.0
MIN_RADIUS = 0.005
MAX_RADIUS = 0.05
RADIUS_FACTOR = 0.25
BOUNDS = np.asarray(get_conservative_bounds(n_params=9), dtype=float)
AVL_PATH = Path(CAMPAIGN_AVL_PATH)
XFOIL_PATH = Path(XFOIL_CONFIG["binary_path"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One-seed mock/real-LF BO dry run")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "dry_run")
    parser.add_argument("--n-iter", type=int, default=15)
    parser.add_argument("--method", choices=("bo", "random"), default="bo")
    parser.add_argument("--stop-after", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def scale_unit(unit_points: np.ndarray) -> np.ndarray:
    return BOUNDS[:, 0] + unit_points * (BOUNDS[:, 1] - BOUNDS[:, 0])


def smooth_lf(x: np.ndarray) -> float:
    u = (np.asarray(x, dtype=float) - BOUNDS[:, 0]) / (BOUNDS[:, 1] - BOUNDS[:, 0])
    return float(
        22.0 + 5.0 * u[0] + 3.0 * u[1] - 2.0 * u[2] + 2.0 * u[3]
        + 7.0 * u[4] - 3.0 * u[5] + 2.5 * u[6] - 1.5 * u[7]
        + 2.0 * u[8] + 2.0 * np.sin(2.0 * np.pi * u[0] * u[1])
        + np.cos(np.pi * (u[3] + u[6]))
    )


def hf_without_noise(x: np.ndarray, lf_value: float) -> float:
    return float(
        0.6 * lf_value + 30.0 * x[4] - 20.0 * x[5]
        + 25.0 * x[7] - 20.0 * x[8] + 15.0 * x[4] * x[8]
    )


def mock_hf(x: np.ndarray, lf_value: float, seed: int, index: int, sigma: float) -> Tuple[float, bool]:
    rng = np.random.default_rng(seed * 100_003 + index)
    value = hf_without_noise(x, lf_value) + float(rng.normal(0.0, sigma))
    converged = bool(rng.random() >= 0.15)
    return value, converged


def make_lf_evaluator(out_dir: Path) -> LowFidelityEvaluator | None:
    try:
        avl_path = resolve_avl_path(str(AVL_PATH))
        xfoil_path = resolve_xfoil_path(str(XFOIL_PATH))
    except BinaryResolutionError:
        return None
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
        objective_aoa_deg=OBJECTIVE_AOA_DEG,
    )
    return LowFidelityEvaluator(runner, config)


def evaluate_lf_value(x: np.ndarray, evaluator: LowFidelityEvaluator | None) -> float | None:
    if evaluator is None:
        return smooth_lf(x)
    wing = build_wing_from_vector(x, target_area=0.3)
    result = evaluator.evaluate(wing, v_inf=20.0)
    if (
        result is None
        or result.unconverged
        or result.CL_CD is None
        or not np.isfinite(result.CL_CD)
    ):
        return None
    return float(result.CL_CD)


def get_lf_training_data(
    seed: int,
    out_dir: Path,
    evaluator: LowFidelityEvaluator | None,
) -> Tuple[np.ndarray, np.ndarray, str]:
    lf_x = scale_unit(qmc.LatinHypercube(d=9, seed=seed * 101 + 5).random(30))
    lf_values: List[float] = []
    accepted_x: List[np.ndarray] = []
    if evaluator is None:
        for x in lf_x:
            accepted_x.append(x)
            lf_values.append(smooth_lf(x))
        return np.asarray(accepted_x), np.asarray(lf_values), "smooth_mock"
    for x in lf_x:
        value = evaluate_lf_value(x, evaluator)
        if value is not None:
            accepted_x.append(x)
            lf_values.append(value)
    if len(accepted_x) < 2:
        raise RuntimeError(
            f"Real local LF produced only {len(accepted_x)} valid results out of 30; "
            "cannot fit the low-fidelity GP."
        )
    return np.asarray(accepted_x), np.asarray(lf_values), "real_local_lf"


def make_optimizer(lf_x: np.ndarray, lf_y: np.ndarray) -> WingOptimizer:
    CoKrigingSurrogate.RHO_GRID_N = 20
    optimizer = WingOptimizer(
        [tuple(row) for row in BOUNDS],
        PARAM_NAMES,
        metrics=["L_D_max"],
    )
    surrogate = optimizer.surrogates["L_D_max"]
    surrogate.gp_low.n_restarts_optimizer = 1
    surrogate.gp_delta.n_restarts_optimizer = 1
    optimizer.add_observations(lf_x, {"L_D_max": lf_y}, fidelity=FIDELITY_LOW)
    return optimizer


def add_hf_observations(optimizer: WingOptimizer, x: np.ndarray, y: np.ndarray) -> None:
    surrogate = optimizer.surrogates["L_D_max"]
    if surrogate.n_high + len(y) >= surrogate.MIN_HF_FOR_COKRIGING:
        surrogate._ensure_gp_delta()
        surrogate.gp_delta.n_restarts_optimizer = 0
    optimizer.add_observations(
        x,
        {"L_D_max": y},
        fidelity=FIDELITY_HIGH,
    )


def failed_radius(surrogate) -> float:
    scales = surrogate.get_ard_lengthscales().get("gp_low")
    if scales is None:
        return 0.02
    normalized_scales = np.asarray(scales) * surrogate.x_scaler.scale_ / (BOUNDS[:, 1] - BOUNDS[:, 0])
    normalized_scales = normalized_scales[np.isfinite(normalized_scales) & (normalized_scales > 0)]
    if not len(normalized_scales):
        return 0.02
    return float(np.clip(np.median(normalized_scales) * RADIUS_FACTOR, MIN_RADIUS, MAX_RADIUS))


def inside_failed_radius(x: np.ndarray, failed_x: List[List[float]], radius: float) -> bool:
    if not failed_x:
        return False
    widths = BOUNDS[:, 1] - BOUNDS[:, 0]
    candidate = (np.asarray(x) - BOUNDS[:, 0]) / widths
    for failed in failed_x:
        normalized_failed = (np.asarray(failed) - BOUNDS[:, 0]) / widths
        if float(np.linalg.norm(candidate - normalized_failed)) <= radius:
            return True
    return False


def propose(
    optimizer: WingOptimizer,
    failed_x: List[List[float]],
    seed: int,
    iteration: int,
    n_iter: int,
    method: str,
) -> Tuple[np.ndarray, float, bool]:
    candidate_rng = np.random.default_rng(seed * 100_003 + iteration * 17 + 3)
    unit = qmc.LatinHypercube(d=9, seed=seed * 10_007 + iteration).random(2048)
    candidates = scale_unit(unit)
    geometry_ok = np.asarray([is_relaxed_naca9_design(x, target_area=0.3) for x in candidates])
    radius = failed_radius(optimizer.surrogates["L_D_max"])
    not_failed = np.asarray([not inside_failed_radius(x, failed_x, radius) for x in candidates])
    valid = geometry_ok & not_failed
    if not np.any(valid):
        candidates = candidate_rng.uniform(BOUNDS[:, 0], BOUNDS[:, 1], size=(20_000, 9))
        geometry_ok = np.asarray([is_relaxed_naca9_design(x, target_area=0.3) for x in candidates])
        not_failed = np.asarray([not inside_failed_radius(x, failed_x, radius) for x in candidates])
        valid = geometry_ok & not_failed
    if not np.any(valid):
        raise RuntimeError("No geometry-valid candidate outside failed_X exclusion radii.")
    candidates = candidates[valid]
    surrogate = optimizer.surrogates["L_D_max"]
    mu, sigma = surrogate.predict(candidates, return_std=True)
    progress = min(iteration / max(n_iter, 1), 1.0)
    xi = 0.1 * (1.0 - progress) + 0.01 * progress
    xi_scaled = xi * surrogate.y_std_high
    ei = ACQUISITION_FNS["EI"](mu, sigma, surrogate.best_high_fi, xi=xi_scaled)
    if method == "random":
        chosen = int(candidate_rng.integers(0, len(candidates)))
    else:
        chosen = int(np.argmax(ei))
    return candidates[chosen], float(ei[chosen]), inside_failed_radius(candidates[chosen], failed_x, radius)


def csv_path_for(args: argparse.Namespace) -> Path:
    return args.out_dir / f"{args.method}_seed_{args.seed}.csv"


def checkpoint_path_for(args: argparse.Namespace) -> Path:
    return args.out_dir / f"{args.method}_seed_{args.seed}_checkpoint.json"


def write_checkpoint(path: Path, state: Dict[str, object]) -> None:
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    temp_path.replace(path)


def load_state(
    args: argparse.Namespace,
    csv_path: Path,
) -> Dict[str, object]:
    checkpoint = checkpoint_path_for(args)
    if args.resume:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint}")
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state.get("data_version") != "ld-at-4deg-v1":
            raise ValueError(
                f"Refusing checkpoint with data_version={state.get('data_version')!r}; "
                "current objective data_version is 'ld-at-4deg-v1'."
            )
        return state

    lf_evaluator = make_lf_evaluator(args.out_dir)
    lf_x, lf_y, lf_source = get_lf_training_data(args.seed, args.out_dir, lf_evaluator)
    optimizer = make_optimizer(lf_x, lf_y)
    initial_x = scale_unit(qmc.LatinHypercube(d=9, seed=args.seed * 101 + 29).random(INITIAL_HF))
    hf_x: List[List[float]] = []
    hf_y: List[float] = []
    failed_x: List[List[float]] = []
    hf_range = np.ptp([
        hf_without_noise(x, float(lf_value))
        for x, lf_value in zip(lf_x, lf_y)
    ])
    noise_sigma = 0.01 * float(hf_range)
    for index, x in enumerate(initial_x):
        lf_value = evaluate_lf_value(x, lf_evaluator)
        if lf_value is None:
            raise RuntimeError(f"Real LF evaluation failed for initial HF design {index + 1}/15.")
        value, converged = mock_hf(x, lf_value, args.seed, index, noise_sigma)
        if converged:
            hf_x.append(x.tolist())
            hf_y.append(float(value))
        else:
            failed_x.append(x.tolist())
    if hf_x:
        add_hf_observations(optimizer, np.asarray(hf_x), np.asarray(hf_y))
    state = {
        "data_version": "ld-at-4deg-v1",
        "seed": args.seed,
        "method": args.method,
        "lf_source": lf_source,
        "lf_X": lf_x.tolist(),
        "lf_Y": lf_y.tolist(),
        "hf_X": hf_x,
        "hf_Y": hf_y,
        "failed_X": failed_x,
        "noise_sigma": noise_sigma,
        "iteration": 0,
        "best_by_iteration": {"0": max(hf_y) if hf_y else None},
        "candidate_by_iteration": {},
        "n_iter": args.n_iter,
    }
    write_checkpoint(checkpoint_path_for(args), state)
    return state


def append_csv(path: Path, row: Dict[str, object]) -> None:
    fields = [
        "iteration", "n_HF", "n_failed_X", "rho", "GP_lengthscales", "EI_value",
        "chosen_x", "cokriging_active", "best_HF_LD_so_far",
        "proposal_inside_failed_radius", "mock_HF_LD", "best_HF_LD_before", "converged",
        "geometry_rejected",
    ]
    exists = path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def restore_optimizer(state: Dict[str, object]) -> WingOptimizer:
    optimizer = make_optimizer(
        np.asarray(state["lf_X"], dtype=float),
        np.asarray(state["lf_Y"], dtype=float),
    )
    if state["hf_X"]:
        add_hf_observations(
            optimizer,
            np.asarray(state["hf_X"], dtype=float),
            np.asarray(state["hf_Y"], dtype=float),
        )
    return optimizer


def summary_lines(state: Dict[str, object], count_inside: int, decreased: bool, csv_path: Path) -> List[str]:
    history = state["best_by_iteration"]
    entries = [f"seed={state['seed']} method={state['method']} lf={state['lf_source']}"]
    entries.append(f"best_HF_LD_by_iteration={json.dumps(history, sort_keys=True)}")
    entries.append(f"proposal_inside_failed_radius_count={count_inside}")
    entries.append(f"best_so_far_ever_decreased={decreased}")
    entries.append(f"n_HF_observations={len(state['hf_Y'])} n_failed_X={len(state['failed_X'])}")
    entries.append(f"csv={csv_path}")
    return entries


def main() -> int:
    args = parse_args()
    if args.seed < 0 or args.n_iter < 0:
        raise ValueError("--seed and --n-iter must be non-negative.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output_csv = csv_path_for(args)
    state = load_state(args, output_csv)
    optimizer = restore_optimizer(state)
    lf_evaluator = (
        make_lf_evaluator(args.out_dir)
        if state["lf_source"] == "real_local_lf"
        else None
    )

    start = int(state["iteration"]) + 1
    end = args.n_iter
    if args.stop_after is not None:
        end = min(end, args.stop_after)
    if start <= end:
        csv_iterations = set()
        if output_csv.is_file():
            with output_csv.open("r", newline="", encoding="utf-8") as handle:
                csv_iterations = {int(row["iteration"]) for row in csv.DictReader(handle)}
        for iteration in range(start, end + 1):
            x, ei, inside = propose(
                optimizer,
                state["failed_X"],
                args.seed,
                iteration,
                args.n_iter,
                args.method,
            )
            lf_value = evaluate_lf_value(x, lf_evaluator)
            if lf_value is None:
                raise RuntimeError(f"Real LF evaluation failed for BO proposal at iteration {iteration}.")
            value, converged = mock_hf(
                x,
                lf_value,
                args.seed,
                INITIAL_HF + iteration,
                float(state["noise_sigma"]),
            )
            best_before = max(state["hf_Y"]) if state["hf_Y"] else None
            if converged:
                state["hf_X"].append(x.tolist())
                state["hf_Y"].append(float(value))
                add_hf_observations(
                    optimizer,
                    x.reshape(1, -1),
                    np.asarray([value]),
                )
            else:
                state["failed_X"].append(x.tolist())
            best = max(state["hf_Y"]) if state["hf_Y"] else None
            surrogate = optimizer.surrogates["L_D_max"]
            scales = surrogate.get_ard_lengthscales()
            low_scales = scales.get("gp_low")
            delta_scales = scales.get("gp_delta")
            row = {
                "iteration": iteration,
                "n_HF": len(state["hf_Y"]),
                "n_failed_X": len(state["failed_X"]),
                "rho": surrogate.rho,
                "GP_lengthscales": json.dumps({
                    "low": None if low_scales is None else np.asarray(low_scales).tolist(),
                    "delta": None if delta_scales is None else np.asarray(delta_scales).tolist(),
                }, separators=(",", ":")),
                "EI_value": ei,
                "chosen_x": json.dumps(x.tolist(), separators=(",", ":")),
                "cokriging_active": surrogate.cokriging_active,
                "best_HF_LD_so_far": best,
                "proposal_inside_failed_radius": inside,
                "mock_HF_LD": value,
                "best_HF_LD_before": best_before,
                "converged": converged,
                "geometry_rejected": not is_relaxed_naca9_design(x, target_area=0.3),
            }
            if iteration not in csv_iterations:
                append_csv(output_csv, row)
                csv_iterations.add(iteration)
            state["iteration"] = iteration
            state["best_by_iteration"][str(iteration)] = best
            state["candidate_by_iteration"][str(iteration)] = x.tolist()
            write_checkpoint(checkpoint_path_for(args), state)

    decreasing = False
    observed_bests = [v for v in state["best_by_iteration"].values() if v is not None]
    decreasing = any(b < a for a, b in zip(observed_bests, observed_bests[1:]))
    inside_count = 0
    if output_csv.is_file():
        with output_csv.open("r", newline="", encoding="utf-8") as handle:
            inside_count = sum(
                row["proposal_inside_failed_radius"].lower() == "true"
                for row in csv.DictReader(handle)
            )
    lines = summary_lines(state, inside_count, decreasing, output_csv)
    text = "\n".join(lines[:30])
    (args.out_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
