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
from scipy.optimize import differential_evolution
from scipy.stats import qmc, spearmanr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "modules"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One-seed one-scenario multi-fidelity BO simulation")
    parser.add_argument("--scenario", choices=("easy", "realistic", "adversarial"), required=True)
    parser.add_argument("--method", choices=("cokriging", "cokriging_guarded", "hf_only", "random"), required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--n-init", type=int, default=15)
    parser.add_argument("--n-iter", type=int, default=15)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "dry_run" / "v2")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__" and ("--help" in sys.argv or "-h" in sys.argv):
    parse_args()

from CFD_machine_learning import ACQUISITION_FNS, CoKrigingSurrogate  # noqa: E402
from multi_fidelity_campaign import get_conservative_bounds, is_relaxed_naca9_design  # noqa: E402
from surrogate_guard import HighFidelitySurrogate, select_surrogate  # noqa: E402

logging.getLogger().setLevel(logging.WARNING)
logging.disable(logging.INFO)
warnings.filterwarnings("ignore")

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
INITIAL_XI = 0.1
FINAL_XI = 0.01


def unit_coordinates(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=float) - BOUNDS[:, 0]) / (BOUNDS[:, 1] - BOUNDS[:, 0])


def from_unit(unit_x: np.ndarray) -> np.ndarray:
    return BOUNDS[:, 0] + np.asarray(unit_x, dtype=float) * (BOUNDS[:, 1] - BOUNDS[:, 0])


def lf_value(x: np.ndarray) -> float:
    u = unit_coordinates(x)
    return float(
        22.0 + 5.0 * u[0] + 3.0 * u[1] - 2.0 * u[2] + 2.0 * u[3]
        + 7.0 * u[4] - 3.0 * u[5] + 2.5 * u[6] - 1.5 * u[7]
        + 2.0 * u[8] + 2.0 * np.sin(2.0 * np.pi * u[0] * u[1])
        + np.cos(np.pi * (u[3] + u[6]))
    )


def hf_noise_free(x: np.ndarray, scenario: str) -> float:
    u = unit_coordinates(x)
    low = lf_value(x)
    if scenario == "easy":
        return float(
            0.6 * low + 30.0 * x[4] - 20.0 * x[5]
            + 25.0 * x[7] - 20.0 * x[8] + 15.0 * x[4] * x[8]
        )
    if scenario == "realistic":
        root_thickness = 4.0 * (1.0 - u[4]) - 14.0 * max(0.0, 0.25 - u[4]) ** 2
        tip_thickness = 3.0 * (1.0 - u[7]) - 12.0 * max(0.0, 0.22 - u[7]) ** 2
        camber = -7.0 * (u[5] - 0.38) ** 2 - 5.0 * (u[8] - 0.32) ** 2
        planform = -3.2 * u[1] - 2.4 * u[3] + 1.5 * u[0] - 0.5 * u[2]
        return float(0.2 * low + root_thickness + tip_thickness + camber + planform)
    adversarial = (
        18.0
        + 8.0 * np.sin(2.0 * np.pi * u[0]) * np.sin(2.0 * np.pi * u[1])
        + 7.0 * np.cos(2.0 * np.pi * u[2] * u[7])
        + 6.0 * np.sin(2.0 * np.pi * (u[3] + u[5]))
        + 4.0 * np.cos(2.0 * np.pi * u[6])
    )
    return float(adversarial)


def failure_probability(x: np.ndarray, scenario: str) -> float:
    if scenario == "realistic":
        u = unit_coordinates(x)
        return float(np.clip(0.25 * (1.0 - u[7]) + 0.25 * u[1], 0.0, 0.9))
    return 0.15


def scenario_noise_sigma(scenario: str) -> float:
    unit = qmc.LatinHypercube(d=9, seed=6631).random(4096)
    values = np.asarray([hf_noise_free(x, scenario) for x in from_unit(unit)])
    fraction = 0.02 if scenario == "realistic" else 0.01
    return float(fraction * (np.max(values) - np.min(values)))


def optimum_cache(out_dir: Path, scenario: str) -> Tuple[float, np.ndarray]:
    path = out_dir / f"optimum_{scenario}.json"
    if path.is_file():
        cache = json.loads(path.read_text(encoding="utf-8"))
        return float(cache["value"]), np.asarray(cache["x"], dtype=float)
    result = differential_evolution(
        lambda unit_x: -hf_noise_free(from_unit(unit_x), scenario),
        bounds=[(0.0, 1.0)] * 9,
        seed=8400 + ("easy", "realistic", "adversarial").index(scenario),
        maxiter=80,
        popsize=10,
        tol=1e-7,
        polish=True,
        updating="immediate",
        workers=1,
    )
    best_x = from_unit(result.x)
    best_value = hf_noise_free(best_x, scenario)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps({"value": best_value, "x": best_x.tolist()}), encoding="utf-8")
    temp.replace(path)
    return float(best_value), best_x


def mock_hf(x: np.ndarray, args: argparse.Namespace, budget_index: int, sigma: float) -> Tuple[float, bool]:
    rng = np.random.default_rng(args.seed * 100_003 + budget_index)
    value = hf_noise_free(x, args.scenario) + float(rng.normal(0.0, sigma))
    converged = bool(rng.random() >= failure_probability(x, args.scenario))
    return value, converged


def make_cokriging_model(lf_x: np.ndarray, lf_y: np.ndarray) -> CoKrigingSurrogate:
    CoKrigingSurrogate.RHO_GRID_N = 20
    surrogate = CoKrigingSurrogate("L_D_max")
    surrogate.gp_low.n_restarts_optimizer = 0
    surrogate.add_low_fidelity(lf_x, lf_y)
    return surrogate


def make_hf_model(
    x: np.ndarray,
    y: np.ndarray,
) -> Tuple[StandardScaler, GaussianProcessRegressor, float]:
    scaler = StandardScaler()
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(length_scale=np.ones(9), length_scale_bounds=(0.05, 20.0), nu=2.5)
        + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e-1))
    )
    gp = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=0,
        random_state=0,
    )
    if len(y):
        scaler.fit(x)
        gp.fit(scaler.transform(x), y)
    y_std = float(np.std(y)) if len(y) > 1 else 1.0
    return scaler, gp, y_std


def refresh_model(
    args: argparse.Namespace,
    lf_x: np.ndarray,
    lf_y: np.ndarray,
    hf_x: List[List[float]],
    hf_y: List[float],
):
    x_high = np.asarray(hf_x, dtype=float).reshape(-1, 9)
    y_high = np.asarray(hf_y, dtype=float)
    if args.method in ("cokriging", "cokriging_guarded"):
        surrogate = make_cokriging_model(lf_x, lf_y)
        if len(y_high):
            if len(y_high) >= surrogate.MIN_HF_FOR_COKRIGING:
                surrogate._ensure_gp_delta()
                surrogate.gp_delta.n_restarts_optimizer = 0
            surrogate.add_high_fidelity(x_high, y_high)
        surrogate.fit()
        return surrogate
    if args.method == "hf_only":
        return make_hf_model(x_high, y_high)
    return None


def score_candidates(
    args: argparse.Namespace,
    model,
    candidates: np.ndarray,
    iteration: int,
    best: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    progress = min(
        (args.n_init + iteration - 1) / max(args.n_init + args.n_iter, 1),
        1.0,
    )
    xi = INITIAL_XI * (1.0 - progress) + FINAL_XI * progress
    if isinstance(model, (CoKrigingSurrogate, HighFidelitySurrogate)):
        mean, std = model.predict(candidates, return_std=True)
        reference_std = model.y_std_high
        rho = float(model.rho) if isinstance(model, CoKrigingSurrogate) else 0.0
        active = bool(model.cokriging_active) if isinstance(model, CoKrigingSurrogate) else False
    elif args.method == "hf_only":
        scaler, gp, reference_std = model
        if not hasattr(gp, "X_train_"):
            mean = np.zeros(len(candidates), dtype=float)
            std = np.ones(len(candidates), dtype=float)
        else:
            mean, std = gp.predict(scaler.transform(candidates), return_std=True)
        rho = 1.0
        active = False
    else:
        return np.zeros(len(candidates)), np.zeros(len(candidates), dtype=bool), 0.0
    ei = ACQUISITION_FNS["EI"](
        mean,
        std,
        best if np.isfinite(best) else 0.0,
        xi=xi * max(reference_std, 1e-12),
    )
    return np.asarray(ei), np.full(len(candidates), active, dtype=bool), rho


def choose_candidate(
    args: argparse.Namespace,
    model,
    iteration: int,
    best: float,
) -> Tuple[np.ndarray, float]:
    unit = qmc.LatinHypercube(
        d=9,
        seed=args.seed * 10_007 + ("easy", "realistic", "adversarial").index(args.scenario) * 100 + iteration,
    ).random(2048)
    candidates = from_unit(unit)
    valid = np.asarray([is_relaxed_naca9_design(x, target_area=0.3) for x in candidates])
    candidates = candidates[valid]
    if not len(candidates):
        raise RuntimeError("Candidate pool contains no geometry-valid designs.")
    if args.method == "random":
        rng = np.random.default_rng(args.seed * 100_003 + iteration * 17 + 3)
        index = int(rng.integers(0, len(candidates)))
        return candidates[index], 0.0
    ei, _, _ = score_candidates(args, model, candidates, iteration, best)
    index = int(np.argmax(ei))
    return candidates[index], float(ei[index])


def csv_file(args: argparse.Namespace) -> Path:
    return args.out_dir / args.scenario / args.method / f"seed_{args.seed}.csv"


def checkpoint_file(args: argparse.Namespace) -> Path:
    return args.out_dir / args.scenario / args.method / f"seed_{args.seed}_checkpoint.json"


def summary_file(args: argparse.Namespace) -> Path:
    return args.out_dir / args.scenario / args.method / "summary.txt"


def clear_run_outputs(args: argparse.Namespace) -> None:
    for path in (
        csv_file(args),
        checkpoint_file(args),
        checkpoint_file(args).with_suffix(".tmp"),
        summary_file(args),
    ):
        if path.is_file():
            path.unlink()


CSV_FIELDS = [
    "scenario", "method", "seed", "iteration", "hf_budget_used", "n_HF",
    "n_failed", "rho", "cokriging_active", "EI", "chosen_x",
    "best_HF_so_far", "regret", "converged", "HF_value",
]
GUARD_FIELDS = [
    "n_HF_at_proposal", "loo_rmse_cokriging", "loo_rmse_hf_only",
    "spearman_lf_hf", "surrogate_used", "guard_reason",
]


def append_row(path: Path, row: Dict[str, object]) -> None:
    exists = path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        fields = CSV_FIELDS + GUARD_FIELDS if row["method"] == "cokriging_guarded" else CSV_FIELDS
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def save_state(path: Path, state: Dict[str, object]) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    temp.replace(path)


def load_or_create_state(args: argparse.Namespace, optimum: float) -> Dict[str, object]:
    state_path = checkpoint_file(args)
    if args.resume:
        if not state_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {state_path}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("scenario") != args.scenario or state.get("method") != args.method:
            raise ValueError("Checkpoint scenario/method does not match this run.")
        if state.get("seed") != args.seed or state.get("n_init") != args.n_init:
            raise ValueError("Checkpoint seed/n-init does not match this run.")
        return state
    lf_unit = qmc.LatinHypercube(d=9, seed=args.seed * 101 + 5).random(40)
    lf_x = from_unit(lf_unit)
    lf_y = np.asarray([lf_value(x) for x in lf_x], dtype=float)
    initial_x = from_unit(
        qmc.LatinHypercube(d=9, seed=args.seed * 101 + 29).random(args.n_init)
    )
    initial_lf: List[float] = []
    initial_hf: List[float] = []
    initial_records: List[Dict[str, object]] = []
    initial_noise_sigma = scenario_noise_sigma(args.scenario)
    for index, x in enumerate(initial_x, start=1):
        noisy_value, converged = mock_hf(x, args, index, initial_noise_sigma)
        initial_lf.append(lf_value(x))
        initial_hf.append(noisy_value)
        initial_records.append({
            "x": x.tolist(),
            "y": float(noisy_value),
            "converged": converged,
        })
    correlation = float(spearmanr(initial_lf, initial_hf).statistic)
    state = {
        "scenario": args.scenario,
        "method": args.method,
        "seed": args.seed,
        "n_init": args.n_init,
        "n_iter": args.n_iter,
        "lf_X": lf_x.tolist(),
        "lf_Y": lf_y.tolist(),
        "hf_X": [],
        "hf_Y": [],
        "failed_X": [],
        "initial_noise_sigma": initial_noise_sigma,
        "spearman_initial": correlation,
        "initial_values": initial_records,
        "iteration": 0,
        "hf_budget_used": 0,
        "best_by_budget": {},
        "candidate_by_iteration": {},
        "optimum": optimum,
    }
    save_state(state_path, state)
    return state


def write_initial_rows(args: argparse.Namespace, state: Dict[str, object], optimum: float) -> None:
    path = csv_file(args)
    existing_budgets = set()
    if path.is_file():
        with path.open("r", newline="", encoding="utf-8") as handle:
            existing_budgets = {
                int(row["hf_budget_used"])
                for row in csv.DictReader(handle)
                if row.get("iteration") == "0"
            }
    model = refresh_model(
        args,
        np.asarray(state["lf_X"]),
        np.asarray(state["lf_Y"]),
        state["hf_X"],
        state["hf_Y"],
    )
    for index, record in enumerate(state["initial_values"], start=1):
        if index <= int(state["hf_budget_used"]):
            continue
        if record["converged"]:
            state["hf_X"].append(record["x"])
            state["hf_Y"].append(record["y"])
            model = refresh_model(
                args,
                np.asarray(state["lf_X"]),
                np.asarray(state["lf_Y"]),
                state["hf_X"],
                state["hf_Y"],
            )
        else:
            state["failed_X"].append(record["x"])
        state["hf_budget_used"] = index
        best = max(state["hf_Y"]) if state["hf_Y"] else None
        active = bool(model.cokriging_active) if args.method in ("cokriging", "cokriging_guarded") else False
        rho = float(model.rho) if args.method in ("cokriging", "cokriging_guarded") else 1.0
        row = {
            "scenario": args.scenario,
            "method": args.method,
            "seed": args.seed,
            "iteration": 0,
            "hf_budget_used": index,
            "n_HF": len(state["hf_Y"]),
            "n_failed": len(state["failed_X"]),
            "rho": rho,
            "cokriging_active": active,
            "EI": "",
            "chosen_x": json.dumps(record["x"], separators=(",", ":")),
            "best_HF_so_far": best,
            "regret": "" if best is None else max(0.0, (optimum - best) / max(abs(optimum), 1e-12)),
            "converged": record["converged"],
            "HF_value": record["y"],
        }
        if args.method == "cokriging_guarded":
            row.update(dict.fromkeys(GUARD_FIELDS, ""))
        if index not in existing_budgets:
            append_row(path, row)
            existing_budgets.add(index)
        state["best_by_budget"][str(index)] = best
        save_state(checkpoint_file(args), state)


def run_iterations(args: argparse.Namespace, state: Dict[str, object], optimum: float) -> None:
    path = csv_file(args)
    written_iterations = set()
    if path.is_file():
        with path.open("r", newline="", encoding="utf-8") as handle:
            written_iterations = {
                int(row["iteration"])
                for row in csv.DictReader(handle)
                if int(row["iteration"]) > 0
            }
    for iteration in range(int(state["iteration"]) + 1, args.n_iter + 1):
        model = refresh_model(
            args,
            np.asarray(state["lf_X"]),
            np.asarray(state["lf_Y"]),
            state["hf_X"],
            state["hf_Y"],
        )
        decision = None
        n_hf_at_proposal = len(state["hf_Y"])
        if args.method == "cokriging_guarded":
            lf_at_hf = np.asarray([lf_value(np.asarray(x)) for x in state["hf_X"]])
            model, decision = select_surrogate(model, lf_at_hf=lf_at_hf)
        best_before = max(state["hf_Y"]) if state["hf_Y"] else -np.inf
        x, ei = choose_candidate(args, model, iteration, best_before)
        budget_index = int(state["hf_budget_used"]) + 1
        value, converged = mock_hf(x, args, budget_index, float(state["initial_noise_sigma"]))
        if converged:
            state["hf_X"].append(x.tolist())
            state["hf_Y"].append(float(value))
        else:
            state["failed_X"].append(x.tolist())
        state["hf_budget_used"] = budget_index
        state["iteration"] = iteration
        state["candidate_by_iteration"][str(iteration)] = x.tolist()
        best = max(state["hf_Y"]) if state["hf_Y"] else None
        state["best_by_budget"][str(budget_index)] = best

        model_after = refresh_model(
            args,
            np.asarray(state["lf_X"]),
            np.asarray(state["lf_Y"]),
            state["hf_X"],
            state["hf_Y"],
        )
        if args.method in ("cokriging", "cokriging_guarded"):
            rho = float(model_after.rho)
            active = bool(model_after.cokriging_active)
        else:
            rho = 1.0
            active = False
        regret = "" if best is None else max(0.0, (optimum - best) / max(abs(optimum), 1e-12))
        row = {
            "scenario": args.scenario,
            "method": args.method,
            "seed": args.seed,
            "iteration": iteration,
            "hf_budget_used": budget_index,
            "n_HF": len(state["hf_Y"]),
            "n_failed": len(state["failed_X"]),
            "rho": rho,
            "cokriging_active": active,
            "EI": ei,
            "chosen_x": json.dumps(x.tolist(), separators=(",", ":")),
            "best_HF_so_far": best,
            "regret": regret,
            "converged": converged,
            "HF_value": value,
        }
        if decision is not None:
            row.update({
                "n_HF_at_proposal": n_hf_at_proposal,
                "loo_rmse_cokriging": decision.cokriging_loo_rmse,
                "loo_rmse_hf_only": decision.hf_only_loo_rmse,
                "spearman_lf_hf": decision.spearman_lf_hf,
                "surrogate_used": decision.surrogate_used,
                "guard_reason": decision.reason,
                "rho": decision.rho,
                "cokriging_active": decision.surrogate_used == "cokriging",
            })
        if iteration not in written_iterations:
            append_row(path, row)
            written_iterations.add(iteration)
        save_state(checkpoint_file(args), state)


def summarize(args: argparse.Namespace, state: Dict[str, object], optimum: float) -> List[str]:
    lines = [
        f"scenario={args.scenario} method={args.method} seed={args.seed}",
        f"HF_LF_spearman_initial_15={float(state['spearman_initial']):.10f}",
        f"noise_sigma={float(state['initial_noise_sigma']):.10f} true_noise_free_optimum={optimum:.10f}",
        f"hf_budget_used={state['hf_budget_used']} n_HF={len(state['hf_Y'])} n_failed={len(state['failed_X'])}",
        f"best_HF_so_far={max(state['hf_Y']) if state['hf_Y'] else 'none'}",
        f"csv={csv_file(args)}",
        f"checkpoint={checkpoint_file(args)}",
    ]
    return lines


def main() -> int:
    args = parse_args()
    if args.seed < 0 or args.n_init < 1 or args.n_iter < 0:
        raise ValueError("--seed and --n-iter must be non-negative; --n-init must be positive.")
    if args.resume and not checkpoint_file(args).is_file():
        print(f"Resume failed: checkpoint not found: {checkpoint_file(args)}", file=sys.stderr)
        return 3
    run_dir = args.out_dir / args.scenario / args.method
    run_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        clear_run_outputs(args)
    optimum, _ = optimum_cache(args.out_dir, args.scenario)
    state = load_or_create_state(args, optimum)
    if int(state["hf_budget_used"]) < args.n_init:
        write_initial_rows(args, state, optimum)
        state = json.loads(checkpoint_file(args).read_text(encoding="utf-8"))
    run_iterations(args, state, optimum)
    state = json.loads(checkpoint_file(args).read_text(encoding="utf-8"))
    lines = summarize(args, state, optimum)
    summary = "\n".join(lines[:30])
    (run_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
