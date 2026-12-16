"""
multi_fidelity_campaign.py
==========================
Unified multi-fidelity Bayesian Optimization campaign.
Fuses XFLR5 (low-fi) and OpenFOAM (high-fi) via Co-Kriging.
"""

from __future__ import annotations

import os
import sys
import time
import shutil
import logging
import copy
from datetime import datetime
from pathlib import Path

# Add project root and modules to sys.path FIRST (before all project imports)
root_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(root_dir)
sys.path.append(os.path.join(root_dir, 'modules'))

# ===========================================================================
# Logging Bootstrap — MUST be before any project module imports so that
# every sub-module's getLogger(__name__) inherits these handlers automatically.
# ===========================================================================
_log_dir = Path(root_dir) / "results" / "logs"
_log_dir.mkdir(parents=True, exist_ok=True)
_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
_log_file = _log_dir / f"campaign_master_{_timestamp}.log"

# Wipe any handlers that stdlib may have pre-installed
for _h in logging.root.handlers[:]:
    logging.root.removeHandler(_h)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[
        logging.FileHandler(_log_file, mode='a', encoding='utf-8'),
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger(__name__)
logger.info("=" * 70)
logger.info(f"Campaign started.  Full log saved -> {_log_file}")
logger.info("[BOOTSTRAP-CHECK] SUCCESS: Running the LATEST version with plot fixes.")
logger.info("=" * 70)

# ===========================================================================
# Now safe to import project modules — they will inherit the root handlers.
# ===========================================================================
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
import json
from datetime import datetime
from scipy.stats import qmc

# Project module imports
from CFD_machine_learning import WingOptimizer, FIDELITY_LOW, FIDELITY_HIGH
from xflr5_integration.parametric_wing import ParametricWing, CSTAirfoil, NACA4Airfoil
from avl_integration.avl_runner import AVLRunner
from lf_evaluator import (
    LF_DATA_VERSION,
    LowFidelityEvaluator,
    XFoilConfig,
    ld_from_forces,
)
from binary_paths import (
    AVL_DEFAULT_PATH,
    XFOIL_DEFAULT_PATH,
)
from modules.openfoam_runner.case_generator import MeshConfig, MeshCapError
from parametric_CAD.geometry_validation import GeometryValidator
import stall_detector
from dataclasses import dataclass, asdict
from modules.openfoam_runner.compute_profiles import (
    CLUSTER_PROFILE,
    get_compute_profile,
    validate_compute_profile,
)

# Import baseline loader (moved to modules/ to avoid circular imports with app package)
from baseline_loader import BaselineConfig, load_baseline_config, create_default_baseline_config

# ===========================================================================
# Checkpoint & Persistence
# ===========================================================================

@dataclass
class CampaignCheckpoint:
    """
    Full serialisable state of a campaign at any point in time.
    Loading this restores the GP posterior exactly as it was.
    """
    campaign_id: str
    created_at: str
    last_updated: str

    # Training data
    lf_X: list           # LF design vectors, list of lists
    lf_Y_clmax: list     # LF CLmax values
    lf_Y_ld: list        # LF L/D values
    hf_X: list           # HF design vectors
    hf_Y_clmax: list     # HF CLmax values
    hf_Y_ld: list        # HF L/D values

    # GP hyperparameters — serialised as dicts
    gp_params: dict

    # Campaign state
    n_lf_completed: int
    n_hf_completed: int
    best_hf_clmax: float
    best_hf_design_vector: list
    best_hf_iter_label: str
    xi_current: float

    # Full iteration history for dashboard
    iteration_log: list  # list of dicts, one per evaluation
    best_hf_ld: float = -1e9

    # Metadata & Versioning
    pipeline_version: str = "v2-ld-at-4deg"
    data_version: str = "ld-at-4deg-v1"
    profile: str = "cluster"
    mean_chord: float | None = None
    reynolds: float | None = None
    objective_aoa_deg: float = 4.0
    failed_X: list = None
    lf_metric_values: dict = None
    hf_metric_values: dict = None
    cokriging_guarded: bool = False
    lf_data_version: str = LF_DATA_VERSION
    failed_reasons: list = None
    n_hf_init: int = 8
    hf_init_seed: int = 2024

# ===========================================================================
# Configuration & Constants
# ===========================================================================
BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__))) / "results" / "campaign_results"
TARGET_WING_AREA = 0.3 # m^2
MAX_SWEEP_TIGHT = 5.0
BO_STEP_FRACTION = 0.12  # max per-dimension move as fraction of bound width
BO_BLEND_ALPHA = 0.30    # move 30% toward acquisition candidate
FAILED_X_RADIUS_FALLBACK_NORMALIZED = 0.02
FAILED_X_RADIUS_MIN_NORMALIZED = 0.005
FAILED_X_RADIUS_MAX_NORMALIZED = 0.05
FAILED_X_LENGTH_SCALE_FACTOR = 0.25
BISECTION_TOLERANCE_DEG = 0.5   # stop bisecting when bracket < this
BISECTION_MAX_AOA       = 22.0  # hard upper limit for OpenFOAM AoA
BISECTION_EXTENSION_STEP = 2.0  # degrees to extend bracket if stall not found
BISECTION_MAX_EXTENSIONS = 3    # max times to extend before giving up

BASE_DIR.mkdir(parents=True, exist_ok=True)

# BO Acquisition & Budget Config
DEFAULT_N_HF_TOTAL = 50
DEFAULT_XI_START   = 0.1
DEFAULT_XI_END     = 0.01
DEFAULT_N_HF_INIT = 8
DEFAULT_HF_INIT_SEED = 2024
OBJECTIVE_AOA_DEG = 4.0
DATA_VERSION = "ld-at-4deg-v1"

# AVL Config
AVL_PATH = AVL_DEFAULT_PATH
AVL_WORK_DIR = BASE_DIR / "avl_temp"

# OpenFOAM Config
OF_RUNS_DIR = Path(r"home/adum/openfoam_test/of_runs")  # Used for both local WSL and cluster modes; cluster config will override if in cluster mode
OF_CORES = 4
XFOIL_CONFIG = {
    "binary_path": XFOIL_DEFAULT_PATH,
    "reynolds": 500000,
    "aoa_start": -2.0,
    "aoa_stop": 20.0,
    "aoa_step": 0.5,
    "margin_deg": 1.0,
    "timeout_sec": 30,
    "objective_aoa_deg": OBJECTIVE_AOA_DEG,
}


def validate_evaluation_version(
    record: Dict[str, Any],
    expected_data_version: str = DATA_VERSION,
    expected_aoa_deg: float = OBJECTIVE_AOA_DEG,
    expected_profile: str | None = None,
) -> None:
    """Reject evaluations produced for an older objective or AoA."""
    data_version = record.get("data_version")
    if data_version != expected_data_version:
        raise ValueError(
            f"Refusing evaluation with data_version={data_version!r}; "
            f"current data_version is {expected_data_version!r}"
        )
    if expected_profile is not None:
        record_profile = record.get("profile")
        if record_profile is not None and record_profile != expected_profile:
            raise ValueError(
                f"Refusing evaluation with profile={record_profile!r}; "
                f"current profile is {expected_profile!r}"
            )
    if record.get("debug") is True or record.get("profile") == "local_debug":
        raise ValueError("Refusing debug-profile HF evaluation for thesis data")
    aoa = record.get("objective_aoa_deg")
    if aoa is None or not np.isclose(float(aoa), float(expected_aoa_deg)):
        raise ValueError(
            f"Refusing evaluation at AoA={aoa!r}; "
            f"current objective AoA is {float(expected_aoa_deg):.1f} deg"
        )

# HPC Cluster Config (used when execution_mode="cluster")
DEFAULT_CLUSTER_CONFIG = {
    "hostname": "hpc-core.um.si",
    "username": "adum",
    "remote_base_dir": "/home/adum/openfoam_test",
    "ssh_key_path": "",
    "container_path": "/home/adum/containers/ofv11s.sif",  # OpenFOAM v11 container
    "of_source_cmd": "source /opt/openfoam11/etc/bashrc",
    "solver_cmd": "foamRun",  # foamRun for OpenFOAM v11
    "n_cores": 16,
    "mem_per_cpu": "5G",
    "max_wall_time_solve": "6-00:00:00",
    "node_list": "hpc-core-15",  # Single node — SLURM queues here until free. Change to 16 or 17 if 15 is busy.
    "modules": ["gnu9/9.4.0", "openmpi4/4.1.1", "singularity/3.7.1"],
    "poll_interval_seconds": 30,
}


def make_hf_initial_design(
    param_bounds: List[Tuple[float, float]],
    n_points: int,
    seed: int,
) -> np.ndarray:
    """Generate a space-filling initial HF design with fixed dimensions held constant."""
    bounds = np.asarray(param_bounds, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError("param_bounds must be a list of (low, high) pairs")
    if bounds.shape[0] == 0:
        raise ValueError("param_bounds must contain at least one dimension")
    if not np.all(np.isfinite(bounds)):
        raise ValueError("param_bounds must contain only finite values")
    if np.any(bounds[:, 0] > bounds[:, 1]):
        raise ValueError("param_bounds contains low > high")
    if not isinstance(n_points, int) or isinstance(n_points, bool) or n_points < 0:
        raise ValueError("n_points must be an integer >= 0")

    lows = bounds[:, 0]
    highs = bounds[:, 1]
    free_indices = np.flatnonzero(lows < highs)
    design = np.repeat(lows.reshape(1, -1), n_points, axis=0)

    if n_points == 0 or free_indices.size == 0:
        return design

    sobol_m = max(1, int(np.ceil(np.log2(n_points))))
    sampler = qmc.Sobol(d=int(free_indices.size), scramble=True, seed=seed)
    unit_samples = sampler.random_base2(m=sobol_m)[:n_points]
    free_lows = lows[free_indices]
    free_widths = highs[free_indices] - free_lows
    design[:, free_indices] = free_lows + unit_samples * free_widths
    return design


def run_hf_initial_phase(
    campaign: "MultiFidelityCampaign",
    param_bounds: List[Tuple[float, float]],
    n_hf_init: int = DEFAULT_N_HF_INIT,
    hf_init_seed: int = DEFAULT_HF_INIT_SEED,
    target_area: float = 0.3,
    campaign_rows: Optional[List[Dict[str, Any]]] = None,
    log_fn=None,
) -> bool:
    """Run the shared Sobol HF initial phase and stop before BO if it is incomplete."""
    if not isinstance(n_hf_init, int) or isinstance(n_hf_init, bool) or n_hf_init < 1:
        raise ValueError("n_hf_init must be an integer >= 1")
    if not isinstance(hf_init_seed, int) or isinstance(hf_init_seed, bool):
        raise ValueError("hf_init_seed must be an integer")

    optimizer = campaign.optimizer
    evaluator = campaign.evaluator
    max_draws = 2 * n_hf_init

    logger.info(
        "HF initial design: n=%d, seed=%d, source=sobol",
        n_hf_init,
        hf_init_seed,
    )
    if log_fn is not None:
        log_fn(f"HF initial design: n={n_hf_init}, seed={hf_init_seed}, source=sobol")

    initial_design = make_hf_initial_design(
        param_bounds,
        n_points=max_draws,
        seed=hf_init_seed,
    )
    existing_hf_obs = [
        obs for obs in optimizer._observations
        if obs.fidelity == FIDELITY_HIGH
    ]
    campaign.n_hf_completed = len(existing_hf_obs)

    success_origins: set[tuple] = set()
    success_evaluated: set[tuple] = set()
    failed_origins: set[tuple] = set()
    failed_evaluated: set[tuple] = set()
    for row in getattr(campaign, "campaign_data", []) or []:
        if row.get("stage") != "high_fidelity_initial":
            continue
        origin = row.get("original_X")
        evaluated = row.get("evaluated_X")
        if origin is not None:
            try:
                origin_key = tuple(np.asarray(origin, dtype=float).reshape(-1).tolist())
                if row.get("success") is True:
                    success_origins.add(origin_key)
                elif row.get("success") is False:
                    failed_origins.add(origin_key)
            except (TypeError, ValueError):
                pass
        if evaluated is not None:
            try:
                evaluated_key = tuple(np.asarray(evaluated, dtype=float).reshape(-1).tolist())
                if row.get("success") is True:
                    success_evaluated.add(evaluated_key)
                    if origin is None:
                        success_origins.add(evaluated_key)
                elif row.get("success") is False:
                    failed_evaluated.add(evaluated_key)
            except (TypeError, ValueError):
                pass

    successful_initial_count = len(success_origins)
    def matches(candidate: np.ndarray, entries: List[np.ndarray]) -> bool:
        return any(
            np.max(np.abs(candidate - np.asarray(entry, dtype=float).reshape(-1))) <= 1e-9
            for entry in entries
        )

    draw_count = 0
    for candidate_index, candidate in enumerate(initial_design):
        if successful_initial_count >= n_hf_init:
            break
        draw_count += 1

        candidate_key = tuple(candidate.tolist())
        success_resume_keys = list(success_origins) + list(success_evaluated)
        if any(
            np.max(np.abs(candidate - np.asarray(origin, dtype=float).reshape(-1))) <= 1e-9
            for origin in (np.asarray(key, dtype=float) for key in success_resume_keys)
        ):
            continue
        failed_resume_keys = list(failed_origins) + list(failed_evaluated)
        if any(
            np.max(np.abs(candidate - np.asarray(origin, dtype=float).reshape(-1))) <= 1e-9
            for origin in (np.asarray(key, dtype=float) for key in failed_resume_keys)
        ):
            continue
        if matches(candidate, [np.asarray(obs.X, dtype=float) for obs in existing_hf_obs]):
            successful_initial_count += 1
            continue
        if matches(candidate, campaign.failed_X):
            continue

        point_label = f"{candidate_index + 1}/{max_draws}"
        logger.info(
            "  HF initial point %s original=%s",
            point_label,
            np.array2string(candidate, precision=6, separator=", "),
        )
        if log_fn is not None:
            log_fn(
                f"  HF initial point {point_label} original="
                f"{np.array2string(candidate, precision=6, separator=', ')}"
            )

        evaluated_x, res_h = evaluate_with_tweaks(
            evaluator,
            candidate,
            param_bounds,
            FIDELITY_HIGH,
            return_evaluated=True,
        )
        if evaluated_x is None:
            evaluated_x = candidate.copy()

        evaluated_x = np.asarray(evaluated_x, dtype=float).reshape(-1)
        logger.info(
            "  HF initial point %s evaluated=%s",
            point_label,
            np.array2string(evaluated_x, precision=6, separator=", "),
        )
        if log_fn is not None:
            log_fn(
                f"  HF initial point {point_label} evaluated="
                f"{np.array2string(evaluated_x, precision=6, separator=', ')}"
            )

        if res_h:
            metrics_dict = {
                m: np.array([res_h[m]])
                for m in optimizer.metrics
                if res_h.get(m) is not None
            }
            if metrics_dict:
                optimizer.add_observations(
                    evaluated_x.reshape(1, -1),
                    metrics_dict,
                    fidelity=FIDELITY_HIGH,
                )
            successful_initial_count += 1
            campaign.n_hf_completed += 1
            row = {
                "stage": "high_fidelity_initial",
                "success": True,
                "original_X": candidate.tolist(),
                "evaluated_X": evaluated_x.tolist(),
                "CL": float(res_h.get("CLmax", 0.0)) if res_h.get("CLmax") is not None else 0.0,
                "CD": float(res_h.get("CD", 0.0)) if res_h.get("CD") is not None else 0.0,
                "CL_CD": float(res_h.get("L_D_max", 0.0)) if res_h.get("L_D_max") is not None else 0.0,
                "stall_aoa": float(res_h.get("alpha_stall", 0.0)),
                "stall_detected": True,
                "data_version": res_h.get("data_version", getattr(evaluator, "data_version", DATA_VERSION)),
                "objective_aoa_deg": float(res_h.get("objective_aoa_deg", OBJECTIVE_AOA_DEG)),
                "profile": res_h.get("profile", getattr(evaluator, "profile_name", "cluster")),
                "debug": bool(res_h.get("debug", False)),
                "n_cells": res_h.get("n_cells"),
                "iterations": res_h.get("iterations", 0),
                "converged": bool(res_h.get("converged", False)),
                "spread": res_h.get("spread"),
                "ld_last": res_h.get("ld_last"),
                "convergence_mean_shift_limit": res_h.get("convergence_mean_shift_limit"),
                "convergence_range_cap": res_h.get("convergence_range_cap"),
                "convergence_hold_rows": res_h.get("convergence_hold_rows"),
                "convergence_window": res_h.get("convergence_window"),
                "shift": res_h.get("shift"),
                "range": res_h.get("range"),
                "final_shift": res_h.get("final_shift", res_h.get("shift")),
                "final_range": res_h.get("final_range", res_h.get("range")),
                "wall_time_s": res_h.get("wall_time_s"),
                "yplus_mean": res_h.get("yplus_mean"),
                "yplus_max": res_h.get("yplus_max"),
                "yplus_min": res_h.get("yplus_min"),
                "reynolds": res_h.get("reynolds"),
                "mean_chord": res_h.get("mean_chord"),
            }
            campaign.campaign_data.append(row)
            if campaign_rows is not None:
                campaign_rows.append(row)
            campaign.save_checkpoint()
            success_origins.add(candidate_key)
            success_evaluated.add(tuple(evaluated_x.tolist()))
        else:
            reason = getattr(evaluator, "last_failure_reason", None) or "HF evaluation failed"
            campaign.record_failed_hf_x(evaluated_x, reason)
            campaign.campaign_data.append(
                {
                    "stage": "high_fidelity_initial",
                    "success": False,
                    "original_X": candidate.tolist(),
                    "evaluated_X": evaluated_x.tolist(),
                    "reason": reason,
                }
            )
            campaign.save_checkpoint()
            failed_origins.add(candidate_key)
            failed_evaluated.add(tuple(evaluated_x.tolist()))
            logger.error(
                "  High-fidelity initial point %s marked failed: %s",
                point_label,
                reason,
            )
            if log_fn is not None:
                log_fn(
                    f"  High-fidelity initial point {point_label} marked failed: {reason}"
                )

        if successful_initial_count >= n_hf_init:
            break

    if successful_initial_count < n_hf_init:
        missing = n_hf_init - successful_initial_count
        message = (
            f"HF initial design failed: reached the cap of {max_draws} draws "
            f"with {successful_initial_count}/{n_hf_init} successful points "
            f"(missing {missing}); no BO iterations will start"
        )
        logger.error(message)
        if log_fn is not None:
            log_fn("ERROR: " + message)
        return False

    logger.info(
        "HF initial design status: successful initial points=%d/%d, draws=%d",
        successful_initial_count,
        n_hf_init,
        draw_count,
    )
    return True


def get_conservative_bounds(n_params: int) -> List[Tuple[float, float]]:
    """
    Returns BO-safe bounds that keep search in AVL-reliable regions.
    """
    base_bounds = GeometryValidator.constrained_parameter_bounds(n_params=n_params)
    bounds = [tuple(b) for b in base_bounds]

    if n_params == 29:
        # [semi_span, taper, sweep, dihedral, twist_tip, 24*CST]
        bounds[2] = (-MAX_SWEEP_TIGHT, MAX_SWEEP_TIGHT)

        # Tight CST bounds to reduce non-physical shapes
        for i in range(5, 11):   # root upper
            bounds[i] = (0.08, 0.30)
        for i in range(11, 17):  # root lower
            bounds[i] = (-0.30, -0.08)
        for i in range(17, 23):  # tip upper
            bounds[i] = (0.06, 0.25)
        for i in range(23, 29):  # tip lower
            bounds[i] = (-0.25, -0.06)
            
    elif n_params == 9:
        # [semi_span, taper, twist_tip, sweep, root_tc, root_mc, root_mcp, tip_tc, tip_mc]
        bounds[1] = (0.30, 0.70)   # taper
        bounds[2] = (-6.0, -1.5)   # twist_tip
        bounds[3] = (-8.0, 8.0)    # sweep
        bounds[4] = (0.10, 0.18)   # root_tc
        bounds[5] = (0.00, 0.06)   # root_mc
        bounds[6] = (0.25, 0.70)   # root_mcp
        bounds[7] = (0.08, 0.16)   # tip_tc
        bounds[8] = (0.00, 0.06)   # tip_mc

    return bounds


def _max_normalized_step(x_prev: np.ndarray, x_new: np.ndarray, param_bounds: List[Tuple[float, float]]) -> float:
    widths = np.array([b[1] - b[0] for b in param_bounds], dtype=float)
    widths = np.where(widths <= 1e-12, 1.0, widths)
    return float(np.max(np.abs((x_new - x_prev) / widths)))


def conservative_candidate(
    x_candidate: np.ndarray,
    param_bounds: List[Tuple[float, float]],
    x_anchor: Optional[np.ndarray] = None,
    blend_alpha: float = BO_BLEND_ALPHA,
    step_fraction: float = BO_STEP_FRACTION,
) -> np.ndarray:
    """
    Blend and clip candidate moves in normalized space for BO stability.
    """
    x = np.asarray(x_candidate, dtype=float).copy()
    low = np.array([b[0] for b in param_bounds], dtype=float)
    high = np.array([b[1] for b in param_bounds], dtype=float)
    widths = high - low

    x = np.clip(x, low, high)
    if x_anchor is None:
        return x

    anchor = np.asarray(x_anchor, dtype=float)
    blended = (1.0 - blend_alpha) * anchor + blend_alpha * x
    delta = blended - anchor
    max_step = step_fraction * widths
    clipped = anchor + np.clip(delta, -max_step, max_step)
    return np.clip(clipped, low, high)


def _extract_cst_blocks(x: np.ndarray) -> Optional[List[np.ndarray]]:
    if len(x) != 29:
        return None
    return [
        x[5:11],   # root upper
        x[11:17],  # root lower
        x[17:23],  # tip upper
        x[23:29],  # tip lower
    ]


def _cst_regularity_ok(x: np.ndarray, l2_limit: float = 0.85, roughness_limit: float = 0.60) -> bool:
    blocks = _extract_cst_blocks(x)
    if blocks is None:
        return True
    for coeff in blocks:
        l2 = float(np.linalg.norm(coeff))
        # Curvature proxy on coefficients (second finite difference)
        roughness = float(np.sum(np.abs(np.diff(coeff, n=2))))
        if l2 > l2_limit or roughness > roughness_limit:
            return False
    return True


def _airfoil_physical_ok(wing: ParametricWing) -> bool:
    validator = GeometryValidator()
    root_x, root_y = wing.airfoil_root.compute_coords(250)
    tip_x, tip_y = wing.airfoil_tip.compute_coords(250)
    root_ok, _ = validator.validate_airfoil(np.array(root_x), np.array(root_y))
    tip_ok, _ = validator.validate_airfoil(np.array(tip_x), np.array(tip_y))
    return bool(root_ok and tip_ok)


def is_physically_meaningful_design(
    x: np.ndarray,
    target_area: float,
    param_bounds: List[Tuple[float, float]],
    strict_airfoil: bool = True,
) -> bool:
    """
    Strict validity gate used by BO acquisition and evaluation retries.
    """
    try:
        # Bound check first
        low = np.array([b[0] for b in param_bounds], dtype=float)
        high = np.array([b[1] for b in param_bounds], dtype=float)
        if np.any(x < low) or np.any(x > high):
            return False

        wing = build_wing_from_vector(x, target_area=target_area)

        # Relaxed feasibility for 9-param NACA mode.
        if len(x) == 9:
            taper = float(x[1])
            twist = float(x[2])
            sweep = float(x[3])
            root_tc, root_mc, root_mcp, tip_tc, tip_mc = map(float, x[4:9])
            if not (0.28 <= taper <= 0.72):
                return False
            if not (-6.5 <= twist <= -1.0):
                return False
            if not (-10.0 <= sweep <= 10.0):
                return False
            if not (0.09 <= root_tc <= 0.20 and 0.07 <= tip_tc <= 0.18):
                return False
            if tip_tc > root_tc + 0.03:
                return False
            if not (0.0 <= root_mc <= 0.07 and 0.0 <= tip_mc <= 0.07):
                return False
            if not (0.20 <= root_mcp <= 0.75):
                return False
        else:
            v = GeometryValidator()
            is_planform_valid, _ = v.validate_wing_planform(wing)
            if not is_planform_valid:
                return False

        # Tight sweep consistency for all design vectors.
        if len(x) == 9:
            if abs(float(wing.sweep_LE)) > 10.0:
                return False
        elif abs(float(wing.sweep_LE)) > MAX_SWEEP_TIGHT:
            return False

        if not _cst_regularity_ok(x):
            return False
        if strict_airfoil and not _airfoil_physical_ok(wing):
            return False

        return True
    except Exception:
        return False


def is_relaxed_naca9_design(x: np.ndarray, target_area: float) -> bool:
    """
    Feasibility gate tuned for 9-parameter NACA mode.
    """
    try:
        if len(x) != 9:
            return False
        wing = build_wing_from_vector(x, target_area=target_area)
        taper = float(x[1])
        twist = float(x[2])
        sweep = float(x[3])
        root_tc, root_mc, root_mcp, tip_tc, tip_mc = map(float, x[4:9])

        if not (0.25 <= taper <= 0.75):
            return False
        if not (-7.0 <= twist <= -1.0):
            return False
        if not (-10.0 <= sweep <= 10.0):
            return False
        if not (0.08 <= root_tc <= 0.20 and 0.06 <= tip_tc <= 0.18):
            return False
        if tip_tc > root_tc + 0.05:
            return False
        if not (0.0 <= root_mc <= 0.08 and 0.0 <= tip_mc <= 0.08):
            return False
        if not (0.15 <= root_mcp <= 0.80):
            return False

        # Keep broad geometric sanity only.
        if wing.span <= wing.root_chord:
            return False
        ar = (wing.span ** 2) / target_area if target_area > 0 else 0.0
        if not (4.0 <= ar <= 16.0):
            return False
        return True
    except Exception:
        return False

# ===========================================================================
# Helper: Geometry Bridge (Parameters -> Wing -> CAD/CFD)
# ===========================================================================

def build_wing_from_vector(X: np.ndarray, n_cst: int = 6, target_area: float = 0.3) -> ParametricWing:
    """
    Reconstructs a ParametricWing from the optimization design vector.
    X = [semi_span, taper, sweep, dihedral, twist_tip, au_root(6), al_root(6), au_tip(6), al_tip(6)]
    Total = 5 + 6*4 = 29 parameters.
    """
    wing = ParametricWing()
    
    # Extract planform parameters
    semi_span  = float(X[0])
    taper      = float(X[1])
    span_full  = 2.0 * semi_span
    
    # 1. Planform Derivation (Fixed Area Mode)
    # Area = 0.5 * (c_root + c_tip) * span = 0.5 * c_root * (1 + taper) * span
    # c_root = (2 * target_area) / (span * (1 + taper))
    root_chord = (2.0 * target_area) / (span_full * (1.0 + taper))
    tip_chord  = root_chord * taper
    
    # Immediate area verification
    actual_area_check = 0.5 * (root_chord + tip_chord) * span_full
    assert abs(actual_area_check - target_area) < 1e-4, \
        f"Area mismatch in build_wing_from_vector: {actual_area_check:.4f} vs {target_area:.4f}"

    wing.span       = span_full
    wing.root_chord = root_chord
    wing.tip_chord  = tip_chord

    if len(X) == 29:
        wing.sweep_LE   = float(X[2])
        wing.dihedral   = float(X[3])
        wing.twist_tip  = float(X[4])
        
        # CST (24 params)
        idx = 5
        au_root = X[idx:idx+n_cst]; idx += n_cst
        al_root = X[idx:idx+n_cst]; idx += n_cst
        au_tip  = X[idx:idx+n_cst]; idx += n_cst
        al_tip  = X[idx:idx+n_cst]; idx += n_cst
        
        from xflr5_integration.parametric_wing import CSTAirfoil
        wing.airfoil_root = CSTAirfoil(au_root, al_root)
        wing.airfoil_tip  = CSTAirfoil(au_tip, al_tip)
    elif len(X) == 9:
        # NACA 4-digit (9 params total)
        # Vector: [semi_span, taper, twist, sweep, root_tc, root_mc, root_mcp, tip_tc, tip_mc]
        from xflr5_integration.parametric_wing import NACA4Airfoil
        
        # Extract NACA params
        root_tc = float(X[4])
        root_mc = float(X[5])
        root_p  = float(X[6])
        tip_tc  = float(X[7])
        tip_mc  = float(X[8])
        tip_p   = root_p # Tie tip position to root to save a dimension
        
        wing.airfoil_root = NACA4Airfoil(m=root_mc, p=root_p, t=root_tc)
        wing.airfoil_tip  = NACA4Airfoil(m=tip_mc, p=tip_p, t=tip_tc)
        
        # Override planform for specific n=9 mapping
        wing.dihedral = 3.0 # Fixed as per discussion
        wing.sweep_LE = float(X[3])
        wing.twist_tip = float(X[2])
    
    # Sanity checks
    assert wing.span > wing.root_chord, f"Span ({wing.span:.2f}) < Root Chord ({wing.root_chord:.2f}); likely swapped."
    ar = (wing.span**2) / target_area if target_area > 0 else 1.0
    assert 4.0 < ar < 15.0, f"Unrealistic Aspect Ratio: {ar:.2f}"
    
    return wing

def wing_to_stl(wing: ParametricWing, stl_path: Path, target_area: float = TARGET_WING_AREA):
    """
    Exports the wing to STL using OpenVSP isolated in a Python 3.10 subprocess.
    """
    import tempfile
    import json
    import subprocess
    import os
    
    logger.info(f"Exporting wing to STL via OpenVSP: {stl_path}")
    
    step_path = str(stl_path).replace(".stl", ".step")
    Path(stl_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Extract root and tip airfoils
    root_x, root_y = wing.airfoil_root.compute_coords(200)
    tip_x, tip_y = wing.airfoil_tip.compute_coords(200)
    
    # Use actual wing area for logging/reference
    actual_area = wing.span * (wing.root_chord + wing.tip_chord) / 2.0
    logger.info(
        f"STL export planform: full_span={wing.span:.4f} m, semi={wing.span/2.0:.4f} m, "
        f"c_root={wing.root_chord:.4f} m, c_tip={wing.tip_chord:.4f} m "
        f"(actual area {actual_area:.4f} m^2 | Target {target_area:.4f} m^2)"
    )
    
    semi = float(wing.span) * 0.5
    params = {
        'span': float(wing.span),
        'semi_span': semi,
        'root_chord': float(wing.root_chord),
        'tip_chord': float(wing.tip_chord),
        'sweep_LE': float(wing.sweep_LE),
        'dihedral': float(wing.dihedral),
        'twist_root': float(wing.twist_root),
        'twist_tip': float(wing.twist_tip),
        'geometry_version': 'fix-twist-v1',
        'root_x': root_x.tolist(),
        'root_y': root_y.tolist(),
        'tip_x': tip_x.tolist(),
        'tip_y': tip_y.tolist(),
        'stl_path': str(stl_path),
        'step_path': step_path
    }
    
    # Dump to temp JSON
    fd, json_path = tempfile.mkstemp(suffix='.json')
    with os.fdopen(fd, 'w') as f:
        json.dump(params, f)
        
    vsp_exporter_script = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'modules',
        'openvsp_export',
        'vsp_exporter.py'
    )
    
    try:
        # OpenVSP 3.47.0 _vsp.pyd requires Python 3.13
        res = subprocess.run(['py', '-3.13', vsp_exporter_script, json_path], capture_output=True, text=True)
        if res.returncode != 0:
            logger.error(f"OpenVSP Export Failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            return False
        
        # Parse JSON output from the exporter
        try:
            # The exporter might have printed other things, so we find the last line that looks like JSON
            json_out = None
            for line in reversed(res.stdout.splitlines()):
                if line.strip().startswith('{') and line.strip().endswith('}'):
                    json_out = json.loads(line)
                    break
            
            if json_out and json_out.get('success'):
                # We expect "surface" and "root" keys
                surface_path = json_out.get('surface')
                root_path = json_out.get('root')
                
                if surface_path and os.path.exists(surface_path) and root_path and os.path.exists(root_path):
                    logger.info(f"STL Split Success: Surface={os.path.basename(surface_path)}, Root={os.path.basename(root_path)}")
                    # We store these in a way that CaseGenerator can find them.
                    # For now, we'll return a dict or stick to the stl_path naming convention.
                    # We'll use the stl_path as the base name.
                    return {
                        "surface": surface_path,
                        "root": root_path,
                        "addLayers": True,
                        "geometry_version": json_out.get("geometry_version", "fix-twist-v1")
                    }
                else:
                    logger.warning("STL Split produced missing files. Falling back to single STL.")
            else:
                logger.warning("vsp_exporter.py did not report success in JSON. Falling back.")
        except Exception as json_err:
            logger.warning(f"Failed to parse vsp_exporter JSON output: {json_err}. Falling back to single STL path.")

        # Fallback: check if the original stl_path exists
        if os.path.exists(stl_path):
            logger.info("Falling back to single-STL mode (addLayers=False)")
            return {
                "surface": str(stl_path),
                "root": None,
                "addLayers": False
            }
        
        logger.error(f"OpenVSP Exporter completed but no STL files found at {stl_path} or via JSON.")
        return False
    except Exception as e:
        logger.error(f"Exception running OpenVSP exporter: {e}")
        return False
    finally:
        if os.path.exists(json_path):
            try:
                os.remove(json_path)
            except:
                pass

# ===========================================================================
# Stall Detection Helpers
# ===========================================================================
from stall_detector import find_stall_bracket_coarse, bisect_stall_aoa, extract_clmax_bisection

# ===========================================================================
# Evaluation Wrapper
# ===========================================================================

class MultiFidelityEvaluator:
    def __init__(self, of_runs_dir: Optional[Path] = None, n_cores: int = 4, 
                 mesh_settings: Optional[dict] = None, solver_settings: Optional[dict] = None,
                 target_area: float = 0.3, xfoil_config: Optional[dict] = None,
                 execution_mode: str = "local", cluster_config: Optional[dict] = None,
                 compute_profile: Optional[str] = None,
                 n_hf_total: int = DEFAULT_N_HF_TOTAL,
                 xi_start: float = DEFAULT_XI_START,
                 xi_end: float = DEFAULT_XI_END,
                 mesh_config: MeshConfig = None,
                 avl_path: Optional[str] = None,
                 objective_aoa_deg: float = OBJECTIVE_AOA_DEG,
                 min_cl: Optional[float] = None):
        from avl_integration.avl_runner import AVLRunner
        resolved_avl_path = avl_path or AVL_PATH
        self.low_fi_runner = AVLRunner(avl_path=resolved_avl_path, work_dir=str(AVL_WORK_DIR))
        self.xfoil_config = XFoilConfig(**xfoil_config) if isinstance(xfoil_config, dict) else XFoilConfig()
        if xfoil_config is not None and isinstance(xfoil_config, dict):
            objective_aoa_deg = float(xfoil_config.get("objective_aoa_deg", objective_aoa_deg))
        self.xfoil_config.objective_aoa_deg = float(objective_aoa_deg)
        self.objective_aoa_deg = float(objective_aoa_deg)
        self.min_cl = None if min_cl is None else float(min_cl)
        self.lf_evaluator = LowFidelityEvaluator(self.low_fi_runner, self.xfoil_config)
        requested_profile = get_compute_profile(explicit_profile=compute_profile)
        validate_compute_profile(execution_mode, requested_profile)
        self.compute_profile = CLUSTER_PROFILE if execution_mode == "cluster" else requested_profile
        self.profile_name = self.compute_profile.name
        self.data_version = self.compute_profile.data_version
        self.profile_reynolds = None
        self.profile_mean_chord = None
        if of_runs_dir is not None:
            self.of_runs_dir = of_runs_dir
        elif execution_mode == "cluster":
            self.of_runs_dir = OF_RUNS_DIR
        else:
            self.of_runs_dir = Path(root_dir) / self.compute_profile.results_dir
        self.n_cores = (
            int(self.compute_profile.n_cores)
            if execution_mode != "cluster" and self.compute_profile.n_cores is not None
            else n_cores
        )
        self.mesh_settings = mesh_settings
        self.solver_settings = solver_settings
        self.target_area = target_area
        self.mesh_config = copy.deepcopy(mesh_config) if mesh_config else MeshConfig()
        
        # Execution mode: "local" (WSL) or "cluster" (SLURM/HPC)
        self.execution_mode = execution_mode
        self.cluster_config = cluster_config or (DEFAULT_CLUSTER_CONFIG if execution_mode == "cluster" else None)
        if self.execution_mode == "cluster":
            logger.info(f"HPC Cluster mode enabled → {self.cluster_config.get('hostname', 'unknown')}")
        
        # Bias correction state (Legacy, unused but kept for compatibility)
        self.alpha_correction = 3.0
        self.recorded_offsets = []

    def _run_adaptive_polar_cfd_local(self, wing, actual_area, xfoil_stall_aoa):
        """Compatibility fallback: rerun the adaptive polar through local execution."""
        cluster_mode = self.execution_mode
        cluster_config = self.cluster_config
        self.execution_mode = "local"
        self.cluster_config = None
        try:
            return self.run_adaptive_polar_cfd(wing, actual_area, xfoil_stall_aoa)
        finally:
            self.execution_mode = cluster_mode
            self.cluster_config = cluster_config

    def run_adaptive_polar_cfd(self, wing, actual_area, xfoil_stall_aoa):
        """
        Runs an adaptive OpenFOAM polar search using bisection grounded by XFoil.
        Expected run count: 4 min, typically 6-8, max 10.
        """
        iteration_id = str(int(time.time()))[-6:]
        work_dir = self.of_runs_dir / f"bo_iter_{iteration_id}"
        work_dir.mkdir(parents=True, exist_ok=True)
        
        temp_stl = work_dir / "wing.stl"
        stl_info = wing_to_stl(wing, temp_stl, target_area=self.target_area)
        if not stl_info:
            logger.error("  Geometry generation failed.")
            return None
        
        of_ref_area = actual_area / 2.0
        logger.info(f"  Syncing OpenFOAM Reference: Aref={of_ref_area:.4f} m^2 (Half of {actual_area:.4f} m^2)")
        
        from openfoam_runner.runner import OpenFOAMRunner
        of_runner = OpenFOAMRunner(
            base_work_dir=str(work_dir),
            stl_info=stl_info,
            n_cores=self.n_cores,
            ref_area=of_ref_area,
            execution_mode=self.execution_mode,
            cluster_config=self.cluster_config,
            mesh_config=copy.deepcopy(self.mesh_config),
            mean_chord=(wing.root_chord + wing.tip_chord) / 2.0,
            compute_profile=self.compute_profile,
        )
        
        polar_history = []
        
        def run_aoa(aoa: float) -> Optional[dict]:
            # Always run in isolated sweep mode
            logger.info(f"  [Adaptive Polar] Exploring AoA: {aoa:.2f}")
            res = of_runner.run_sweep(
                aoa_list=[aoa], 
                mesh_settings=self.mesh_settings,
                solver_settings=self.solver_settings,
                use_adaptive_cell_count=True,
                target_cells=5_000_000,
                cell_tolerance=0.05
            )
            data = res.get(aoa)
            if data:
                ld = data.get('cl', 0.0) / data.get('cd', 1e-9) if data.get('cd', 0.0) > 0 else 0.0
                logger.info(f"    Polar point: AoA={aoa:.2f} CL={data.get('cl',0.0):.4f} CD={data.get('cd',0.0):.4f} L/D={ld:.2f}")
                polar_history.append((aoa, data.get('cl'), data.get('cd'), data.get('cm')))
            else:
                logger.warning(f"    Polar point: AoA={aoa:.2f} FAILED")
                polar_history.append((aoa, None, None, None))
            return data
            
        # Phase 1 — establish CL trend
        try:
            run_aoa(0.0)
        except MeshCapError as exc:
            # The mesh is built once per geometry; a cap failure invalidates this design point only.
            logger.error(f"  Mesh cap error, design point marked failed: {exc}")
            return None
        run_aoa(max(0.0, xfoil_stall_aoa - 4.0))
        
        # Phase 2 — initial bracket from XFoil estimate
        lower_aoa, upper_aoa = stall_detector.find_stall_bracket_coarse(xfoil_stall_aoa, step=2.0, max_aoa=BISECTION_MAX_AOA)
        
        res_lower = run_aoa(lower_aoa)
        res_upper = run_aoa(upper_aoa)
        
        cl_lower = res_lower.get('cl') if res_lower else None
        cl_upper = res_upper.get('cl') if res_upper else None
        
        extentions = 0
        while cl_lower is not None and cl_upper is not None and cl_upper >= cl_lower:
            if extentions >= BISECTION_MAX_EXTENSIONS:
                logger.warning("  Max extensions reached without detecting stall. Using observed maximum.")
                break
                
            new_upper = upper_aoa + BISECTION_EXTENSION_STEP
            if new_upper > BISECTION_MAX_AOA:
                logger.warning(f"  Hit maximum AoA threshold of {BISECTION_MAX_AOA} without descending CL.")
                break
                
            logger.info(f"  CL_upper ({cl_upper:.4f}) >= CL_lower ({cl_lower:.4f}). Extending bracket upwards to {new_upper:.2f}")
            lower_aoa = upper_aoa
            cl_lower = cl_upper
            upper_aoa = float(new_upper)
            res_upper = run_aoa(upper_aoa)
            cl_upper = res_upper.get('cl') if res_upper else None
            extentions += 1
            
        # Phase 3 — bisection
        bisection_step = 0
        MAX_BISECTION_STEPS = 6
        
        while (upper_aoa - lower_aoa) > BISECTION_TOLERANCE_DEG and bisection_step < MAX_BISECTION_STEPS:
            if cl_lower is None or cl_upper is None:
                logger.warning("  Bisection encountering NULL sweeps, breaking early.")
                break
                
            mid_aoa = stall_detector.bisect_stall_aoa(cl_lower, cl_upper, lower_aoa, upper_aoa, BISECTION_TOLERANCE_DEG)
            if mid_aoa is None or abs(mid_aoa - upper_aoa) < 1e-4 or abs(mid_aoa - lower_aoa) < 1e-4:
                break
                
            res_mid = run_aoa(mid_aoa)
            cl_mid = res_mid.get('cl') if res_mid else None
            
            if cl_mid is None:
                logger.warning("  Midpoint run failed, breaking bisection.")
                break
                
            if cl_mid < cl_lower:
                upper_aoa = float(mid_aoa)
                cl_upper = cl_mid
            else:
                lower_aoa = float(mid_aoa)
                cl_lower = cl_mid
                
            bisection_step += 1
            
        # Phase 4 — extract
        cl_max, l_d_max, res_stall = stall_detector.extract_clmax_bisection(polar_history)
        
        logger.info(f"  --- Full Polar History ---")
        for p in polar_history:
            logger.info(f"    AoA={p[0]:.2f} CL={p[1]} CD={p[2]}")
            
        return polar_history

    def run_fixed_aoa_cfd(self, wing, actual_area):
        """Run one converged OpenFOAM solve at the campaign objective AoA."""
        self.last_failure_reason = None
        work_dir = self.of_runs_dir / f"bo_fixed_{int(time.time())}"
        work_dir.mkdir(parents=True, exist_ok=True)

        temp_stl = work_dir / "wing.stl"
        stl_info = wing_to_stl(wing, temp_stl, target_area=self.target_area)
        if not stl_info:
            self.last_failure_reason = "Geometry generation failed"
            logger.error("  Geometry generation failed.")
            return None

        of_ref_area = actual_area / 2.0
        from openfoam_runner.runner import OpenFOAMRunner
        of_runner = OpenFOAMRunner(
            base_work_dir=str(work_dir),
            stl_info=stl_info,
            n_cores=self.n_cores,
            ref_area=of_ref_area,
            execution_mode=self.execution_mode,
            cluster_config=self.cluster_config,
            mesh_config=copy.deepcopy(self.mesh_config),
            mean_chord=(wing.root_chord + wing.tip_chord) / 2.0,
            compute_profile=self.compute_profile,
        )

        try:
            res = of_runner.run_sweep(
                aoa_list=[self.objective_aoa_deg],
                mesh_settings=self.mesh_settings,
                solver_settings=self.solver_settings,
                use_adaptive_cell_count=True,
                target_cells=5_000_000,
                cell_tolerance=0.05,
            )
        except MeshCapError as exc:
            self.last_failure_reason = f"Mesh cap error: {exc}"
            logger.error("  Mesh cap error, design point marked failed: %s", exc)
            return None
        except RuntimeError as exc:
            self.last_failure_reason = str(exc)
            logger.error("  OpenFOAM evaluation failed, design point marked failed: %s", exc)
            return None

        data = res.get(self.objective_aoa_deg) if res else None
        if not isinstance(data, dict):
            self.last_failure_reason = f"OpenFOAM solve failed at fixed AoA={self.objective_aoa_deg:.2f} deg"
            logger.warning("  OpenFOAM solve failed at fixed AoA=%.2f deg.", self.objective_aoa_deg)
            return None
        if data.get("converged") is not True:
            if self.compute_profile.is_cluster:
                self.last_failure_reason = f"OpenFOAM solve did not converge at fixed AoA={self.objective_aoa_deg:.2f} deg"
                logger.warning(
                    "  OpenFOAM solve did not converge at fixed AoA=%.2f deg.",
                    self.objective_aoa_deg,
                )
                return None
            logger.warning(
                "  Local profile hard-cap/result was not converged at fixed AoA=%.2f deg; "
                "keeping the point as an HF observation.",
                self.objective_aoa_deg,
            )

        cl = data.get("cl")
        cd = data.get("cd")
        cm = data.get("cm", 0.0)
        ld = data.get("ld")
        if ld is None:
            ld = ld_from_forces(cl, cd)
        if ld is None:
            self.last_failure_reason = (
                f"OpenFOAM forces invalid at AoA={self.objective_aoa_deg:.2f} deg: "
                f"CL={cl} CD={cd}"
            )
            logger.warning(
                "  OpenFOAM forces invalid at AoA=%.2f deg: CL=%s CD=%s",
                self.objective_aoa_deg,
                cl,
                cd,
            )
            return None

        try:
            cm_value = float(cm)
        except (TypeError, ValueError):
            cm_value = 0.0
        if not np.isfinite(cm_value):
            cm_value = 0.0

        mean_chord = data.get("mean_chord")
        if mean_chord is None:
            mean_chord = (wing.root_chord + wing.tip_chord) / 2.0
        reynolds = data.get("reynolds")
        if reynolds is None:
            reynolds = 20.0 * float(mean_chord) / 1.5e-05
        self.profile_reynolds = reynolds
        self.profile_mean_chord = mean_chord

        return {
            "cl": float(cl),
            "cd": float(cd),
            "cm": cm_value,
            "ld": ld,
            "converged": bool(data.get("converged", False)),
            "stop_reason": data.get("stop_reason"),
            "iterations": int(data.get("iterations", 0)),
            "spread": data.get("spread"),
            "n_cells": data.get("n_cells"),
            "ld_last": data.get("ld_last"),
            "convergence_mean_shift_limit": data.get("convergence_mean_shift_limit"),
            "convergence_range_cap": data.get("convergence_range_cap"),
            "convergence_hold_rows": data.get("convergence_hold_rows"),
            "convergence_window": data.get("convergence_window"),
            "shift": data.get("shift"),
            "range": data.get("range"),
            "final_shift": data.get("final_shift", data.get("shift")),
            "final_range": data.get("final_range", data.get("range")),
            "wall_time_s": data.get("wall_time_s"),
            "yplus_mean": data.get("yplus_mean"),
            "yplus_max": data.get("yplus_max"),
            "yplus_min": data.get("yplus_min"),
            "reynolds": reynolds,
            "mean_chord": mean_chord,
            "profile": data.get("profile", self.profile_name),
            "data_version": data.get("data_version", self.data_version),
            "debug": bool(data.get("debug", self.compute_profile.debug)),
        }

    def evaluate(self, X: np.ndarray, fidelity: int) -> Dict[str, Any]:
        logger.info(f"Evaluator entry: fidelity={fidelity}, design_vector={X.tolist()}")
        if fidelity == FIDELITY_HIGH:
            self.last_failure_reason = None
        wing = build_wing_from_vector(X, target_area=self.target_area)
        n_params = len(X)
        
        # Validation gate:
        # - strict validator for CST/29D
        # - relaxed NACA-specific gate for 9D mode
        if n_params == 9:
            logger.info("Validation mode: relaxed 9-parameter NACA gate")
            if not is_relaxed_naca9_design(np.asarray(X, dtype=float), self.target_area):
                logger.warning("Rejecting invalid 9-param geometry (relaxed gate failed).")
                return None
        else:
            validator = GeometryValidator()
            is_valid, msg = validator.validate_wing_planform(wing)
            if not is_valid:
                logger.warning(f"Rejecting invalid geometry: {msg}")
                return None
        
        # Calculate actual area for solver consistency
        actual_area = (wing.root_chord + wing.tip_chord) * wing.span / 2.0
        
        if fidelity == FIDELITY_LOW:
            # Coupled XFoil+AVL is valid only for 9-param NACA designs.
            if n_params == 9:
                logger.info("--- Running Coupled LF (XFoil + AVL) ---")
                lf_res = self.lf_evaluator.evaluate(wing)
                if lf_res is None or lf_res.CL_CD is None or lf_res.CL is None:
                    return None
                cl_lf = float(lf_res.CL)
                ld_lf = float(lf_res.CL_CD)
                cd_lf = float(lf_res.CD) if lf_res.CD is not None else None
                if self.min_cl is not None and cl_lf < self.min_cl:
                    logger.info(
                        "  LF constraint rejected: CL=%.4f below min_Cl=%.4f at AoA=%.2f deg",
                        cl_lf,
                        self.min_cl,
                        self.objective_aoa_deg,
                    )
                    return None
                results = {
                    "CLmax": cl_lf,
                    "Cl_at_objective_AoA": cl_lf,
                    "L_D_max": ld_lf,
                    "alpha_stall": self.objective_aoa_deg,
                    "alpha_stall_avl": self.objective_aoa_deg,
                    "xfoil_stall_aoa": self.objective_aoa_deg,
                    "objective_aoa_deg": self.objective_aoa_deg,
                    "data_version": LF_DATA_VERSION,
                    "avl_monotonic": False,
                    "CL0": 0.0,
                    "Cm_cruise": 0.0,
                    "CD": cd_lf,
                    "stall_detected": True,
                    "unconverged": False,
                    "converged": True,
                    "min_cl_passed": True,
                    "actual_area": actual_area,
                    "polar": lf_res.avl_polar,
                }
                logger.info(
                    "  LF Results: AoA=%.2f deg CL=%s CD=%s L/D=%s (Area=%.4f)",
                    self.objective_aoa_deg,
                    f"{lf_res.CL:.3f}" if lf_res.CL is not None else "None", 
                    f"{lf_res.CD:.4f}" if lf_res.CD is not None else "None", 
                    f"{lf_res.CL_CD:.2f}" if lf_res.CL_CD is not None else "None",
                    actual_area,
                )
                return results

            # For CST / 29D mode, keep legacy AVL-only low-fi.
            logger.info("--- Running AVL (Low Fidelity, CST mode) ---")
            results = self.low_fi_runner.analyze(
                wing,
                v_inf=20.0,
                alpha_start=0.0,
                alpha_end=20.0,
                alpha_step=1.0,
            )
            if results and 'polar' in results:
                polar = results['polar']
                alphas = np.asarray(polar.get("alpha", []), dtype=float)
                cls = np.asarray(polar.get("cl", []), dtype=float)
                cds = np.asarray(polar.get("cd", []), dtype=float)
                if alphas.size < 2 or cls.size != alphas.size or cds.size != alphas.size:
                    return None
                cl = float(np.interp(self.objective_aoa_deg, alphas, cls))
                cd = float(np.interp(self.objective_aoa_deg, alphas, cds))
                ld = ld_from_forces(cl, cd)
                if ld is None:
                    logger.warning("  CST LF forces invalid at fixed AoA=%.2f deg.", self.objective_aoa_deg)
                    return None
                if self.min_cl is not None and cl < self.min_cl:
                    logger.info(
                        "  LF constraint rejected: CL=%.4f below min_Cl=%.4f at AoA=%.2f deg",
                        cl,
                        self.min_cl,
                        self.objective_aoa_deg,
                    )
                    return None
                results['CLmax'] = cl
                results['Cl_at_objective_AoA'] = cl
                results['L_D_max'] = ld
                results['alpha_stall'] = self.objective_aoa_deg
                results['alpha_stall_avl'] = self.objective_aoa_deg
                results['objective_aoa_deg'] = self.objective_aoa_deg
                results['data_version'] = LF_DATA_VERSION
                results['avl_monotonic'] = False
                results['actual_area'] = actual_area
                results['stall_detected'] = True
                results['unconverged'] = False
                results['converged'] = True
                results['min_cl_passed'] = True
                results['CD'] = cd
            return results
        
        else: # HIGH FIDELITY
            logger.info("--- Running Fixed-AoA OpenFOAM (High Fidelity) ---")
            fixed = self.run_fixed_aoa_cfd(wing, actual_area)
            if fixed is None:
                logger.error("  OpenFOAM fixed-AoA evaluation failed or did not converge.")
                return None
            cl = fixed["cl"]
            cd = fixed["cd"]
            ld = fixed["ld"]
            if self.min_cl is not None and cl < self.min_cl:
                logger.info(
                    "  HF constraint rejected: CL=%.4f below min_Cl=%.4f at AoA=%.2f deg",
                    cl,
                    self.min_cl,
                    self.objective_aoa_deg,
                )
                return None
            logger.info(
                "  Fixed-AoA Success: AoA=%.2f deg CL=%.3f CD=%.4f L/D=%.3f",
                self.objective_aoa_deg,
                cl,
                cd,
                ld,
            )
            return {
                "CLmax": cl,
                "Cl_at_objective_AoA": cl,
                "L_D_max": ld,
                "alpha_stall": self.objective_aoa_deg,
                "alpha_stall_avl": self.objective_aoa_deg,
                "objective_aoa_deg": self.objective_aoa_deg,
                "data_version": fixed.get("data_version", self.data_version),
                "CL0": cl,
                "Cm_cruise": fixed["cm"],
                "CD": cd,
                "converged": bool(fixed["converged"]),
                "stop_reason": fixed.get("stop_reason"),
                "unconverged": not bool(fixed["converged"]),
                "stall_detected": True,
                "min_cl_passed": True,
                "profile": fixed.get("profile", self.profile_name),
                "debug": bool(fixed.get("debug", False)),
                "n_cells": fixed.get("n_cells"),
                "iterations": fixed.get("iterations", 0),
                "spread": fixed.get("spread"),
                "ld_last": fixed.get("ld_last"),
                "convergence_mean_shift_limit": fixed.get("convergence_mean_shift_limit"),
                "convergence_range_cap": fixed.get("convergence_range_cap"),
                "convergence_hold_rows": fixed.get("convergence_hold_rows"),
                "convergence_window": fixed.get("convergence_window"),
                "shift": fixed.get("shift"),
                "range": fixed.get("range"),
                "final_shift": fixed.get("final_shift", fixed.get("shift")),
                "final_range": fixed.get("final_range", fixed.get("range")),
                "wall_time_s": fixed.get("wall_time_s"),
                "yplus_mean": fixed.get("yplus_mean"),
                "yplus_max": fixed.get("yplus_max"),
                "yplus_min": fixed.get("yplus_min"),
                "reynolds": fixed.get("reynolds"),
                "mean_chord": fixed.get("mean_chord"),
            }

# ===========================================================================
# Robust Evaluation with Tweaking
# ===========================================================================

def evaluate_with_tweaks(
    evaluator,
    x_raw,
    param_bounds,
    fidelity,
    max_retries=5,
    return_evaluated=False,
):
    """
    Attempts to evaluate a wing, and if it fails validation, applies small
    perturbations (tweaks) to bring it into the valid design space.
    """
    x = x_raw.copy()
    n_params = len(x_raw)
    
    prescreen_fail_count = 0
    for attempt in range(max_retries):
        x = GeometryValidator.repair_parameter_vector(x, param_bounds)
        # For 9-param low-fi, treat airfoil checks as advisory to avoid dead-looping DOE.
        strict_airfoil = False if (fidelity == FIDELITY_LOW and n_params == 9) else (fidelity == FIDELITY_LOW and n_params == 9)
        if n_params == 9:
            design_ok = is_relaxed_naca9_design(np.asarray(x, dtype=float), evaluator.target_area)
        else:
            design_ok = is_physically_meaningful_design(
                x, evaluator.target_area, param_bounds, strict_airfoil=strict_airfoil
            )
        if not design_ok:
            prescreen_fail_count += 1
            if attempt == max_retries - 1:
                logger.info(
                    "  Pre-screen failed %d/%d attempts (strict_airfoil=%s). Trying final guarded evaluation.",
                    prescreen_fail_count, max_retries, strict_airfoil
                )
            if attempt < max_retries - 1:
                for i in range(len(x)):
                    low, high = param_bounds[i]
                    noise = np.random.normal(0, 0.01 * (high - low))
                    x[i] = np.clip(x[i] + noise, low, high)
                # For 9-param low-fi, do not block evaluation even when pre-screen says no.
                if not (fidelity == FIDELITY_LOW and n_params == 9):
                    continue
            # Last attempt: for high-fi, try one guarded evaluation anyway.
            if fidelity != FIDELITY_LOW:
                res_last = evaluator.evaluate(x, fidelity)
                if res_last is not None:
                    logger.info("  Salvaged high-fi design despite pre-screen failure.")
                    return x, res_last
                return (x, None) if return_evaluated else (None, None)
            # In low-fi 9-param mode, allow evaluator to decide.
            if fidelity == FIDELITY_LOW and n_params == 9:
                res_last = evaluator.evaluate(x, fidelity)
                if res_last is not None:
                    return x, res_last
            return (x, None) if return_evaluated else (None, None)
        res = evaluator.evaluate(x, fidelity)
        if res is not None:
            if attempt > 0:
                logger.info(f"  Successfully salvaged design on attempt {attempt+1}")
            return x, res
            
        if attempt < max_retries - 1:
            logger.info(f"  Attempt {attempt+1} failed validation, tweaking...")
            for i in range(len(x)):
                low, high = param_bounds[i]
                noise = np.random.normal(0, 0.01 * (high - low))
                x[i] = np.clip(x[i] + noise, low, high)
                
    return (x, None) if return_evaluated else (None, None)

# ===========================================================================
# Sensitivity Analysis Plotting
# ===========================================================================

def plot_sensitivity_analysis(optimizer, baseline_x, param_bounds, param_names, save_path):
    """
    Generates a 3x3 grid of plots showing how each parameter affects CLmax and L/D.
    Saves the figure to disk. Errors are caught and logged - never silent.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"[PLOT] Generating sensitivity dashboard -> {save_path}")
    
    try:
        n_params = len(baseline_x)
        fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        fig.suptitle("Wing Parameter Performance Impact (Surrogate Prediction)", 
                     fontsize=16, fontweight='bold', y=1.01)
        axes = axes.flatten()
        n_points = 40
        
        for i in range(n_params):
            ax = axes[i]
            p_name = param_names[i]
            p_low, p_high = param_bounds[i]
            sweep_values = np.linspace(p_low, p_high, n_points)
            X_sweep = np.tile(baseline_x, (n_points, 1))
            X_sweep[:, i] = sweep_values

            try:
                preds = optimizer.predict(X_sweep)
                cl_mean = preds['CLmax']['mean']
                cl_std  = preds['CLmax']['std']
                ld_mean = preds['L_D_max']['mean']
                ld_std  = preds['L_D_max']['std']
            except Exception as pred_err:
                logger.warning(f"[PLOT] Surrogate predict failed for param '{p_name}': {pred_err}")
                ax.set_title(f"{p_name}\n(no data yet)", fontsize=10, color='gray')
                ax.axis('off')
                continue

            # Left axis: CLmax
            color_cl = '#1f77b4'
            ax.set_title(f"Impact of {p_name}", fontweight='bold', fontsize=11)
            ax.set_xlabel(f"{p_name}")
            line1 = ax.plot(sweep_values, cl_mean, color=color_cl, label='CLmax', linewidth=2)
            ax.fill_between(sweep_values, cl_mean - cl_std, cl_mean + cl_std, color=color_cl, alpha=0.15)
            ax.set_ylabel('Max CL', color=color_cl)
            ax.tick_params(axis='y', labelcolor=color_cl)

            # Right axis: L/D
            ax2 = ax.twinx()
            color_ld = '#d62728'
            line2 = ax2.plot(sweep_values, ld_mean, color=color_ld, linestyle='--', label='L/D max', linewidth=2)
            ax2.fill_between(sweep_values, ld_mean - ld_std, ld_mean + ld_std, color=color_ld, alpha=0.1)
            ax2.set_ylabel('Max L/D', color=color_ld)
            ax2.tick_params(axis='y', labelcolor=color_ld)
            ax.grid(True, alpha=0.25)

            # Combined legend
            lns = line1 + line2
            labs = [l.get_label() for l in lns]
            ax.legend(lns, labs, loc='best', fontsize='small')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"[PLOT] [OK] Sensitivity dashboard saved -> {save_path}")
        print(f"[PLOT] [OK] Graph saved: {save_path}", flush=True)

    except Exception as e:
        logger.error(f"[PLOT] [FAIL] plot_sensitivity_analysis FAILED: {e}", exc_info=True)
        print(f"[PLOT] [FAIL] Graph FAILED: {e}", flush=True)
        try:
            plt.close('all')
        except Exception:
            pass


def run_optimization(n_low=10, n_iter=5, target_area=0.3, execution_mode="local",
                     cluster_config=None, bound_fraction_override=None,
                     n_hf_total=DEFAULT_N_HF_TOTAL, xi_start=DEFAULT_XI_START, xi_end=DEFAULT_XI_END,
                     objective_aoa_deg=OBJECTIVE_AOA_DEG, min_cl=None, cokriging_guarded=False,
                     compute_profile=None, n_hf_init=DEFAULT_N_HF_INIT,
                     hf_init_seed=DEFAULT_HF_INIT_SEED):
    """
    Main Multi-Fidelity Bayesian Optimization entry point.
    n_hf_total, xi_start, xi_end are forwarded to MultiFidelityCampaign with sensible defaults.
    """
    resolved_profile = get_compute_profile(explicit_profile=compute_profile)
    validate_compute_profile(execution_mode, resolved_profile)
    logger.info(f"compute_profile={resolved_profile.name}")
    logger.info(f"execution_mode={execution_mode}")
    if not isinstance(n_hf_init, int) or isinstance(n_hf_init, bool) or n_hf_init < 1:
        raise ValueError("n_hf_init must be an integer >= 1")

    n_params = 9
    param_names = [
        'semi_span', 'taper', 'twist_tip', 'sweep', 
        'root_tc', 'root_mc', 'root_mcp', 'tip_tc', 'tip_mc'
    ]
    
    # ========== BASELINE-ANCHORED BOUNDS SETUP ==========
    baseline_config_path = Path(__file__).parent / "config" / "baseline.yaml"
    
    # Create default baseline.yaml if it doesn't exist
    if not baseline_config_path.exists():
        logger.info(f"Creating default baseline config at {baseline_config_path}")
        create_default_baseline_config(baseline_config_path)
    
    # Load baseline config and compute dynamic bounds
    try:
        baseline_config = load_baseline_config(
            baseline_config_path,
            param_names,
            bound_fraction_override=bound_fraction_override
        )
        param_bounds = baseline_config.compute_bounds()
        baseline_vector = baseline_config.get_baseline_vector()
        
        # Print bounds summary
        baseline_config.print_summary()
        
    except Exception as e:
        logger.error(f"Failed to load baseline config: {e}. Falling back to conservative bounds.")
        param_bounds = get_conservative_bounds(n_params=n_params)
        baseline_vector = None
    
    # ========================================================

    optimizer = WingOptimizer(param_bounds, param_names)
    xfoil_config = dict(XFOIL_CONFIG)
    xfoil_config["objective_aoa_deg"] = float(objective_aoa_deg)
    evaluator = MultiFidelityEvaluator(
        target_area=target_area, xfoil_config=xfoil_config,
        execution_mode=execution_mode, cluster_config=cluster_config,
        compute_profile=resolved_profile.name,
        objective_aoa_deg=float(objective_aoa_deg),
        min_cl=min_cl,
    )
    campaign_rows: List[Dict[str, Any]] = []

    logger.info(f"=== Starting DOE (Low-Fidelity, n={n_low}) ===")
    count = 0
    X_low = []
    
    # ========== INJECT BASELINE AS FIRST LF POINT ==========
    baseline_injected = False
    if baseline_vector is not None:
        logger.info("Evaluating baseline wing as first LF sample...")
        x_final, res = evaluate_with_tweaks(evaluator, baseline_vector, param_bounds, FIDELITY_LOW)
        if res:
            metrics_dict = {m: np.array([res[m]]) for m in optimizer.metrics if res.get(m) is not None}
            if metrics_dict:
                optimizer.add_observations(x_final.reshape(1, -1), metrics_dict, fidelity=FIDELITY_LOW, is_baseline=True)
            X_low.append(x_final)
            campaign_rows.append(
                {
                    "stage": "low_fidelity",
                    "is_baseline": True,
                    "CL": float(res.get("CLmax", 0.0)) if res.get("CLmax") is not None else 0.0,
                    "CD": float(res.get("CD", 0.0)) if res.get("CD") is not None else 0.0,
                    "CL_CD": float(res.get("L_D_max", 0.0)) if res.get("L_D_max") is not None else 0.0,
                    "stall_aoa": float(res.get("alpha_stall", 0.0)),
                    "stall_detected": bool(res.get("stall_detected", False)),
                    "data_version": LF_DATA_VERSION,
                    "objective_aoa_deg": float(res.get("objective_aoa_deg", OBJECTIVE_AOA_DEG)),
                }
            )
            count += 1
            baseline_injected = True
            logger.info(f"Baseline injected successfully (CLmax={res.get('CLmax', 0.0):.4f})")
        else:
            logger.warning("Baseline evaluation failed; continuing with random sampling.")
    
    # ========================================================
    
    while count < n_low:
        x_raw = np.random.uniform([b[0] for b in param_bounds], [b[1] for b in param_bounds], n_params)
        x_final, res = evaluate_with_tweaks(evaluator, x_raw, param_bounds, FIDELITY_LOW)
        if res:
            metrics_dict = {m: np.array([res[m]]) for m in optimizer.metrics if res.get(m) is not None}
            if metrics_dict:
                optimizer.add_observations(x_final.reshape(1, -1), metrics_dict, fidelity=FIDELITY_LOW)
            X_low.append(x_final)
            campaign_rows.append(
                {
                    "stage": "low_fidelity",
                    "CL": float(res.get("CLmax", 0.0)) if res.get("CLmax") is not None else 0.0,
                    "CD": float(res.get("CD", 0.0)) if res.get("CD") is not None else 0.0,
                    "CL_CD": float(res.get("L_D_max", 0.0)) if res.get("L_D_max") is not None else 0.0,
                    "stall_aoa": float(res.get("alpha_stall", 0.0)),
                    "stall_detected": bool(res.get("stall_detected", False)),
                    "data_version": LF_DATA_VERSION,
                    "objective_aoa_deg": float(res.get("objective_aoa_deg", OBJECTIVE_AOA_DEG)),
                }
            )
            count += 1
            
            # Immediately update progress plot during DOE
            if count >= 2:
                logger.info(f"[PLOT-TRIGGER] Attempting plot for sample {count}/{n_low}")
                plot_sensitivity_analysis(
                    optimizer, 
                    x_final, 
                    param_bounds, 
                    param_names, 
                    BASE_DIR / "parameter_sensitivity_dashboard.png"
                )
                logger.info(f"  Updated sensitivity dashboard (DOE progress: {count}/{n_low})")
        else:
            logger.warning("  Could not salvage sample after multiple tweaks, retrying with new seed.")
    
    # Generate initial sensitivity plot after DOE
    if len(optimizer._observations) > 0:
        logger.info("Generating initial parameter sensitivity dashboard...")
        plot_sensitivity_analysis(
            optimizer, 
            optimizer._observations[0].X, 
            param_bounds, 
            param_names, 
            BASE_DIR / "parameter_sensitivity_dashboard.png"
        )

    # ===========================================================================
    # PHASE 3: Bayesian Optimization (OpenFOAM)
    # ===========================================================================
    # Initialize the Campaign Orchestrator before the initial HF design stage.
    campaign = MultiFidelityCampaign(
        optimizer=optimizer,
        evaluator=evaluator,
        n_hf_total=n_hf_total,
        xi_start=xi_start,
        xi_end=xi_end,
        param_bounds=param_bounds,
        param_names=param_names,
        cokriging_guarded=cokriging_guarded,
        n_hf_init=n_hf_init,
        hf_init_seed=hf_init_seed,
    )

    initial_ready = run_hf_initial_phase(
        campaign,
        param_bounds,
        n_hf_init=campaign.n_hf_init,
        hf_init_seed=campaign.hf_init_seed,
        target_area=target_area,
        campaign_rows=campaign_rows,
    )
    if not initial_ready:
        return

    logger.info(f"=== Starting Bayesian Optimization Loop (iters={n_iter}) ===")
    logger.info(f"BO Schedule: xi decays from {xi_start} to {xi_end} over {n_hf_total} HF evaluations.")
    for i in range(n_iter):
        logger.info(f"BO Iteration {i+1}/{n_iter}")
        res = campaign.run_iteration(i, target_area)

        if not res:
            logger.warning("  BO iteration failed to return result.")

        # [Fix 3] Campaign-level regression warning — visible in main log
        if res and res.get("regression_warning"):
            logger.warning(
                f"[Campaign] BO Iter {i+1}: REGRESSION WARNING propagated from run_iteration. "
                "Zadnjih 4 HF iteracij ni izboljšalo best-so-far CLmax. "
                "Preveri bo_surrogate_diagnostics.csv za rho/kernel informacije."
            )
        
        # Use the true_iter_num generated by run_iteration for pareto plot
        true_iter = getattr(campaign, 'current_true_iter', i + 1)
        optimizer.plot_pareto_front(show=False, save_path=str(BASE_DIR / f"pareto_iter_{true_iter}.png"))
        
        # Update sensitivity plot after each high-fidelity run
        hi_fi_so_far = [obs for obs in optimizer._observations if obs.fidelity == FIDELITY_HIGH]
        if hi_fi_so_far:
            best_x = hi_fi_so_far[-1].X
            plot_sensitivity_analysis(
                optimizer, 
                best_x, 
                param_bounds, 
                param_names, 
                BASE_DIR / "parameter_sensitivity_dashboard.png"
            )
            logger.info(f"  Updated sensitivity dashboard (Iter {i+1})")

    # ===========================================================================
    # Final Post-Processing: Save Champions
    # ===========================================================================
    logger.info("=== Campaign Complete: Identifying Champions ===")
    
    hi_fi_obs = [obs for obs in optimizer._observations if obs.fidelity == FIDELITY_HIGH]
    if not hi_fi_obs:
        logger.warning("No high-fidelity results to save.")
        return

    # Find Best L/D
    best_ld_obs = max(
        hi_fi_obs,
        key=lambda o: o.y.get('L_D_max', -float('inf'))
        if getattr(o, 'converged', True) and np.isfinite(o.y.get('L_D_max', np.nan)) else -float('inf')
    )
    # Find Best Cl at the objective AoA
    best_cl_obs = max(
        hi_fi_obs,
        key=lambda o: o.y.get('CLmax', o.y.get('Cl_at_objective_AoA', -float('inf')))
        if getattr(o, 'converged', True) else -float('inf')
    )

    champions = {
        "best_efficiency_ld": best_ld_obs,
        "best_lift_clmax": best_cl_obs
    }

    for name, obs in champions.items():
        logger.info(f"Saving {name}... (Score: {obs.y.get('L_D_max' if 'efficiency' in name else 'CLmax'):.3f})")
        
        # 1. Save STL
        wing = build_wing_from_vector(obs.X, target_area=target_area)
        stl_path = BASE_DIR / f"{name}_wing.stl"
        stl_info = wing_to_stl(wing, stl_path, target_area=target_area)
        
        # 2. Save Parameters to JSON
        json_path = BASE_DIR / f"{name}_params.json"
        metadata = {
            "name": name,
            "performance": obs.y,
            "design_vector": obs.X.tolist(),
            "param_names": param_names,
            "fidelity": "High-Fidelity (OpenFOAM)",
            "execution_mode": execution_mode,
            "profile": evaluator.profile_name,
            "data_version": evaluator.data_version,
        }
        with open(json_path, 'w') as f:
            json.dump(metadata, f, indent=4)
        
        if stl_info:
            logger.info(f"  Exported STL to {stl_path.name}")
        else:
            logger.error(f"  Failed to export STL for {name}")
        logger.info(f"  Saved metadata to {json_path.name}")

    # 3. Sensitivity Analysis (Baseline is the best L/D design)
    sensitivity_path = BASE_DIR / "parameter_sensitivity_dashboard.png"
    plot_sensitivity_analysis(
        optimizer, 
        best_ld_obs.X, 
        param_bounds, 
        param_names, 
        sensitivity_path
    )

    # Final best wing export
    campaign.export_best_wing(BASE_DIR)
    
    logger.info("Optimization Campaign Demo Complete!")
    if campaign_rows:
        df_campaign = pd.DataFrame(campaign_rows)
        out_csv = BASE_DIR / "campaign_metrics_with_stall.csv"
        df_campaign.to_csv(out_csv, index=False)
        logger.info("Saved campaign metrics with stall AoA to %s", out_csv)

class MultiFidelityCampaign:
    """
    Orchestrates the multi-fidelity Bayesian Optimization process.
    Manages budget, acquisition schedule, and result export.
    """
    def __init__(self, optimizer: WingOptimizer, evaluator: MultiFidelityEvaluator,
                 n_hf_total: int = DEFAULT_N_HF_TOTAL,
                 xi_start: float = DEFAULT_XI_START,
                 xi_end: float = DEFAULT_XI_END,
                 param_bounds: List[Tuple[float, float]] = None,
                 param_names: List[str] = None,
                 campaign_id: Optional[str] = None,
                 cokriging_guarded: bool = False,
                 n_hf_init: int = DEFAULT_N_HF_INIT,
                 hf_init_seed: int = DEFAULT_HF_INIT_SEED):
        self.optimizer = optimizer
        self.evaluator = evaluator
        self.n_hf_total = n_hf_total
        self.xi_start = xi_start
        self.xi_end = xi_end
        self.param_bounds = param_bounds
        self.param_names = param_names
        self.cokriging_guarded = cokriging_guarded
        self.n_hf_init = n_hf_init
        self.hf_init_seed = hf_init_seed
        
        self.n_hf_completed = 0
        self.campaign_data = []
        self.campaign_id = campaign_id or f"wing_opt_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.pipeline_version = "v2-ld-at-4deg"
        self.data_version = getattr(evaluator, "data_version", DATA_VERSION)
        self.profile_name = getattr(evaluator, "profile_name", "cluster")
        self.profile_reynolds = getattr(evaluator, "profile_reynolds", None)
        self.profile_mean_chord = getattr(evaluator, "profile_mean_chord", None)
        self.objective_aoa_deg = float(getattr(evaluator, "objective_aoa_deg", OBJECTIVE_AOA_DEG))
        self.failed_X: List[np.ndarray] = []
        self.failed_reasons: Dict[tuple, str] = {}
        self.checkpoint_dir = Path(root_dir) / "results" / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        # Cache of CLmax partial-dependence arrays from the previous BO iteration;
        # used by diagnose_surrogate_flatness() for the bit-identity check.
        self._prev_pd_cache: Optional[Dict] = None
        # [Fix 3] Per-iteration HF results for regression-guard monitoring.
        # Each entry: {'CLmax': float, 'L_D_max': float, 'iter': int}
        self._hf_history: List[Dict[str, float]] = []

    def get_current_xi(self) -> float:
        from CFD_machine_learning import xi_schedule
        return xi_schedule(self.n_hf_completed, self.n_hf_total, self.xi_start, self.xi_end)

    def record_failed_hf_x(self, x: np.ndarray, reason: str = "HF evaluation failed") -> None:
        """Persist a rejected HF candidate for distance exclusion in acquisition."""
        candidate = np.asarray(x, dtype=float).reshape(-1)
        if candidate.size != len(self.param_bounds):
            logger.warning(
                "Ignoring failed_X entry with wrong size: got %d dimensions, expected %d.",
                candidate.size,
                len(self.param_bounds),
            )
            return
        if candidate.size == 0 or not np.all(np.isfinite(candidate)):
            return
        for failed in self.failed_X:
            if np.linalg.norm(candidate - failed) <= 1e-10:
                return
        self.failed_X.append(candidate.copy())
        self.failed_reasons[tuple(candidate.tolist())] = reason

    def get_failed_x_radius_normalized(self) -> float:
        """Scale the failed-X exclusion radius from fitted GP ARD lengthscales."""
        normalized_lengthscales: List[float] = []
        bounds = np.asarray(self.param_bounds, dtype=float)
        widths = np.maximum(bounds[:, 1] - bounds[:, 0], 1e-12)

        for surrogate in self.optimizer.surrogates.values():
            if not getattr(surrogate, "_fitted", False):
                continue
            ard = surrogate.get_ard_lengthscales()
            for gp_label in ("gp_low", "gp_delta"):
                lengthscales = ard.get(gp_label)
                if lengthscales is None:
                    continue
                lengthscales = np.asarray(lengthscales, dtype=float).reshape(-1)
                if lengthscales.size != len(self.param_bounds):
                    continue
                standard_scale = getattr(surrogate.x_scaler, "scale_", None)
                if standard_scale is None:
                    continue
                standard_scale = np.asarray(standard_scale, dtype=float).reshape(-1)
                if standard_scale.size != len(self.param_bounds):
                    continue
                normalized_lengthscales.extend(
                    float(lengthscale * scale / width)
                    for lengthscale, scale, width in zip(
                        lengthscales,
                        standard_scale,
                        widths,
                    )
                    if np.isfinite(lengthscale)
                    and np.isfinite(scale)
                    and np.isfinite(width)
                    and lengthscale > 0.0
                    and scale > 0.0
                    and width > 0.0
                )

        if normalized_lengthscales:
            median_normalized_lengthscale = float(np.median(normalized_lengthscales))
            radius = median_normalized_lengthscale * FAILED_X_LENGTH_SCALE_FACTOR
            radius = float(np.clip(
                radius,
                FAILED_X_RADIUS_MIN_NORMALIZED,
                FAILED_X_RADIUS_MAX_NORMALIZED,
            ))
            logger.info(
                "failed_X radius=%.6g normalized units "
                "(median GP normalized lengthscale=%.6g, factor=%.3g, clamp=[%.3g, %.3g])",
                radius,
                median_normalized_lengthscale,
                FAILED_X_LENGTH_SCALE_FACTOR,
                FAILED_X_RADIUS_MIN_NORMALIZED,
                FAILED_X_RADIUS_MAX_NORMALIZED,
            )
            return radius

        logger.info(
            "failed_X radius=%.6g normalized units "
            "(fallback: no fitted GP lengthscales available)",
            FAILED_X_RADIUS_FALLBACK_NORMALIZED,
        )
        return FAILED_X_RADIUS_FALLBACK_NORMALIZED

    def is_failed_candidate(self, x: np.ndarray) -> bool:
        """Return True when x is within the failed-candidate exclusion radius."""
        if not self.failed_X or self.param_bounds is None:
            return False
        candidate = np.asarray(x, dtype=float).reshape(-1)
        if candidate.size != len(self.param_bounds) or not np.all(np.isfinite(candidate)):
            return True
        bounds = np.asarray(self.param_bounds, dtype=float)
        widths = np.maximum(bounds[:, 1] - bounds[:, 0], 1e-12)
        candidate_normalized = (candidate - bounds[:, 0]) / widths
        radius = self.get_failed_x_radius_normalized()
        for failed in self.failed_X:
            failed_normalized = (np.asarray(failed, dtype=float) - bounds[:, 0]) / widths
            if np.linalg.norm(candidate_normalized - failed_normalized) <= radius:
                return True
        return False

    def check_regression(self, window: int = 4, cl_drop_threshold: float = 0.15) -> bool:
        """
        Detect regression in HF campaign results across both primary metrics (L_D_max and CLmax).

        Returns True if:
        1. Monotone regression in L_D_max: ALL of the last `window` HF evaluations produced
           an L_D_max strictly below the best-so-far before that window, OR
        2. Monotone regression in CLmax: ALL of the last `window` evaluations produced
           a CLmax strictly below the best-so-far before that window, OR
        3. Severe drop in CLmax: The latest evaluation (or all recent evaluations) dropped by more
           than `cl_drop_threshold` (default 15%) relative to the best-so-far CLmax.

        Returns False when there is insufficient data (< window + 1 points) or recent
        results maintain or improve the baseline.

        Parameters
        ----------
        window : int
            Number of most-recent HF iterations to consider (default 4).
        cl_drop_threshold : float
            Fractional drop in CLmax from best_so_far that triggers a warning (default 0.15 = 15%).
        """
        if len(self._hf_history) < window + 1:
            return False

        prior = self._hf_history[:-window]
        recent = self._hf_history[-window:]
        latest = recent[-1]

        best_ld = max((h["L_D_max"] for h in prior if "L_D_max" in h and h["L_D_max"] is not None), default=-1e9)
        best_cl = max((h["CLmax"] for h in prior if "CLmax" in h and h["CLmax"] is not None), default=-1e9)

        latest_cl = latest.get("CLmax", 0.0)
        latest_ld = latest.get("L_D_max", 0.0)

        # If the latest evaluation is a new record on both objectives, no regression
        if latest_ld >= best_ld and latest_cl >= best_cl:
            return False

        ld_regressed = all(h.get("L_D_max", 0.0) < best_ld for h in recent)
        cl_regressed = all(h.get("CLmax", 0.0) < best_cl for h in recent)
        cl_severe_drop = (best_cl > 0) and ((best_cl - latest_cl) / best_cl > cl_drop_threshold)

        if ld_regressed or cl_regressed or cl_severe_drop:
            reasons = []
            if ld_regressed:
                reasons.append(f"L_D_max < best-so-far ({best_ld:.2f}) skozi {window} iteracij")
            if cl_regressed:
                reasons.append(f"CLmax < best-so-far ({best_cl:.3f}) skozi {window} iteracij")
            if cl_severe_drop:
                reasons.append(f"trenutni CLmax ({latest_cl:.3f}) je >{cl_drop_threshold*100:.0f}% pod best-so-far ({best_cl:.3f})")
            logger.warning(
                f"[Campaign] Regression guard sprožen: {'; '.join(reasons)}. "
                "Možen degenerate surrogate fit (preveri rho/kernel diagnostiko). "
                "Priporočam pavzo BO in dodatne LHS HF vzorce."
            )
            return True

        return False

    def export_best_wing(self, output_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
        """
        Identifies the best HF design and exports its geometry via OpenVSP.
        """
        hi_fi_obs = [obs for obs in self.optimizer._observations if obs.fidelity == FIDELITY_HIGH]
        if not hi_fi_obs:
            logger.warning("No high-fidelity results available for export.")
            return None

        # Find best by L/D, then Cl at the objective AoA
        best_obs = max(
            hi_fi_obs,
            key=lambda o: (
                o.y.get('L_D_max', -float('inf')),
                o.y.get('CLmax', o.y.get('Cl_at_objective_AoA', -float('inf'))),
            )
            if getattr(o, 'converged', True) else (-float('inf'), -float('inf'))
        )
        
        clmax = best_obs.y.get('CLmax', 0)
        ld = best_obs.y.get('L_D_max', 0)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        export_dir = output_dir or (Path("results") / "exports" / f"best_wing_{timestamp}")
        export_dir.mkdir(parents=True, exist_ok=True)
        
        stl_path = export_dir / "best_wing.stl"
        step_path = export_dir / "best_wing.step"
        
        logger.info(f"Exporting best wing: CLmax={clmax:.4f}, L/D={ld:.3f}")
        
        try:
            wing = build_wing_from_vector(best_obs.X, target_area=self.evaluator.target_area)
            # Use the existing utility but expect it to handle STEP if updated, 
            # or we manually call it if we need more control.
            # vsp_exporter.py already handles STEP by default when called without extra flags.
            stl_info = wing_to_stl(wing, stl_path, target_area=self.evaluator.target_area)
            if not stl_info:
                logger.error("Failed to generate wing STL/STEP via wing_to_stl.")
                return None
            
            # The wing_to_stl utility calls vsp_exporter.py which generates both STL and STEP 
            # in the same directory as the STL path.
            return {
                "clmax": float(clmax),
                "ld_max": float(ld),
                "design_vector": best_obs.X.tolist(),
                "stl_path": str(stl_path),
                "step_path": str(step_path),
                "iter": "best_of_campaign"
            }
        except Exception as e:
            logger.error(f"Failed to export best wing: {e}")
            return None

    def run_iteration(self, iter_idx: int, target_area: float) -> Optional[Dict[str, Any]]:
        """
        Runs a single BO iteration with adaptive acquisition.
        """
        from CFD_machine_learning import ACQUISITION_FNS
        
        # Compute monotonic iteration index to survive resumes
        existing_bo_iters = [
            int(row["iter"].split("-")[1]) for row in self.campaign_data 
            if isinstance(row.get("iter"), str) and row["iter"].startswith("bo-")
        ]
        true_iter_num = max(existing_bo_iters) + 1 if existing_bo_iters else 1
        self.current_true_iter = true_iter_num

        current_xi = self.get_current_xi()
        logger.info(f"Acquisition: EI with xi={current_xi:.4f} ({self.n_hf_completed}/{self.n_hf_total} HF completed)")
        
        def is_design_valid(x: np.ndarray) -> bool:
            if self.is_failed_candidate(x):
                return False
            if len(x) == 9:
                geometry_valid = is_relaxed_naca9_design(x, target_area=target_area)
            else:
                geometry_valid = is_physically_meaningful_design(x, target_area=target_area, param_bounds=self.param_bounds)
            if not geometry_valid:
                return False
            if getattr(self.evaluator, "min_cl", None) is not None:
                preds = self.optimizer.predict(np.asarray(x, dtype=float).reshape(1, -1))
                cl_pred = float(preds["CLmax"]["mean"][0])
                if not np.isfinite(cl_pred) or cl_pred < self.evaluator.min_cl:
                    return False
            return True

        guard_kwargs = {}
        if self.cokriging_guarded:
            from surrogate_guard import select_surrogate
            selected, decision = select_surrogate(self.optimizer.surrogates["L_D_max"])
            guard_kwargs["surrogate_overrides"] = {"L_D_max": selected}
            logger.info(
                "[GUARD] iteration=%d surrogate=%s rho=%.6g co_loo_rmse=%s hf_loo_rmse=%s spearman_lf_gp_prediction=%s reason=%s",
                true_iter_num, decision.surrogate_used, decision.rho,
                decision.cokriging_loo_rmse, decision.hf_only_loo_rmse,
                decision.spearman_lf_hf, decision.reason,
            )
            import csv
            guard_path = self.checkpoint_dir / f"{self.campaign_id}_guard_diagnostics.csv"
            with guard_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                if handle.tell() == 0:
                    writer.writerow(["iteration", "n_hf", "surrogate_used", "rho",
                                     "loo_rmse_cokriging", "loo_rmse_hf_only",
                                     "spearman_lf_gp_prediction_hf", "reason"])
                writer.writerow([true_iter_num, self.optimizer.surrogates["L_D_max"].n_high,
                                 decision.surrogate_used, decision.rho, decision.cokriging_loo_rmse,
                                 decision.hf_only_loo_rmse, decision.spearman_lf_hf, decision.reason])
                handle.flush()
                os.fsync(handle.fileno())
        # Suggest next sample
        next_x_raw = self.optimizer.suggest_next_sample(
            method="EI", 
            xi=current_xi,
            weights={
                "L_D_max": 1.0,
                "CLmax": 0.0,
                "alpha_stall": 0.0,
                "CL0": 0.0,
                "Cm_cruise": 0.0,
            },
            constraint_callback=is_design_valid,
            **guard_kwargs
        )
        
        # Candidate stabilization (optional, using previous observation if available)
        prev_hf = [obs for obs in self.optimizer._observations if obs.fidelity == FIDELITY_HIGH]
        if prev_hf:
            next_x_raw = conservative_candidate(next_x_raw, self.param_bounds, x_anchor=prev_hf[-1].X)

        # Execute evaluation
        x_final, res = evaluate_with_tweaks(self.evaluator, next_x_raw, self.param_bounds, FIDELITY_HIGH)
        if res is None:
            reason = getattr(self.evaluator, "last_failure_reason", None) or "HF evaluation failed"
            logger.error("  High-fidelity point marked failed: %s", reason)
            self.record_failed_hf_x(next_x_raw, reason)
            self.save_checkpoint()
        
        if res:
            self.n_hf_completed += 1
            metrics_dict = {m: np.array([res[m]]) for m in self.optimizer.metrics if res.get(m) is not None}
            
            # FIXED: Surrogate must be re-fit after EVERY new HF evaluation on the COMPLETE accumulated dataset
            # (optimizer.add_observations fits surrogates internally using fit=True on all accumulated data)
            self.optimizer.add_observations(x_final.reshape(1, -1), metrics_dict, fidelity=FIDELITY_HIGH)

            # [Fix 3] Record HF result in history for regression-guard
            self._hf_history.append({
                "CLmax":   float(res.get("CLmax", 0.0)),
                "L_D_max": float(res.get("L_D_max", 0.0)),
                "iter":    true_iter_num,
            })
            
            # FIXED: Get predictions and fitted rho for iteration diagnostics
            preds = self.optimizer.predict(x_final.reshape(1, -1))
            ld_mean = float(preds['L_D_max']['mean'][0])
            ld_std = float(preds['L_D_max']['std'][0])
            fitted_rho = float(self.optimizer.surrogates['L_D_max'].rho)
            
            # Find best observed HF value so far
            hi_fi_obs = [obs for obs in self.optimizer._observations if obs.fidelity == FIDELITY_HIGH]
            best_hf_val = max([o.y.get('L_D_max', -1e9) for o in hi_fi_obs]) if hi_fi_obs else -1e9
            
            # Compute acquisition value for logging
            acq_val = ACQUISITION_FNS["EI"](np.array([ld_mean]), np.array([ld_std]), best_hf_val, xi=current_xi)[0]

            # FIXED: Add per-iteration diagnostics logging to stdout
            logger.info("=" * 60)
            logger.info(f"BO ITERATION DIAGNOSTICS - ITERATION {true_iter_num}")
            logger.info(f"  Candidate design vector: {x_final.tolist()}")
            logger.info(f"  Surrogate prediction at candidate: L/D mean={ld_mean:.4f}, std={ld_std:.4f}")
            logger.info(f"  Actual HF objective value (L/D): {float(res.get('L_D_max', 0.0)):.4f}")
            logger.info(f"  Fitted rho value (L/D): {fitted_rho:.4f}")
            logger.info(f"  Acquisition value (EI): {acq_val:.4f}")
            logger.info(f"  Best observed HF value so far: {best_hf_val:.4f}")
            logger.info("=" * 60)

            # FIXED: Add per-iteration diagnostics logging to CSV
            try:
                csv_path = BASE_DIR / "bo_diagnostics.csv"
                headers = ["Iteration", "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", 
                           "Pred_Mean", "Pred_Std", "Actual_HF", "Fitted_Rho", "Acq_Val", "Best_HF_So_Far"]
                row = [true_iter_num] + x_final.tolist() + [ld_mean, ld_std, float(res.get("L_D_max", 0.0)), fitted_rho, acq_val, best_hf_val]
                
                import csv
                file_exists = csv_path.exists()
                with open(csv_path, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    if not file_exists:
                        writer.writerow(headers)
                    writer.writerow(row)
                logger.info(f"  Saved diagnostics row to {csv_path}")
            except Exception as csv_err:
                logger.error(f"  Failed to write diagnostics to CSV: {csv_err}")

            # Per-metric surrogate diagnostics (co-kriging status, rho, residuals)
            try:
                surrogate_csv_path = BASE_DIR / "bo_surrogate_diagnostics.csv"
                surrogate_headers = [
                    "iteration", "metric_name", "n_high", "n_low",
                    "cokriging_active", "rho", "residual_variance",
                ]
                surrogate_rows = []
                for metric_name, surrogate in self.optimizer.surrogates.items():
                    diag = surrogate.get_diagnostics()
                    surrogate_rows.append([
                        true_iter_num,
                        metric_name,
                        diag["n_high"],
                        diag["n_low"],
                        diag["cokriging_active"],
                        diag["rho"],
                        diag["residual_variance"],
                    ])
                    logger.info(
                        f"  Surrogate [{metric_name}]: n_high={diag['n_high']}, "
                        f"n_low={diag['n_low']}, cokriging_active={diag['cokriging_active']}, "
                        f"rho={diag['rho']:.4f}, "
                        f"residual_var={diag['residual_variance'] if diag['residual_variance'] is not None else 'N/A'}"
                    )

                import csv
                surrogate_file_exists = surrogate_csv_path.exists()
                with open(surrogate_csv_path, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    if not surrogate_file_exists:
                        writer.writerow(surrogate_headers)
                    writer.writerows(surrogate_rows)
                logger.info(f"  Saved surrogate diagnostics to {surrogate_csv_path}")
            except Exception as surrogate_csv_err:
                logger.error(f"  Failed to write surrogate diagnostics to CSV: {surrogate_csv_err}")

            # ----------------------------------------------------------------
            # Flatness diagnostics — run after every HF evaluation
            # ----------------------------------------------------------------
            try:
                flatness_csv = BASE_DIR / "bo_surrogate_diagnostics.csv"
                self._prev_pd_cache = self.optimizer.diagnose_surrogate_flatness(
                    baseline_x=x_final,
                    param_names=self.param_names,
                    param_bounds=self.param_bounds,
                    n_points=40,
                    ard_flag_multiplier=10.0,
                    csv_path=str(flatness_csv),
                    _prev_pd_cache=self._prev_pd_cache,
                )
            except Exception as flatness_err:
                logger.error(f"  diagnose_surrogate_flatness() failed: {flatness_err}")

            cl = float(res.get("CLmax", 0.0))
            cl_cd = float(res.get("L_D_max", 0.0))
            cd = float(res.get("CD", 0.0))

            # [Fix 3] Check for monotone regression and attach warning to result
            regression_warn = self.check_regression(window=4)
            if regression_warn:
                hi_fi_obs = [obs for obs in self.optimizer._observations
                             if obs.fidelity == FIDELITY_HIGH]
                best_so_far = max((o.y.get('L_D_max', -1e9) for o in hi_fi_obs), default=-1e9)
                logger.warning(
                    f"[Campaign] Zadnjih 4 HF iteracij ni izboljšalo best-so-far "
                    f"L/D ({best_so_far:.3f}). Možen degenerate surrogate fit "
                    "(preveri rho/kernel diagnostiko). Priporočam pavzo BO in "
                    "dodatne LHS HF vzorce."
                )

            iter_data = {
                "stage": "bo_iteration",
                "iter": f"bo-{true_iter_num}",
                "CL": cl,
                "CD": cd,
                "CL_CD": cl_cd,
                "stall_aoa": float(res.get("alpha_stall", 0.0)),
                "stall_detected": True,
                "objective_aoa_deg": self.objective_aoa_deg,
                "data_version": self.data_version,
                "profile": res.get("profile", self.profile_name),
                "debug": bool(res.get("debug", False)),
                "n_cells": res.get("n_cells"),
                "iterations": res.get("iterations", 0),
                "converged": bool(res.get("converged", False)),
                "stop_reason": res.get("stop_reason"),
                "spread": res.get("spread"),
                "ld_last": res.get("ld_last"),
                "convergence_mean_shift_limit": res.get("convergence_mean_shift_limit"),
                "convergence_range_cap": res.get("convergence_range_cap"),
                "convergence_hold_rows": res.get("convergence_hold_rows"),
                "convergence_window": res.get("convergence_window"),
                "shift": res.get("shift"),
                "range": res.get("range"),
                "final_shift": res.get("final_shift", res.get("shift")),
                "final_range": res.get("final_range", res.get("range")),
                "wall_time_s": res.get("wall_time_s"),
                "yplus_mean": res.get("yplus_mean"),
                "yplus_max": res.get("yplus_max"),
                "yplus_min": res.get("yplus_min"),
                "reynolds": res.get("reynolds"),
                "mean_chord": res.get("mean_chord"),
                "xi": current_xi,
                "regression_warning": regression_warn,  # [Fix 3]
            }
            self.campaign_data.append(iter_data)
            self.save_checkpoint()
            res["regression_warning"] = regression_warn  # [Fix 3] propagate to caller
            return res
        return None

    def save_checkpoint(self, path=None):
        """
        Serialises the campaign state to JSON.
        """
        try:
            # Extract data from optimizer
            lf_obs = [o for o in self.optimizer._observations if o.fidelity == FIDELITY_LOW]
            hf_obs = [o for o in self.optimizer._observations if o.fidelity == FIDELITY_HIGH]
            
            best_hf_clmax = -1e9
            best_hf_ld = -1e9
            best_hf_design_vector = []
            best_hf_iter_label = "none"
            
            # Find the best HF observation
            for i, obs in enumerate(hf_obs):
                ld = obs.y.get('L_D_max', -1e9)
                cl = obs.y.get('CLmax', -1e9)
                if ld > best_hf_ld:
                    best_hf_ld = ld
                    best_hf_clmax = cl
                    best_hf_design_vector = obs.X.tolist()
                    
            # Identify the matching iteration label from campaign_data
            for row in self.campaign_data:
                if abs(row.get('CL_CD', -1e9) - best_hf_ld) < 1e-6:
                    best_hf_iter_label = str(row.get('iter', f"hf-matching"))
                    break

            checkpoint = CampaignCheckpoint(
                campaign_id=self.campaign_id,
                created_at=getattr(self, '_created_at', datetime.now().isoformat()),
                last_updated=datetime.now().isoformat(),
                pipeline_version=self.pipeline_version,
                lf_X=[o.X.tolist() for o in lf_obs],
                lf_Y_clmax=[o.y.get('CLmax') for o in lf_obs],
                lf_Y_ld=[o.y.get('L_D_max') for o in lf_obs],
                hf_X=[o.X.tolist() for o in hf_obs],
                hf_Y_clmax=[o.y.get('CLmax') for o in hf_obs],
                hf_Y_ld=[o.y.get('L_D_max') for o in hf_obs],
                gp_params=self.optimizer.get_gp_params(),
                n_lf_completed=len(lf_obs),
                n_hf_completed=self.n_hf_completed,
                best_hf_clmax=float(best_hf_clmax),
                best_hf_ld=float(best_hf_ld),
                best_hf_design_vector=best_hf_design_vector,
                best_hf_iter_label=best_hf_iter_label,
                xi_current=self.get_current_xi(),
                iteration_log=self.campaign_data,
                data_version=self.data_version,
                profile=self.profile_name,
                mean_chord=self.profile_mean_chord,
                reynolds=self.profile_reynolds,
                objective_aoa_deg=self.objective_aoa_deg,
                cokriging_guarded=self.cokriging_guarded,
                lf_data_version=LF_DATA_VERSION,
                n_hf_init=self.n_hf_init,
                hf_init_seed=self.hf_init_seed,
                failed_X=[x.tolist() for x in self.failed_X],
                failed_reasons=[
                    {"x": x.tolist(), "reason": self.failed_reasons.get(tuple(x.tolist()), "HF evaluation failed")}
                    for x in self.failed_X
                ],
                lf_metric_values={
                    metric: [o.y.get(metric) for o in lf_obs]
                    for metric in self.optimizer.metrics
                },
                hf_metric_values={
                    metric: [o.y.get(metric) for o in hf_obs]
                    for metric in self.optimizer.metrics
                },
            )
            
            # Preserve original created_at
            if not hasattr(self, '_created_at'):
                self._created_at = checkpoint.created_at

            target_path = Path(path) if path else self.checkpoint_dir / f"{self.campaign_id}_latest.json"
            
            # Write latest
            with open(target_path, 'w') as f:
                json.dump(asdict(checkpoint), f, indent=2)
            
            # Write timestamped backup
            backup_path = self.checkpoint_dir / f"{self.campaign_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(backup_path, 'w') as f:
                json.dump(asdict(checkpoint), f, indent=2)
                
            logger.info(f"Checkpoint saved: {checkpoint.n_lf_completed} LF, {checkpoint.n_hf_completed} HF — {target_path}")
            return str(target_path)
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}", exc_info=True)
            return None

    def load_checkpoint(self, path, force_resume=False):
        """
        Loads campaign state from JSON and restores GP.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {path}")
            
        with open(path, 'r') as f:
            data = json.load(f)

        stored_lf_data_version = data.get("lf_data_version")
        if (
            stored_lf_data_version is not None
            and stored_lf_data_version != LF_DATA_VERSION
        ):
            raise ValueError(
                f"Refusing checkpoint with LF data_version={stored_lf_data_version!r}; "
                f"current LF data_version is {LF_DATA_VERSION!r}. "
                "Old inviscid-LF checkpoints must be recreated."
            )
        if stored_lf_data_version is None:
            complete_checkpoint_payload = all(
                key in data
                for key in (
                    "lf_X",
                    "lf_Y_clmax",
                    "lf_Y_ld",
                    "hf_X",
                    "hf_Y_clmax",
                    "hf_Y_ld",
                    "gp_params",
                )
            )
            if not complete_checkpoint_payload:
                raise ValueError(
                    "Refusing incomplete checkpoint without lf_data_version: "
                    f"current LF data_version is {LF_DATA_VERSION!r}. "
                    "Old inviscid-LF checkpoints must be recreated."
                )

        # Objective data version is intentionally not overridable.
        stored_data_version = data.get("data_version")
        if stored_data_version != self.data_version:
            raise ValueError(
                f"Refusing checkpoint with data_version={stored_data_version!r}; "
                f"current objective data_version is {self.data_version!r}."
            )
        stored_profile = data.get("profile")
        if stored_profile is not None and stored_profile != self.profile_name:
            raise ValueError(
                f"Refusing checkpoint with profile={stored_profile!r}; "
                f"current profile is {self.profile_name!r}. "
                "Use a checkpoint produced by the same COMPUTE_PROFILE."
            )
        if stored_profile is None and self.profile_name != "cluster":
            raise ValueError(
                "Refusing legacy checkpoint without profile metadata for "
                f"current profile={self.profile_name!r}; use a checkpoint "
                "produced by the same COMPUTE_PROFILE."
            )
        stored_aoa = data.get("objective_aoa_deg")
        if stored_aoa is None or not np.isclose(float(stored_aoa), self.objective_aoa_deg):
            raise ValueError(
                f"Refusing checkpoint with objective AoA={stored_aoa!r}; "
                f"current objective AoA is {self.objective_aoa_deg:.1f} deg."
            )

        # Version Check
        stored_version = data.get("pipeline_version", "unknown")
        if stored_version != self.pipeline_version:
            msg = f"Checkpoint was created with pipeline {stored_version}. Current pipeline is {self.pipeline_version}."
            if not force_resume:
                logger.error(msg)
                raise ValueError(msg)
            else:
                logger.warning(f"{msg} (Forcing resume anyway)")

        # Dimension Check
        n_params_current = len(self.param_bounds)
        if data.get("lf_X"):
            n_params_stored = len(data["lf_X"][0])
            if n_params_stored != n_params_current:
                raise ValueError(f"Dimension mismatch: Checkpoint has {n_params_stored}D designs, current campaign is {n_params_current}D.")

        # Restore Data
        lf_X = np.array(data["lf_X"])
        lf_Y = {"CLmax": np.array(data["lf_Y_clmax"]), "L_D_max": np.array(data["lf_Y_ld"])}
        
        hf_X = np.array(data["hf_X"])
        hf_Y = {"CLmax": np.array(data["hf_Y_clmax"]), "L_D_max": np.array(data["hf_Y_ld"])}

        lf_metric_values = data.get("lf_metric_values") or {}
        hf_metric_values = data.get("hf_metric_values") or {}
        for metric, values in lf_metric_values.items():
            try:
                metric_values = np.asarray(values, dtype=float).reshape(-1)
            except (TypeError, ValueError) as exc:
                logger.warning(
                    "Ignoring LF checkpoint metric %r because it could not be converted to floats: %s",
                    metric,
                    exc,
                )
                continue
            if not np.any(np.isfinite(metric_values)):
                continue
            non_finite_count = int(np.count_nonzero(~np.isfinite(metric_values)))
            if non_finite_count:
                logger.warning(
                    "LF checkpoint metric %r has %d non-finite value(s); "
                    "preserving existing checkpoint filtering behaviour.",
                    metric,
                    non_finite_count,
                )
            lf_Y[metric] = metric_values
        for metric, values in hf_metric_values.items():
            try:
                metric_values = np.asarray(values, dtype=float).reshape(-1)
            except (TypeError, ValueError) as exc:
                logger.warning(
                    "Ignoring HF checkpoint metric %r because it could not be converted to floats: %s",
                    metric,
                    exc,
                )
                continue
            if not np.any(np.isfinite(metric_values)):
                continue
            non_finite_count = int(np.count_nonzero(~np.isfinite(metric_values)))
            if non_finite_count:
                logger.warning(
                    "HF checkpoint metric %r has %d non-finite value(s); "
                    "preserving existing checkpoint filtering behaviour.",
                    metric,
                    non_finite_count,
                )
            hf_Y[metric] = metric_values

        lf_valid = np.isfinite(lf_Y["CLmax"]) & np.isfinite(lf_Y["L_D_max"])
        hf_valid = np.isfinite(hf_Y["CLmax"]) & np.isfinite(hf_Y["L_D_max"])
        lf_X = lf_X[lf_valid] if lf_X.size else lf_X
        hf_X = hf_X[hf_valid] if hf_X.size else hf_X
        lf_Y = {m: vals[lf_valid] for m, vals in lf_Y.items()}
        hf_Y = {m: vals[hf_valid] for m, vals in hf_Y.items()}
        
        # We need to reconstruct Observation objects and surrogates
        # simplest way is to use add_observations but we should be careful not to trigger full fit until we set params
        self.optimizer._observations = []
        self.optimizer.add_observations(lf_X, lf_Y, fidelity=FIDELITY_LOW, fit=False)
        self.optimizer.add_observations(hf_X, hf_Y, fidelity=FIDELITY_HIGH, fit=False)
        restored_lf_count = sum(
            observation.fidelity == FIDELITY_LOW
            for observation in self.optimizer._observations
        )
        restored_hf_count = sum(
            observation.fidelity == FIDELITY_HIGH
            for observation in self.optimizer._observations
        )
        if restored_lf_count != len(lf_X):
            logger.warning(
                "Checkpoint LF restore appended %d observations but %d finite LF rows were available.",
                restored_lf_count,
                len(lf_X),
            )
        if restored_hf_count != len(hf_X):
            logger.warning(
                "Checkpoint HF restore appended %d observations but %d finite HF rows were available.",
                restored_hf_count,
                len(hf_X),
            )
        
        # Restore GP Params (Warm Start)
        self.optimizer.set_gp_params(data["gp_params"])
        for m in self.optimizer.metrics:
            surrogate = self.optimizer.surrogates[m]

            # Restore the exact serialized posterior hyperparameters.  Fitting
            # warm state again can slightly perturb kernel theta and then changes
            # acquisition samples even when training X/y and JSON floats are exact.
            state = data["gp_params"].get(m, {})
            low_theta = state.get("gp_low_theta")
            if low_theta is not None and surrogate.gp_low is not None:
                theta = np.asarray(low_theta, dtype=float)
                surrogate.gp_low.optimizer = None
                if hasattr(surrogate.gp_low.kernel, "clone_with_theta"):
                    surrogate.gp_low.kernel = surrogate.gp_low.kernel.clone_with_theta(theta)
                else:
                    surrogate.gp_low.kernel.theta = theta
            delta_theta = state.get("gp_delta_theta")
            if delta_theta is not None and surrogate.gp_delta is not None:
                theta = np.asarray(delta_theta, dtype=float)
                surrogate.gp_delta.optimizer = None
                if hasattr(surrogate.gp_delta.kernel, "clone_with_theta"):
                    surrogate.gp_delta.kernel = surrogate.gp_delta.kernel.clone_with_theta(theta)
                else:
                    surrogate.gp_delta.kernel.theta = theta

            surrogate.fit()
            surrogate.rho = float(state.get("rho", surrogate.rho))
            surrogate.cokriging_active = bool(
                state.get("cokriging_active", surrogate.cokriging_active)
            )
            if low_theta is not None and hasattr(surrogate.gp_low, "kernel_"):
                theta = np.asarray(low_theta, dtype=float)
                surrogate.gp_low.kernel_.theta = theta
            if delta_theta is not None and surrogate.gp_delta is not None and hasattr(surrogate.gp_delta, "kernel_"):
                theta = np.asarray(delta_theta, dtype=float)
                surrogate.gp_delta.kernel_.theta = theta
            if surrogate.X_low is not None and surrogate.y_low is not None:
                surrogate._fitted = True
            else:
                surrogate._fitted = False
            
        # Restore State
        self.campaign_id = data["campaign_id"]
        self.n_hf_completed = data["n_hf_completed"]
        self.campaign_data = data["iteration_log"]
        self.cokriging_guarded = data.get("cokriging_guarded", self.cokriging_guarded)
        self.n_hf_init = int(data.get("n_hf_init", self.n_hf_init))
        self.hf_init_seed = int(data.get("hf_init_seed", self.hf_init_seed))
        self._created_at = data["created_at"]
        failed_entries = data.get("failed_X", [])
        if failed_entries is None:
            failed_entries = []
        restored_failed_X: List[np.ndarray] = []
        for index, x in enumerate(failed_entries):
            try:
                candidate = np.asarray(x, dtype=float).reshape(-1)
            except (TypeError, ValueError) as exc:
                logger.warning(
                    "Ignoring failed_X[%d] with non-numeric value on checkpoint load: %r (%s)",
                    index,
                    x,
                    exc,
                )
                continue
            if candidate.size != len(self.param_bounds):
                logger.warning(
                    "Ignoring failed_X[%d] with wrong size on checkpoint load: "
                    "got %d dimensions, expected %d.",
                    index,
                    candidate.size,
                    len(self.param_bounds),
                )
                continue
            if not np.all(np.isfinite(candidate)):
                logger.warning(
                    "Ignoring failed_X[%d] with non-finite values on checkpoint load.",
                    index,
                )
                continue
            restored_failed_X.append(candidate)
        self.failed_X = restored_failed_X
        self.failed_reasons = {}
        restored_failed_reasons = data.get("failed_reasons") or []
        if isinstance(restored_failed_reasons, list):
            for entry in restored_failed_reasons:
                if not isinstance(entry, dict):
                    continue
                try:
                    reason_x = np.asarray(entry.get("x"), dtype=float).reshape(-1)
                    reason = str(entry.get("reason") or "HF evaluation failed")
                except (TypeError, ValueError):
                    continue
                if reason_x.size == len(self.param_bounds) and np.all(np.isfinite(reason_x)):
                    self.failed_reasons[tuple(reason_x.tolist())] = reason
        
        best_ld = data.get("best_hf_ld", data.get("best_hf_clmax", -1e9))
        logger.info(
            f"Resumed from checkpoint: {restored_lf_count} LF, {restored_hf_count} HF, "
            f"best L/D={float(best_ld):.4f}"
        )
        return True

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Multi-Fidelity Wing Optimization Campaign")
    parser.add_argument("--mode", choices=["local", "cluster"], default="local",
                        help="Execution mode: 'local' (WSL) or 'cluster' (HPC/SLURM)")
    parser.add_argument("--compute-profile", choices=["cluster", "local", "local_debug"],
                        default=None,
                        help="Compute profile (explicit value overrides COMPUTE_PROFILE)")
    parser.add_argument("--n-low", type=int, default=10, help="Number of low-fidelity DOE samples")
    parser.add_argument("--n-iter", type=int, default=5, help="Number of BO iterations")
    parser.add_argument("--n-hf-init", type=int, default=DEFAULT_N_HF_INIT,
                        help="Number of space-filling high-fidelity initial points")
    parser.add_argument("--hf-init-seed", type=int, default=DEFAULT_HF_INIT_SEED,
                        help="Seed for deterministic high-fidelity initial design")
    parser.add_argument("--target-area", type=float, default=0.3, help="Target wing area (m^2)")
    parser.add_argument("--bound-fraction", type=float, default=None,
                        help="Bound fraction override (overrides baseline.yaml setting). Example: --bound-fraction 0.15")
    parser.add_argument("--cluster-node", type=str, default=DEFAULT_CLUSTER_CONFIG["node_list"],
                        help="Pin SLURM jobs to a specific node (e.g. hpc-core-16)")
    parser.add_argument("--cluster-cores", type=int, default=16,
                        help="Number of cores per SLURM job (default: 16)")
    parser.add_argument("--solver", type=str, default="simpleFoam",
                        help="OpenFOAM solver command for cluster (e.g. simpleFoam, foamRun)")
    parser.add_argument("--objective-aoa", type=float, default=OBJECTIVE_AOA_DEG,
                        help="Fixed objective angle of attack in degrees (both LF and HF)")
    parser.add_argument("--min-cl", type=float, default=None,
                        help="Optional minimum Cl constraint at the objective AoA")
    parser.add_argument("--cokriging-guarded", action="store_true",
                        help="Use HF-only L/D predictions when co-kriging fails the LOO guard")
    args = parser.parse_args()

    cluster_cfg = None
    if args.mode == "cluster":
        cluster_cfg = dict(DEFAULT_CLUSTER_CONFIG)
        cluster_cfg["node_list"] = args.cluster_node
        cluster_cfg["n_cores"] = args.cluster_cores
        cluster_cfg["solver_cmd"] = args.solver
        logger.info(f"Cluster mode: {cluster_cfg['hostname']} | solver={args.solver} | cores={args.cluster_cores}")

    if args.bound_fraction is not None:
        logger.info(f"Bound fraction override: {args.bound_fraction:.2%}")

    run_optimization(
        n_low=args.n_low,
        n_iter=args.n_iter,
        target_area=args.target_area,
        execution_mode=args.mode,
        cluster_config=cluster_cfg,
        bound_fraction_override=args.bound_fraction,
        compute_profile=args.compute_profile,
        objective_aoa_deg=args.objective_aoa,
        min_cl=args.min_cl,
        cokriging_guarded=args.cokriging_guarded,
        n_hf_init=args.n_hf_init,
        hf_init_seed=args.hf_init_seed,
    )
