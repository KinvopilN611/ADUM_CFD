"""
mf_optim.py
===========
NiceGUI page for the Multi-Fidelity Bayesian Optimization campaign.
Ported from app/app.py (`mode == "Multi-Fi Optimization"`).

Route:  /mf_optim
Called: mf_optim.render()   (from nicegui_app.py @ui.page handler)

Architecture
------------
- MFOptimState         — all form values, persisted to mf_optim_state.json
- run_campaign_task()  — sync worker dispatched via run.io_bound()
- render()             — 4-step ui.stepper wizard + live results panel

Progress updates
----------------
A ui.timer polls `results/checkpoints/*_latest.json` every 3 s while the
campaign is running.  The campaign writes checkpoints automatically after
every HF evaluation (MultiFidelityCampaign.save_checkpoint() called inside
run_iteration()).

Dry-run / synthetic mode
-------------------------
When state.use_synthetic is True, MultiFidelityEvaluator is replaced by
SyntheticSolverAdapter (Forrester 1-D benchmark) — no real CFD required.
The BO loop runs in seconds, ideal for UI testing.
"""

from __future__ import annotations

import csv
import inspect
import json
import os
import queue
import sys
import time
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from nicegui import app as ng_app
from nicegui import run, ui

# ---------------------------------------------------------------------------
# Path bootstrap — mirror nicegui_app.py
# ---------------------------------------------------------------------------
_app_dir = Path(__file__).resolve().parent.parent          # …/app
_root_dir = _app_dir.parent                                # …/Code
for _p in [str(_root_dir), str(_root_dir / "modules"), str(_app_dir)]:
    if _p not in sys.path:
        sys.path.append(_p)

# ---------------------------------------------------------------------------
# Pure-pipeline imports (unchanged from Streamlit version)
# ---------------------------------------------------------------------------
from CFD_machine_learning import FIDELITY_HIGH, FIDELITY_LOW, WingOptimizer
from multi_fidelity_campaign import (
    AVL_PATH,
    DEFAULT_CLUSTER_CONFIG,
    DEFAULT_HF_INIT_SEED,
    DEFAULT_N_HF_INIT,
    XFOIL_CONFIG,
    MultiFidelityCampaign,
    MultiFidelityEvaluator,
    evaluate_with_tweaks,
    get_conservative_bounds,
    plot_sensitivity_analysis,
    run_hf_initial_phase,
)
try:
    from multi_fidelity_campaign import build_sensitivity_dashboard_figure
except ImportError:
    build_sensitivity_dashboard_figure = None
from modules.openfoam_runner.case_generator import (
    MeshConfig,
    compute_first_layer_thickness,
)
from modules.openfoam_runner.compute_profiles import get_compute_profile
from synthetic_benchmark import SyntheticSolverAdapter

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
STATE_FILE = str(_root_dir / "mf_optim_state.json")
CHECKPOINT_DIR = _root_dir / "results" / "checkpoints"
RESULTS_DIR = _root_dir / "results" / "campaign_results"
DIAGNOSTICS_CSV = RESULTS_DIR / "bo_diagnostics.csv"
RESULT_HISTORY_FILE = RESULTS_DIR / "mf_optim_history.json"
PARAM_NAMES: List[str] = [
    "semi_span", "taper", "twist_tip", "sweep",
    "root_tc", "root_mc", "root_mcp", "tip_tc", "tip_mc",
]
N_PARAMS = 9
DEFAULT_NACA_PROFILES = {"root": "2312", "tip": "1310"}
TARGET_AREA_DEFAULT = 0.3  # m²


def _compute_profile_name_for_ui_execution_mode(execution_mode: str) -> str:
    """Map a UI execution mode to the explicit compute profile passed to the evaluator."""
    mode = str(execution_mode).strip().lower()
    if mode == "local":
        return "local"
    if mode == "cluster":
        return "cluster"
    raise ValueError(f"Unknown UI execution mode: {execution_mode!r}")


def _parse_naca4_code(code: str) -> Tuple[float, float, float]:
    code = str(code).strip()
    if len(code) != 4 or not code.isdigit():
        raise ValueError("NACA code must contain exactly four digits.")
    camber_digit, position_digit = int(code[0]), int(code[1])
    thickness_digits = int(code[2:])
    if camber_digit and position_digit == 0:
        raise ValueError("Cambered NACA profiles need a non-zero camber-position digit.")
    if not camber_digit and position_digit != 0:
        raise ValueError("Symmetric NACA 00xx profiles must have zero in the camber-position digit.")
    if camber_digit > 8 or (camber_digit and position_digit > 8):
        raise ValueError("Supported NACA profiles allow up to 8% camber at 80% chord.")
    if thickness_digits == 0:
        raise ValueError("NACA profile thickness must be greater than zero.")
    if thickness_digits > 20:
        raise ValueError("Supported NACA profiles allow at most 20% thickness.")
    camber = camber_digit / 100.0
    position = position_digit / 10.0 if camber_digit else 0.0
    thickness = thickness_digits / 100.0
    return camber, position, thickness


def _naca_profile_vector_values(profiles: Dict[str, str]) -> Tuple[float, ...]:
    root_m, root_p, root_t = _parse_naca4_code(profiles["root"])
    tip_m, tip_p, tip_t = _parse_naca4_code(profiles["tip"])
    if tip_t > 0.18:
        raise ValueError("Tip NACA thickness must not exceed 18%.")
    if root_m and tip_m and root_p != tip_p:
        raise ValueError("Cambered root and tip profiles must use the same second NACA digit.")
    shared_position = root_p if root_m else tip_p
    return root_t, root_m, shared_position, tip_t, tip_m


def _checkpoint_matches_naca_profiles(
    checkpoint_data: Dict[str, Any], profiles: Dict[str, str]
) -> bool:
    designs = (checkpoint_data.get("lf_X") or []) + (checkpoint_data.get("hf_X") or [])
    profile_metadata = checkpoint_data.get("naca_profiles")
    if profile_metadata is not None and profile_metadata != profiles:
        return False
    expected = _naca_profile_vector_values(profiles)
    return all(
        len(design) == N_PARAMS
        and np.allclose(design[4:], expected, rtol=0.0, atol=1e-10)
        for design in designs
    )


def _build_naca_profiles_figure(
    profiles: Dict[str, str], te_thickness_coefficient: float = -0.1015
):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from xflr5_integration.parametric_wing import NACA4Airfoil

    figure = make_subplots(rows=1, cols=2, subplot_titles=[
        f"Root · NACA {profiles['root']}", f"Tip · NACA {profiles['tip']}",
    ], horizontal_spacing=0.12)
    for column, role in enumerate(("root", "tip"), start=1):
        camber, position, thickness = _parse_naca4_code(profiles[role])
        x, y = NACA4Airfoil(
            m=camber,
            p=position,
            t=thickness,
            te_thickness_coefficient=te_thickness_coefficient,
        ).compute_coords(151)
        figure.add_trace(go.Scatter(
            x=x, y=y, mode="lines", fill="toself",
            line=dict(color="#0369a1" if role == "root" else "#c2410c", width=2),
            fillcolor="rgba(3,105,161,0.12)" if role == "root" else "rgba(194,65,12,0.12)",
            name=f"{role.title()} NACA {profiles[role]}",
        ), row=1, col=column)
        figure.update_xaxes(title_text="Chord / c", range=[-0.04, 1.04], row=1, col=column)
        figure.update_yaxes(title_text="Thickness / c", scaleanchor=f"x{column}", scaleratio=1, row=1, col=column)
    figure.update_layout(
        title="Selected airfoil sections", template="plotly_white", height=360,
        margin=dict(t=70, b=35, l=45, r=20), showlegend=False,
    )
    return figure


# Module-level flag — set True while run_campaign_task is active in the thread pool
_campaign_running: bool = False


# ===========================================================================
# State
# ===========================================================================

class MFOptimState:
    """
    All persisted form values for the MF Optimization page.
    Mirrors the pattern established by AoASweepState in aoa_sweep.py.
    """

    # ---- defaults ----------------------------------------------------------
    def __init__(self):
        # Campaign parameters
        self.n_low: int = 10
        self.n_iter: int = 5
        self.hf_budget: int = 50
        self.n_hf_init: int = DEFAULT_N_HF_INIT
        self.hf_init_seed: int = DEFAULT_HF_INIT_SEED
        self.xi_start: float = 0.15
        self.xi_end: float = 0.01
        self.freestream_velocity: float = 30.0
        self.target_area: float = TARGET_AREA_DEFAULT
        self.mean_chord: float = 0.2
        self.y_plus_target: float = 1.0

        # UI-only editable view of the 9D design-space bounds.
        # This is intentionally a presentation/persistence layer only; it does not
        # change the optimizer's runtime bounds unless a separate explicit apply step is added.
        self.design_bounds: Dict[str, Dict[str, float]] = {
            "semi_span": {"min": 0.575, "max": 1.05},
            "taper_ratio": {"min": 0.35, "max": 0.60},
            "twist_tip": {"min": -6.0, "max": -2.0},
            "sweep_LE": {"min": -10.0, "max": 15.0},
            "root_tc": {"min": 0.10, "max": 0.18},
            "root_max_camber": {"min": 0.00, "max": 0.05},
            "root_camber_pos": {"min": 0.30, "max": 0.60},
            "tip_tc": {"min": 0.08, "max": 0.14},
            "tip_max_camber": {"min": 0.00, "max": 0.05},
        }
        self.naca_profiles: Dict[str, str] = DEFAULT_NACA_PROFILES.copy()
        self.te_thickness_coefficient: float = -0.1015

        # Dry-run toggle
        self.use_synthetic: bool = False

        # Execution mode
        self.execution_mode: str = "cluster"  # "local" | "cluster"

        # Cluster auth
        self.ssh_auth_mode: str = "SSH Key"  # "SSH Key" | "Password"
        self.cluster_hostname: str = DEFAULT_CLUSTER_CONFIG["hostname"]
        self.cluster_username: str = DEFAULT_CLUSTER_CONFIG["username"]
        self.cluster_remote_base: str = DEFAULT_CLUSTER_CONFIG["remote_base_dir"]
        self.cluster_solver_cmd: str = DEFAULT_CLUSTER_CONFIG["solver_cmd"]
        self.cluster_node_list: str = DEFAULT_CLUSTER_CONFIG.get("node_list", "hpc-core-15")
        self.ssh_key_path: str = DEFAULT_CLUSTER_CONFIG.get("ssh_key_path", "")
        self.ssh_password: str = ""

        # Tool paths
        self.avl_path: str = AVL_PATH
        self.xfoil_path: str = XFOIL_CONFIG.get("binary_path", "")

        # Solver / work dir
        self.of_work_dir: str = str(_root_dir / "results" / "of_runs")
        self.n_cores: int = 16
        self.of_end_time: int = 500

        self.y_plus_target: float = 1.0

        # Mesh config (as flat dict → reconstructed to MeshConfig on use)
        self.mesh: Dict[str, Any] = asdict(MeshConfig())
        self.mesh["y_plus_target"] = self.y_plus_target
        self.mesh_config_version: int = 1
        self._ensure_mesh_defaults()

        # Checkpoint resume
        self.checkpoint_path: str = ""  # empty → start fresh

        # Job status
        self.job_status: str = "idle"  # "idle" | "running" | "completed" | "failed"
        self.campaign_id: str = ""

        self.load()

    # ---- persistence -------------------------------------------------------
    def _ensure_mesh_defaults(self):
        defaults = asdict(MeshConfig())
        defaults["y_plus_target"] = float(getattr(self, "y_plus_target", 1.0))
        if not isinstance(self.mesh, dict):
            self.mesh = {}
        for key, value in defaults.items():
            self.mesh.setdefault(key, value)

        if getattr(self, "y_plus_target", 0.0) <= 0:
            self.y_plus_target = 1.0
        self._refresh_layer_thicknesses()

    def _refresh_layer_thicknesses(self) -> Dict[str, Any]:
        mean_chord = float(getattr(self, "mean_chord", 0.2) or 0.2)
        if mean_chord <= 0:
            mean_chord = 0.2
        nu = 1.5e-5
        first_layer = compute_first_layer_thickness(
            y_plus_target=float(self.y_plus_target),
            freestream_velocity=float(self.freestream_velocity),
            mean_chord=mean_chord,
            kinematic_viscosity=nu,
        )
        first = float(first_layer["y1_m"])
        layers = int(self.mesh["n_surface_layers"])
        growth = float(self.mesh["expansion_ratio"])
        self.mesh["first_layer_thickness"] = first
        self.mesh["min_thickness"] = first * 0.1
        self.mesh["final_layer_thickness"] = first * growth ** max(layers - 1, 0)
        return first_layer

    def set_mesh_value(self, key: str, value: Any):
        if not isinstance(self.mesh, dict):
            self.mesh = {}
        self.mesh[key] = value
        self.save()

    def set_design_bound_value(self, name: str, bound: str, value: float):
        if not isinstance(self.design_bounds, dict):
            self.design_bounds = {}
        bucket = self.design_bounds.setdefault(name, {"min": 0.0, "max": 1.0})
        if bound not in {"min", "max"}:
            raise ValueError(f"Invalid bound key: {bound}")
        bucket[bound] = float(value)

        if name == "semi_span":
            min_span = float(np.sqrt(4.0 * max(self.target_area, 1e-6)) / 2.0) * 1.05
            bucket["min"] = max(bucket["min"], min_span)
            bucket["max"] = max(bucket["max"], bucket["min"] + 1e-6)

        if bucket["min"] >= bucket["max"]:
            bucket["max"] = float(bucket["min"] + 1e-6)
        self.save()

    def set_naca_profile(self, role: str, code: str):
        if role not in {"root", "tip"}:
            raise ValueError(f"Unknown NACA profile role: {role}")
        _parse_naca4_code(code)
        profiles = {**self.naca_profiles, role: str(code).strip()}
        _naca_profile_vector_values(profiles)
        self.naca_profiles = profiles
        self.save()

    def _sanitize_design_bounds(self):
        """Clamp persisted UI bounds to valid geometry-safe ranges."""
        defaults = {
            "semi_span": {"min": 0.75, "max": 1.05},
            "taper_ratio": {"min": 0.35, "max": 0.60},
            "twist_tip": {"min": -6.0, "max": -2.0},
            "sweep_LE": {"min": -10.0, "max": 15.0},
            "root_tc": {"min": 0.10, "max": 0.18},
            "root_max_camber": {"min": 0.00, "max": 0.05},
            "root_camber_pos": {"min": 0.30, "max": 0.60},
            "tip_tc": {"min": 0.08, "max": 0.14},
            "tip_max_camber": {"min": 0.00, "max": 0.05},
        }
        if not isinstance(self.design_bounds, dict):
            self.design_bounds = {}

        min_span = float(np.sqrt(4.0 * max(self.target_area, 1e-6)) / 2.0) * 1.05
        for name, bound in defaults.items():
            bucket = self.design_bounds.setdefault(name, bound.copy())
            if not isinstance(bucket, dict):
                bucket = bound.copy()
            low = float(bucket.get("min", bound["min"]))
            high = float(bucket.get("max", bound["max"]))
            if name == "semi_span":
                low = max(low, min_span)
            if name in {"taper_ratio"}:
                low = max(low, 0.35)
                high = min(high, 0.60)
            if name in {"twist_tip"}:
                low = min(low, -2.0)
                high = max(high, -6.0)
            if low >= high:
                high = low + 1e-6
            bucket["min"] = low
            bucket["max"] = high
            self.design_bounds[name] = bucket

    def runtime_param_bounds(self) -> List[Tuple[float, float]]:
        """Return the actual 9D optimizer bounds derived from the editable UI values."""
        self._sanitize_design_bounds()
        mapping = {
            "semi_span": "semi_span",
            "taper": "taper_ratio",
            "twist_tip": "twist_tip",
            "sweep": "sweep_LE",
            "root_tc": "root_tc",
            "root_mc": "root_max_camber",
            "root_mcp": "root_camber_pos",
            "tip_tc": "tip_tc",
            "tip_mc": "tip_max_camber",
        }
        bounds: List[Tuple[float, float]] = []
        for actual_name in [
            "semi_span",
            "taper",
            "twist_tip",
            "sweep",
            "root_tc",
            "root_mc",
            "root_mcp",
            "tip_tc",
            "tip_mc",
        ]:
            source = mapping[actual_name]
            value = self.design_bounds.get(source, {"min": 0.0, "max": 1.0})
            low = float(value.get("min", 0.0))
            high = float(value.get("max", 1.0))
            if low >= high:
                high = low + 1e-6
            bounds.append((low, high))
        bounds[4:] = [(value, value) for value in _naca_profile_vector_values(self.naca_profiles)]
        return bounds

    def save(self):
        try:
            self._ensure_mesh_defaults()
            self.update_boundary_layer_from_y_plus()
            with open(STATE_FILE, "w") as f:
                json.dump(self.__dict__, f, indent=2)
        except Exception as e:
            print(f"[MFOptimState] Failed to save: {e}")

    def load(self):
        if not os.path.exists(STATE_FILE):
            self._ensure_mesh_defaults()
            return
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
            old_mesh_config = int(data.get("mesh_config_version", 0)) < 1
            for k, v in data.items():
                if hasattr(self, k):
                    setattr(self, k, v)
            self.te_thickness_coefficient = min(
                -0.1015, max(-0.1036, float(self.te_thickness_coefficient))
            )
            if isinstance(self.mesh, dict):
                for legacy_key, current_key in (
                    ("ref_min", "surface_level_min"),
                    ("ref_max", "surface_level_max"),
                    ("ref_feature", "feature_level"),
                ):
                    if legacy_key in self.mesh:
                        legacy_value = self.mesh.pop(legacy_key)
                        if current_key not in self.mesh and legacy_value is not None:
                            self.mesh[current_key] = legacy_value
            if old_mesh_config and isinstance(self.mesh, dict):
                defaults = asdict(MeshConfig())
                legacy_defaults = {
                    "background_x": 96,
                    "background_y": 40,
                    "background_z": 48,
                    "surface_level_min": 3,
                    "surface_level_max": 5,
                    "feature_level": 4,
                    "max_local_cells": 500_000,
                    "max_global_cells": 8_000_000,
                    "n_cells_between_levels": 2,
                    "n_surface_layers": 5,
                    "expansion_ratio": 1.2,
                    "feature_angle": 150.0,
                }
                for key, legacy_value in legacy_defaults.items():
                    if self.mesh.get(key) == legacy_value:
                        self.mesh[key] = defaults[key]
                for key in (
                    "n_surface_layers", "expansion_ratio", "min_thickness",
                    "final_layer_thickness", "n_relax_iter", "n_layer_iter",
                    "n_relaxed_iter_layers",
                ):
                    self.mesh[key] = defaults[key]
            if int(data.get("mesh_config_version", 0)) < 2 and isinstance(self.mesh, dict):
                # Replace persisted defaults of the previous release; user-customised values are kept.
                new_defaults = asdict(MeshConfig())
                previous_defaults = {
                    "feature_angle": 150.0, "n_relax_iter": 50, "n_layer_iter": 50,
                    "max_face_thickness_ratio": 0.5, "max_thick_to_medial_ratio": 0.3,
                    "max_near_wall_ratio_cap": 250.0, "min_tet_quality": 1e-30,
                }
                for key, old_value in previous_defaults.items():
                    if self.mesh.get(key, old_value) == old_value:
                        self.mesh[key] = new_defaults[key]
            self.mesh_config_version = 2
            if int(data.get("mesh_config_version", 0)) < 3 and isinstance(self.mesh, dict):
                if self.mesh.get("max_final_cells") == 4_000_000:
                    self.mesh["max_final_cells"] = MeshConfig().max_final_cells
            self.mesh_config_version = 3
            if int(data.get("mesh_config_version", 0)) < 4 and isinstance(self.mesh, dict):
                # 20 layers at 1.2 are 2.5 mm thick, thicker than the level-5 wall cell
                if self.mesh.get("expansion_ratio") == 1.2:
                    self.mesh["expansion_ratio"] = MeshConfig().expansion_ratio
                    first = float(self.mesh.get("first_layer_thickness", MeshConfig().first_layer_thickness))
                    layers = int(self.mesh.get("n_surface_layers", MeshConfig().n_surface_layers))
                    self.mesh["final_layer_thickness"] = first * self.mesh["expansion_ratio"] ** max(layers - 1, 0)
            self.mesh_config_version = 4
            if int(data.get("mesh_config_version", 0)) < 5 and isinstance(self.mesh, dict):
                # remesh-on-hard-cap became the default; the old persisted default was False
                if self.mesh.get("allow_remesh_on_cap_exceeded") is False:
                    self.mesh["allow_remesh_on_cap_exceeded"] = True
            self.mesh_config_version = 5
            if int(data.get("mesh_config_version", 0)) < 6 and isinstance(self.mesh, dict):
                # layer-robustness defaults changed; user-customised values are kept
                new_defaults = asdict(MeshConfig())
                previous_defaults = {
                    "n_layer_iter": 230, "n_relax_iter": 110, "n_smooth_surface_normals": 10,
                    "n_smooth_thickness": 10, "max_thick_to_medial_ratio": 0.4,
                    "n_solve_iter": 50, "n_feature_snap_iter": 10, "implicit_feature_snap": False,
                }
                for key, old_value in previous_defaults.items():
                    if self.mesh.get(key, old_value) == old_value:
                        self.mesh[key] = new_defaults[key]
            self.mesh_config_version = 6
            if not isinstance(self.naca_profiles, dict):
                self.naca_profiles = DEFAULT_NACA_PROFILES.copy()
            for role in ("root", "tip"):
                try:
                    _parse_naca4_code(self.naca_profiles.get(role, DEFAULT_NACA_PROFILES[role]))
                except ValueError:
                    self.naca_profiles[role] = DEFAULT_NACA_PROFILES[role]
            try:
                _naca_profile_vector_values(self.naca_profiles)
            except ValueError:
                self.naca_profiles = DEFAULT_NACA_PROFILES.copy()
            self._sanitize_design_bounds()
            if isinstance(self.mesh, dict):
                self._ensure_mesh_defaults()
                self.update_boundary_layer_from_y_plus()
            else:
                self.mesh = {}
                self._ensure_mesh_defaults()
                self.update_boundary_layer_from_y_plus()
            if getattr(self, "freestream_velocity", 0.0) <= 0:
                self.freestream_velocity = 30.0
        except Exception as e:
            print(f"[MFOptimState] Failed to load: {e}")
            self._ensure_mesh_defaults()

    # ---- helpers -----------------------------------------------------------
    def update_boundary_layer_from_y_plus(self) -> Dict[str, Any]:
        """Recompute absolute layer thicknesses while preserving the y+ target."""
        if not isinstance(self.mesh, dict):
            self.mesh = asdict(MeshConfig())
        return self._refresh_layer_thicknesses()

    def _refresh_layer_thicknesses(self) -> Dict[str, Any]:
        mean_chord = float(getattr(self, "mean_chord", 0.2) or 0.2)
        if mean_chord <= 0:
            mean_chord = 0.2
        nu = 1.5e-5
        result = compute_first_layer_thickness(
            y_plus_target=float(self.y_plus_target),
            freestream_velocity=float(self.freestream_velocity),
            mean_chord=mean_chord,
            kinematic_viscosity=nu,
        )
        self.mesh["add_layers"] = bool(self.mesh.get("add_layers", True))
        first = float(result["y1_m"])
        layers = int(self.mesh.get("n_surface_layers", MeshConfig().n_surface_layers))
        growth = float(self.mesh.get("expansion_ratio", MeshConfig().expansion_ratio))
        self.mesh["first_layer_thickness"] = first
        self.mesh["final_layer_thickness"] = first * growth ** max(layers - 1, 0)
        self.mesh["min_thickness"] = first * 0.1
        return result

    def mesh_config(self) -> MeshConfig:
        self._ensure_mesh_defaults()
        self.update_boundary_layer_from_y_plus()
        payload = {k: v for k, v in self.mesh.items() if k != "y_plus_target"}
        return MeshConfig.from_legacy(**payload)

    def cluster_cfg_dict(self) -> Optional[Dict[str, Any]]:
        if self.execution_mode != "cluster":
            return None
        target_node = (
            None
            if self.cluster_node_list in ("Any / Auto-assign", "Any", "Auto-assign", "", None)
            else self.cluster_node_list
        )
        cfg = {
            "hostname": self.cluster_hostname,
            "username": self.cluster_username,
            "remote_base_dir": self.cluster_remote_base,
            "solver_cmd": self.cluster_solver_cmd,
            "n_cores": self.n_cores,
            "node_list": target_node,
        }
        if self.ssh_auth_mode == "SSH Key":
            cfg["ssh_key_path"] = self.ssh_key_path
            cfg["ssh_password"] = ""
        else:
            cfg["ssh_key_path"] = ""
            cfg["ssh_password"] = self.ssh_password
        return cfg


# ===========================================================================
# Campaign task — runs synchronously inside run.io_bound()
# ===========================================================================

def run_campaign_task(
    state: MFOptimState,
    log_q: "queue.Queue[str]",
    campaign_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Blocking campaign loop dispatched to the thread pool.
    Writes progress to log_q; MultiFidelityCampaign.save_checkpoint() is
    called after every HF evaluation (inside run_iteration()) so the UI
    timer can read it.

    Returns a summary dict with keys: 'status', 'best_clmax', 'best_ld'.
    """
    global _campaign_running
    _campaign_running = True

    def log(msg: str):
        ts = time.strftime("%H:%M:%S")
        log_q.put(f"[{ts}] {msg}")

    try:
        resolved_compute_profile = get_compute_profile(
            explicit_profile=_compute_profile_name_for_ui_execution_mode(state.execution_mode)
        )
        log(
            "=== Initializing Multi-Fidelity Campaign === "
            f"compute_profile={resolved_compute_profile.name} "
            f"data_version={resolved_compute_profile.data_version}"
        )
        param_bounds = state.runtime_param_bounds()
        if not param_bounds:
            param_bounds = get_conservative_bounds(n_params=N_PARAMS)

        optimizer = WingOptimizer(param_bounds, PARAM_NAMES)

        if state.use_synthetic:
            log("DRY RUN MODE — using SyntheticSolverAdapter (Forrester 1-D)")
            evaluator = SyntheticSolverAdapter(
                benchmark="forrester", target="min", target_area=state.target_area
            )
        else:
            of_dir = Path(state.of_work_dir) / f"bo_opt_{int(time.time())}"
            of_dir.mkdir(parents=True, exist_ok=True)
            evaluator_kwargs = {
                "of_runs_dir": of_dir,
                "n_cores": state.n_cores,
                "mesh_settings": {},
                "solver_settings": {"end_time": state.of_end_time},
                "target_area": state.target_area,
                "xfoil_config": {**XFOIL_CONFIG, "binary_path": state.xfoil_path},
                "execution_mode": state.execution_mode,
                "compute_profile": resolved_compute_profile.name,
                "cluster_config": state.cluster_cfg_dict(),
                "mesh_config": state.mesh_config(),
                "avl_path": state.avl_path,
                "te_thickness_coefficient": state.te_thickness_coefficient,
            }
            evaluator_parameters = inspect.signature(MultiFidelityEvaluator.__init__).parameters
            dropped_kwargs = sorted(
                name for name in evaluator_kwargs
                if name not in evaluator_parameters
            )
            if dropped_kwargs:
                log(
                    "WARNING: evaluator constructor dropped kwargs: "
                    + ", ".join(dropped_kwargs)
                )
            compatible_kwargs = {
                name: value for name, value in evaluator_kwargs.items()
                if name in evaluator_parameters
            }
            try:
                if "freestream_velocity" in evaluator_parameters:
                    compatible_kwargs["freestream_velocity"] = state.freestream_velocity
                evaluator = MultiFidelityEvaluator(**compatible_kwargs)
            except TypeError as exc:
                if "freestream_velocity" not in str(exc):
                    raise
                compatible_kwargs.pop("freestream_velocity", None)
                evaluator = MultiFidelityEvaluator(**compatible_kwargs)
                evaluator.freestream_velocity = float(state.freestream_velocity)

        campaign = MultiFidelityCampaign(
            optimizer=optimizer,
            evaluator=evaluator,
            n_hf_total=state.hf_budget,
            xi_start=state.xi_start,
            xi_end=state.xi_end,
            param_bounds=param_bounds,
            param_names=PARAM_NAMES,
            campaign_id=campaign_id or state.campaign_id or None,
            n_hf_init=state.n_hf_init,
            hf_init_seed=state.hf_init_seed,
        )
        campaign.naca_profiles = state.naca_profiles.copy()

        # ---- Checkpoint resume -------------------------------------------
        n_low = int(state.n_low)
        n_iter = int(state.n_iter)
        if state.checkpoint_path and os.path.exists(state.checkpoint_path):
            log(f"Resuming from {os.path.basename(state.checkpoint_path)} ...")
            profile_mismatch = False
            try:
                with open(state.checkpoint_path, "r") as checkpoint_file:
                    checkpoint_data = json.load(checkpoint_file)
                if not _checkpoint_matches_naca_profiles(checkpoint_data, state.naca_profiles):
                    profile_mismatch = True
                    raise ValueError(
                        "Checkpoint contains observations from varying NACA profiles; "
                        "start a fresh campaign to use the fixed-profile search."
                    )
                campaign.load_checkpoint(state.checkpoint_path)
                num_lf = len([o for o in optimizer._observations if o.fidelity == FIDELITY_LOW])
                num_hf = len([o for o in optimizer._observations if o.fidelity == FIDELITY_HIGH])
                log(f"Restored {num_lf} LF + {num_hf} HF observations")
                n_low = max(0, n_low - num_lf)
                n_iter = max(0, n_iter - campaign.n_hf_completed)
            except Exception as e:
                log(f"WARNING: checkpoint load failed ({e}), starting fresh")
                if profile_mismatch:
                    campaign.campaign_id = (
                        f"mf_optim_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
                    )
                    state.campaign_id = campaign.campaign_id
                    state.checkpoint_path = ""
                    state.save()
                    log("Started with a new campaign ID; the incompatible checkpoint was left unchanged.")

        # ====================================================================
        # Phase A — Low-Fidelity DOE (AVL / Synthetic)
        # ====================================================================
        log(f"=== Phase A: LF DOE  (n={n_low}) ===")
        for count in range(n_low):
            log(f"  DOE sample {count + 1}/{n_low} …")
            x_raw = np.random.uniform(
                [b[0] for b in param_bounds],
                [b[1] for b in param_bounds],
                N_PARAMS,
            ) 
            x_final, res = evaluate_with_tweaks(evaluator, x_raw, param_bounds, FIDELITY_LOW)
            if res:
                metrics = {m: np.array([res[m]]) for m in optimizer.metrics if res.get(m) is not None}
                if metrics:
                    optimizer.add_observations(x_final.reshape(1, -1), metrics, fidelity=FIDELITY_LOW)
                log(f"  DOE {count + 1} ✓ CLmax={res.get('CLmax', 0):.3f}")
            else:
                log(f"  DOE {count + 1} ✗ validation failed")

        _write_parameter_gp_snapshot(campaign.campaign_id, optimizer, param_bounds)

        # ====================================================================
        # Phase B — Space-filling HF initial design
        # ====================================================================
        initial_ready = run_hf_initial_phase(
            campaign,
            param_bounds,
            n_hf_init=campaign.n_hf_init,
            hf_init_seed=campaign.hf_init_seed,
            target_area=state.target_area,
            log_fn=log,
        )
        _write_parameter_gp_snapshot(campaign.campaign_id, optimizer, param_bounds)
        if not initial_ready:
            hf_obs = [o for o in optimizer._observations if o.fidelity == FIDELITY_HIGH]
            return {
                "status": "hf_initial_failed",
                "best_clmax": float(max((o.y.get("CLmax", 0.0) for o in hf_obs), default=0.0)),
                "best_ld": float(max((o.y.get("L_D_max", 0.0) for o in hf_obs), default=0.0)),
                "hf_obs": hf_obs,
                "optimizer": optimizer,
                "campaign": campaign,
            }

        # ====================================================================
        # Phase C — Bayesian Optimization Loop
        # ====================================================================
        log(f"=== Phase C: BO Loop  (n_iter={n_iter}) ===")
        for i in range(n_iter):
            log(f"  BO iteration {i + 1}/{n_iter} …")
            res = campaign.run_iteration(i, state.target_area)
            if res:
                log(
                    f"  BO {i + 1} ✓ CLmax={res.get('CLmax', 0):.4f}  "
                    f"L/D={res.get('L_D_max', 0):.2f}"
                    + ("  ⚠ regression" if res.get("regression_warning") else "")
                )
            else:
                log(f"  BO {i + 1} ✗ evaluation returned None")
            _write_parameter_gp_snapshot(campaign.campaign_id, optimizer, param_bounds)

        # ---- Final summary ------------------------------------------------
        hf_obs = [o for o in optimizer._observations if o.fidelity == FIDELITY_HIGH]
        if hf_obs:
            hf_obs = [o for o in hf_obs if getattr(o, "converged", True)]
            best_idx = int(np.argmax([o.y.get("L_D_max", -1e9) for o in hf_obs]))
            best = hf_obs[best_idx]
            log(
                f"=== Campaign complete ✓  "
                f"Best L/D={best.y.get('L_D_max', 0):.4f}; "
                f"Cl at objective AoA={best.y.get('Cl_at_objective_AoA', best.y.get('CLmax', 0)):.4f} ==="
            )
            return {
                "status": "completed",
                "best_clmax": float(best.y.get("CLmax", 0)),
                "best_ld": float(best.y.get("L_D_max", 0)),
                "hf_obs": hf_obs,
                "optimizer": optimizer,
                "campaign": campaign,
            }

        log("=== Campaign complete (no HF observations produced) ===")
        return {"status": "completed_no_hf", "optimizer": optimizer, "campaign": campaign}

    except Exception as exc:
        import traceback
        tb = traceback.format_exc()
        log(f"=== CAMPAIGN FAILED: {exc} ===")
        log(tb)
        return {"status": "failed", "error": str(exc)}
    finally:
        _campaign_running = False


# ===========================================================================
# Checkpoint file helpers
# ===========================================================================

def _scan_checkpoints() -> List[Dict[str, Any]]:
    """Return list of dicts from all *_latest.json checkpoint files."""
    results = []
    if not CHECKPOINT_DIR.exists():
        return results
    for f in sorted(CHECKPOINT_DIR.glob("*_latest.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            with open(f, "r") as fp:
                d = json.load(fp)
            results.append({
                "display": (
                    f"{d.get('campaign_id', f.stem)} "
                    f"({d.get('last_updated', '')[:16]}) | "
                    f"{d.get('n_lf_completed', 0)}LF, {d.get('n_hf_completed', 0)}HF"
                ),
                "path": str(f),
                "data": d,
            })
        except Exception:
            continue
    return results


def _read_latest_checkpoint() -> Optional[Dict[str, Any]]:
    """Read the most-recently-modified *_latest.json checkpoint, if any."""
    cps = _scan_checkpoints()
    return cps[0]["data"] if cps else None


def _read_campaign_checkpoint(campaign_id: str) -> Optional[Dict[str, Any]]:
    """Read a checkpoint belonging to one specific campaign run."""
    if not campaign_id:
        return None
    path = CHECKPOINT_DIR / f"{campaign_id}_latest.json"
    try:
        with open(path, "r") as f:
            data = json.load(f)
        return data if data.get("campaign_id") == campaign_id else None
    except (OSError, json.JSONDecodeError):
        return None


def _parameter_gp_snapshot_path(campaign_id: str) -> Path:
    return RESULTS_DIR / f"{campaign_id}_parameter_gp.json"


def _write_parameter_gp_snapshot(
    campaign_id: str,
    optimizer: WingOptimizer,
    param_bounds: List[Tuple[float, float]],
) -> None:
    """Persist compact current CLmax and L/D GP slices for live UI rendering."""
    try:
        lf_obs = [o for o in optimizer._observations if o.fidelity == FIDELITY_LOW]
        hf_obs = [o for o in optimizer._observations if o.fidelity == FIDELITY_HIGH]
        if len(lf_obs) < 2:
            return

        hf_obs = [o for o in hf_obs if getattr(o, "converged", True)]
        best_hf = max(hf_obs, key=lambda obs: obs.y.get("L_D_max", -float("inf"))) if hf_obs else None
        anchor = best_hf.X if best_hf is not None else np.mean([obs.X for obs in lf_obs], axis=0)
        cl_surrogate = optimizer.surrogates["CLmax"]
        ld_surrogate = optimizer.surrogates["L_D_max"]
        cl_lf_fit_mean, _ = cl_surrogate.predict(np.asarray([obs.X for obs in lf_obs]), return_std=True)
        ld_lf_fit_mean, _ = ld_surrogate.predict(np.asarray([obs.X for obs in lf_obs]), return_std=True)
        cl_hf_fit_mean = (
            cl_surrogate.predict(np.asarray([obs.X for obs in hf_obs]), return_std=True)[0]
            if hf_obs else np.asarray([])
        )
        ld_hf_fit_mean = (
            ld_surrogate.predict(np.asarray([obs.X for obs in hf_obs]), return_std=True)[0]
            if hf_obs else np.asarray([])
        )
        panels = []
        for index, (name, bounds) in enumerate(zip(optimizer.param_names, param_bounds)):
            if np.isclose(float(bounds[0]), float(bounds[1])):
                continue
            sweep = np.linspace(float(bounds[0]), float(bounds[1]), 50)
            inputs = np.tile(anchor, (len(sweep), 1))
            inputs[:, index] = sweep
            cl_mean, cl_deviation = cl_surrogate.predict(inputs, return_std=True)
            ld_mean, ld_deviation = ld_surrogate.predict(inputs, return_std=True)
            panels.append({
                "name": name,
                "x": sweep.tolist(),
                "mean": np.nan_to_num(cl_mean, nan=0.0, posinf=0.0, neginf=0.0).tolist(),
                "std": np.nan_to_num(cl_deviation, nan=0.0, posinf=0.0, neginf=0.0).tolist(),
                "lf_x": [float(obs.X[index]) for obs in lf_obs],
                "lf_y": [float(obs.y.get("CLmax", 0.0)) for obs in lf_obs],
                "lf_fit_y": np.nan_to_num(cl_lf_fit_mean, nan=0.0, posinf=0.0, neginf=0.0).tolist(),
                "hf_x": [float(obs.X[index]) for obs in hf_obs],
                "hf_y": [float(obs.y.get("CLmax", 0.0)) for obs in hf_obs],
                "hf_fit_y": np.nan_to_num(cl_hf_fit_mean, nan=0.0, posinf=0.0, neginf=0.0).tolist(),
                "ld_mean": np.nan_to_num(ld_mean, nan=0.0, posinf=0.0, neginf=0.0).tolist(),
                "ld_std": np.nan_to_num(ld_deviation, nan=0.0, posinf=0.0, neginf=0.0).tolist(),
                "ld_lf_y": [float(obs.y.get("L_D_max", 0.0)) for obs in lf_obs],
                "ld_lf_fit_y": np.nan_to_num(ld_lf_fit_mean, nan=0.0, posinf=0.0, neginf=0.0).tolist(),
                "ld_hf_y": [float(obs.y.get("L_D_max", 0.0)) for obs in hf_obs],
                "ld_hf_fit_y": np.nan_to_num(ld_hf_fit_mean, nan=0.0, posinf=0.0, neginf=0.0).tolist(),
            })

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        target = _parameter_gp_snapshot_path(campaign_id)
        temp_target = target.with_suffix(".tmp")
        with open(temp_target, "w") as stream:
            json.dump({"campaign_id": campaign_id, "panels": panels}, stream)
        os.replace(temp_target, target)
    except Exception as exc:
        print(f"[MFOptim] Could not write parameter GP snapshot: {exc}")


def _read_parameter_gp_snapshot(campaign_id: str) -> Optional[Dict[str, Any]]:
    if not campaign_id:
        return None
    try:
        with open(_parameter_gp_snapshot_path(campaign_id), "r") as stream:
            data = json.load(stream)
        return data if data.get("campaign_id") == campaign_id else None
    except (OSError, json.JSONDecodeError):
        return None


def _create_parameter_gp_snapshot_from_checkpoint(
    checkpoint: Dict[str, Any],
    param_bounds: List[Tuple[float, float]],
) -> None:
    """Backfill a missing plot snapshot from an older campaign checkpoint."""
    campaign_id = checkpoint.get("campaign_id", "")
    if not campaign_id or _read_parameter_gp_snapshot(campaign_id):
        return

    lf_pairs = [
        (x, cl, ld) for x, cl, ld in zip(
            checkpoint.get("lf_X", []),
            checkpoint.get("lf_Y_clmax", []),
            checkpoint.get("lf_Y_ld", []),
        )
        if cl is not None and ld is not None
    ]
    hf_pairs = [
        (x, cl, ld) for x, cl, ld in zip(
            checkpoint.get("hf_X", []),
            checkpoint.get("hf_Y_clmax", []),
            checkpoint.get("hf_Y_ld", []),
        )
        if cl is not None and ld is not None
    ]
    if len(lf_pairs) < 2:
        return

    optimizer = WingOptimizer(param_bounds, PARAM_NAMES)
    optimizer.add_observations(
        np.asarray([x for x, _, _ in lf_pairs], dtype=float),
        {
            "CLmax": np.asarray([cl for _, cl, _ in lf_pairs], dtype=float),
            "L_D_max": np.asarray([ld for _, _, ld in lf_pairs], dtype=float),
        },
        fidelity=FIDELITY_LOW,
        fit=False,
    )
    if hf_pairs:
        optimizer.add_observations(
            np.asarray([x for x, _, _ in hf_pairs], dtype=float),
            {
                "CLmax": np.asarray([cl for _, cl, _ in hf_pairs], dtype=float),
                "L_D_max": np.asarray([ld for _, _, ld in hf_pairs], dtype=float),
            },
            fidelity=FIDELITY_HIGH,
            fit=False,
        )

    gp_params = checkpoint.get("gp_params", {})
    for metric in ("CLmax", "L_D_max"):
        surrogate = optimizer.surrogates[metric]
        gp_state = gp_params.get(metric, {})
        surrogate.set_state(gp_state)
        surrogate.fit()
    _write_parameter_gp_snapshot(campaign_id, optimizer, param_bounds)


def _build_parameter_gp_figure(snapshot: Dict[str, Any]):
    """Build a 3x3 plot of observed LF/HF data and CLmax GP mean ±1 sigma."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    panels = snapshot.get("panels", [])
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[panel.get("name", f"Parameter {i + 1}") for i, panel in enumerate(panels[:4])],
        horizontal_spacing=0.09,
        vertical_spacing=0.12,
    )
    for index, panel in enumerate(panels[:4]):
        row, col = divmod(index, 2)
        row += 1
        col += 1
        x_values = panel.get("x", [])
        mean = np.asarray(panel.get("mean", []), dtype=float)
        std = np.asarray(panel.get("std", []), dtype=float)
        if len(x_values) and len(mean) == len(x_values) and len(std) == len(x_values):
            fig.add_trace(go.Scatter(
                x=x_values, y=(mean + std).tolist(), mode="lines",
                line=dict(width=0), showlegend=False, hoverinfo="skip",
            ), row=row, col=col)
            fig.add_trace(go.Scatter(
                x=x_values, y=(mean - std).tolist(), mode="lines",
                line=dict(width=0), fill="tonexty", fillcolor="rgba(2,132,199,0.16)",
                name="GP ±1σ", legendgroup="gp", showlegend=index == 0,
                hoverinfo="skip",
            ), row=row, col=col)
            fig.add_trace(go.Scatter(
                x=x_values, y=mean.tolist(), mode="lines",
                line=dict(color="#0369a1", width=2), name="GP slice at best HF design",
                legendgroup="gp", showlegend=index == 0,
            ), row=row, col=col)
        fig.add_trace(go.Scatter(
            x=panel.get("lf_x", []), y=panel.get("lf_y", []), mode="markers",
            marker=dict(color="#d97706", size=7, symbol="circle-open"),
            name="LF acquired", legendgroup="lf", showlegend=index == 0,
        ), row=row, col=col)
        if len(panel.get("lf_fit_y", [])) == len(panel.get("lf_x", [])):
            fig.add_trace(go.Scatter(
                x=panel.get("lf_x", []), y=panel.get("lf_fit_y", []), mode="markers",
                marker=dict(color="#047857", size=7, symbol="square-open"),
                name="GP at LF designs", legendgroup="lf-fit", showlegend=index == 0,
            ), row=row, col=col)
        fig.add_trace(go.Scatter(
            x=panel.get("hf_x", []), y=panel.get("hf_y", []), mode="markers",
            marker=dict(color="#be123c", size=8, symbol="diamond"),
            name="HF acquired", legendgroup="hf", showlegend=index == 0,
        ), row=row, col=col)
        if len(panel.get("hf_fit_y", [])) == len(panel.get("hf_x", [])):
            fig.add_trace(go.Scatter(
                x=panel.get("hf_x", []), y=panel.get("hf_fit_y", []), mode="markers",
                marker=dict(color="#7c2d12", size=8, symbol="x"),
                name="GP at HF designs", legendgroup="hf-fit", showlegend=index == 0,
            ), row=row, col=col)
        fig.update_xaxes(title_text=panel.get("name", "Parameter"), row=row, col=col)
        if col == 1:
            fig.update_yaxes(title_text="CLmax", row=row, col=col)

    fig.update_layout(
        title="CLmax by planform parameter: acquired data, GP at observations, and best-HF slice",
        template="plotly_white",
        height=650,
        margin=dict(t=90, b=35, l=45, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def _build_parameter_ld_figure(snapshot: Dict[str, Any]):
    """Build a 2x2 plot of LF/HF L/D observations and the L/D GP."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    panels = snapshot.get("panels", [])
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[panel.get("name", f"Parameter {i + 1}") for i, panel in enumerate(panels[:4])],
        horizontal_spacing=0.09,
        vertical_spacing=0.12,
    )
    for index, panel in enumerate(panels[:4]):
        row, col = divmod(index, 2)
        row += 1
        col += 1
        x_values = panel.get("x", [])
        mean = np.asarray(panel.get("ld_mean", []), dtype=float)
        std = np.asarray(panel.get("ld_std", []), dtype=float)
        if len(x_values) and len(mean) == len(x_values) and len(std) == len(x_values):
            fig.add_trace(go.Scatter(
                x=x_values, y=(mean + std).tolist(), mode="lines",
                line=dict(width=0), showlegend=False, hoverinfo="skip",
            ), row=row, col=col)
            fig.add_trace(go.Scatter(
                x=x_values, y=(mean - std).tolist(), mode="lines",
                line=dict(width=0), fill="tonexty", fillcolor="rgba(194,65,12,0.16)",
                name="GP ±1σ", legendgroup="ld-gp", showlegend=index == 0,
                hoverinfo="skip",
            ), row=row, col=col)
            fig.add_trace(go.Scatter(
                x=x_values, y=mean.tolist(), mode="lines",
                line=dict(color="#c2410c", width=2),
                name="GP slice at best HF design",
                legendgroup="ld-gp", showlegend=index == 0,
            ), row=row, col=col)
        fig.add_trace(go.Scatter(
            x=panel.get("lf_x", []), y=panel.get("ld_lf_y", []), mode="markers",
            marker=dict(color="#d97706", size=7, symbol="circle-open"),
            name="LF acquired", legendgroup="ld-lf", showlegend=index == 0,
        ), row=row, col=col)
        if len(panel.get("ld_lf_fit_y", [])) == len(panel.get("lf_x", [])):
            fig.add_trace(go.Scatter(
                x=panel.get("lf_x", []), y=panel.get("ld_lf_fit_y", []), mode="markers",
                marker=dict(color="#047857", size=7, symbol="square-open"),
                name="GP at LF designs", legendgroup="ld-lf-fit", showlegend=index == 0,
            ), row=row, col=col)
        fig.add_trace(go.Scatter(
            x=panel.get("hf_x", []), y=panel.get("ld_hf_y", []), mode="markers",
            marker=dict(color="#be123c", size=8, symbol="diamond"),
            name="HF acquired", legendgroup="ld-hf", showlegend=index == 0,
        ), row=row, col=col)
        if len(panel.get("ld_hf_fit_y", [])) == len(panel.get("hf_x", [])):
            fig.add_trace(go.Scatter(
                x=panel.get("hf_x", []), y=panel.get("ld_hf_fit_y", []), mode="markers",
                marker=dict(color="#7c2d12", size=8, symbol="x"),
                name="GP at HF designs", legendgroup="ld-hf-fit", showlegend=index == 0,
            ), row=row, col=col)
        fig.update_xaxes(title_text=panel.get("name", "Parameter"), row=row, col=col)
        if col == 1:
            fig.update_yaxes(title_text="L/D (objective AoA 4 deg)", row=row, col=col)

    fig.update_layout(
        title="L/D by planform parameter: acquired data and GP response",
        template="plotly_white",
        height=650,
        margin=dict(t=90, b=35, l=45, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def _read_diagnostics_csv() -> Optional[List[Dict[str, Any]]]:
    """Read bo_diagnostics.csv as a list of row dicts."""
    if not DIAGNOSTICS_CSV.exists():
        return None
    try:
        rows = []
        with open(DIAGNOSTICS_CSV, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
        return rows if rows else None
    except Exception:
        return None


def _read_campaign_history() -> List[Dict[str, Any]]:
    """Read retained MF campaign summaries from disk."""
    try:
        if not RESULT_HISTORY_FILE.exists():
            return []
        with open(RESULT_HISTORY_FILE, "r") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
    except Exception:
        pass
    return []


def _write_campaign_history(entry: Dict[str, Any]) -> None:
    """Append a summary entry to the persisted MF history file."""
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        history = _read_campaign_history()
        history.append(entry)
        if len(history) > 25:
            history = history[-25:]
        with open(RESULT_HISTORY_FILE, "w") as f:
            json.dump(history, f, indent=2)
    except Exception:
        pass


# ===========================================================================
# Render
# ===========================================================================

def render():
    """
    Main page renderer.  Called from the @ui.page('/mf_optim') handler in
    nicegui_app.py.  All UI state lives in the MFOptimState singleton.
    """
    state = MFOptimState()

    # Transient in-memory state (not persisted)
    log_q: queue.Queue = queue.Queue()
    result_holder: Dict[str, Any] = {}   # filled by the io_bound callback
    live_plot = None
    live_parameter_plot = None
    live_ld_parameter_plot = None
    live_results_table = None
    parameter_snapshot_stamp = [0]
    history_rows: List[Dict[str, Any]] = _read_campaign_history()

    # -------------------------------------------------------------------------
    # Page header card
    # -------------------------------------------------------------------------
    with ui.card().classes("w-full max-w-6xl mx-auto mt-8 shadow-2xl rounded-2xl p-0 overflow-hidden"):
        # Title bar
        with ui.row().classes("w-full bg-gradient-to-r from-violet-700 to-indigo-700 text-white p-6 items-center gap-4"):
            ui.icon("model_training", size="36px")
            with ui.column().classes("gap-0"):
                ui.label("Multi-Fidelity Wing Optimization").classes("text-2xl font-bold tracking-wide")
                ui.label(
                    "Co-Kriging Bayesian Optimization · AVL (Low-Fi) → OpenFOAM (High-Fi)"
                ).classes("text-sm text-violet-200 mt-1")

        ui.label("NACA 4-digit profiles").classes("text-lg font-semibold text-gray-800 mt-4")

        def update_naca_profile(role: str, raw_code: Any):
            try:
                state.set_naca_profile(role, str(raw_code or ""))
            except ValueError as exc:
                ui.notify(str(exc), type="negative")
                return
            profile_preview.update_figure(_build_naca_profiles_figure(
                state.naca_profiles, state.te_thickness_coefficient
            ))

        def update_te_coefficient(value: Any):
            coefficient = float(value if value is not None else -0.1015)
            state.te_thickness_coefficient = min(-0.1015, max(-0.1036, coefficient))
            state.save()
            profile_preview.update_figure(_build_naca_profiles_figure(
                state.naca_profiles, state.te_thickness_coefficient
            ))

        with ui.row().classes("w-full gap-4 px-6"):
            ui.input(
                "Root profile (NACA 4 digits)", value=state.naca_profiles["root"],
                on_change=lambda event: update_naca_profile("root", event.value),
            ).props("outlined maxlength=4 inputmode=numeric").classes("flex-1")
            ui.input(
                "Tip profile (NACA 4 digits)", value=state.naca_profiles["tip"],
                on_change=lambda event: update_naca_profile("tip", event.value),
            ).props("outlined maxlength=4 inputmode=numeric").classes("flex-1")

        ui.number(
            "NACA trailing-edge coefficient",
            value=state.te_thickness_coefficient,
            min=-0.1036,
            max=-0.1015,
            step=0.0001,
            format="%.4f",
            on_change=lambda event: update_te_coefficient(event.value),
        ).props("outlined dense").classes("mx-6 w-72")

        profile_preview = ui.plotly(_build_naca_profiles_figure(
            state.naca_profiles, state.te_thickness_coefficient
        )).classes("w-full px-6")

        # ---- Interrupted-campaign resume banner ----------------------------
        if state.job_status == "running" and not _campaign_running:
            with ui.card().classes("w-full bg-amber-50 border border-amber-300 shadow-none rounded-none p-4"):
                with ui.row().classes("items-center gap-3"):
                    ui.icon("warning_amber", color="amber", size="24px")
                    ui.label(
                        "A previous campaign was interrupted.  "
                        "Select its checkpoint in Step 1 and click Resume."
                    ).classes("text-amber-800 font-medium text-sm flex-1")
                    ui.button(
                        "Clear status",
                        on_click=lambda: (setattr(state, "job_status", "idle"), state.save(), ui.navigate.reload()),
                    ).props("flat dense color=amber")

        # =====================================================================
        # STEPPER
        # =====================================================================
        with ui.stepper().props("vertical").classes("w-full p-4") as stepper:

            # =================================================================
            # STEP 1 — Campaign Parameters & Checkpoint Resume
            # =================================================================
            with ui.step("Campaign Parameters"):
                ui.label("Optimization Budget").classes("text-lg font-semibold text-gray-800 mb-4")
                with ui.row().classes("w-full gap-6 mb-4"):
                    ui.number(
                        "Low-Fi (AVL) Designs",
                        value=state.n_low, min=2, format="%d",
                        on_change=lambda e: (setattr(state, "n_low", int(e.value or 2)), state.save()),
                    ).props("outlined color=violet").classes("flex-1").tooltip(
                        "Number of initial AVL designs for building the surrogate"
                    )
                    ui.number(
                        "High-Fi (BO) Iterations",
                        value=state.n_iter, min=1, format="%d",
                        on_change=lambda e: (setattr(state, "n_iter", int(e.value or 1)), state.save()),
                    ).props("outlined color=violet").classes("flex-1").tooltip(
                        "Number of surrogate-based BO cycles with OpenFOAM"
                    )
                    ui.number(
                        "HF Budget (Total Samples)",
                        value=state.hf_budget, min=10, format="%d",
                        on_change=lambda e: (setattr(state, "hf_budget", int(e.value or 10)), state.save()),
                    ).props("outlined color=violet").classes("flex-1")

                ui.label("HF Initial Sobol Design").classes("text-lg font-semibold text-gray-800 mb-2 mt-4")
                with ui.row().classes("w-full gap-6 mb-4"):
                    ui.number(
                        "HF Initial Points",
                        value=state.n_hf_init, min=1, format="%d",
                        on_change=lambda e: (
                            setattr(state, "n_hf_init", max(1, int(e.value or 1))),
                            state.save(),
                        ),
                    ).props("outlined color=violet").classes("flex-1")
                    ui.number(
                        "HF Sobol Seed",
                        value=state.hf_init_seed, format="%d",
                        on_change=lambda e: (
                            setattr(state, "hf_init_seed", int(e.value or 2024)),
                            state.save(),
                        ),
                    ).props("outlined color=violet").classes("flex-1")

                ui.label("Acquisition Schedule (xi)").classes("text-lg font-semibold text-gray-800 mb-2 mt-4")
                with ui.row().classes("w-full gap-6 mb-4"):
                    ui.number(
                        "xi start (exploration)", value=state.xi_start, min=0.0, max=1.0, step=0.01, format="%.2f",
                        on_change=lambda e: (setattr(state, "xi_start", float(e.value or 0.15)), state.save()),
                    ).props("outlined color=indigo").classes("flex-1")
                    ui.number(
                        "xi end (exploitation)", value=state.xi_end, min=0.0, max=0.5, step=0.005, format="%.3f",
                        on_change=lambda e: (setattr(state, "xi_end", float(e.value or 0.01)), state.save()),
                    ).props("outlined color=indigo").classes("flex-1")
                    ui.number(
                        "Freestream Velocity (m/s)", value=state.freestream_velocity, min=0.1, step=0.5, format="%.1f",
                        on_change=lambda e: (setattr(state, "freestream_velocity", float(e.value or 30.0)), state.save()),
                    ).props("outlined color=indigo").classes("flex-1")
                    ui.number(
                        "Target Wing Area (m²)", value=state.target_area, min=0.01, format="%.3f",
                        on_change=lambda e: (setattr(state, "target_area", float(e.value or 0.3)), state.save()),
                    ).props("outlined color=indigo").classes("flex-1")

                ui.separator().classes("my-4")
                ui.label("Design Bounds (editable, UI-only)").classes("text-lg font-semibold text-gray-800 mb-3")
                ui.label(
                    "The campaign optimizes span, taper, twist, and sweep while keeping selected profiles fixed. Two cambered sections must share the second NACA digit; a symmetric 00xx section may pair with any cambered profile."
                ).classes("text-xs text-gray-500 mb-3")

                param_order = [
                    ("semi_span", "semi_span"),
                    ("taper_ratio", "taper_ratio"),
                    ("twist_tip", "twist_tip"),
                    ("sweep_LE", "sweep_LE"),
                    ("root_tc", "root_tc"),
                    ("root_max_camber", "root_max_camber"),
                    ("root_camber_pos", "root_camber_pos"),
                    ("tip_tc", "tip_tc"),
                    ("tip_max_camber", "tip_max_camber"),
                ]
                fixed_profile_values = dict(zip(
                    ("root_tc", "root_max_camber", "root_camber_pos", "tip_tc", "tip_max_camber"),
                    _naca_profile_vector_values(state.naca_profiles),
                ))
                for label, name in param_order:
                    bucket = state.design_bounds.get(name, {"min": 0.0, "max": 1.0})
                    profile_is_fixed = name in fixed_profile_values
                    displayed_min = fixed_profile_values[name] if profile_is_fixed else float(bucket.get("min", 0.0))
                    displayed_max = fixed_profile_values[name] if profile_is_fixed else float(bucket.get("max", 1.0))
                    control_props = "outlined dense color=violet" + (" disable" if profile_is_fixed else "")
                    with ui.row().classes("w-full gap-3 items-end mb-2"):
                        ui.label(label.replace("_", " ").title()).classes("w-36 text-sm text-gray-700")
                        ui.number(
                            f"{label} min",
                            value=displayed_min,
                            step=0.01,
                            on_change=lambda e, n=name: state.set_design_bound_value(n, "min", float(e.value if e.value is not None else 0.0)),
                        ).props(control_props).classes("flex-1")
                        ui.number(
                            f"{label} max",
                            value=displayed_max,
                            step=0.01,
                            on_change=lambda e, n=name: state.set_design_bound_value(n, "max", float(e.value if e.value is not None else 1.0)),
                        ).props(control_props).classes("flex-1")

                # Dry-run toggle
                ui.separator().classes("my-4")
                ui.checkbox(
                    "Dry Run — use Synthetic Solver (Forrester 1-D, no CFD required)",
                    value=state.use_synthetic,
                    on_change=lambda e: (setattr(state, "use_synthetic", bool(e.value)), state.save()),
                ).classes("font-medium text-gray-700 mb-2")
                ui.label(
                    "When enabled, SyntheticSolverAdapter replaces AVL + OpenFOAM.  "
                    "The BO loop completes in seconds — ideal for testing the UI pipeline."
                ).classes("text-xs text-gray-500 mb-4")

                # Checkpoint resume
                ui.separator().classes("my-4")
                ui.label("Checkpoint Resume").classes("text-lg font-semibold text-gray-800 mb-2")
                checkpoints = _scan_checkpoints()
                cp_options = ["Start Fresh"] + [c["display"] for c in checkpoints]
                cp_value = state.checkpoint_path
                # Try to find display label for saved path
                current_cp_display = "Start Fresh"
                for c in checkpoints:
                    if c["path"] == cp_value:
                        current_cp_display = c["display"]
                        break

                cp_info_label = ui.label("").classes("text-xs text-gray-500 mt-2")

                def _on_cp_change(e, cps=checkpoints):
                    val = e.value
                    if val == "Start Fresh":
                        state.checkpoint_path = ""
                        cp_info_label.set_text("")
                    else:
                        matched = next((c for c in cps if c["display"] == val), None)
                        if matched:
                            state.checkpoint_path = matched["path"]
                            d = matched["data"]
                            cp_info_label.set_text(
                                f"Campaign: {d.get('campaign_id','?')}  |  "
                                f"LF done: {d.get('n_lf_completed', 0)}  |  "
                                f"HF done: {d.get('n_hf_completed', 0)}  |  "
                                f"Best CLmax: {d.get('best_hf_clmax', 0):.4f}"
                            )
                    state.save()

                ui.select(
                    cp_options,
                    value=current_cp_display,
                    label="Resume from Checkpoint",
                    on_change=_on_cp_change,
                ).props("outlined color=teal").classes("w-full mb-1")

                with ui.stepper_navigation().classes("mt-6"):
                    ui.button("Next →", on_click=stepper.next).props("color=violet rounded")

            # =================================================================
            # STEP 2 — Mesh & Solver Settings
            # =================================================================
            with ui.step("Mesh & Solver Settings"):
                ui.label("Background Mesh (blockMesh)").classes("text-lg font-semibold text-gray-800 mb-4")
                with ui.row().classes("w-full gap-6 mb-4"):
                    ui.number(
                        "nx", value=state.mesh.get("background_x", 188), min=20, format="%d",
                        on_change=lambda e: state.set_mesh_value("background_x", int(e.value if e.value is not None else 188)),
                    ).props("outlined color=teal").classes("flex-1")
                    ui.number(
                        "ny", value=state.mesh.get("background_y", 50), min=10, format="%d",
                        on_change=lambda e: state.set_mesh_value("background_y", int(e.value if e.value is not None else 50)),
                    ).props("outlined color=teal").classes("flex-1")
                    ui.number(
                        "nz", value=state.mesh.get("background_z", 100), min=10, format="%d",
                        on_change=lambda e: state.set_mesh_value("background_z", int(e.value if e.value is not None else 100)),
                    ).props("outlined color=teal").classes("flex-1")

                ui.label("snappyHexMesh Refinement").classes("text-lg font-semibold text-gray-800 mb-4 mt-4")
                with ui.row().classes("w-full gap-6 mb-4"):
                    ui.number(
                        "surface_level_min", value=state.mesh.get("surface_level_min", 4), min=1, max=8, format="%d",
                        on_change=lambda e: state.set_mesh_value("surface_level_min", int(e.value if e.value is not None else 4)),
                    ).props("outlined color=teal").classes("flex-1")
                    ui.number(
                        "surface_level_max", value=state.mesh.get("surface_level_max", 6), min=1, max=8, format="%d",
                        on_change=lambda e: state.set_mesh_value("surface_level_max", int(e.value if e.value is not None else 6)),
                    ).props("outlined color=teal").classes("flex-1")
                    ui.number(
                        "feature_level", value=state.mesh.get("feature_level", 6), min=1, max=8, format="%d",
                        on_change=lambda e: state.set_mesh_value("feature_level", int(e.value if e.value is not None else 6)),
                    ).props("outlined color=teal").classes("flex-1")

                with ui.row().classes("w-full gap-6 mb-4"):
                    ui.number(
                        "Max Local Cells", value=state.mesh.get("max_local_cells", 500_000), format="%d", step=100_000,
                        on_change=lambda e: state.set_mesh_value("max_local_cells", int(e.value if e.value is not None else 500_000)),
                    ).props("outlined color=teal").classes("flex-1")
                    ui.number(
                        "Max Global Cells", value=state.mesh.get("max_global_cells", 8_000_000), format="%d", step=500_000,
                        on_change=lambda e: state.set_mesh_value("max_global_cells", int(e.value if e.value is not None else 8_000_000)),
                    ).props("outlined color=teal").classes("flex-1")
                    ui.number(
                        "Cells between levels", value=state.mesh.get("n_cells_between_levels", 2), min=1, max=5, format="%d",
                        on_change=lambda e: state.set_mesh_value("n_cells_between_levels", int(e.value if e.value is not None else 2)),
                    ).props("outlined color=teal").classes("flex-1")

                ui.label("Boundary Layers").classes("text-lg font-semibold text-gray-800 mb-2 mt-4")
                with ui.row().classes("w-full gap-6 mb-2"):
                    ui.number(
                        "Y+ Target", value=state.y_plus_target, min=0.1, max=20.0, step=0.1, format="%.1f",
                        on_change=lambda e: (
                            setattr(state, "y_plus_target", float(e.value if e.value is not None else 1.0)),
                            state.save(),
                            state.update_boundary_layer_from_y_plus(),
                            bl_row.update(),
                        ),
                    ).props("outlined color=teal").classes("flex-1")
                    bl_enabled_check = ui.checkbox(
                        "Enable Boundary Layers",
                        value=state.mesh.get("add_layers", True),
                        on_change=lambda e: (state.set_mesh_value("add_layers", bool(e.value)), bl_row.set_visibility(bool(e.value))),
                    ).classes("font-medium mb-2")

                with ui.row().classes("w-full gap-6") as bl_row:
                    bl_row.set_visibility(state.mesh.get("add_layers", True))
                    ui.input(
                        "Surface Layers", value=f"{state.mesh.get('n_surface_layers', 5)}",
                    ).props("outlined color=teal readonly").classes("flex-1")
                    ui.input(
                        "Expansion Ratio", value=f"{state.mesh.get('expansion_ratio', 1.2):.2f}",
                    ).props("outlined color=teal readonly").classes("flex-1")
                    ui.input(
                        "Final Layer Thickness", value=f"{state.mesh.get('final_layer_thickness', 0.5):.8f}",
                    ).props("outlined color=teal readonly").classes("flex-1")
                    ui.input(
                        "Min Thickness", value=f"{state.mesh.get('min_thickness', 0.25):.8f}",
                    ).props("outlined color=teal readonly").classes("flex-1")

                ui.separator().classes("my-4")
                ui.label("Solver").classes("text-lg font-semibold text-gray-800 mb-4")
                with ui.row().classes("w-full gap-6"):
                    ui.number(
                        "CPU Cores", value=state.n_cores, min=1, max=128, format="%d",
                        on_change=lambda e: (setattr(state, "n_cores", int(e.value or 16)), state.save()),
                    ).props("outlined color=teal").classes("flex-1")
                    ui.number(
                        "Max Solver Iterations (end_time)", value=state.of_end_time, min=50, format="%d",
                        on_change=lambda e: (setattr(state, "of_end_time", int(e.value or 500)), state.save()),
                    ).props("outlined color=teal").classes("flex-1")
                    ui.input(
                        "OpenFOAM Work Dir", value=state.of_work_dir,
                        on_change=lambda e: (setattr(state, "of_work_dir", e.value), state.save()),
                    ).props("outlined color=teal").classes("flex-1")

                with ui.stepper_navigation().classes("mt-6"):
                    ui.button("Next →", on_click=stepper.next).props("color=teal rounded")
                    ui.button("← Back", on_click=stepper.previous).props("flat color=gray")

            # =================================================================
            # STEP 3 — Cluster Authentication & Tool Paths
            # =================================================================
            with ui.step("Cluster & Tool Paths"):
                # Execution mode toggle
                ui.label("Execution Mode").classes("text-lg font-semibold text-gray-800 mb-2")
                with ui.row().classes("gap-4 mb-6"):
                    exec_btns = ui.toggle(
                        {"local": "Local (WSL)", "cluster": "SLURM Cluster"},
                        value=state.execution_mode,
                        on_change=lambda e: (
                            setattr(state, "execution_mode", e.value),
                            state.save(),
                            cluster_section.set_visibility(e.value == "cluster"),
                        ),
                    ).props("color=indigo")

                with ui.column().classes("w-full") as cluster_section:
                    cluster_section.set_visibility(state.execution_mode == "cluster")

                    ui.label("SLURM Cluster Settings").classes("text-lg font-semibold text-gray-800 mb-4")
                    with ui.row().classes("w-full gap-6 mb-4"):
                        ui.input(
                            "Hostname", value=state.cluster_hostname,
                            on_change=lambda e: (setattr(state, "cluster_hostname", e.value), state.save()),
                        ).props("outlined color=indigo").classes("flex-1")
                        ui.input(
                            "Username", value=state.cluster_username,
                            on_change=lambda e: (setattr(state, "cluster_username", e.value), state.save()),
                        ).props("outlined color=indigo").classes("flex-1")

                    with ui.row().classes("w-full gap-6 mb-4"):
                        ui.input(
                            "Remote Base Dir", value=state.cluster_remote_base,
                            on_change=lambda e: (setattr(state, "cluster_remote_base", e.value), state.save()),
                        ).props("outlined color=indigo").classes("flex-1")
                        ui.input(
                            "Solver Command", value=state.cluster_solver_cmd,
                            on_change=lambda e: (setattr(state, "cluster_solver_cmd", e.value), state.save()),
                        ).props("outlined color=indigo").classes("flex-1")

                    node_options = (
                        [f"hpc-core-{n}" for n in range(1, 13)]
                        + [f"hpc-core-{n}" for n in range(14, 18)]
                        + ["Any / Auto-assign"]
                    )
                    node_val = state.cluster_node_list if state.cluster_node_list in node_options else "Any / Auto-assign"
                    ui.select(
                        node_options, value=node_val, label="Target Node",
                        on_change=lambda e: (setattr(state, "cluster_node_list", e.value), state.save()),
                    ).props("outlined color=indigo").classes("w-full mb-6")

                    ui.label("Authentication").classes("text-lg font-semibold text-gray-800 mb-2")
                    auth_toggle = ui.toggle(
                        {"SSH Key": "SSH Key", "Password": "Password"},
                        value=state.ssh_auth_mode,
                        on_change=lambda e: (
                            setattr(state, "ssh_auth_mode", e.value),
                            state.save(),
                            key_row.set_visibility(e.value == "SSH Key"),
                            pw_row.set_visibility(e.value == "Password"),
                        ),
                    ).props("color=teal").classes("mb-4")

                    with ui.row().classes("w-full gap-6") as key_row:
                        key_row.set_visibility(state.ssh_auth_mode == "SSH Key")
                        ui.input(
                            "SSH Private Key Path", value=state.ssh_key_path,
                            on_change=lambda e: (setattr(state, "ssh_key_path", e.value), state.save()),
                        ).props("outlined color=teal").classes("w-full")

                    with ui.row().classes("w-full gap-6") as pw_row:
                        pw_row.set_visibility(state.ssh_auth_mode == "Password")
                        ui.input(
                            "SSH Password", value=state.ssh_password, password=True,
                            on_change=lambda e: (setattr(state, "ssh_password", e.value), state.save()),
                        ).props("outlined color=teal").classes("w-full")

                ui.separator().classes("my-6")
                ui.label("Tool Paths").classes("text-lg font-semibold text-gray-800 mb-4")
                with ui.row().classes("w-full gap-6"):
                    avl_input = ui.input(
                        "AVL Executable", value=state.avl_path,
                        on_change=lambda e: (setattr(state, "avl_path", e.value), state.save()),
                    ).props("outlined color=orange").classes("flex-1")
                    xfoil_input = ui.input(
                        "XFoil Executable", value=state.xfoil_path,
                        on_change=lambda e: (setattr(state, "xfoil_path", e.value), state.save()),
                    ).props("outlined color=orange").classes("flex-1")

                if state.avl_path and not os.path.exists(state.avl_path):
                    ui.label(f"⚠ AVL not found at: {state.avl_path}").classes("text-amber-600 text-sm mt-1")
                if state.xfoil_path and not os.path.exists(state.xfoil_path):
                    ui.label(f"⚠ XFoil not found at: {state.xfoil_path}").classes("text-amber-600 text-sm mt-1")

                with ui.stepper_navigation().classes("mt-6"):
                    ui.button(
                        "Launch Campaign →",
                        on_click=lambda: _start_campaign(stepper),
                    ).props("color=violet rounded icon=rocket_launch")
                    ui.button("← Back", on_click=stepper.previous).props("flat color=gray")

            # =================================================================
            # STEP 4 — Execution & Live Results
            # =================================================================
            with ui.step("Execution & Results"):
                # ---- Progress area ----------------------------------------
                with ui.card().classes("w-full bg-gradient-to-br from-slate-900 to-slate-800 text-white shadow-xl p-6 rounded-xl mb-4"):
                    with ui.row().classes("w-full items-center justify-between mb-4"):
                        status_label = ui.label("Initialising…").classes("text-xl font-bold")
                        spinner = ui.spinner("dots", size="2em", color="violet")

                    prog_bar = ui.linear_progress(value=0.0, size="12px", color="violet").classes("w-full mb-4").props("instant-feedback")

                    # KPI cards
                    with ui.row().classes("w-full gap-4"):
                        with ui.card().classes("flex-1 bg-slate-700 rounded-lg p-4 text-center"):
                            ui.label("Best CLmax").classes("text-xs text-slate-400 uppercase tracking-wide")
                            kpi_cl = ui.label("—").classes("text-2xl font-black text-violet-300 mt-1")
                        with ui.card().classes("flex-1 bg-slate-700 rounded-lg p-4 text-center"):
                            ui.label("Best L/D").classes("text-xs text-slate-400 uppercase tracking-wide")
                            kpi_ld = ui.label("—").classes("text-2xl font-black text-indigo-300 mt-1")
                        with ui.card().classes("flex-1 bg-slate-700 rounded-lg p-4 text-center"):
                            ui.label("HF Iterations").classes("text-xs text-slate-400 uppercase tracking-wide")
                            kpi_iter = ui.label("0 / ?").classes("text-2xl font-black text-teal-300 mt-1")

                import plotly.graph_objects as go
                empty_fig = go.Figure()
                empty_fig.update_layout(
                    title="Live optimization results",
                    xaxis_title="HF iteration",
                    yaxis_title="CLmax",
                    template="plotly_white",
                    height=300,
                    margin=dict(t=45, b=35, l=45, r=15),
                )
                live_plot = ui.plotly(empty_fig).classes("w-full mb-4")
                ui.label("Nine-parameter GP response").classes("text-sm font-semibold text-gray-700 mb-1")
                live_parameter_plot = ui.plotly(go.Figure()).classes("w-full mb-4")
                ui.label("Nine-parameter L/D GP response").classes("text-sm font-semibold text-gray-700 mb-1")
                live_ld_parameter_plot = ui.plotly(go.Figure()).classes("w-full mb-4")
                ui.label("High-fidelity observations").classes("text-sm font-semibold text-gray-700 mb-1")
                live_results_table = ui.table(
                    columns=[
                        {"name": "iteration", "label": "HF Iteration", "field": "iteration", "align": "center"},
                        {"name": "clmax", "label": "CLmax", "field": "clmax", "align": "right"},
                        {"name": "ld", "label": "L/D", "field": "ld", "align": "right"},
                        {"name": "best", "label": "Best CLmax", "field": "best", "align": "right"},
                    ],
                    rows=[],
                    row_key="iteration",
                ).classes("w-full mb-4")

                # ---- Live log area ----------------------------------------
                ui.label("Campaign Log").classes("text-sm font-semibold text-gray-700 mb-1")
                log_area = ui.log(max_lines=200).classes(
                    "w-full font-mono text-xs bg-slate-900 text-green-300 rounded-lg p-2"
                ).style("height: 200px")

                # ---- Retained campaign history -----------------------------
                with ui.card().classes("w-full bg-white border border-slate-200 rounded-xl p-4 mt-4"):
                    ui.label("Recent campaign history").classes("text-sm font-semibold text-gray-700 mb-2")
                    history_data = _read_campaign_history()
                    if history_data:
                        summary_rows = []
                        for h in history_data[-8:]:
                            summary_rows.append({
                                "timestamp": h.get("timestamp", "—")[:19].replace("T", " "),
                                "status": h.get("status", "unknown"),
                                "best_clmax": f"{float(h.get('best_clmax', 0.0) or 0.0):.4f}",
                                "best_ld": f"{float(h.get('best_ld', 0.0) or 0.0):.3f}",
                                "hf_obs": h.get("hf_obs", 0),
                            })
                        ui.table(
                            columns=[
                                {"name": "timestamp", "label": "Timestamp", "field": "timestamp"},
                                {"name": "status", "label": "Status", "field": "status"},
                                {"name": "best_clmax", "label": "Best CLmax", "field": "best_clmax"},
                                {"name": "best_ld", "label": "Best L/D", "field": "best_ld"},
                                {"name": "hf_obs", "label": "HF Obs", "field": "hf_obs"},
                            ],
                            rows=summary_rows,
                            row_key="timestamp",
                        ).classes("w-full")
                    else:
                        ui.label("No persisted campaign summaries yet.").classes("text-xs text-gray-500")

                # ---- Results panel (built post-completion) -----------------
                results_container = ui.column().classes("w-full mt-6")

                # ---- Save checkpoint button --------------------------------
                with ui.row().classes("mt-4 gap-3"):
                    def _force_save():
                        cps_now = _scan_checkpoints()
                        if cps_now:
                            ui.notify(f"Latest checkpoint: {os.path.basename(cps_now[0]['path'])}", type="positive")
                        else:
                            ui.notify("No checkpoint found on disk yet.", type="warning")

                    ui.button(
                        "💾 Check Checkpoint Status",
                        on_click=_force_save,
                    ).props("outline color=violet icon=save")

                    def _reset_campaign_state():
                        try:
                            setattr(state, "job_status", "idle")
                            state.save()
                            stepper.set_value("Campaign Parameters")
                        except Exception:
                            pass
                        try:
                            ui.navigate.reload()
                        except Exception:
                            pass

                    ui.button(
                        "↺ New Campaign",
                        on_click=_reset_campaign_state,
                    ).props("outline color=gray icon=restart_alt")

                with ui.stepper_navigation().classes("mt-4"):
                    pass  # no back/next; flow is controlled by _start_campaign

    # =========================================================================
    # Campaign launch logic
    # =========================================================================

    async def _start_campaign(stepper_ref):
        """Validates, advances stepper, dispatches background task."""
        # Validate
        if not state.use_synthetic:
            if not state.avl_path or not os.path.exists(state.avl_path):
                ui.notify(
                    f"AVL executable not found at: {state.avl_path}",
                    type="negative", position="top",
                )
                return
            if not state.xfoil_path or not os.path.exists(state.xfoil_path):
                ui.notify(
                    f"XFoil executable not found at: {state.xfoil_path}",
                    type="negative", position="top",
                )
                return

        # Transition to Step 4
        stepper_ref.next()

        if state.checkpoint_path and os.path.exists(state.checkpoint_path):
            try:
                with open(state.checkpoint_path, "r") as checkpoint_file:
                    state.campaign_id = json.load(checkpoint_file).get("campaign_id", "")
            except (OSError, json.JSONDecodeError):
                state.campaign_id = ""
        if not state.campaign_id or not state.checkpoint_path:
            state.campaign_id = f"mf_optim_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

        state.job_status = "running"
        state.save()

        # Update UI elements safely — the client may have already disconnected
        try:
            status_label.set_text("Running campaign…")
            spinner.visible = True
            prog_bar.value = 0.0
            kpi_cl.set_text("—")
            kpi_ld.set_text("—")
            kpi_iter.set_text(f"0 / {state.hf_budget}")
            results_container.clear()
            parameter_snapshot_stamp[0] = 0
        except Exception as ui_err:
            print(f"Initial UI update skipped (client disconnected/reloaded): {ui_err}")

        # Start poll timer
        poll_timer = ui.timer(3.0, lambda: _poll_progress(), active=True)

        # Dispatch blocking work to thread pool
        try:
            res = await run.io_bound(run_campaign_task, state, log_q, state.campaign_id)
        except Exception as exc:
            res = {"status": "failed", "error": str(exc)}

        # Stop timer
        try:
            poll_timer.cancel()
        except Exception:
            pass

        # Drain remaining log lines
        try:
            _drain_log()
        except Exception:
            pass

        is_success = res.get("status") in ("completed", "completed_no_hf")
        state.job_status = "completed" if is_success else "failed"
        state.save()

        if is_success:
            result_holder.update(res)
            optimizer = res.get("optimizer")
            hf_obs = [o for o in getattr(optimizer, "_observations", []) if o.fidelity == FIDELITY_HIGH] if optimizer else []
            summary = {
                "timestamp": datetime.now().isoformat(),
                "status": res.get("status", "completed"),
                "best_clmax": float(res.get("best_clmax", 0.0) or 0.0),
                "best_ld": float(res.get("best_ld", 0.0) or 0.0),
                "hf_obs": len(hf_obs),
            }
            _write_campaign_history(summary)
        else:
            _write_campaign_history({
                "timestamp": datetime.now().isoformat(),
                "status": "failed",
                "best_clmax": 0.0,
                "best_ld": 0.0,
                "hf_obs": 0,
                "error": res.get("error", "unknown"),
            })

        # Update UI elements safely (the client/browser tab may have reloaded or disconnected)
        try:
            spinner.visible = False
            if is_success:
                status_label.set_text("Campaign complete ✓")
                prog_bar.value = 1.0
                ui.notify("Optimization campaign complete! 🎉", type="positive", position="top")
                _draw_results(res)
            else:
                status_label.set_text(f"Campaign failed: {res.get('error', '?')}")
                prog_bar.value = 0.0
                ui.notify(f"Campaign failed: {res.get('error', '?')}", type="negative", position="top")
        except Exception as ui_err:
            print(f"UI update skipped (client disconnected/reloaded): {ui_err}")

    def _drain_log():
        """Pull all pending messages from log_q into log_area."""
        while not log_q.empty():
            try:
                msg = log_q.get_nowait()
                log_area.push(msg)
            except Exception:
                break

    def _poll_progress():
        """Called by ui.timer every 3 s to update progress widgets from disk."""
        try:
            _drain_log()

            _update_live_parameter_plot()

            cp_data = _read_campaign_checkpoint(state.campaign_id)
            if not cp_data:
                return

            n_hf_done = int(cp_data.get("n_hf_completed", 0))
            n_hf_total = state.hf_budget
            n_lf_done = int(cp_data.get("n_lf_completed", 0))
            total_steps = max(1, state.n_low + 1 + state.n_iter)
            current_steps = n_lf_done + min(n_hf_done, state.n_iter + 1)

            prog_bar.value = min(0.99, current_steps / total_steps)
            kpi_iter.set_text(f"{n_hf_done} / {n_hf_total}")

            best_cl = float(cp_data.get("best_hf_clmax", 0.0))
            if best_cl > 0:
                kpi_cl.set_text(f"{best_cl:.4f}")
            _update_live_results(cp_data)
        except Exception:
            pass

    def _update_live_parameter_plot():
        if live_parameter_plot is None and live_ld_parameter_plot is None:
            return
        try:
            snapshot_path = _parameter_gp_snapshot_path(state.campaign_id)
            if not snapshot_path.exists():
                checkpoint = _read_campaign_checkpoint(state.campaign_id)
                if checkpoint:
                    _create_parameter_gp_snapshot_from_checkpoint(
                        checkpoint,
                        [tuple(bounds) for bounds in state.runtime_param_bounds()],
                    )
            stamp = snapshot_path.stat().st_mtime_ns
            if stamp == parameter_snapshot_stamp[0]:
                return
            snapshot = _read_parameter_gp_snapshot(state.campaign_id)
            if snapshot and snapshot.get("panels"):
                if live_parameter_plot is not None:
                    live_parameter_plot.update_figure(_build_parameter_gp_figure(snapshot))
                if live_ld_parameter_plot is not None:
                    live_ld_parameter_plot.update_figure(_build_parameter_ld_figure(snapshot))
                parameter_snapshot_stamp[0] = stamp
        except (OSError, RuntimeError, TypeError, ValueError):
            pass

    def _update_live_results(cp_data: Dict[str, Any]):
        """Refresh the live graph and observation table from this campaign checkpoint."""
        try:
            import plotly.graph_objects as go

            cl_values = [float(value) for value in cp_data.get("hf_Y_clmax", []) if value is not None]
            ld_values = [float(value) for value in cp_data.get("hf_Y_ld", []) if value is not None]
            if not cl_values:
                return

            best_so_far = []
            running_best = -float("inf")
            rows = []
            for index, cl_value in enumerate(cl_values):
                running_best = max(running_best, cl_value)
                ld_value = ld_values[index] if index < len(ld_values) else None
                rows.append({
                    "iteration": index + 1,
                    "clmax": f"{cl_value:.4f}",
                    "ld": f"{ld_value:.3f}" if ld_value is not None else "—",
                    "best": f"{running_best:.4f}",
                })
                best_so_far.append(running_best)

            kpi_cl.set_text(f"{max(cl_values):.4f}")
            if ld_values:
                kpi_ld.set_text(f"{max(ld_values):.3f}")
            kpi_iter.set_text(f"{len(cl_values)} / {state.hf_budget}")

            if live_results_table is not None:
                live_results_table.rows = rows
                live_results_table.update()

            if live_plot is not None:
                fig = go.Figure()
                iterations = list(range(1, len(cl_values) + 1))
                fig.add_trace(go.Scatter(
                    x=iterations, y=cl_values, mode="lines+markers", name="CLmax",
                    line=dict(color="#d97706", width=1.5, dash="dot"),
                ))
                fig.add_trace(go.Scatter(
                    x=iterations, y=best_so_far, mode="lines+markers", name="Best so far",
                    line=dict(color="#047857", width=2.5),
                ))
                fig.update_layout(
                    title="Live optimization results",
                    xaxis_title="HF iteration",
                    yaxis_title="CLmax",
                    template="plotly_white",
                    height=300,
                    margin=dict(t=45, b=35, l=45, r=15),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                )
                live_plot.update_figure(fig)
        except (RuntimeError, TypeError, ValueError):
            pass

    # =========================================================================
    # Post-completion results panel
    # =========================================================================

    def _draw_results(res: Dict[str, Any]):
        """Build the tabbed results panel after campaign completes."""
        import plotly.express as px
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        optimizer = res.get("optimizer")
        campaign = res.get("campaign")

        results_container.clear()
        with results_container:
            ui.separator().classes("my-4")
            ui.label("Optimization Results").classes("text-2xl font-bold text-gray-800 mb-4")

            # KPI summary row
            best_cl = res.get("best_clmax", 0.0)
            best_ld = res.get("best_ld", 0.0)
            with ui.row().classes("w-full gap-4 mb-6"):
                with ui.card().classes("flex-1 bg-violet-50 border border-violet-200 p-4 rounded-xl text-center"):
                    ui.label("Best CLmax").classes("text-xs text-violet-500 uppercase tracking-wide font-bold")
                    ui.label(f"{best_cl:.4f}").classes("text-3xl font-black text-violet-700 mt-1")
                with ui.card().classes("flex-1 bg-indigo-50 border border-indigo-200 p-4 rounded-xl text-center"):
                    ui.label("Best L/D").classes("text-xs text-indigo-500 uppercase tracking-wide font-bold")
                    ui.label(f"{best_ld:.2f}").classes("text-3xl font-black text-indigo-700 mt-1")

            if not optimizer:
                ui.label("No optimizer data available.").classes("text-gray-500")
                return

            hf_obs = [o for o in optimizer._observations if o.fidelity == FIDELITY_HIGH]
            lf_obs = [o for o in optimizer._observations if o.fidelity == FIDELITY_LOW]

            # ---- Tabs -------------------------------------------------------
            with ui.tabs().classes("w-full") as tabs:
                tab_charts = ui.tab(name="charts", label="📊 Charts")
                tab_logs = ui.tab(name="trace", label="📋 BO Trace")
                tab_export = ui.tab(name="export", label="📦 Export")

            with ui.tab_panels(tabs, value="charts").classes("w-full mt-4"):
                # ---- CHARTS tab -------------------------------------------
                with ui.tab_panel("charts"):
                    if campaign:
                        try:
                            _write_parameter_gp_snapshot(
                                campaign.campaign_id,
                                optimizer,
                                [tuple(bounds) for bounds in state.runtime_param_bounds()],
                            )
                            parameter_snapshot = _read_parameter_gp_snapshot(campaign.campaign_id)
                            if parameter_snapshot and parameter_snapshot.get("panels"):
                                ui.label("Fixed-profile planform GP response (CLmax)").classes(
                                    "text-sm font-semibold text-gray-700 mt-2 mb-2"
                                )
                                ui.plotly(_build_parameter_gp_figure(parameter_snapshot)).classes("w-full")
                                ui.label("Fixed-profile planform GP response (L/D)").classes(
                                    "text-sm font-semibold text-gray-700 mt-4 mb-2"
                                )
                                ui.plotly(_build_parameter_ld_figure(parameter_snapshot)).classes("w-full")
                        except Exception as e:
                            ui.label(f"Parameter GP chart unavailable: {e}").classes(
                                "text-xs text-gray-400 mt-2"
                            )

                    if hf_obs:
                        cl_vals = [o.y.get("CLmax", 0) for o in hf_obs]
                        ld_vals = [o.y.get("L_D_max", 0) for o in hf_obs]
                        iters = list(range(1, len(hf_obs) + 1))

                        # Convergence
                        best_so_far = []
                        running_max = -1e9
                        for v in cl_vals:
                            running_max = max(running_max, v)
                            best_so_far.append(running_max)

                        fig_conv = go.Figure()
                        fig_conv.add_trace(go.Scatter(
                            x=iters, y=cl_vals, mode="lines+markers",
                            name="CLmax (each iteration)",
                            line=dict(color="#8b5cf6", width=1.5, dash="dot"),
                            marker=dict(size=6),
                        ))
                        fig_conv.add_trace(go.Scatter(
                            x=iters, y=best_so_far, mode="lines+markers",
                            name="Best CLmax so far",
                            line=dict(color="#6d28d9", width=2.5),
                            marker=dict(size=8, symbol="diamond"),
                        ))
                        fig_conv.update_layout(
                            title="Optimization Convergence (High-Fidelity)",
                            xaxis_title="HF Iteration",
                            yaxis_title="CLmax",
                            template="plotly_white",
                            height=350,
                            margin=dict(t=50, b=40),
                            legend=dict(orientation="h", yanchor="bottom", y=1.02),
                        )
                        ui.plotly(fig_conv).classes("w-full")

                        # Pareto scatter
                        fig_pareto = px.scatter(
                            x=cl_vals, y=ld_vals, color=iters,
                            labels={"x": "CLmax", "y": "L/D Max", "color": "Iteration"},
                            title="CLmax vs L/D Trade-Space",
                            color_continuous_scale="Viridis",
                        )
                        fig_pareto.update_traces(marker=dict(size=10))
                        fig_pareto.update_layout(
                            template="plotly_white", height=350,
                            margin=dict(t=50, b=40),
                        )
                        ui.plotly(fig_pareto).classes("w-full mt-4")

                        # Sensitivity dashboard (9 subplots for 9 parameters)
                        if campaign:
                            try:
                                sens_path = (
                                    _root_dir / "results" / "campaign_results" / "latest_sensitivity_dashboard.png"
                                )
                                best_idx = int(np.argmax(cl_vals))
                                best_x = hf_obs[best_idx].X
                                param_bounds = get_conservative_bounds(n_params=N_PARAMS)
                                plot_sensitivity_analysis(
                                    optimizer, best_x,
                                    [tuple(b) for b in param_bounds],
                                    PARAM_NAMES,
                                    str(sens_path),
                                )
                                if build_sensitivity_dashboard_figure is not None:
                                    sens_fig = build_sensitivity_dashboard_figure(
                                        optimizer,
                                        best_x,
                                        [tuple(b) for b in param_bounds],
                                        PARAM_NAMES,
                                    )
                                    ui.label("Sensitivity Dashboard (Surrogate Prediction)").classes(
                                        "text-sm font-semibold text-gray-700 mt-6 mb-2"
                                    )
                                    ui.plotly(sens_fig).classes("w-full mt-2")
                                else:
                                    ui.label("Sensitivity dashboard unavailable in this pipeline version.").classes(
                                        "text-xs text-gray-400 mt-4"
                                    )
                            except Exception as e:
                                ui.label(f"Sensitivity chart unavailable: {e}").classes("text-xs text-gray-400 mt-4")
                    else:
                        ui.label("No high-fidelity observations available for charts.").classes("text-gray-500")

                # ---- BO TRACE tab -----------------------------------------
                with ui.tab_panel("trace"):
                    ui.label("BO Transparency Trace").classes("text-lg font-semibold text-gray-700 mb-2")

                    if hf_obs:
                        trace_rows = []
                        prev_cl, prev_ld = None, None
                        for i, obs in enumerate(hf_obs):
                            cl = float(obs.y.get("CLmax", 0))
                            ld = float(obs.y.get("L_D_max", 0))
                            d_cl = round(cl - prev_cl, 4) if prev_cl is not None else None
                            d_ld = round(ld - prev_ld, 3) if prev_ld is not None else None
                            effect = (
                                "Baseline" if prev_cl is None else
                                "Good" if (cl >= (prev_cl or 0) and ld >= (prev_ld or 0)) else
                                "Bad" if (cl < (prev_cl or 0) and ld < (prev_ld or 0)) else
                                "Mixed"
                            )
                            trace_rows.append({
                                "iter": i + 1,
                                "CLmax": round(cl, 4),
                                "L_D_max": round(ld, 3),
                                "ΔCLmax": d_cl if d_cl is not None else "—",
                                "ΔL/D": d_ld if d_ld is not None else "—",
                                "effect": effect,
                            })
                            prev_cl, prev_ld = cl, ld

                        cols = [
                            {"name": "iter", "label": "Iter", "field": "iter", "align": "center"},
                            {"name": "CLmax", "label": "CLmax", "field": "CLmax", "align": "right"},
                            {"name": "L_D_max", "label": "L/D", "field": "L_D_max", "align": "right"},
                            {"name": "ΔCLmax", "label": "ΔCLmax", "field": "ΔCLmax", "align": "right"},
                            {"name": "ΔL/D", "label": "ΔL/D", "field": "ΔL/D", "align": "right"},
                            {"name": "effect", "label": "Quality", "field": "effect", "align": "center"},
                        ]
                        ui.table(columns=cols, rows=trace_rows, row_key="iter").classes("w-full")

                        # Delta chart
                        if len(trace_rows) > 1:
                            numeric_rows = [r for r in trace_rows if isinstance(r["ΔCLmax"], float)]
                            if numeric_rows:
                                fig_delta = go.Figure()
                                fig_delta.add_trace(go.Scatter(
                                    x=[r["iter"] for r in numeric_rows],
                                    y=[r["ΔCLmax"] for r in numeric_rows],
                                    mode="lines+markers", name="ΔCLmax",
                                    line=dict(color="#8b5cf6"),
                                ))
                                fig_delta.add_trace(go.Scatter(
                                    x=[r["iter"] for r in numeric_rows],
                                    y=[r["ΔL/D"] for r in numeric_rows],
                                    mode="lines+markers", name="ΔL/D",
                                    line=dict(color="#06b6d4"),
                                ))
                                fig_delta.add_hline(y=0, line_dash="dash", line_color="gray")
                                fig_delta.update_layout(
                                    title="Per-Iteration Performance Delta",
                                    xaxis_title="HF Iteration",
                                    template="plotly_white",
                                    height=300,
                                    margin=dict(t=50, b=40),
                                )
                                ui.plotly(fig_delta).classes("w-full mt-4")

                        # CSV download
                        import io as _io
                        import csv as _csv
                        buf = _io.StringIO()
                        writer = _csv.DictWriter(buf, fieldnames=list(trace_rows[0].keys()))
                        writer.writeheader()
                        writer.writerows(trace_rows)
                        csv_bytes = buf.getvalue().encode()
                        ui.button(
                            "⬇ Download Results (CSV)",
                            on_click=lambda: ui.download(csv_bytes, "mf_optim_results.csv"),
                        ).props("color=violet outline icon=download").classes("mt-4")

                    else:
                        ui.label("No HF trace data available.").classes("text-gray-500")

                # ---- EXPORT tab -------------------------------------------
                with ui.tab_panel("export"):
                    ui.label("Geometry Export").classes("text-lg font-semibold text-gray-700 mb-2")

                    if hf_obs and campaign:
                        ui.label(
                            "Export the best high-fidelity wing design as STL and STEP via OpenVSP."
                        ).classes("text-sm text-gray-500 mb-4")

                        export_status = ui.label("").classes("text-sm text-gray-600")

                        async def _do_export():
                            try:
                                export_status.set_text("Generating CAD export via OpenVSP…")
                            except Exception:
                                pass
                            try:
                                export_res = await run.io_bound(campaign.export_best_wing)
                            except Exception as exc:
                                try:
                                    export_status.set_text(f"Export error: {exc}")
                                except Exception:
                                    pass
                                return

                            try:
                                if export_res:
                                    export_status.set_text(
                                        f"Exported ✓  CLmax={export_res['clmax']:.4f}  "
                                        f"L/D={export_res['ld_max']:.3f}"
                                    )
                                    # Offer downloads if files exist locally
                                    for label, key, fname in [
                                        ("⬇ Download STL", "stl_path", "best_wing.stl"),
                                        ("⬇ Download STEP", "step_path", "best_wing.step"),
                                    ]:
                                        fpath = export_res.get(key, "")
                                        if fpath and os.path.exists(fpath):
                                            with open(fpath, "rb") as fp:
                                                data = fp.read()
                                            ui.button(
                                                label,
                                                on_click=lambda d=data, fn=fname: ui.download(d, fn),
                                            ).props("color=teal outline icon=download").classes("mt-2 mr-2")
                                        else:
                                            ui.label(f"{fname}: {fpath}").classes("text-xs text-gray-400")
                                else:
                                    export_status.set_text("Export failed. Check campaign logs.")
                            except Exception as ui_err:
                                print(f"UI update skipped (client disconnected/reloaded): {ui_err}")

                        ui.button(
                            "📦 Export Best Wing (STL & STEP)",
                            on_click=_do_export,
                        ).props("color=indigo rounded icon=architecture").classes("mb-2")

                    else:
                        ui.label(
                            "No high-fidelity observations available. "
                            "Run at least one HF evaluation first."
                        ).classes("text-gray-500")

    # =========================================================================
    # Restore completed state on page reload
    # =========================================================================
    if state.job_status == "completed":
        stepper.set_value("Execution & Results")
        status_label.set_text("Previous campaign complete ✓")
        spinner.visible = False
        prog_bar.value = 1.0

    elif state.job_status == "running" and _campaign_running:
        stepper.set_value("Execution & Results")
        status_label.set_text("Campaign running…")
        spinner.visible = True
        ui.timer(3.0, lambda: _poll_progress(), active=True)

    elif state.job_status == "running" and not _campaign_running:
        stepper.set_value("Execution & Results")
        status_label.set_text("Campaign was interrupted — select checkpoint above and resume")
        spinner.visible = False

    elif state.job_status == "failed":
        stepper.set_value("Execution & Results")
        status_label.set_text("Previous campaign failed")
        spinner.visible = False
        prog_bar.value = 0.0

    saved_campaign = _read_campaign_checkpoint(state.campaign_id)
    if saved_campaign:
        _update_live_results(saved_campaign)
        _update_live_parameter_plot()
