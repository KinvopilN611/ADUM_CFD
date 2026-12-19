"""Frozen compute profiles for OpenFOAM HF runs."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


COMPUTE_PROFILE_ENV = "COMPUTE_PROFILE"
CLUSTER_DATA_VERSION = "ld-at-4deg-v1"
LOCAL_DATA_VERSION = "ld-at-4deg-v2-local-wf"
LOCAL_DEBUG_DATA_VERSION = "ld-at-4deg-v1-local-debug-500k-wf"


@dataclass(frozen=True)
class ComputeProfile:
    name: str
    data_version: str
    results_dir: str
    target_cells: int | None = None
    hard_max_cells: int | None = None
    n_cores: int | None = None
    n_surface_layers: int | None = None
    expansion_ratio: float | None = None
    first_layer_thickness: float | None = None
    y_plus_target: float | None = None
    wall_function_k: str | None = None
    wall_function_omega: str | None = None
    wall_function_nut: str | None = None
    debug: bool = False
    min_iterations: int = 300
    convergence_window: int = 100
    convergence_spread_limit: float = 1e-3
    convergence_mean_shift_limit: float | None = None
    convergence_range_cap: float = 1e-2
    convergence_hold_rows: int = 25
    hard_iteration_cap: int = 1500
    end_time: int | None = None
    min_chord_threshold: float = 1e-6
    max_reynolds: float = 1e7

    @property
    def is_cluster(self) -> bool:
        return self.name == "cluster"

    @property
    def is_local(self) -> bool:
        return self.name in {"local", "local_debug"}

    @property
    def mesh_cache_token(self) -> str | None:
        if self.is_cluster:
            return None
        return (
            f"{self.name}:cells={self.target_cells}:hard={self.hard_max_cells}:"
            f"layers={self.n_surface_layers}:expansion={self.expansion_ratio}:"
            f"first={self.first_layer_thickness}:yplus={self.y_plus_target}:"
            f"k={self.wall_function_k}:"
            f"omega={self.wall_function_omega}:nut={self.wall_function_nut}:"
            f"debug={int(self.debug)}"
        )


CLUSTER_PROFILE = ComputeProfile(
    name="cluster",
    data_version=CLUSTER_DATA_VERSION,
    results_dir="of_runs",
    target_cells=1_500_000,
    hard_max_cells=1_875_000,
    n_cores=16,
    n_surface_layers=20,
    expansion_ratio=1.12,
    first_layer_thickness=1.0e-05,
    wall_function_k="kLowReWallFunction",
    wall_function_omega="omegaWallFunction",
    wall_function_nut="nutLowReWallFunction",
)

LOCAL_PROFILE = ComputeProfile(
    name="local",
    data_version=LOCAL_DATA_VERSION,
    results_dir="results/of_runs/local_2M",
    target_cells=2_000_000,
    hard_max_cells=2_500_000,
    n_cores=5,
    n_surface_layers=5,
    expansion_ratio=1.2,
    y_plus_target=50.0,
    wall_function_k="kqRWallFunction",
    wall_function_omega="omegaWallFunction",
    wall_function_nut="nutkWallFunction",
    convergence_mean_shift_limit=1e-3,
    convergence_range_cap=1e-2,
    convergence_hold_rows=25,
)

LOCAL_DEBUG_PROFILE = ComputeProfile(
    name="local_debug",
    data_version=LOCAL_DEBUG_DATA_VERSION,
    results_dir="results/of_runs/local_debug_500k",
    target_cells=500_000,
    hard_max_cells=625_000,
    n_cores=5,
    n_surface_layers=5,
    expansion_ratio=1.2,
    y_plus_target=50.0,
    wall_function_k="kqRWallFunction",
    wall_function_omega="omegaWallFunction",
    wall_function_nut="nutkWallFunction",
    convergence_mean_shift_limit=1e-3,
    convergence_range_cap=1e-2,
    convergence_hold_rows=25,
    debug=True,
)


PROFILES = {
    CLUSTER_PROFILE.name: CLUSTER_PROFILE,
    LOCAL_PROFILE.name: LOCAL_PROFILE,
    LOCAL_DEBUG_PROFILE.name: LOCAL_DEBUG_PROFILE,
}


def get_compute_profile(
    name: str | None = None,
    environ: dict[str, str] | None = None,
    explicit_profile: str | None = None,
) -> ComputeProfile:
    """Resolve and validate the selected compute profile."""
    if explicit_profile is not None:
        name = explicit_profile
    elif name is None:
        environment = environ if environ is not None else os.environ
        name = environment.get(COMPUTE_PROFILE_ENV, "cluster")
    name = str(name).strip()
    profile = PROFILES.get(name)
    if profile is None:
        valid = ", ".join(sorted(PROFILES))
        raise ValueError(
            f"Unknown COMPUTE_PROFILE={name!r}; expected one of: {valid}"
        )
    return profile


def validate_compute_profile(execution_mode: str, profile: ComputeProfile) -> ComputeProfile:
    """Refuse profile/execution-mode combinations that could mix local and cluster inputs."""
    if execution_mode == "local" and profile.name == "cluster":
        raise ValueError(
            "Local execution cannot use compute_profile='cluster'; "
            "set --compute-profile local or local_debug."
        )
    if execution_mode == "cluster" and profile.name in {"local", "local_debug"}:
        raise ValueError(
            f"Cluster execution cannot use compute_profile='{profile.name}'; "
            "set --compute-profile cluster."
        )
    return profile


select_compute_profile = get_compute_profile


@dataclass(frozen=True)
class WallLayerReport:
    re: float
    mean_chord: float
    cf: float
    u_tau: float
    y: float
    first_layer_thickness: float
    total_first_cell_thickness: float
    total_layer_thickness: float
    y_plus_target: float


def compute_wall_layer(
    freestream_velocity: float,
    mean_chord: float,
    kinematic_viscosity: float,
    y_plus_target: float,
    n_surface_layers: int,
    expansion_ratio: float,
) -> WallLayerReport:
    """Compute the requested wall-function y+ height and absolute layer stack."""
    if freestream_velocity <= 0:
        raise ValueError("freestream_velocity must be > 0")
    if mean_chord <= 0:
        raise ValueError("mean_chord must be > 0")
    if kinematic_viscosity <= 0:
        raise ValueError("kinematic_viscosity must be > 0")
    if y_plus_target <= 0:
        raise ValueError("y_plus_target must be > 0")
    if n_surface_layers <= 0:
        raise ValueError("n_surface_layers must be > 0")
    if expansion_ratio <= 0:
        raise ValueError("expansion_ratio must be > 0")

    reynolds = freestream_velocity * mean_chord / kinematic_viscosity
    cf = 0.026 * (reynolds ** (-1.0 / 7.0))
    u_tau = freestream_velocity * ((cf / 2.0) ** 0.5)
    y = y_plus_target * kinematic_viscosity / u_tau
    first_layer_thickness = 2.0 * y

    if abs(expansion_ratio - 1.0) < 1e-12:
        total_layer_thickness = first_layer_thickness * n_surface_layers
    else:
        total_layer_thickness = first_layer_thickness * (
            (expansion_ratio ** n_surface_layers - 1.0)
            / (expansion_ratio - 1.0)
        )

    return WallLayerReport(
        re=reynolds,
        mean_chord=mean_chord,
        cf=cf,
        u_tau=u_tau,
        y=y,
        first_layer_thickness=first_layer_thickness,
        total_first_cell_thickness=first_layer_thickness,
        total_layer_thickness=total_layer_thickness,
        y_plus_target=y_plus_target,
    )


def parse_ld_history(values: Iterable[float]) -> dict[str, float | int | None]:
    ld = [float(value) for value in values if value is not None]
    if not ld:
        return {
            "ld_mean": None,
            "spread": None,
            "ld_last": None,
            "iterations": 0,
        }
    return {
        "ld_mean": float(sum(ld) / len(ld)),
        "spread": (max(ld) - min(ld)) / abs(sum(ld) / len(ld)) if abs(sum(ld) / len(ld)) > 1e-12 else 0.0,
        "ld_last": float(ld[-1]),
        "iterations": len(ld),
    }


def evaluate_ld_convergence(
    ld_values: Iterable[float],
    profile: ComputeProfile,
    *,
    hard_cap_hit: bool = False,
) -> dict[str, float | int | bool | None]:
    """Apply the profile L/D convergence and hard-cap rules."""
    ld = [float(value) for value in ld_values if value is not None]
    if not ld:
        return {
            "ld_mean": None,
            "spread": None,
            "shift": None,
            "range": None,
            "hold_count": 0,
            "ld_last": None,
            "convergence_mean_shift_limit": profile.convergence_mean_shift_limit,
            "convergence_range_cap": profile.convergence_range_cap,
            "convergence_hold_rows": profile.convergence_hold_rows,
            "convergence_window": profile.convergence_window,
            "iterations": 0,
            "converged": False,
        }

    window = ld[-profile.convergence_window:]
    mean = sum(window) / len(window)
    spread = (max(window) - min(window)) / abs(mean) if abs(mean) > 1e-12 else 0.0
    iterations = len(ld)

    if profile.convergence_mean_shift_limit is None:
        converged = (
            iterations >= profile.min_iterations
            and not hard_cap_hit
            and iterations <= profile.hard_iteration_cap
            and spread < profile.convergence_spread_limit
        )
        return {
            "ld_mean": float(mean),
            "spread": float(spread),
            "shift": None,
            "range": float(spread),
            "hold_count": 0,
            "ld_last": float(ld[-1]),
            "convergence_mean_shift_limit": None,
            "convergence_range_cap": profile.convergence_range_cap,
            "convergence_hold_rows": profile.convergence_hold_rows,
            "convergence_window": profile.convergence_window,
            "iterations": iterations,
            "converged": converged,
        }

    w_count = profile.convergence_window
    shift = None
    range_value = None
    hold_count = 0

    if iterations >= 2 * w_count:
        for end in range(2 * w_count, iterations + 1):
            w = ld[end - w_count:end]
            q = ld[end - 2 * w_count:end - w_count]
            w_mean = sum(w) / len(w)
            q_mean = sum(q) / len(q)
            row_shift = (
                abs(w_mean - q_mean) / abs(w_mean)
                if abs(w_mean) > 1e-12
                else 0.0
            )
            row_range = (
                (max(w) - min(w)) / abs(w_mean)
                if abs(w_mean) > 1e-12
                else 0.0
            )
            if (
                row_shift < profile.convergence_mean_shift_limit
                and row_range < profile.convergence_range_cap
            ):
                hold_count = min(
                    profile.convergence_hold_rows,
                    hold_count + 1,
                )
            else:
                hold_count = 0

        w = ld[-w_count:]
        q = ld[-2 * w_count:-w_count]
        w_mean = sum(w) / len(w)
        q_mean = sum(q) / len(q)
        shift = (
            abs(w_mean - q_mean) / abs(w_mean)
            if abs(w_mean) > 1e-12
            else 0.0
        )
        range_value = (
            (max(w) - min(w)) / abs(w_mean)
            if abs(w_mean) > 1e-12
            else 0.0
        )

    converged = (
        iterations >= profile.min_iterations
        and not hard_cap_hit
        and iterations <= profile.hard_iteration_cap
        and shift is not None
        and range_value is not None
        and shift < profile.convergence_mean_shift_limit
        and range_value < profile.convergence_range_cap
        and hold_count >= profile.convergence_hold_rows
    )
    return {
        "ld_mean": float(mean),
        "spread": float(range_value if range_value is not None else spread),
        "shift": float(shift) if shift is not None else None,
        "range": float(range_value) if range_value is not None else None,
        "hold_count": hold_count,
        "ld_last": float(ld[-1]),
        "convergence_mean_shift_limit": profile.convergence_mean_shift_limit,
        "convergence_range_cap": profile.convergence_range_cap,
        "convergence_hold_rows": profile.convergence_hold_rows,
        "convergence_window": profile.convergence_window,
        "iterations": iterations,
        "converged": converged,
    }
