import os
import shutil
import math
import logging
import json
import copy
import statistics
import struct
import hashlib
import time
import subprocess
import tempfile
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .stl_geometry import orient_stl_to_positive_y, stl_overlaps_half_model, read_stl_triangles, triangle_bbox
from .parse_mesh_summary import parse_mesh_summary
from .compute_profiles import ComputeProfile

log = logging.getLogger(__name__)

DOMAIN_MIN = (-15.0, 0.0, -20.0)
DOMAIN_MAX = (60.0, 20.0, 20.0)


def background_divisions(cell_size: float) -> tuple[int, int, int]:
    """Return blockMesh divisions that approximate cubic cells for this domain."""
    if not math.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("cell_size must be a finite value > 0")
    return tuple(
        int(round((DOMAIN_MAX[i] - DOMAIN_MIN[i]) / cell_size))
        for i in range(3)
    )


_DEFAULT_BACKGROUND_DIVISIONS = background_divisions(0.4)


def compute_first_layer_thickness(
    y_plus_target: float,
    freestream_velocity: float,
    mean_chord: float,
    kinematic_viscosity: float,
    density: float = None,
    dynamic_viscosity: float = None,
    *,
    schlichting: bool = False,
):
    """Compute the first wall-adjacent cell height based on a target y+.

    Parameters
    ----------
    y_plus_target : float
        Desired wall y-plus, typically 1 for low-Re viscous layers.
    freestream_velocity : float
        Free-stream velocity [m/s].
    mean_chord : float
        Mean aerodynamic chord [m].  This is passed in from the existing wing/
        geometry calculations rather than recomputed here.
    kinematic_viscosity : float
        Kinematic viscosity [m^2/s].
    density : float | None
        Fluid density [kg/m^3].
    dynamic_viscosity : float | None
        Dynamic viscosity [Pa*s]. If provided and density is None, density is
        inferred via rho = mu / nu.
    schlichting : bool, default False
        Use the Schlichting flat-plate estimate when True.

    Returns
    -------
    dict
        Includes the final y1 in meters plus intermediate values Re, Cf, u_tau,
        and density for UI/debug output.
    """
    if mean_chord <= 0:
        raise ValueError("mean_chord must be > 0")
    if kinematic_viscosity <= 0:
        raise ValueError("kinematic_viscosity must be > 0")
    if freestream_velocity <= 0:
        raise ValueError("freestream_velocity must be > 0")
    if y_plus_target <= 0:
        raise ValueError("y_plus_target must be > 0")

    if density is None:
        if dynamic_viscosity is not None:
            density = dynamic_viscosity / kinematic_viscosity
        else:
            density = 1.225
    if density <= 0:
        raise ValueError("density must be > 0")

    Re = freestream_velocity * mean_chord / kinematic_viscosity

    if schlichting:
        # Schlichting correlation for a smooth flat plate.
        # This is a more detailed approximation than the simple 0.058 * Re^-0.2.
        # It switches to a laminar value when Re is low enough for the boundary
        # layer to remain laminar.
        if Re <= 5e5:
            Cf = 1.328 / math.sqrt(Re)
        else:
            Cf = 0.074 / (Re ** 0.2)
    else:
        if Re > 5e5:
            Cf = 0.058 * (Re ** -0.2)
        else:
            # Transitional/low-Re approximation keeps the formula stable and
            # physically meaningful for the small-UAV regime requested here.
            Cf = 0.074 * (Re ** -0.2)

    tau_wall = 0.5 * Cf * density * (freestream_velocity ** 2)
    u_tau = math.sqrt(tau_wall / density)
    y1 = y_plus_target * kinematic_viscosity / u_tau

    return {
        "Re": Re,
        "Cf": Cf,
        "tau_wall": tau_wall,
        "u_tau": u_tau,
        "y1_m": y1,
        "density": density,
        "mean_chord": mean_chord,
        "y_plus_target": y_plus_target,
    }


def validate_absolute_layer_sizes(
    first_layer_thickness: float,
    final_layer_thickness: float,
    min_thickness: float,
    n_surface_layers: int,
    expansion_ratio: float,
    *,
    relative_sizes: bool,
):
    """Reject mixed relative/absolute sizing before writing snappyHexMeshDict."""
    if n_surface_layers <= 0:
        raise ValueError("n_surface_layers must be > 0")
    if expansion_ratio <= 0:
        raise ValueError("expansion_ratio must be > 0")
    if first_layer_thickness <= 0:
        raise ValueError("first_layer_thickness must be > 0")
    if final_layer_thickness <= 0 or min_thickness <= 0:
        raise ValueError("finalLayerThickness and minThickness must be > 0")
    if relative_sizes:
        raise ValueError(
            "relativeSizes=true is incompatible with absolute layer thicknesses computed from y+; "
            "set relativeSizes=false and keep all layer thicknesses in meters."
        )
    if final_layer_thickness < first_layer_thickness:
        raise ValueError(
            "finalLayerThickness must be >= first_layer_thickness when using absolute layer sizing."
        )
    if min_thickness > first_layer_thickness:
        raise ValueError("minThickness must not exceed first_layer_thickness in absolute units.")

    expected_final = first_layer_thickness * (expansion_ratio ** max(n_surface_layers - 1, 0))
    if abs(final_layer_thickness - expected_final) > 1e-12 * max(1.0, expected_final):
        raise ValueError(
            "finalLayerThickness must equal first_layer_thickness * expansion_ratio^(nSurfaceLayers-1) "
            "for absolute layer sizing."
        )


def compute_local_cell_size_at_wing(
    background_x: int = _DEFAULT_BACKGROUND_DIVISIONS[0],
    background_y: int = _DEFAULT_BACKGROUND_DIVISIONS[1],
    background_z: int = _DEFAULT_BACKGROUND_DIVISIONS[2],
    surface_level_max: int = 6,
    *,
    domain_length: float = DOMAIN_MAX[0] - DOMAIN_MIN[0],
    domain_height: float = DOMAIN_MAX[1] - DOMAIN_MIN[1],
    domain_width: float = DOMAIN_MAX[2] - DOMAIN_MIN[2],
    normal_axis: str = "z",
):
    """Return the local near-wing cell size from the real background mesh geometry.

    The blockMesh domain extents are fixed by the template and the background grid is
    defined by background_x/y/z. We divide the domain size along the requested axis by
    its background count and then by the finest wing surface refinement level.
    """
    if surface_level_max < 0:
        raise ValueError("surface_level_max must be >= 0")
    if background_x <= 0 or background_y <= 0 or background_z <= 0:
        raise ValueError("background_x/y/z must all be > 0")

    domain_sizes = {"x": float(domain_length), "y": float(domain_height), "z": float(domain_width)}
    axis = normal_axis.lower()
    if axis not in domain_sizes:
        raise ValueError(f"Unsupported normal_axis={normal_axis!r}; expected one of {tuple(domain_sizes)}")

    base_cell_size = domain_sizes[axis] / float({"x": background_x, "y": background_y, "z": background_z}[axis])
    local_cell_size = base_cell_size / (2 ** int(surface_level_max))
    return float(local_cell_size)


def solve_boundary_layer_stack(
    first_layer_thickness: float,
    target_final_thickness: float,
    min_n_layers: int = 20,
    expansion_ratio_bounds: tuple[float, float] = (1.05, 1.3),
):
    """Solve a consistent n_layers/expansion_ratio pair from the first layer and target thickness.

    The solver starts from the 20-layer floor and increases the number of layers until the
    solved growth rate falls within the permitted range. If even a very large layer count
    cannot satisfy the bound, it clamps the ratio to the upper bound and logs a warning.
    """
    if first_layer_thickness <= 0:
        raise ValueError("first_layer_thickness must be > 0")
    if target_final_thickness <= 0:
        raise ValueError("target_final_thickness must be > 0")
    if min_n_layers <= 0:
        raise ValueError("min_n_layers must be > 0")
    if len(expansion_ratio_bounds) != 2:
        raise ValueError("expansion_ratio_bounds must be a 2-tuple (lower, upper)")

    lower_bound, upper_bound = expansion_ratio_bounds
    if lower_bound <= 0 or upper_bound <= 0 or lower_bound > upper_bound:
        raise ValueError("expansion_ratio_bounds must satisfy 0 < lower <= upper")

    n_layers = max(int(min_n_layers), 20)
    warning = None
    expansion_ratio = float("nan")

    for _ in range(10000):
        if n_layers <= 1:
            raise ValueError("n_layers must be >= 2 to compute expansion_ratio")

        solved_ratio = (target_final_thickness / first_layer_thickness) ** (1.0 / (n_layers - 1))
        if solved_ratio < lower_bound:
            n_layers += 1
            continue
        if solved_ratio > upper_bound:
            # Increase n_layers to lower the growth rate back into the valid window.
            # If the target is genuinely impossible to reach without runaway growth,
            # fall back to the upper bound and keep a warning instead of exploding the ratio.
            if n_layers >= 10000:
                expansion_ratio = float(upper_bound)
                warning = (
                    "Target final thickness is too far from the first layer for a sane growth rate; "
                    "clamped expansion_ratio to the upper bound and left final_layer_thickness below target."
                )
                break
            n_layers += 1
            continue

        expansion_ratio = float(solved_ratio)
        break
    else:
        expansion_ratio = float(upper_bound)
        warning = (
            "Target final thickness could not be reached within the configured growth bounds; "
            "clamped expansion_ratio to the upper bound."
        )

    final_layer_thickness = first_layer_thickness * (expansion_ratio ** max(n_layers - 1, 0))
    if n_layers < 20:
        raise AssertionError("n_layers must be >= 20 before returning a boundary-layer stack")

    result = {
        "n_layers": int(n_layers),
        "expansion_ratio": float(expansion_ratio),
        "first_layer_thickness": float(first_layer_thickness),
        "final_layer_thickness": float(final_layer_thickness),
        "warning": warning,
    }
    if warning is not None:
        log.warning(warning)
    return result


def compute_boundary_layers(
    y_plus_target: float,
    Re: float,
    chord: float,
    freestream_velocity: float,
    kinematic_viscosity: float,
    n_layers: int = None,
    expansion_ratio: float = None,
    *,
    density: float = None,
    dynamic_viscosity: float = None,
    feature_level: int = 6,
    surface_level_max: int = 6,
    base_cell_size: float = None,
    background_x: int = None,
    background_y: int = None,
    background_z: int = None,
    domain_length: float = 75.0,
    domain_height: float = 20.0,
    domain_width: float = 40.0,
    normal_axis: str = "z",
):
    """Compute a boundary-layer stack consistent with the snappyHexMesh layer dict.

    Manual override path: pass explicit n_layers and expansion_ratio to keep the old
    fixed-growth behavior. Auto-solve path: omit or set either value to None to derive
    the stack from the actual local wing cell size and a wall-normal mesh-resolution model.
    """
    first_layer = compute_first_layer_thickness(
        y_plus_target=y_plus_target,
        freestream_velocity=freestream_velocity,
        mean_chord=chord,
        kinematic_viscosity=kinematic_viscosity,
        density=density,
        dynamic_viscosity=dynamic_viscosity,
    )
    first_layer_thickness = float(first_layer["y1_m"])

    if n_layers is not None or expansion_ratio is not None:
        if n_layers is None or expansion_ratio is None:
            raise ValueError("Both n_layers and expansion_ratio must be supplied together for manual override mode.")
        if n_layers <= 0:
            raise ValueError("n_layers must be > 0")
        if expansion_ratio <= 0:
            raise ValueError("expansion_ratio must be > 0")
        final_layer_thickness = first_layer_thickness * (expansion_ratio ** max(n_layers - 1, 0))
        min_thickness = first_layer_thickness * 0.1
        total_bl = first_layer_thickness * ((expansion_ratio ** n_layers - 1.0) / (expansion_ratio - 1.0)) if abs(expansion_ratio - 1.0) > 1e-12 else first_layer_thickness * n_layers
        warning = None
        suggestion = None
        if base_cell_size is None:
            pad = 0.5
            base_cell_size = pad / (2 ** max(feature_level, surface_level_max))
        if total_bl > base_cell_size:
            suggestion = "reduce expansion_ratio or increase n_layers"
            warning = (
                f"Boundary-layer thickness {total_bl:.3e} m exceeds the estimated near-wall cell size "
                f"{base_cell_size:.3e} m. Consider increasing n_layers and/or lowering expansion_ratio."
            )

        validate_absolute_layer_sizes(
            first_layer_thickness=float(first_layer_thickness),
            final_layer_thickness=float(final_layer_thickness),
            min_thickness=float(min_thickness),
            n_surface_layers=int(n_layers),
            expansion_ratio=float(expansion_ratio),
            relative_sizes=False,
        )
        return {
            "add_layers": True,
            "n_surface_layers": int(n_layers),
            "expansion_ratio": float(expansion_ratio),
            "final_layer_thickness": float(final_layer_thickness),
            "final_layer_thickness_openfoam": float(final_layer_thickness),
            "first_layer_thickness": first_layer_thickness,
            "min_thickness": float(min_thickness),
            "total_boundary_layer_thickness": float(total_bl),
            "Re": float(Re),
            "Cf": float(first_layer["Cf"]),
            "u_tau": float(first_layer["u_tau"]),
            "warning": warning,
            "recommended_action": suggestion,
        }

    if base_cell_size is None:
        bg_x = background_x if background_x is not None else _DEFAULT_BACKGROUND_DIVISIONS[0]
        bg_y = background_y if background_y is not None else _DEFAULT_BACKGROUND_DIVISIONS[1]
        bg_z = background_z if background_z is not None else _DEFAULT_BACKGROUND_DIVISIONS[2]
        base_cell_size = compute_local_cell_size_at_wing(
            background_x=bg_x,
            background_y=bg_y,
            background_z=bg_z,
            surface_level_max=surface_level_max,
            domain_length=domain_length,
            domain_height=domain_height,
            domain_width=domain_width,
            normal_axis=normal_axis,
        )

    solved = solve_boundary_layer_stack(
        first_layer_thickness=first_layer_thickness,
        target_final_thickness=base_cell_size,
        min_n_layers=20,
        expansion_ratio_bounds=(1.05, 1.3),
    )

    n_layers = int(solved["n_layers"])
    expansion_ratio = float(solved["expansion_ratio"])
    final_layer_thickness = float(solved["final_layer_thickness"])
    min_thickness = first_layer_thickness * 0.1
    total_bl = first_layer_thickness * ((expansion_ratio ** n_layers - 1.0) / (expansion_ratio - 1.0)) if abs(expansion_ratio - 1.0) > 1e-12 else first_layer_thickness * n_layers
    warning = solved.get("warning")
    suggestion = None
    if total_bl > base_cell_size:
        suggestion = "reduce expansion_ratio or increase n_layers"
        warning = (warning + "; " if warning else "") + (
            f"Boundary-layer thickness {total_bl:.3e} m exceeds the local wing cell size {base_cell_size:.3e} m. "
            "Consider raising n_layers or reducing expansion_ratio."
        )

    validate_absolute_layer_sizes(
        first_layer_thickness=float(first_layer_thickness),
        final_layer_thickness=float(final_layer_thickness),
        min_thickness=float(min_thickness),
        n_surface_layers=int(n_layers),
        expansion_ratio=float(expansion_ratio),
        relative_sizes=False,
    )
    return {
        "add_layers": True,
        "n_surface_layers": int(n_layers),
        "expansion_ratio": float(expansion_ratio),
        "final_layer_thickness": float(final_layer_thickness),
        "final_layer_thickness_openfoam": float(final_layer_thickness),
        "first_layer_thickness": first_layer_thickness,
        "min_thickness": float(min_thickness),
        "total_boundary_layer_thickness": float(total_bl),
        "Re": float(Re),
        "Cf": float(first_layer["Cf"]),
        "u_tau": float(first_layer["u_tau"]),
        "warning": warning,
        "recommended_action": suggestion,
    }


@dataclass
class MeshConfig:
    """
    All tuneable snappyHexMesh and boundary layer parameters.
    Defaults match current hardcoded values for backward compatibility.
    """
    # Background mesh
    background_cell_size: float = 0.4
    background_x: int | None = None
    background_y: int | None = None
    background_z: int | None = None
    # simpleGrading of the background blockMesh (gx, gy, gz); > 1 makes
    # cells progressively larger in the + direction of each axis, < 1
    # progressively smaller. Uniform (1, 1, 1) by default.
    block_grading: tuple[float, float, float] = (1.0, 1.0, 1.0)

    # Surface refinement.
    surface_level_min: int = 4
    surface_level_max: int = 6
    feature_level: int | None = None
    wing_root_level_min: int | None = None
    wing_root_level_max: int | None = None
    refinement_box_level: int = 2
    wake_level: int = 3
    resolve_feature_angle: float = 30.0
    n_smooth_patch: int = 5
    snap_tolerance: float = 2.0
    n_solve_iter: int = 100
    n_feature_snap_iter: int = 15
    implicit_feature_snap: bool = True

    # Near-wall resolution guard.
    max_near_wall_ratio: float = 100.0
    max_near_wall_ratio_cap: float = 150.0

    # Cell counts
    max_local_cells: int = 10000000
    max_global_cells: int = 30000000
    n_cells_between_levels: int = 4 # # FIXED: was 2, reduces layer truncation
    max_final_cells: int = 6_000_000
    # deprecated, unused: kept so persisted configs still load
    cell_cap_tolerance: int = 1_000_000
    castellated_target_fraction: float = 0.78
    max_mesh_attempts: int = 1
    allow_remesh_on_cap_exceeded: bool = True
    # max_final_cells is the soft target; above hard_max_final_cells (default 1.25x) remesh/raise
    hard_max_final_cells: int | None = None
    # actual_final / raw_estimate; the runner replaces it by the rolling median of the history
    estimate_correction_factor: float = 1.17
    estimate_history_window: int = 5
    estimate_history_path: str | None = None
    estimated_avg_layer_fraction: float = 0.75

    # Boundary layer
    add_layers: bool = True
    auto_layer_stack: bool = True
    layer_target_fraction: float = 1.0
    layer_expansion_bounds: tuple[float, float] = (1.1, 1.25)
    max_surface_layers: int = 40
    n_surface_layers: int = 20
    expansion_ratio: float = 1.12
    first_layer_thickness: float = 1.0e-05
    final_layer_thickness: float | None = None
    min_thickness: float | None = None
    relative_sizes: bool = False
    feature_angle: float = 180.0
    feature_included_angle: float | None = None
    slip_feature_angle: float = 30.0
    n_grow: int = 0
    n_buffer_cells_no_extrude: int = 0
    # Layer-extrusion robustness values taken from meshes that reached >=94 % coverage
    n_relax_iter: int = 100
    n_layer_iter: int = 150
    n_relaxed_iter: int = 5
    n_relaxed_iter_layers: int = 20
    n_smooth_surface_normals: int = 20
    n_smooth_normals: int = 3
    n_smooth_thickness: int = 20
    max_face_thickness_ratio: float = 0.7
    max_thick_to_medial_ratio: float = 0.5
    # snappy's default 1e-30 rejects ~10-20 degenerate tets that collapse layers on the whole wing
    min_tet_quality: float = -1e30
    # main meshQualityControls minDeterminant (the relaxed block stays at 1e-30)
    min_determinant: float = 1e-6
    # scales the distance-refinement shells around wing_surface (1.0 = 0.25/0.75 chord)
    shell_distance_scale: float = 1.0
    min_medial_axis_angle: float = 90.0
    tip_thickness_limit_fraction: float = 0.5
    max_total_layer_thickness: float | None = None
    max_mesh_retries: int = 2
    wing_surface_min_coverage: float = 0.95
    # coverage between this floor and wing_surface_min_coverage is accepted as degraded
    wing_surface_accept_coverage: float = 0.80
    wing_surface_min_avg_layer_fraction: float = 0.75
    wing_root_min_coverage: float = 0.80
    wing_root_min_avg_layer_fraction: float = 0.5
    inflation_history_path: str | None = None
    inflation_history_window: int = 20
    layer_inflation_default: float = 3.0

    # Retry ladder structural parameters (per rung)
    # These control layer extrusion robustness without changing y+ (first_layer_thickness,
    # expansion_ratio, n_surface_layers remain fixed unless allow_layer_count_reduction=True)
    rung_max_face_thickness_ratio: tuple[float, ...] = (0.5, 0.7, 0.9)
    rung_feature_angle: tuple[float, ...] = (150.0, 180.0, 180.0)
    rung_max_thick_to_medial_ratio: tuple[float, ...] = (0.3, 0.4, 0.5)
    rung_n_relax_iter: tuple[int, ...] = (50, 60, 70)
    rung_n_layer_iter: tuple[int, ...] = (50, 80, 100)
    rung_min_thickness_factor: tuple[float, ...] = (1.0, 0.5, 0.25)

    # Allow reducing n_surface_layers/expansion_ratio on final rung (default False to preserve y+)
    allow_layer_count_reduction: bool = False
    # "capped_total" (needs allow_layer_count_reduction) trades layer count for a larger expansion ratio
    layer_profile: str = "fixed_first_layer"
    expansion_ratio_cap: float = 1.3

    # Layer gate: coverage AND share of faces with >= min_layers_required layers (avg layers is log-only)
    min_layers_required: int = 10
    min_face_fraction_with_min_layers: float = 0.9
    # writes nSurfaceLayers/thickness fields and layer sets for post-mesh diagnostics
    write_layer_fields: bool = True

    # Accept best mesh even if degraded after all retries exhausted
    accept_best_mesh_on_exhaustion: bool = True

    # Adaptive mesh parameters
    max_probe_iters: int = 4

    # First-layer percentile gates used by mesh sweep diagnostics.
    first_layer_p90_max_factor: float = 3.0
    first_layer_p99_max_factor: float = 5.0

    # Solver quality gates
    max_non_ortho: int = 90
    max_boundary_skewness: int = 20

    # Mesh download control
    download_mesh_on_accept: bool = False

    # Fluid seed point for snappyHexMesh (dynamically derived by MeshGenerator)
    location_in_mesh: str = "(-1.0 0.5 0.0)"

    def __post_init__(self):
        self._wing_root_level_min_derived = self.wing_root_level_min is None
        self._wing_root_level_max_derived = self.wing_root_level_max is None
        self._min_thickness_explicit = self.min_thickness is not None
        self._background_divisions_derived = all(
            value is None for value in (self.background_x, self.background_y, self.background_z)
        )
        if not math.isfinite(self.background_cell_size) or self.background_cell_size <= 0:
            raise ValueError("background_cell_size must be a finite value > 0")
        divisions = (self.background_x, self.background_y, self.background_z)
        if self._background_divisions_derived:
            self.background_x, self.background_y, self.background_z = background_divisions(
                self.background_cell_size
            )
        elif any(value is None for value in divisions):
            raise ValueError(
                "background_x, background_y, and background_z must be supplied together"
            )
        self._validate_background_grid()
        if self.max_final_cells <= 0:
            raise ValueError("max_final_cells must be > 0")
        if self.cell_cap_tolerance < 0:
            raise ValueError("cell_cap_tolerance must be >= 0")
        if not 0 < self.castellated_target_fraction <= 1:
            raise ValueError("castellated_target_fraction must be in (0, 1]")
        if self.max_mesh_attempts < 1:
            raise ValueError("max_mesh_attempts must be >= 1")
        if self.hard_max_final_cells is not None and self.hard_max_final_cells < self.max_final_cells:
            raise ValueError("hard_max_final_cells must be >= max_final_cells")
        if self.estimate_correction_factor <= 0:
            raise ValueError("estimate_correction_factor must be > 0")
        if self.estimate_history_window < 1:
            raise ValueError("estimate_history_window must be >= 1")
        if self.max_near_wall_ratio <= 0 or self.max_near_wall_ratio_cap <= 0:
            raise ValueError("near-wall ratios must be > 0")
        if not 0 < self.layer_target_fraction:
            raise ValueError("layer_target_fraction must be > 0")
        if self.max_surface_layers < 1:
            raise ValueError("max_surface_layers must be >= 1")
        if self.layer_profile not in ("fixed_first_layer", "capped_total"):
            raise ValueError("layer_profile must be 'fixed_first_layer' or 'capped_total'")
        if self.expansion_ratio_cap < 1.0:
            raise ValueError("expansion_ratio_cap must be >= 1")
        if self.min_layers_required < 1:
            raise ValueError("min_layers_required must be >= 1")
        if not 0 <= self.min_face_fraction_with_min_layers <= 1:
            raise ValueError("min_face_fraction_with_min_layers must be in [0, 1]")
        if not 0 <= self.estimated_avg_layer_fraction <= 1:
            raise ValueError("estimated_avg_layer_fraction must be in [0, 1]")
        self.revalidate()

    def _validate_background_grid(self) -> None:
        if not math.isfinite(self.background_cell_size) or self.background_cell_size <= 0:
            raise ValueError("background_cell_size must be a finite value > 0")
        divisions = (self.background_x, self.background_y, self.background_z)
        if any(value is None or int(value) <= 0 for value in divisions):
            raise ValueError("background_x/y/z must all be > 0")
        cell_sizes = tuple(
            (DOMAIN_MAX[i] - DOMAIN_MIN[i]) / int(value)
            for i, value in enumerate(divisions)
        )
        if max(cell_sizes) / min(cell_sizes) > 1.05:
            log.warning(
                "Background cells are anisotropic by %.1f%% (dx=%.6g, dy=%.6g, dz=%.6g m)",
                (max(cell_sizes) / min(cell_sizes) - 1.0) * 100.0,
                *cell_sizes,
            )

    @classmethod
    def from_legacy(cls, **kw):
        """Construct from a persisted config that still uses legacy refinement keys."""
        aliases = {
            "ref_min": "surface_level_min",
            "ref_max": "surface_level_max",
            "ref_feature": "feature_level",
        }
        mapped = dict(kw)
        for legacy_key, current_key in aliases.items():
            if legacy_key in mapped:
                legacy_value = mapped.pop(legacy_key)
                mapped.setdefault(current_key, legacy_value)
        return cls(**mapped)

    def local_wall_cell_size(self) -> float:
        cell_sizes = (
            (DOMAIN_MAX[i] - DOMAIN_MIN[i]) / int(value)
            for i, value in enumerate((self.background_x, self.background_y, self.background_z))
        )
        return min(cell_sizes) / (2 ** int(self.surface_level_max))

    def revalidate(self) -> None:
        """Re-derive values tied to current refinement and first-layer settings."""
        if not 0 < self.min_determinant <= 0.001:
            raise ValueError("min_determinant must be in (0, 0.001]")
        self.feature_level = max(int(self.feature_level or 0), int(self.surface_level_max))
        if self._wing_root_level_min_derived:
            self.wing_root_level_min = max(0, int(self.surface_level_min) - 1)
        if self._wing_root_level_max_derived:
            self.wing_root_level_max = max(
                int(self.wing_root_level_min), int(self.surface_level_max) - 1
            )
        if self.first_layer_thickness <= 0:
            raise ValueError(
                "first_layer_thickness must be set explicitly by compute_first_layer_thickness()/"
                "compute_boundary_layers(); it must not be inferred from min_thickness or final_layer_thickness."
            )

        if not self._min_thickness_explicit:
            self.min_thickness = float(self.first_layer_thickness * 0.1)
        elif self.min_thickness is None:
            self._min_thickness_explicit = False
            self.min_thickness = float(self.first_layer_thickness * 0.1)
        else:
            self.min_thickness = float(self.min_thickness)
        self.final_layer_thickness = float(
            self.first_layer_thickness * (self.expansion_ratio ** max(self.n_surface_layers - 1, 0))
        )
        if self.relative_sizes:
            raise ValueError("MeshConfig uses absolute y+-based layer thicknesses; relative_sizes must be False.")
        validate_absolute_layer_sizes(
            first_layer_thickness=self.first_layer_thickness,
            final_layer_thickness=self.final_layer_thickness,
            min_thickness=self.min_thickness,
            n_surface_layers=self.n_surface_layers,
            expansion_ratio=self.expansion_ratio,
            relative_sizes=False,
        )


def compute_mesh_config_hash(cfg: MeshConfig) -> str:
    """Return MD5 hash of MeshConfig fields that affect the snappyHexMesh output."""
    relevant_keys = [
        "background_cell_size", "background_x", "background_y", "background_z", "block_grading",
        "surface_level_min", "surface_level_max", "feature_level",
        "refinement_box_level", "wake_level", "wing_root_level_min", "wing_root_level_max",
        "resolve_feature_angle",
        "n_smooth_patch", "snap_tolerance", "n_solve_iter", "n_feature_snap_iter",
        "implicit_feature_snap", "add_layers", "auto_layer_stack", "layer_target_fraction",
        "layer_expansion_bounds", "max_surface_layers", "n_surface_layers", "expansion_ratio",
        "first_layer_thickness", "final_layer_thickness", "min_thickness",
        "feature_angle", "slip_feature_angle", "n_grow", "n_buffer_cells_no_extrude",
        "n_relax_iter", "n_layer_iter", "n_relaxed_iter", "n_relaxed_iter_layers",
        "n_smooth_surface_normals", "n_smooth_normals", "n_smooth_thickness",
        "max_face_thickness_ratio", "max_thick_to_medial_ratio", "min_tet_quality", "min_determinant", "min_medial_axis_angle",
        "tip_thickness_limit_fraction", "max_total_layer_thickness",
        "max_local_cells", "max_global_cells", "n_cells_between_levels",
        "max_near_wall_ratio", "shell_distance_scale", "layer_profile", "expansion_ratio_cap",
    ]
    data = {k: getattr(cfg, k, None) for k in relevant_keys}
    raw = json.dumps(data, sort_keys=True, default=str)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def _stl_paths(geometry) -> tuple[str, str | None]:
    if isinstance(geometry, dict):
        return geometry.get("surface"), geometry.get("root")
    return geometry, None


def _clipped_box_volume(box_min, box_max, domain_min, domain_max) -> float:
    lengths = [
        max(0.0, min(box_max[i], domain_max[i]) - max(box_min[i], domain_min[i]))
        for i in range(3)
    ]
    return lengths[0] * lengths[1] * lengths[2]


def _triangles_area(triangles) -> float:
    total = 0.0
    for tri in triangles:
        a, b, c = tri["v1"], tri["v2"], tri["v3"]
        u = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
        v = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
        total += 0.5 * math.sqrt(
            (u[1] * v[2] - u[2] * v[1]) ** 2
            + (u[2] * v[0] - u[0] * v[2]) ** 2
            + (u[0] * v[1] - u[1] * v[0]) ** 2
        )
    return total


_REFERENCE_FINAL_CELLS = 12_090_934
# Fitted on real meshes: the untruncated 9.44 M run (chord 0.262, 89x128x41, levels 4-5,
# box 1, wake 2) gives raw/actual = 1.01 once the offset-shell edge term is included.
# Runs cut short by the maxGlobalCells guard (e.g. 6.76 M) are only lower bounds.
_CASTELLATED_CALIBRATION = 1.02
# 12.09 M final at the reference config: 2.196 M layer cells on 240 k faces x 15.
_LAYER_CALIBRATION = 0.610
_STL_AREA_CACHE: dict[tuple[str, int, int], float] = {}


def _stl_area(path: str) -> float:
    stat = Path(path).stat()
    key = (path, stat.st_mtime_ns, stat.st_size)
    if key not in _STL_AREA_CACHE:
        _STL_AREA_CACHE[key] = _triangles_area(read_stl_triangles(path))
    return _STL_AREA_CACHE[key]


def _raw_mesh_cell_components(geometry, cfg: MeshConfig) -> dict[str, float]:
    """Estimate mesh cells from STL facets, block divisions, and configured regions."""
    surface_path, root_path = _stl_paths(geometry)
    if not surface_path or not Path(surface_path).is_file():
        raise FileNotFoundError(f"Wing surface STL not found: {surface_path!r}")

    surface_area = _stl_area(str(surface_path))
    if surface_area <= 0:
        raise ValueError(f"Wing surface STL has no triangles: {surface_path}")
    root_area = _stl_area(str(root_path)) if root_path and Path(root_path).is_file() else 0.0

    domain = MeshGenerator._compute_block_domain(surface_path)
    domain_min = (domain["x_min"], domain["y_min"], domain["z_min"])
    domain_max = (domain["x_max"], domain["y_max"], domain["z_max"])
    domain_volume = math.prod(max(0.0, domain_max[i] - domain_min[i]) for i in range(3))
    if domain_volume <= 0:
        raise ValueError(f"Invalid blockMesh domain for {surface_path}")

    box_min, box_max = (-2.0, -1.0, -1.0), (12.0, 8.0, 1.0)
    wake_min, wake_max = (-0.05, -0.05, -0.15), (0.75, 0.85, 0.15)
    box_volume = _clipped_box_volume(box_min, box_max, domain_min, domain_max)
    wake_volume = _clipped_box_volume(wake_min, wake_max, domain_min, domain_max)
    overlap_volume = _clipped_box_volume(
        tuple(max(box_min[i], wake_min[i]) for i in range(3)),
        tuple(min(box_max[i], wake_max[i]) for i in range(3)),
        domain_min,
        domain_max,
    )

    background = float(cfg.background_x * cfg.background_y * cfg.background_z)
    base_cell_volume = domain_volume / background
    box_cells = max(0.0, box_volume - overlap_volume) / base_cell_volume
    wake_cells = wake_volume / base_cell_volume
    box_refinement = box_cells * (8 ** int(cfg.refinement_box_level) - 1)
    wake_refinement = wake_cells * (8 ** max(int(cfg.wake_level), int(cfg.refinement_box_level)) - 1)
    # distance-refinement shells around wing_surface (see snappy refinementRegions)
    bbox = triangle_bbox(read_stl_triangles(str(surface_path)))
    chord = bbox[1][0] - bbox[0][0]
    dist_near = max(0.02, 0.25 * chord) * float(cfg.shell_distance_scale)
    dist_mid = max(0.06, 0.75 * chord) * float(cfg.shell_distance_scale)
    # Offset volume of a thin wing: planform slabs (A*d) plus half-cylinders around the free
    # edges (pi/2*d^2*L, L ~ LE + TE + tip), which dominates for thin, small-chord wings.
    edge_length = 2.0 * (bbox[1][1] - bbox[0][1]) + 0.5 * chord

    def offset_volume(distance: float) -> float:
        return surface_area * distance + 0.5 * math.pi * distance ** 2 * edge_length

    shells = (
        offset_volume(dist_near) * 8 ** int(cfg.surface_level_max)
        + (offset_volume(dist_mid) - offset_volume(dist_near)) * 8 ** int(cfg.surface_level_min)
    ) / base_cell_volume
    # snappy surface cell size is base_cell / 2^level, independent of STL facet count
    base_cell_area = base_cell_volume ** (2.0 / 3.0)
    surface_faces_final = surface_area / base_cell_area * (4 ** int(cfg.surface_level_max))
    surface = surface_faces_final + shells + root_area / base_cell_area * (
        4 ** int(cfg.wing_root_level_max or 0)
    )

    return {
        "surface": surface,
        "wake": box_refinement + wake_refinement,
        "shells": shells,
        "background": background,
        "surface_faces_final": surface_faces_final,
    }


class MeshCapError(RuntimeError):
    """The mesh cannot satisfy the final cell cap (raised before or after meshing)."""


def hard_max_final_cells(cfg: MeshConfig) -> int:
    if cfg.hard_max_final_cells is not None:
        return int(cfg.hard_max_final_cells)
    return math.ceil(1.25 * cfg.max_final_cells)


def _read_estimate_history(path) -> list[dict]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [e for e in data if isinstance(e, dict)] if isinstance(data, list) else []


def load_estimate_correction_factor(cfg: MeshConfig) -> float:
    """Rolling median of recent actual_final / raw_estimate, else cfg.estimate_correction_factor."""
    if not cfg.estimate_history_path:
        return float(cfg.estimate_correction_factor)
    ratios = [
        float(e["final_ratio"]) for e in _read_estimate_history(cfg.estimate_history_path)
        if isinstance(e.get("final_ratio"), (int, float)) and 0 < e["final_ratio"] < 100
    ]
    window = ratios[-cfg.estimate_history_window:]
    if not window:
        return float(cfg.estimate_correction_factor)
    return float(statistics.median(window))


def record_estimate_ratios(cfg: MeshConfig, estimate: dict, summary: dict, mesh_key: str) -> dict | None:
    """Persist actual/estimate ratios of a completed mesh (final, castellated, layers)."""
    final_actual = summary.get("n_cells")
    castellated_actual = summary.get("castellated_cells")
    if not cfg.estimate_history_path or not final_actual or not estimate.get("final"):
        return None
    entry = {
        "mesh_key": mesh_key,
        "time": datetime.now(timezone.utc).isoformat(),
        "final_actual": int(final_actual),
        "final_estimate": int(estimate["final"]),
        "final_ratio": final_actual / estimate["final"],
    }
    if castellated_actual and estimate.get("castellated"):
        entry["castellated_actual"] = int(castellated_actual)
        entry["castellated_estimate"] = int(estimate["castellated"])
        entry["castellated_ratio"] = castellated_actual / estimate["castellated"]
        if estimate.get("layers"):
            entry["layers_actual"] = int(final_actual) - int(castellated_actual)
            entry["layers_estimate"] = int(estimate["layers"])
            entry["layers_ratio"] = entry["layers_actual"] / estimate["layers"]
    path = Path(cfg.estimate_history_path)
    history = _read_estimate_history(path)
    history.append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(history[-max(50, cfg.estimate_history_window):], indent=2), encoding="utf-8"
    )
    return entry


def _snappy_guard_cells(castellated_estimate: float, cfg: MeshConfig) -> int:
    """snappy stops refining at this limit, so keep it above both the estimate and the hard cap."""
    return math.ceil(max(
        castellated_estimate * cfg.estimate_correction_factor * 1.25, hard_max_final_cells(cfg)
    ))


def estimate_mesh_cells(geometry, cfg: MeshConfig) -> dict[str, int | float]:
    """Return calibrated castellated and final cell estimates by component.

    The component model is normalized to the recorded 9,894,641-cell
    castellated mesh at divisions (88, 76, 44), surface levels 4-6,
    refinement-box level 2, and wake level 3.
    """
    components = _raw_mesh_cell_components(geometry, cfg)
    calibration = _CASTELLATED_CALIBRATION

    scaled = {
        name: int(round(float(components[name]) * calibration))
        for name in ("surface", "wake", "background")
    }
    castellated = int(round(
        sum(float(components[name]) for name in ("surface", "wake", "background"))
        * calibration
    ))
    scaled["background"] += castellated - sum(scaled.values())
    # Layer cells: faces x layers x avg fraction (conservative: the 4.47 M run grew fewer).
    layer_calibration = _LAYER_CALIBRATION
    layers = int(math.ceil(
        components["surface_faces_final"]
        * int(cfg.n_surface_layers)
        * float(cfg.estimated_avg_layer_fraction)
        * layer_calibration
    )) if cfg.add_layers else 0
    return {
        **scaled,
        "layers": layers,
        "castellated": castellated,
        "final": castellated + layers,
        "surface_faces_final": components["surface_faces_final"],
    }


def choose_mesh_config(geometry, cfg: MeshConfig) -> MeshConfig:
    """Choose the finest deterministic mesh configuration estimated under the final cap."""
    selected = copy.deepcopy(cfg)
    selected_surface, _ = _stl_paths(geometry)
    domain = MeshGenerator._compute_block_domain(selected_surface)
    domain_sizes = (
        domain["x_max"] - domain["x_min"],
        domain["y_max"],
        domain["z_max"] - domain["z_min"],
    )

    candidates = [selected]
    labels = ["initial"]

    def add_step(label: str, mutate) -> None:
        step = copy.deepcopy(candidates[-1])
        mutate(step)
        candidates.append(step)
        labels.append(label)

    def lower_levels(step: MeshConfig) -> None:
        step.surface_level_max = min(step.surface_level_max, 5)
        step.feature_level = min(int(step.feature_level or 5), 5)
        step.revalidate()

    def lower_surface_min(step: MeshConfig) -> None:
        step.surface_level_min = max(1, min(step.surface_level_min, 3))
        step.revalidate()

    def lower_cells_between(step: MeshConfig) -> None:
        step.n_cells_between_levels = min(step.n_cells_between_levels, 3)

    def lower_root_levels(step: MeshConfig) -> None:
        step.wing_root_level_min = max(0, int(step.wing_root_level_min) - 1)
        step.wing_root_level_max = max(
            step.wing_root_level_min, int(step.wing_root_level_max) - 1
        )

    def lower_regions(step: MeshConfig) -> None:
        step.refinement_box_level = max(0, step.refinement_box_level - 1)
        step.wake_level = max(0, step.wake_level - 1)

    if selected.surface_level_max > 5:
        add_step("surface_level_max/feature_level -> 5", lower_levels)
    if selected.surface_level_min > 3:
        add_step("surface_level_min -> 3", lower_surface_min)
    add_step("n_cells_between_levels -> 3", lower_cells_between)
    add_step("wing_root levels -1", lower_root_levels)
    # Extra levers, reached only when the ladder above does not fit.
    add_step("wake/refinement box levels -1", lower_regions)
    add_step("surface_level_min -1", lambda s: (
        setattr(s, "surface_level_min", max(1, s.surface_level_min - 1)),
        s.revalidate(),
    ))
    add_step("wake/refinement box levels -1 (again)", lower_regions)
    # Thinner distance shells: the dominant cell sink for larger wings once levels are minimal.
    for shell_scale in (0.7, 0.5, 0.35):
        add_step(
            f"shell_distance_scale -> {shell_scale}",
            lambda s, v=shell_scale: setattr(s, "shell_distance_scale", min(s.shell_distance_scale, v)),
        )

    selected_candidate = None
    selected_estimate = None
    factor = float(cfg.estimate_correction_factor)
    target = 0.95 * cfg.max_final_cells
    logger = logging.getLogger(__name__)

    def fits(candidate: MeshConfig, estimate: dict[str, int | float]) -> bool:
        return estimate["final"] * factor <= target

    for label, candidate in zip(labels, candidates):
        estimate = estimate_mesh_cells(geometry, candidate)
        logger.info(
            "Mesh cap step | %-40s | raw %11s -> corrected %11s (x%.3f, target %s)",
            label, f"{estimate['final']:,}", f"{int(estimate['final'] * factor):,}",
            factor, f"{int(target):,}",
        )
        if fits(candidate, estimate):
            selected_candidate, selected_estimate = candidate, estimate
            break

    if selected_candidate is None and cfg.allow_layer_count_reduction:
        candidate = copy.deepcopy(candidates[-1])
        for layer_count in range(candidate.n_surface_layers - 1, 0, -1):
            candidate.n_surface_layers = layer_count
            candidate.revalidate()
            estimate = estimate_mesh_cells(geometry, candidate)
            if fits(candidate, estimate):
                selected_candidate, selected_estimate = copy.deepcopy(candidate), estimate
                break

    if selected_candidate is None or selected_estimate is None:
        selected_candidate = candidates[-1]
        selected_estimate = estimate_mesh_cells(geometry, selected_candidate)
        corrected = selected_estimate["final"] * factor
        lever_state = (
            f"levels=({selected_candidate.surface_level_min},{selected_candidate.surface_level_max}), "
            f"feature={selected_candidate.feature_level}, "
            f"box={selected_candidate.refinement_box_level}, wake={selected_candidate.wake_level}, "
            f"root=({selected_candidate.wing_root_level_min},{selected_candidate.wing_root_level_max}), "
            f"nCellsBetweenLevels={selected_candidate.n_cells_between_levels}, "
            f"max_near_wall_ratio={selected_candidate.max_near_wall_ratio}, "
            f"shell_distance_scale={selected_candidate.shell_distance_scale}, "
            f"background=({selected_candidate.background_x},{selected_candidate.background_y},"
            f"{selected_candidate.background_z})"
        )
        table = (
            f"surface={selected_estimate['surface']:,}, wake={selected_estimate['wake']:,}, "
            f"background={selected_estimate['background']:,}, layers={selected_estimate['layers']:,}, "
            f"raw final={selected_estimate['final']:,}, corrected final={int(corrected):,} "
            f"(x{factor:.3f})"
        )
        if corrected > cfg.max_final_cells:
            message = (
                f"No MeshConfig fits max_final_cells={cfg.max_final_cells:,} after all levers; "
                f"leanest estimate: {table}; lever state: {lever_state}"
            )
            logger.error(message)
            raise MeshCapError(message)
        logger.warning(
            "Leanest MeshConfig is between 0.95 and 1.0 x max_final_cells; proceeding: %s; %s",
            table, lever_state,
        )

    selected_candidate.estimate_correction_factor = factor
    background_counts = (
        selected_candidate.background_x,
        selected_candidate.background_y,
        selected_candidate.background_z,
    )
    required_wall_ratio = max(
        domain_sizes[i] / int(background_counts[i])
        / (2 ** int(selected_candidate.surface_level_max))
        / float(selected_candidate.first_layer_thickness)
        for i in range(3)
    )
    if required_wall_ratio > selected_candidate.max_near_wall_ratio:
        old_wall_ratio = selected_candidate.max_near_wall_ratio
        selected_candidate.max_near_wall_ratio = required_wall_ratio
        logger.warning(
            "Preserving configured background divisions; relaxing max_near_wall_ratio "
            "from %.3g to %.3g for surface level %d",
            old_wall_ratio,
            required_wall_ratio,
            selected_candidate.surface_level_max,
        )
    selected_candidate.max_global_cells = _snappy_guard_cells(
        selected_estimate["castellated"], selected_candidate
    )
    selected_candidate.max_local_cells = selected_candidate.max_global_cells
    logger.info(
        "Mesh estimate | component | cells\n"
        "  surface     | %10s\n"
        "  wake/regions| %10s\n"
        "  background  | %10s\n"
        "  layers      | %10s\n"
        "  castellated | %10s\n"
        "  final       | %10s / %s",
        f"{selected_estimate['surface']:,}",
        f"{selected_estimate['wake']:,}",
        f"{selected_estimate['background']:,}",
        f"{selected_estimate['layers']:,}",
        f"{selected_estimate['castellated']:,}",
        f"{selected_estimate['final']:,}",
        f"{selected_candidate.max_final_cells:,}",
    )
    logger.info(
        "Selected mesh levels: surface=(%d,%d), feature=%d, refinementBox=%d, wake=%d, "
        "nCellsBetweenLevels=%d, background=(%d,%d,%d), max_near_wall_ratio=%.1f",
        selected_candidate.surface_level_min,
        selected_candidate.surface_level_max,
        selected_candidate.feature_level,
        selected_candidate.refinement_box_level,
        selected_candidate.wake_level,
        selected_candidate.n_cells_between_levels,
        selected_candidate.background_x,
        selected_candidate.background_y,
        selected_candidate.background_z,
        selected_candidate.max_near_wall_ratio,
    )
    return selected_candidate


class MeshGenerator:
    """
    Generates the base OpenFOAM mesh and configuration files.
    This is intended to be run once per geometry.
    """
    @staticmethod
    def _normalize_mesh_settings(mesh_settings):
        """Normalize legacy alias names to the current MeshConfig field names."""
        if not isinstance(mesh_settings, dict):
            return {}

        normalized = {}
        alias_map = {
            "nx": "background_x",
            "ny": "background_y",
            "nz": "background_z",
            "ref_min": "surface_level_min",
            "ref_max": "surface_level_max",
            "ref_feature": "feature_level",
        }
        for key, value in mesh_settings.items():
            mapped_key = alias_map.get(key, key)
            normalized[mapped_key] = value
        return normalized

    @staticmethod
    def _resolve_layer_thicknesses(cfg):
        """Canonical layer resolution: first_layer_thickness is always explicit."""
        if cfg is None:
            raise ValueError("MeshConfig is required to resolve the layer thickness stack.")

        first_layer = float(getattr(cfg, 'first_layer_thickness', 0.0) or 0.0)
        if first_layer <= 0:
            raise ValueError(
                "first_layer_thickness must be set explicitly by compute_first_layer_thickness()/"
                "compute_boundary_layers(); it must not be guessed from min_thickness or any other proxy."
            )

        n_layers = int(getattr(cfg, 'n_surface_layers', 1) or 1)
        expansion = float(getattr(cfg, 'expansion_ratio', 1.0) or 1.0)
        cfg.revalidate()
        cfg.first_layer_thickness = first_layer
        cfg.final_layer_thickness = first_layer * (expansion ** max(n_layers - 1, 0))
        validate_absolute_layer_sizes(
            first_layer_thickness=float(cfg.first_layer_thickness),
            final_layer_thickness=float(cfg.final_layer_thickness),
            min_thickness=float(cfg.min_thickness),
            n_surface_layers=n_layers,
            expansion_ratio=expansion,
            relative_sizes=False,
        )
        return cfg

    @staticmethod
    def _total_layer_thickness(first_layer_thickness: float, expansion_ratio: float, n_layers: int) -> float:
        """Return the absolute sum of a geometric layer stack in metres."""
        if n_layers <= 0 or expansion_ratio <= 0:
            return 0.0
        if abs(expansion_ratio - 1.0) < 1e-12:
            return first_layer_thickness * n_layers
        return first_layer_thickness * (expansion_ratio ** n_layers - 1.0) / (expansion_ratio - 1.0)

    @classmethod
    def _limit_layer_stack(cls, cfg: MeshConfig) -> float:
        """Limit total inflation to the configured fraction of local tip thickness."""
        total = cls._total_layer_thickness(
            float(cfg.first_layer_thickness), float(cfg.expansion_ratio), int(cfg.n_surface_layers)
        )
        limit = cfg.max_total_layer_thickness
        if limit is None or limit <= 0 or total <= limit:
            log.info(
                "Layer stack effective: nSurfaceLayers=%d expansionRatio=%.4g total=%.6g m "
                "tipLimit=%s m firstLayer/y+ unchanged",
                cfg.n_surface_layers,
                cfg.expansion_ratio,
                total,
                "none" if limit is None else f"{limit:.6g}",
            )
            cfg.final_layer_thickness = float(
                cfg.first_layer_thickness * cfg.expansion_ratio ** max(cfg.n_surface_layers - 1, 0)
            )
            return total

        if not cfg.allow_layer_count_reduction:
            log.warning(
                "Layer stack total %.6g m exceeds tip limit %.6g m, but layer-count "
                "reduction is disabled; preserving firstLayerThickness, expansionRatio, "
                "and nSurfaceLayers.",
                total,
                limit,
            )
            return total

        old_layers, old_ratio = cfg.n_surface_layers, cfg.expansion_ratio
        old_final = cfg.final_layer_thickness
        cfg.expansion_ratio = min(float(cfg.expansion_ratio), 1.2)
        while cfg.n_surface_layers > 1 and cls._total_layer_thickness(
            float(cfg.first_layer_thickness), float(cfg.expansion_ratio), int(cfg.n_surface_layers)
        ) > limit:
            cfg.n_surface_layers -= 1

        if not cfg._min_thickness_explicit:
            cfg.min_thickness = float(cfg.first_layer_thickness) * 0.1
        cfg.final_layer_thickness = float(
            cfg.first_layer_thickness * cfg.expansion_ratio ** max(cfg.n_surface_layers - 1, 0)
        )
        total = cls._total_layer_thickness(
            float(cfg.first_layer_thickness), float(cfg.expansion_ratio), int(cfg.n_surface_layers)
        )
        log.warning(
            "Layer stack limited by tip geometry: total %.6g m -> %.6g m (limit %.6g m); "
            "layers %d -> %d, expansion %.4g -> %.4g; first layer/y+ unchanged",
            cls._total_layer_thickness(float(cfg.first_layer_thickness), old_ratio, old_layers),
            total, limit, old_layers, cfg.n_surface_layers, old_ratio, cfg.expansion_ratio,
        )
        if cfg.n_surface_layers < old_layers:
            ratio = cfg.final_layer_thickness / cfg.local_wall_cell_size()
            log.warning(
                "Layer-count limiting removed layers; finalLayerThickness/local wall cell size "
                "is now %.3f (final thickness %.6g m; previous %.6g m)",
                ratio,
                cfg.final_layer_thickness,
                old_final,
            )
        log.info(
            "Layer stack final: nSurfaceLayers=%d expansionRatio=%.4g total=%.6g m "
            "tipLimit=%.6g m firstLayer=%.6g m",
            cfg.n_surface_layers,
            cfg.expansion_ratio,
            total,
            limit,
            cfg.first_layer_thickness,
        )
        return total

    @classmethod
    def _apply_layer_profile(cls, cfg: MeshConfig) -> None:
        """'capped_total': fewer layers with a larger expansion ratio, total thickness within +-10 %."""
        if cfg.layer_profile != "capped_total":
            return
        if not cfg.allow_layer_count_reduction:
            log.warning("layer_profile='capped_total' ignored: allow_layer_count_reduction is False")
            return
        first = float(cfg.first_layer_thickness)
        n0, r0 = int(cfg.n_surface_layers), float(cfg.expansion_ratio)
        target = cls._total_layer_thickness(first, r0, n0)
        floor_n = max(1, min(int(cfg.min_layers_required), n0))
        for n in range(n0 - 1, floor_n - 1, -1):
            # bisect the ratio that reproduces the original total thickness with n layers
            lo, hi = 1.0, float(cfg.expansion_ratio_cap)
            if cls._total_layer_thickness(first, hi, n) < target * 0.9:
                continue
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if cls._total_layer_thickness(first, mid, n) < target:
                    lo = mid
                else:
                    hi = mid
            ratio = min(max(hi, r0), float(cfg.expansion_ratio_cap))
            total = cls._total_layer_thickness(first, ratio, n)
            if 0.9 * target <= total <= 1.1 * target:
                cfg.n_surface_layers, cfg.expansion_ratio = n, ratio
                log.warning(
                    "layer_profile=capped_total: layers %d -> %d, expansion %.4g -> %.4g, "
                    "total %.6g m -> %.6g m (first layer unchanged)",
                    n0, n, r0, ratio, target, total,
                )
                return
        log.warning("layer_profile=capped_total: no admissible profile found; keeping %d layers", n0)

    def __init__(self, base_dir, stl_info, mesh_config: MeshConfig = None):
        self.base_dir = base_dir
        self.mesh_config = copy.deepcopy(mesh_config) if mesh_config else MeshConfig()
        self.n_cores = 16
        self.nu = 1.5e-05
        self.mesh_settings = {}
        # stl_info can be a string (path to single STL) or a dict with 'surface', 'root', and 'addLayers'
        if isinstance(stl_info, str):
            self.stl_surface = stl_info
            self.stl_root = None
            self.add_layers = True
        else:
            self.stl_surface = stl_info.get('surface')
            self.stl_root = stl_info.get('root')
            self.add_layers = stl_info.get('addLayers', True)

    def generate(self, mesh_settings, n_cores=32, nu=1.5e-05):
        """Creates the base case directory and writes all meshing-related files.

        Args:
            mesh_settings: dict of override values for MeshConfig fields.
            n_cores: number of MPI ranks.  # FIXED: now used for both decomposeParDict AND parallel snappyHexMesh
            nu: kinematic viscosity [m^2/s].
        """
        self._prepare_mesh_config(mesh_settings, n_cores, nu)
        self._write_mesh_case_files()

    def _prepare_mesh_config(self, mesh_settings, n_cores: int, nu: float):
        self.n_cores = n_cores
        self.mesh_settings = self._normalize_mesh_settings(mesh_settings)
        self.nu = nu
        cfg = self.mesh_config
        background_axes = {"background_x", "background_y", "background_z"}
        if background_axes.intersection(self.mesh_settings):
            cfg._background_divisions_derived = False
        elif "background_cell_size" in self.mesh_settings and cfg._background_divisions_derived:
            cfg.background_x, cfg.background_y, cfg.background_z = background_divisions(
                float(self.mesh_settings["background_cell_size"])
            )
        for key, value in self.mesh_settings.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
                if key == "min_thickness":
                    cfg._min_thickness_explicit = value is not None
            else:
                log.warning("mesh_settings key '%s' does not exist on MeshConfig; ignored", key)
        if background_axes.intersection(self.mesh_settings) or "background_cell_size" in self.mesh_settings:
            cfg._validate_background_grid()
        cfg.revalidate()
        self._apply_layer_stack(cfg)
        self._apply_layer_profile(cfg)
        cfg.revalidate()
        self._limit_layer_stack(cfg)
        estimate = estimate_mesh_cells(
            {"surface": self.stl_surface, "root": self.stl_root}, cfg
        )
        cfg.max_global_cells = _snappy_guard_cells(estimate["castellated"], cfg)
        cfg.max_local_cells = cfg.max_global_cells
        log.warning(
            "snappyHexMesh safety limits: maxGlobalCells=maxLocalCells=%s "
            "(max of 1.25 x estimated castellated cells %s and the final-cell cap; hitting this "
            "guard stops refinement early and may degrade mesh quality; it is not the final-cell cap)",
            f"{cfg.max_global_cells:,}",
            f"{estimate['castellated']:,}",
        )
        log.info("Effective MeshConfig: %s", asdict(cfg))
        return estimate

    def _apply_layer_stack(self, cfg: MeshConfig) -> None:
        local_cell_size = cfg.local_wall_cell_size()
        manual_stack = bool(
            {"n_surface_layers", "expansion_ratio"}.intersection(self.mesh_settings)
        )
        if cfg.auto_layer_stack and not manual_stack:
            solved = solve_boundary_layer_stack(
                first_layer_thickness=float(cfg.first_layer_thickness),
                target_final_thickness=float(cfg.layer_target_fraction) * local_cell_size,
                min_n_layers=20,
                expansion_ratio_bounds=cfg.layer_expansion_bounds,
            )
            cfg.n_surface_layers = int(solved["n_layers"])
            cfg.expansion_ratio = float(solved["expansion_ratio"])
            cfg.final_layer_thickness = float(solved["final_layer_thickness"])
            if cfg.n_surface_layers > cfg.max_surface_layers:
                log.warning(
                    "Solved surface layer count %d exceeds max_surface_layers=%d",
                    cfg.n_surface_layers,
                    cfg.max_surface_layers,
                )
        else:
            cfg.revalidate()
            ratio = float(cfg.final_layer_thickness) / local_cell_size
            if manual_stack and not 0.5 <= ratio <= 1.5:
                log.warning(
                    "Manual layer stack final thickness/local wall cell size ratio %.3f "
                    "is outside [0.5, 1.5]",
                    ratio,
                )

        cfg.revalidate()
        if not cfg._min_thickness_explicit:
            cfg.min_thickness = float(cfg.first_layer_thickness) * 0.1
        validate_absolute_layer_sizes(
            first_layer_thickness=float(cfg.first_layer_thickness),
            final_layer_thickness=float(cfg.final_layer_thickness),
            min_thickness=float(cfg.min_thickness),
            n_surface_layers=int(cfg.n_surface_layers),
            expansion_ratio=float(cfg.expansion_ratio),
            relative_sizes=False,
        )
        total = self._total_layer_thickness(
            float(cfg.first_layer_thickness),
            float(cfg.expansion_ratio),
            int(cfg.n_surface_layers),
        )
        ratio = float(cfg.final_layer_thickness) / local_cell_size
        log.info(
            "Boundary layer stack: y1=%.6g m, n_layers=%d, ER=%.5g, final=%.6g m, "
            "local wall cell=%.6g m, ratio=%.4f, total=%.6g m",
            cfg.first_layer_thickness,
            cfg.n_surface_layers,
            cfg.expansion_ratio,
            cfg.final_layer_thickness,
            local_cell_size,
            ratio,
            total,
        )

    def _write_mesh_case_files(self) -> None:
        self._create_directory_structure()
        self._copy_geometry()
        self._write_mesh_configs()
        self._write_allmesh_script()

    def _create_directory_structure(self):
        folders = [
            os.path.join(self.base_dir, "constant", "triSurface"),
            os.path.join(self.base_dir, "system")
        ]
        for folder in folders:
            os.makedirs(folder, exist_ok=True)

    def _copy_geometry(self):
        # Always copy the main surface
        dest_surface = os.path.join(self.base_dir, "constant", "triSurface", "wing_surface.stl")
        if not self.stl_surface or not os.path.exists(self.stl_surface):
            raise FileNotFoundError(
                f"Wing STL not found: {self.stl_surface!r}. "
                "Upload a valid geometry file before meshing."
            )
        if os.path.abspath(self.stl_surface) != os.path.abspath(dest_surface):
            shutil.copy(self.stl_surface, dest_surface)

        # Half-model blockMesh is y >= 0. User STLs often sit on y <= 0 (OpenVSP
        # left wing); snappy then intersects 0 edges, deletes wing_surface, and
        # still exits 0. Mirror before meshing so the patch is actually created.
        orient_stl_to_positive_y(dest_surface, solid_name="wing_surface")
        ok, reason = stl_overlaps_half_model(dest_surface)
        if not ok:
            raise ValueError(reason)

        # Copy the root cap if it exists
        if self.stl_root and os.path.exists(self.stl_root):
            dest_root = os.path.join(self.base_dir, "constant", "triSurface", "wing_root.stl")
            if os.path.abspath(self.stl_root) != os.path.abspath(dest_root):
                shutil.copy(self.stl_root, dest_root)
            orient_stl_to_positive_y(dest_root, solid_name="wing_root")

    @staticmethod
    def _near_wall_min_divisions(
        domain_sizes: tuple[float, float, float],
        surface_level_max: int,
        first_layer_thickness: float,
        max_near_wall_ratio: float,
    ) -> tuple[int, int, int]:
        """Minimum background divisions that keep the refined near-wall
        cell within ``max_near_wall_ratio`` first-layer thicknesses.

        The cell at the surface after refinement is the background
        cell divided by ``2**surface_level_max``. snappyHexMesh
        rejects the layer extrusion once that cell exceeds a few
        hundred first layers, so the background must be fine enough
        that ``domain_size / divisions / 2**level <= ratio * first``.
        """
        refine = float(2 ** int(surface_level_max))
        first = float(first_layer_thickness)
        if first <= 0 or refine <= 0 or max_near_wall_ratio <= 0:
            return (0, 0, 0)
        return tuple(
            int(math.ceil(size / (refine * float(max_near_wall_ratio) * first)))
            for size in domain_sizes
        )

    @staticmethod
    def _compute_block_domain(stl_path: str | None = None) -> dict[str, float]:
        return {
            "x_min": DOMAIN_MIN[0],
            "x_max": DOMAIN_MAX[0],
            "y_min": DOMAIN_MIN[1],
            "y_max": DOMAIN_MAX[1],
            "z_min": DOMAIN_MIN[2],
            "z_max": DOMAIN_MAX[2],
        }

    def _compute_location_in_mesh(self, cfg: MeshConfig) -> str:
        import trimesh

        stl_path = Path(self.base_dir) / "constant" / "triSurface" / "wing_surface.stl"
        if not stl_path.is_file():
            raise FileNotFoundError(f"Wing surface STL not found: {stl_path}")
        mesh = trimesh.load_mesh(stl_path, process=False)
        bounds = mesh.bounds
        bbox_min = tuple(float(value) for value in bounds[0])
        bbox_max = tuple(float(value) for value in bounds[1])
        chord = bbox_max[0] - bbox_min[0]
        if chord <= 0:
            raise ValueError(f"Wing STL has no positive chord extent: {stl_path}")

        cell_sizes = tuple(
            (DOMAIN_MAX[i] - DOMAIN_MIN[i]) / int(value)
            for i, value in enumerate((cfg.background_x, cfg.background_y, cfg.background_z))
        )
        point = [
            bbox_min[0] - 3.0 * chord,
            DOMAIN_MIN[1] + 0.1 * (DOMAIN_MAX[1] - DOMAIN_MIN[1]),
            0.0173,
        ]
        limits = tuple(
            (DOMAIN_MIN[i] + 2.0 * cell_sizes[i], DOMAIN_MAX[i] - 2.0 * cell_sizes[i])
            for i in range(3)
        )
        point = [
            max(limits[i][0], min(limits[i][1], point[i]))
            for i in range(3)
        ]

        for axis in range(3):
            for _ in range(20):
                fraction = ((point[axis] - DOMAIN_MIN[axis]) / cfg.background_cell_size) % 1.0
                if 0.15 <= fraction <= 0.85:
                    break
                point[axis] += 0.137 * cfg.background_cell_size
                if point[axis] > limits[axis][1]:
                    span = limits[axis][1] - limits[axis][0]
                    point[axis] = limits[axis][0] + (
                        (point[axis] - limits[axis][0]) % span
                    )
            else:
                raise ValueError(
                    f"Could not place locationInMesh away from cell boundaries on axis {axis}"
                )

        outside_expanded_bbox = any(
            point[i] < bbox_min[i] - cell_sizes[i]
            or point[i] > bbox_max[i] + cell_sizes[i]
            for i in range(3)
        )
        assert outside_expanded_bbox, "locationInMesh intersects the wing STL expanded by one cell"
        location = f"({point[0]:.6f} {point[1]:.6f} {point[2]:.6f})"
        log.info("locationInMesh: %s", location)
        return location

    def _write_mesh_configs(self):
        self._write_file("constant/momentumTransport", CaseGenerator.MOMENTUM_TRANSPORT_TEMPLATE)
        self._write_file("constant/physicalProperties", CaseGenerator.PHYSICAL_PROPERTIES_TEMPLATE.format(nu=self.nu))

        cfg = self.mesh_config
        self._write_block_mesh_dict(cfg)
        snappy_context = self._snappy_template_context(
            cfg,
            add_layers=self.add_layers,
            castellated_only=False,
        )
        snappy_content = CaseGenerator.SNAPPY_HEX_MESH_DICT_TEMPLATE.format(**snappy_context)
        features_content = CaseGenerator.SURFACE_FEATURES_DICT_TEMPLATE.format(
            feature_angle=cfg.feature_angle
        )
        decompose_content = CaseGenerator.DECOMPOSE_PAR_DICT_TEMPLATE.format(n_cores=self.n_cores)

        self._write_file("system/snappyHexMeshDict", snappy_content)
        self._write_file("system/surfaceFeaturesDict", features_content)
        self._write_file("system/fvSchemes", CaseGenerator.FV_SCHEMES_TEMPLATE)
        self._write_file("system/fvSolution", CaseGenerator.FV_SOLUTION_TEMPLATE)
        self._write_file("system/decomposeParDict", decompose_content)

        self._write_minimal_control_dict()

    def _write_minimal_control_dict(self) -> None:
        self._write_file("system/controlDict", r"""/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Version:  11
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/

FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      controlDict;
}}

application     foamRun;
solver          incompressibleFluid;
startTime       0;
stopAt          endTime;
endTime         {end_time};
deltaT          1;
writeControl    timeStep;
writeInterval   1;
""".format(end_time=0))

    def _write_block_mesh_dict(self, cfg: MeshConfig) -> None:
        domain = self._compute_block_domain()
        block_content = CaseGenerator.BLOCK_MESH_DICT_TEMPLATE.format(
            nx=cfg.background_x,
            ny=cfg.background_y,
            nz=cfg.background_z,
            gx=cfg.block_grading[0],
            gy=cfg.block_grading[1],
            gz=cfg.block_grading[2],
            **domain,
        )
        self._write_file("system/blockMeshDict", block_content)

    def _snappy_template_context(
        self,
        cfg: MeshConfig,
        add_layers: bool,
        castellated_only: bool,
    ) -> dict:
        cfg.revalidate()
        self._resolve_layer_thicknesses(cfg)
        validate_absolute_layer_sizes(
            first_layer_thickness=float(cfg.first_layer_thickness),
            final_layer_thickness=float(cfg.final_layer_thickness),
            min_thickness=float(cfg.min_thickness),
            n_surface_layers=int(cfg.n_surface_layers),
            expansion_ratio=float(cfg.expansion_ratio),
            relative_sizes=False,
        )

        surface_path = Path(self.base_dir) / "constant" / "triSurface" / "wing_surface.stl"
        import trimesh

        mesh = trimesh.load_mesh(surface_path, process=False)
        bounds = mesh.bounds
        chord = float(bounds[1][0] - bounds[0][0])
        if chord <= 0:
            raise ValueError(f"Wing STL has no positive chord extent: {surface_path}")
        scale = float(cfg.shell_distance_scale)
        dist_near = f"{max(0.02, chord * 0.25) * scale:.4f}"
        dist_mid = f"{max(0.06, chord * 0.75) * scale:.4f}"

        root_path = Path(self.base_dir) / "constant" / "triSurface" / "wing_root.stl"
        has_root = root_path.is_file()
        if has_root:
            wing_root_geom = """    wing_root.stl
    {
        type triSurfaceMesh;
        name wing_root;
    }
"""
            wing_root_refine = f"""        wing_root
        {{
            level ({cfg.wing_root_level_min} {cfg.wing_root_level_max});
            patchInfo
            {{
                type symmetry;
            }}
        }}"""
        else:
            wing_root_geom = ""
            wing_root_refine = ""

        context = dict(cfg.__dict__)
        context.update({
            "snap": "false" if castellated_only else "true",
            "add_layers": "true" if add_layers and cfg.add_layers and not castellated_only else "false",
            "wing_root_geom": wing_root_geom,
            "wing_root_refine": wing_root_refine,
            "dist_near": dist_near,
            "dist_mid": dist_mid,
            "feature_level": cfg.feature_level,
            "surface_level_min": cfg.surface_level_min,
            "surface_level_max": cfg.surface_level_max,
            "implicit_feature_snap": "true" if cfg.implicit_feature_snap else "false",
            "relative_sizes": "true" if cfg.relative_sizes else "false",
            "layer_write_flags": (
                "\n    layerSets\n    layerFields" if cfg.write_layer_fields else ""
            ),
            "location_in_mesh": self._compute_location_in_mesh(cfg),
        })
        return context

    def _write_castellated_only_snappy(
        self,
        ref_min: int | None = None,
        ref_max: int | None = None,
    ) -> None:
        cfg = self.mesh_config
        self._resolve_layer_thicknesses(cfg)
        if ref_min is not None and int(ref_min) != int(cfg.surface_level_min):
            raise ValueError("ref_min must match cfg.surface_level_min")
        if ref_max is not None and int(ref_max) != int(cfg.surface_level_max):
            raise ValueError("ref_max must match cfg.surface_level_max")
        context = self._snappy_template_context(
            cfg,
            add_layers=False,
            castellated_only=True,
        )
        snappy_content = CaseGenerator.SNAPPY_HEX_MESH_DICT_TEMPLATE.format(**context)
        self._write_file("system/snappyHexMeshDict", snappy_content)

    def _write_allmesh_script(self):
        n_cores = self.n_cores  # FIXED: use n_cores for parallel snappyHexMesh
        script = f"""#!/bin/bash
cd "$(dirname "$0")" || exit
source /opt/OpenFOAM/OpenFOAM-11/etc/bashrc || \\
    source /opt/openfoam11/etc/bashrc || \\
    source /usr/lib/openfoam/openfoam11/etc/bashrc || \\
    echo "Warning: OpenFOAM bashrc not found"

set -e
set -o pipefail

# Remove stale master mesh before generating; processor meshes remain until validation passes.
rm -rf constant/polyMesh
rm -f log.snappyHexMesh log.checkMesh log.surfaceFeatures log.blockMesh log.decomposePar log.reconstructParMesh

surfaceFeatures | tee log.surfaceFeatures          # serial, fast
blockMesh | tee log.blockMesh                      # serial, fast

# FIXED: decompose background mesh for parallel snappyHexMesh
decomposePar -copyZero | tee log.decomposePar

# FIXED: run snappyHexMesh in parallel (was serial — too slow for level-12 mesh)
mpirun -np {n_cores} snappyHexMesh -overwrite -parallel | tee log.snappyHexMesh

# FIXED: reconstruct only constant/polyMesh so CaseGenerator._clone_mesh() can copy it
reconstructPar -constant 2>&1 | tee log.reconstructParMesh

# checkMesh must run only after the reconstructed mesh exists
checkMesh 2>&1 | tee log.checkMesh

# Post-mesh validation: never discard processor meshes until all required invariants pass.
BOUNDARY="constant/polyMesh/boundary"
wing_n_faces=$(awk '
    /^[[:space:]]*wing_surface[[:space:]]*$/ {{ in_wing=1; next }}
    in_wing && /^[[:space:]]*nFaces[[:space:]]+/ {{ print $2; exit }}
    in_wing && /^[[:space:]]*\}}[[:space:]]*$/ {{ exit }}
' "$BOUNDARY" 2>/dev/null | tr -d ';')
wing_n_faces=${{wing_n_faces:-missing}}
if [ "$wing_n_faces" = "missing" ]; then
    echo "ERROR: post-mesh validation failed: constant/polyMesh/boundary has no wing_surface patch (wing_surface nFaces=missing)"
    exit 1
fi
if [ "$wing_n_faces" -eq 0 ] 2>/dev/null; then
    echo "ERROR: post-mesh validation failed: constant/polyMesh/boundary wing_surface patch has nFaces=0 (wing_surface nFaces=0)"
    exit 1
fi

LAYER_CELLS=$(grep -Eio 'Layer mesh[[:space:]]*:[[:space:]]*cells:[0-9]+' log.snappyHexMesh 2>/dev/null | tail -n1 | grep -Eo '[0-9]+$' || true)
CHECK_CELLS=$(awk '
BEGIN {{ in_stats=0; count=0 }}
/^[[:space:]]*Mesh stats[[:space:]]*$/ {{ in_stats=1; next }}
in_stats && /^[^[:space:]]/ {{ in_stats=0 }}
in_stats && /^[[:space:]]*cells:[[:space:]]*[0-9]+[[:space:]]*$/ {{ matching[count]= $0; count++; cells=$0; sub(/^.*cells:[[:space:]]*/, "", cells); gsub(/[[:space:]]/, "", cells) }}
END {{
    if (count != 1) {{
        print "ERROR: post-mesh validation parse error: checkMesh Mesh stats must contain exactly one line matching ^[[:space:]]*cells:[[:space:]]*[0-9]+[[:space:]]*$" > "/dev/stderr"
        if (count == 0) print "matching lines: <none>" > "/dev/stderr"
        else {{ print "matching lines:" > "/dev/stderr"; for (i=0; i<count; i++) print matching[i] > "/dev/stderr" }}
        exit 2
    }}
    print cells
}}
' log.checkMesh)
BLOCK_CELLS=$(grep -Eio '(nCells|cells|Overall number of cells|Number of cells)[[:space:]]*[:=][[:space:]]*[0-9]+|Overall number of cells[^0-9]*[0-9]+|Number of cells[^0-9]*[0-9]+' log.blockMesh 2>/dev/null | tail -n1 | grep -Eo '[0-9]+$' || true)
LAYER_CELLS=${{LAYER_CELLS:-0}}
BLOCK_CELLS=${{BLOCK_CELLS:-0}}

if [ "$LAYER_CELLS" -gt 0 ] && [ "$CHECK_CELLS" -ne "$LAYER_CELLS" ]; then
    echo "ERROR: post-mesh validation failed: checkMesh cell count=$CHECK_CELLS does not equal Layer mesh : cells=$LAYER_CELLS (checkMesh cells=$CHECK_CELLS, Layer mesh cells=$LAYER_CELLS, blockMesh cells=$BLOCK_CELLS)"
    exit 1
fi
if [ "$BLOCK_CELLS" -gt 0 ] && [ "$CHECK_CELLS" -eq "$BLOCK_CELLS" ]; then
    echo "ERROR: post-mesh validation failed: checkMesh cell count=$CHECK_CELLS equals blockMesh cell count=$BLOCK_CELLS; snappy/wing surface mesh was lost (checkMesh cells=$CHECK_CELLS, Layer mesh cells=$LAYER_CELLS, blockMesh cells=$BLOCK_CELLS)"
    exit 1
fi

# Verify layer inflation
if grep -q "Overall layer coverage" log.snappyHexMesh; then
    grep "Overall layer coverage" log.snappyHexMesh
fi

# snappyHexMesh exits 0 even when it never hits the STL and then deletes the empty patch
if grep -A5 "Removing zero-sized patches:" log.snappyHexMesh | grep -q "wing_surface"; then
    echo "ERROR: snappyHexMesh removed empty wing_surface patch (0 surface intersections)."
    echo "The STL does not overlap the mesh. Half-model fluid is y>=0; check STL bounding box."
    exit 1
fi

# FIXED: remove processor dirs before solver sets up its own decomposition
rm -rf processor*
"""
        script_path = os.path.join(self.base_dir, "Allmesh")
        with open(script_path, 'w', newline='\n', encoding='utf-8') as f:  # FIXED: explicit UTF-8
            f.write(script)
        os.chmod(script_path, 0o755)

    def _write_file(self, relative_path, content):
        path = os.path.join(self.base_dir, relative_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline='\n', encoding='utf-8') as f:  # FIXED: explicit UTF-8 to avoid cp1250 UnicodeEncodeError on Windows
            f.write(content)

    # ──────────────────────────────────────────────────────────────────────
    # Adaptive cell-count meshing
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _parse_cell_count_from_log(log_path: str) -> int:
        """
        Parse the final cell count from a snappyHexMesh log.

        Searches for patterns like:
          "Layer mesh : cells:12084231 ..."   (post-addLayers summary line)
          "cells:12084231"                    (castellated summary)
          "nCells : 12084231"                 (checkMesh style)
          "Overall number of cells ... : 12084231"

        Returns the LAST valid match (final phase), or 0 if nothing found.
        """
        import re
        if not os.path.exists(log_path):
            return 0

        with open(log_path, 'r', encoding='utf-8', errors='replace') as fh:
            text = fh.read()

        # Priority: summary line written by snappy at the very end of each phase
        # e.g. "Layer mesh : cells:12084231  faces:..."
        # or   "Mesh : cells:12084231  faces:..."
        patterns = [
            r'[Ll]ayer mesh\s*:\s*cells:(\d+)',          # addLayers final summary
            r'[Cc]astellated mesh\s*:\s*cells:(\d+)',     # castellated final summary
            r'[Mm]esh\s*:\s*cells:(\d+)',                 # generic mesh summary
            r'nCells\s*[=:]\s*(\d+)',                     # checkMesh style
            r'Overall number of cells[^:]*:\s*(\d+)',     # older OF versions
            r'cells:(\d+)',                               # fallback: any "cells:N"
        ]
        last_count = 0
        for pat in patterns:
            matches = re.findall(pat, text)
            if matches:
                # Take the last occurrence — intermediate refinement steps are earlier
                last_count = int(matches[-1])
                break  # stop at the highest-priority pattern that matched

        return last_count

    @staticmethod
    def _inflation_history_path(cfg: MeshConfig) -> Path:
        if cfg.inflation_history_path:
            return Path(cfg.inflation_history_path)
        return Path(__file__).resolve().parents[2] / "results" / "mesh_cell_counts.json"

    @classmethod
    def _estimate_layer_inflation_factor(cls, cfg: MeshConfig) -> float:
        """Estimate final/castellated count ratio from recent completed meshes."""
        path = cls._inflation_history_path(cfg)
        try:
            records = json.loads(path.read_text(encoding="utf-8"))
            ratios = sorted(
                float(item["final_cell_count"]) / float(item["castellated_cell_count"])
                for item in records[-max(1, cfg.inflation_history_window):]
                if int(item.get("castellated_cell_count", 0)) > 0
                and int(item.get("final_cell_count", 0)) > 0
            )
            if ratios:
                middle = len(ratios) // 2
                return ratios[middle] if len(ratios) % 2 else (ratios[middle - 1] + ratios[middle]) / 2.0
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            pass
        return float(cfg.layer_inflation_default)

    @classmethod
    def _record_cell_counts(cls, cfg: MeshConfig, castellated: int, final: int) -> None:
        """Append a completed mesh count pair to the inflation calibration JSON."""
        if castellated <= 0 or final <= 0:
            return
        path = cls._inflation_history_path(cfg)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            records = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
            records.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "castellated_cell_count": int(castellated),
                "final_cell_count": int(final),
                "ratio": float(final / castellated),
            })
            tmp_path = path.with_suffix(path.suffix + ".tmp")
            tmp_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
            tmp_path.replace(path)
        except (OSError, ValueError, TypeError) as exc:
            log.warning("Could not record mesh cell counts in %s: %s", path, exc)

    def generate_mesh_with_target_cells(
        self,
        mesh_settings: dict,
        target_cells: int = 5_000_000,
        tolerance: float = 0.05,
        max_iterations: int = 8,
        layer_inflation_factor: float | None = None,
        n_cores: int = 16,
        probe_cores: int = 16,
        nu: float = 1.5e-5,
        cluster_runner=None,
        remote_base_dir: str = None,
        download_poly_mesh: bool = True,
    ) -> dict:
        """Generate one mesh and report how closely its final count meets the target."""
        warnings.warn(
            "generate_mesh_with_target_cells is deprecated; configure mesh levels and "
            "background_cell_size directly instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        del max_iterations, layer_inflation_factor
        target_cells = int(target_cells)
        if target_cells <= 0:
            raise ValueError("target_cells must be > 0")

        self.mesh_config = copy.deepcopy(self.mesh_config)
        estimate = self._prepare_mesh_config(mesh_settings or {}, n_cores, nu)
        cfg = self.mesh_config
        self._write_mesh_case_files()
        geometry = {"surface": self.stl_surface, "root": self.stl_root}
        start = time.perf_counter()
        job_id = None
        if cluster_runner is not None:
            if not remote_base_dir:
                raise ValueError("remote_base_dir is required when cluster_runner is provided.")
            job_id = cluster_runner.submit_mesh_remote(
                self.base_dir, remote_base_dir, n_cores
            )
            if not job_id:
                raise RuntimeError("Could not submit deterministic mesh job to the cluster.")
            if not cluster_runner.finish_mesh_remote(
                self.base_dir,
                remote_base_dir,
                job_id,
                download_poly_mesh=download_poly_mesh,
            ):
                raise RuntimeError(f"Deterministic mesh job {job_id} failed on the cluster.")
        else:
            allmesh = Path(self.base_dir) / "Allmesh"
            result = subprocess.run(
                ["bash", str(allmesh)],
                cwd=self.base_dir,
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"Local deterministic meshing failed ({result.returncode}): "
                    f"{result.stderr or result.stdout}"
                )

        mesh_time_s = time.perf_counter() - start
        summary = parse_mesh_summary(Path(self.base_dir))
        if int(summary.get("n_cells", 0) or 0) <= 0:
            raise RuntimeError("Mesh summary did not contain a final cell count.")
        if not (summary.get("check_mesh_passed") or summary.get("check_mesh_minor_failure")):
            raise RuntimeError("checkMesh failed for the deterministic mesh.")

        final_cells = int(summary["n_cells"])
        castellated_cells = int(summary.get("castellated_cells", 0) or 0)
        self._record_cell_counts(cfg, castellated_cells, final_cells)
        warning = None
        within_tolerance = abs(final_cells - target_cells) / target_cells <= float(tolerance)
        if not within_tolerance:
            warning = (
                f"Final cell count {final_cells:,} differs from target {target_cells:,} "
                f"by more than {float(tolerance):.1%}. Change surface_level_min, "
                "surface_level_max, or background_cell_size and run again."
            )
            log.warning(warning)

        summary.update({
            "mesh_time_s": mesh_time_s,
            "estimated_components": estimate,
            "max_final_cells": target_cells,
        })
        summary_path = Path(self.base_dir) / "mesh_summary.json"
        temporary = summary_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        temporary.replace(summary_path)
        return {
            "success": within_tolerance,
            "floor_limited": False,
            "castellated_cell_count": castellated_cells,
            "final_cell_count": final_cells,
            "level_used": (
                self.mesh_config.surface_level_min,
                self.mesh_config.surface_level_max,
            ),
            "iterations": 1,
            "probe_jobs": 0,
            "mesh_jobs": 1,
            "final_divisions": (
                self.mesh_config.background_x,
                self.mesh_config.background_y,
                self.mesh_config.background_z,
            ),
            "mesh_path": self.base_dir,
            "warning": warning,
            "mesh_job_id": job_id,
        }

    def estimate_cell_counts(
        self,
        levels_list: list[tuple[int, int]],
    ) -> dict[tuple[int, int], int]:
        """Probe castellated counts at fixed background divisions for integer level pairs."""
        cfg = copy.deepcopy(self.mesh_config)
        cfg.revalidate()
        probe_cores = min(max(int(self.n_cores), 1), 8)
        counts = {}

        for levels in levels_list:
            if (
                not isinstance(levels, (tuple, list))
                or len(levels) != 2
                or any(isinstance(level, bool) or not isinstance(level, int) for level in levels)
            ):
                raise TypeError("Each level pair must contain two integer levels")
            surface_min, surface_max = levels
            if surface_min < 0 or surface_max < surface_min:
                raise ValueError(f"Invalid surface refinement levels: {levels!r}")

            candidate = copy.deepcopy(cfg)
            candidate.surface_level_min = surface_min
            candidate.surface_level_max = surface_max
            candidate.revalidate()
            with tempfile.TemporaryDirectory(prefix="mesh_probe_") as temp_dir:
                probe_dir = Path(temp_dir) / f"levels_{surface_min}_{surface_max}"
                probe_generator = MeshGenerator(
                    str(probe_dir),
                    {"surface": self.stl_surface, "root": self.stl_root, "addLayers": False},
                    mesh_config=candidate,
                )
                probe_generator.n_cores = probe_cores
                probe_generator._create_directory_structure()
                probe_generator._copy_geometry()
                probe_generator._write_block_mesh_dict(candidate)
                probe_generator._write_file(
                    "system/surfaceFeaturesDict",
                    CaseGenerator.SURFACE_FEATURES_DICT_TEMPLATE.format(
                        feature_angle=candidate.feature_angle
                    ),
                )
                probe_generator._write_minimal_control_dict()
                probe_generator._write_castellated_only_snappy(
                    ref_min=surface_min,
                    ref_max=surface_max,
                )
                script_path = probe_generator._write_probe_script(probe_cores)
                try:
                    result = subprocess.run(
                        ["bash", str(script_path)],
                        cwd=probe_dir,
                        capture_output=True,
                        text=True,
                    )
                    if result.returncode != 0:
                        raise RuntimeError(
                            f"Castellated probe failed ({result.returncode}): "
                            f"{result.stderr or result.stdout}"
                        )
                    count = self._parse_cell_count_from_log(
                        str(probe_dir / "log.snappyHexMesh")
                    )
                    if count <= 0:
                        raise RuntimeError(
                            f"Castellated probe produced no cell count for levels {levels!r}"
                        )
                except Exception:
                    log.exception("Castellated mesh probe failed for levels %s", levels)
                    raise
                counts[(surface_min, surface_max)] = count

        return counts

    def _write_probe_script(self, probe_cores: int) -> Path:
        script = f"""#!/bin/bash
cd "$(dirname "$0")" || exit 1
source /opt/OpenFOAM/OpenFOAM-11/etc/bashrc || \\
    source /opt/openfoam11/etc/bashrc || \\
    source /usr/lib/openfoam/openfoam11/etc/bashrc || \\
    echo "Warning: OpenFOAM bashrc not found"
set -e
set -o pipefail
export OMP_NUM_THREADS={min(max(int(probe_cores), 1), 8)}
rm -rf constant/polyMesh
rm -f log.blockMesh log.surfaceFeatures log.snappyHexMesh
blockMesh | tee log.blockMesh
surfaceFeatures | tee log.surfaceFeatures
snappyHexMesh -overwrite | tee log.snappyHexMesh
"""
        path = Path(self.base_dir) / "ProbeMesh"
        path.write_text(script, encoding="utf-8", newline="\n")
        path.chmod(0o755)
        return path


class CaseGenerator:
    """
    Generates an OpenFOAM case directory structure and configuration files
    based on the provided templates and user inputs.
    """

    # Templates based on the WSL wingCase example
    CONTROL_DICT_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Version:  11
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/

FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      controlDict;
}}

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

application     foamRun;

solver          incompressibleFluid;

startFrom       startTime;
startTime       0;

stopAt          endTime;
endTime         {end_time};

deltaT          1;

writeControl    timeStep;
writeInterval   100;

purgeWrite      0;

writeFormat     binary;
writePrecision  8;
writeCompression off;

timeFormat      general;
timePrecision   6;

// FIXED: removed 'fileHandler collated' — collated I/O writes postProcessing
//        into processor*/ subdirs, making extractor find nothing and return CL=CD=0.
//        Default (uncollated) writes directly to postProcessing/ as expected.

runTimeModifiable true;

functions
{{
    forceCoeffs
    {{
        type            forceCoeffs;
        libs            ("libforces.so");

        patches         ("wing.*");
        rho             rhoInf;
        rhoInf          {rho};

        liftDir         {lift_dir};
        dragDir         {drag_dir};
        pitchAxis       (0 1 0);

        magUInf         {velocity_mag};
        lRef            {l_ref};
        Aref            {a_ref};

        origin          (0 0 0);

        executeControl  timeStep;
        executeInterval 1;
        writeControl    timeStep;
        writeInterval   1;
        log             true;
        CofR            (0 0 0);
    }}
}}
// ************************************************************************* //
"""

    FV_SCHEMES_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Version:  11
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/

FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      fvSchemes;
}

ddtSchemes
{
    default         steadyState;
}

gradSchemes
{
    default         cellLimited Gauss linear 0.5;
    grad(U)         faceLimited Gauss linear 1.0;
}

divSchemes
{
    default         none;
    div(phi,U)      Gauss linearUpwind grad(U);
    div(phi,nuTilda) Gauss upwind;

    div(phi,k)          Gauss upwind;
    div(phi,kl)         Gauss upwind;
    div(phi,kt)         Gauss upwind;
    div(phi,omega)      Gauss upwind;
    div(phi,gammaInt)   Gauss upwind;
    div(phi,ReThetat)   Gauss upwind;

    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}

laplacianSchemes
{
    default         Gauss linear limited 0.333;
}

interpolationSchemes
{
    default         linear;
}

snGradSchemes
{
    default         limited 0.333;
}

wallDist
{
    method          meshWave;
}
"""

    FV_SOLUTION_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Version:  11
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/

FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      fvSolution;
}

solvers
{
    p
    {
        solver          PCG;
        tolerance       1e-06;
        relTol          0.01;
        maxIter         100;
        preconditioner  DIC;
        smoother        GaussSeidel;
        nCellsInCoarsestLevel 1000;
    }

    Phi
    {
        solver          GAMG;
        smoother        DIC;
        tolerance       1e-06;
        relTol          0.01;
    }

    "U.*"
    {
        solver          smoothSolver;
        preconditioner  DILU;
        smoother        symGaussSeidel;
        tolerance       1e-9;
        relTol          0.0;
        maxIter         50;
    }

    "(k|kl|kt|omega|gammaInt|ReThetat|nuTilda)"
    {
        solver          smoothSolver;
        preconditioner  DILU;
        smoother        symGaussSeidel;
        tolerance       1e-16;
        relTol          0.1;
        maxIter         10;
    }
}

SIMPLE
{
    consistent      yes;
    nNonOrthogonalCorrectors 3;

    residualControl
    {
        p               1e-6;
        U               1e-6;
        "(k|kl|kt|omega|gammaInt|ReThetat|nuTilda)" 1e-6;
    }
}

relaxationFactors
{
    fields
    {
        p               0.3;
    }
    equations
    {
        U               0.7;
        "(k|kl|kt|gammaInt|ReThetat|nuTilda|e)" 0.7;
        omega           0.7;
    }
}
"""

    BLOCK_MESH_DICT_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Version:  11
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/

FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      blockMeshDict;
}}

convertToMeters 1;

vertices
(
    ({x_min:.6f} {y_min:.6f} {z_min:.6f})
    ( {x_max:.6f} {y_min:.6f} {z_min:.6f})
    ( {x_max:.6f} {y_max:.6f} {z_min:.6f})
    ({x_min:.6f} {y_max:.6f} {z_min:.6f})
    ({x_min:.6f} {y_min:.6f} {z_max:.6f})
    ( {x_max:.6f} {y_min:.6f} {z_max:.6f})
    ( {x_max:.6f} {y_max:.6f} {z_max:.6f})
    ({x_min:.6f} {y_max:.6f} {z_max:.6f})
);

blocks
(
    hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading ({gx:g} {gy:g} {gz:g})
);

edges ();

boundary
(
    inlet
    {{
        type patch;
        faces ((0 4 7 3));
    }}
    outlet
    {{
        type patch;
        faces ((1 2 6 5));
    }}
    symmetry
    {{
        type symmetry;
        faces ((0 1 5 4));
    }}
    farfield
    {{
        type patch;
        faces 
        (
            (3 7 6 2)
            (4 5 6 7)
            (0 1 2 3)
        );
    }}
);

mergePatchPairs ();
"""

    SNAPPY_HEX_MESH_DICT_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Version:  11
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/

FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      snappyHexMeshDict;
}}

castellatedMesh true;
snap            {snap};
addLayers       {add_layers};

geometry
{{
    wing_surface.stl
    {{
        type triSurfaceMesh;
        name wing_surface;
    }}
{wing_root_geom}
    refinementBox
    {{
        type searchableBox;
        min ( -2.0 -1.0 -1.0 );
        max ( 12.0 8.0  1.0 );
    }}
    
    wakeBox
    {{
        type searchableBox;
        // Wake region: from TE to 3 chords downstream, full span
        min (-0.05 -0.05 -0.15);
        max (0.75  0.85  0.15);
    }}
}}

castellatedMeshControls
{{
    maxLocalCells       {max_local_cells};
    maxGlobalCells      {max_global_cells};
    minRefinementCells  1;
    nCellsBetweenLevels {n_cells_between_levels};

    resolveFeatureAngle {resolve_feature_angle};

    features
    (
        {{
            file "wing_surface.eMesh";
            level {feature_level};
        }}
    );

    refinementSurfaces
    {{
        wing_surface
        {{
            level ({surface_level_min} {surface_level_max});
            patchInfo
            {{
                type wall;
            }}
        }}
{wing_root_refine}
    }}

    refinementRegions
    {{
        wing_surface
        {{
            mode distance;
            levels (({dist_near} {surface_level_max}) ({dist_mid} {surface_level_min}));
        }}
        refinementBox
        {{
            mode inside;
            levels ((1E15 {refinement_box_level}));
        }}
        wakeBox
        {{
            mode inside;
            levels ((1E15 {wake_level}));
        }}
    }}

    // Fluid point upstream of wing (STL x>=0) and outside triSurface; symmetry mesh is y>=0.
    locationInMesh {location_in_mesh};

    allowFreeStandingZoneFaces true;
}}

snapControls
{{
    nSmoothPatch        {n_smooth_patch};
    tolerance           {snap_tolerance};
    nSolveIter          {n_solve_iter};
    nRelaxIter          {n_relaxed_iter};
    nFeatureSnapIter    {n_feature_snap_iter};
    implicitFeatureSnap {implicit_feature_snap};
    explicitFeatureSnap true;
    multiRegionFeatureSnap false;
}}

addLayersControls
{{
    relativeSizes       {relative_sizes};

    layers
    {{
        wing_surface
        {{
            nSurfaceLayers  {n_surface_layers};
        }}
    }}

    expansionRatio      {expansion_ratio};
    finalLayerThickness {final_layer_thickness};
    minThickness        {min_thickness};

    nGrow               {n_grow};
    featureAngle        {feature_angle};
    slipFeatureAngle    {slip_feature_angle};
    nRelaxIter          {n_relax_iter};
    nSmoothSurfaceNormals {n_smooth_surface_normals};
    nSmoothNormals      {n_smooth_normals};
    nSmoothThickness    {n_smooth_thickness};
    maxFaceThicknessRatio {max_face_thickness_ratio};
    maxThicknessToMedialRatio {max_thick_to_medial_ratio};
    minMedialAxisAngle  {min_medial_axis_angle};
    nBufferCellsNoExtrude {n_buffer_cells_no_extrude};
    nLayerIter          {n_layer_iter};
    nRelaxedIter        {n_relaxed_iter_layers};
}}

meshQualityControls
{{
    maxNonOrtho         {max_non_ortho};
    maxBoundarySkewness {max_boundary_skewness};
    maxInternalSkewness 4;
    maxConcave          80;
    minVol              1e-30;
    minTetQuality       {min_tet_quality};
    minArea             -1;
    minTwist            1e-30;
    minDeterminant      {min_determinant};
    minFaceWeight       1e-6;
    minVolRatio         0.01;
    minTriangleTwist    1e-30;
    
    nSmoothScale 10;
    errorReduction 0.75;

    relaxed
    {{
        minFaceWeight -1e30;
        maxConcave 180;
        maxInternalSkewness 100;
        maxBoundarySkewness 100;
        maxNonOrtho 180;
        minTetQuality -1e30;
        minVol 1e-30;
        minDeterminant 1e-30;
        minTwist -1e30;
        minTriangleTwist -1e-30;
        minVolRatio 1e-6;
    }}
}}

writeFlags
(
    scalarLevels{layer_write_flags}
);

mergeTolerance 1e-6;
"""

    U_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Version:  11
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/

FoamFile
{{
    version     2.0;
    format      ascii;
    class       volVectorField;
    location    "0";
    object      U;
}}

dimensions      [0 1 -1 0 0 0 0];

internalField   uniform ({vx} {vy} {vz});

boundaryField
{{
    inlet
    {{
        type            fixedValue;
        value           uniform ({vx} {vy} {vz});
    }}

    outlet
    {{
        type            zeroGradient;
    }}

    symmetry
    {{
        type            symmetry;
    }}

    farfield
    {{
        type            freestream;
        freestreamValue uniform ({vx} {vy} {vz});
    }}

    wing_surface
    {{
        type            noSlip;
    }}

    wing_root
    {{
        type            symmetry;
    }}
}}
"""

    P_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Version:  11
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/

FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    location    "0";
    object      p;
}

dimensions      [0 2 -2 0 0 0 0];

internalField   uniform 0;

boundaryField
{
    inlet
    {
        type            zeroGradient;
    }

    outlet
    {
        type            fixedValue;
        value           uniform 0;
    }

    symmetry
    {
        type            symmetry;
    }

    farfield
    {
        type            freestreamPressure;
        freestreamValue uniform 0;
    }

    wing_surface
    {
        type            zeroGradient;
    }

    wing_root
    {
        type            symmetry;
    }
}
"""

    K_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Version:  11
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/

FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    location    "0";
    object      k;
}

dimensions      [0 2 -2 0 0 0 0];

internalField   uniform 0.15;

boundaryField
{
    inlet
    {
        type            fixedValue;
        value           uniform 0.15;
    }

    outlet
    {
        type            zeroGradient;
    }

    symmetry
    {
        type            symmetry;
    }

    farfield
    {
        type            zeroGradient;
    }

    wing_surface
    {
        type            kLowReWallFunction;
        value           uniform 0.15;
    }

    wing_root
    {
        type            symmetry;
    }
}
"""

    OMEGA_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Version:  11
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/

FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    location    "0";
    object      omega;
}

dimensions      [0 0 -1 0 0 0 0];

internalField   uniform 200;

boundaryField
{
    inlet
    {
        type            fixedValue;
        value           uniform 200;
    }

    outlet
    {
        type            zeroGradient;
    }

    symmetry
    {
        type            symmetry;
    }

    farfield
    {
        type            zeroGradient;
    }

    wing_surface
    {
        type            omegaWallFunction;
        value           uniform 200;
    }

    wing_root
    {
        type            symmetry;
    }
}
"""

    MOMENTUM_TRANSPORT_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Version:  11
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/

FoamFile
{
    format      ascii;
    class       dictionary;
    object      momentumTransport;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

simulationType RAS;

RAS
{
    model               kOmegaSST;
    turbulence          on;
    printCoeffs         on;
}
"""
    
    PHYSICAL_PROPERTIES_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Version:  11
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/

FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      physicalProperties;
}}

transportModel  Newtonian;

nu              nu [0 2 -1 0 0 0 0] {nu};
"""
    
    NUT_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Version:  11
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/

FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    location    "0";
    object      nut;
}

dimensions      [0 2 -1 0 0 0 0];

internalField   uniform 0;

boundaryField
{
    inlet
    {
        type            calculated;
        value           uniform 0;
    }

    outlet
    {
        type            calculated;
        value           uniform 0;
    }

    symmetry
    {
        type            symmetry;
    }

    farfield
    {
        type            calculated;
        value           uniform 0;
    }

    wing_surface
    {
        type            nutLowReWallFunction;
        value           uniform 0;
    }

    wing_root
    {
        type            symmetry;
    }
}
"""
    
    DECOMPOSE_PAR_DICT_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Version:  11
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      decomposeParDict;
}}

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

numberOfSubdomains {n_cores};

method          scotch;
"""

    SURFACE_FEATURES_DICT_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Version:  11
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/

FoamFile
{{
    format      ascii;
    class       dictionary;
    object      surfaceFeaturesDict;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

surfaces (
		"wing_surface.stl"
	);

includedAngle       {feature_angle};

writeObj	true;

subsetFeatures
{{
    nonManifoldEdges       no;
    openEdges       yes;
}}
// ************************************************************************* //
"""

    def __init__(self, base_dir, case_dir):
        self.base_dir = base_dir
        self.case_dir = case_dir

    def generate_case(
        self,
        aoa=0.0,
        velocity_mag=10.0,
        rho=1.225,
        nu=1.5e-05,
        mesh_settings=None,
        solver_settings=None,
        ref_area=0.3889,
        ref_length=0.4,
        n_cores=32,
        compute_profile: ComputeProfile | None = None,
    ):
        """
        Creates the case directory by cloning the base mesh and writing solver files.
        """
        self.n_cores = n_cores
        self.aoa = aoa
        self.velocity_mag = velocity_mag
        self.ref_area = ref_area
        self.ref_length = ref_length
        self.rho = rho
        self.nu = nu
        self.compute_profile = compute_profile
        if compute_profile is not None and compute_profile.is_local:
            self.solver_settings = {'end_time': int(compute_profile.hard_iteration_cap)}
        else:
            self.solver_settings = solver_settings or {'end_time': 1000}
        
        self._create_directory_structure()
        self._clone_mesh()
        self._write_0_folder(aoa, velocity_mag)
        self._write_constant_folder()
        self._write_system_folder()
        self.generate_allrun_script()
        self._write_slurm_solve_script()  # FIXED: generates parallel SLURM solve script automatically

    def _create_directory_structure(self):
        # Always clear the '0' folder to prevent stale fields (like cellLevel) from previous runs
        zero_folder = os.path.join(self.case_dir, "0")
        if os.path.exists(zero_folder):
            shutil.rmtree(zero_folder)
            
        folders = [
            zero_folder,
            os.path.join(self.case_dir, "constant"),
            os.path.join(self.case_dir, "system")
        ]
        for folder in folders:
            os.makedirs(folder, exist_ok=True)

    def _clone_mesh(self):
        """Copies the polyMesh and essential system files from base_dir."""
        # Check if base mesh exists
        src_mesh = os.path.join(self.base_dir, "constant", "polyMesh")
        if not os.path.exists(src_mesh):
            if (
                os.path.exists(os.path.join(self.base_dir, "mesh_stamp.json"))
                or os.path.exists(os.path.join(self.base_dir, "mesh_summary.json"))
                or os.path.exists(os.path.join(self.base_dir, "log.snappyHexMesh"))
            ):
                log.info("Base polyMesh not present locally; cluster solver will copy it from base_mesh.")
                src_tri = os.path.join(self.base_dir, "constant", "triSurface")
                dst_tri = os.path.join(self.case_dir, "constant", "triSurface")
                if os.path.isdir(src_tri):
                    if os.path.exists(dst_tri):
                        shutil.rmtree(dst_tri)
                    shutil.copytree(src_tri, dst_tri)
                return
            raise FileNotFoundError(f"Base mesh not found at {src_mesh}. Please run ./Allmesh in the base directory first.")
            
        # Copy mesh
        dst_mesh = os.path.join(self.case_dir, "constant", "polyMesh")
        if os.path.exists(dst_mesh):
            shutil.rmtree(dst_mesh)
        shutil.copytree(src_mesh, dst_mesh)

        # Copy triSurface (required for some functionObjects or tools)
        src_tri = os.path.join(self.base_dir, "constant", "triSurface")
        dst_tri = os.path.join(self.case_dir, "constant", "triSurface")
        if os.path.isdir(src_tri):
            if os.path.exists(dst_tri):
                shutil.rmtree(dst_tri)
            shutil.copytree(src_tri, dst_tri)

        # Copy essential system files
        sys_files = [
            "fvSchemes", "fvSolution", "decomposeParDict", "surfaceFeaturesDict"
        ]
        for f in sys_files:
            src = os.path.join(self.base_dir, "system", f)
            dst = os.path.join(self.case_dir, "system", f)
            if os.path.exists(src):
                shutil.copy(src, dst)

    def _write_0_folder(self, aoa, velocity_mag):
        """Writes initial conditions U, p, k, omega."""
        rad = math.radians(aoa)
        vx = velocity_mag * math.cos(rad)
        vy = 0.0
        vz = velocity_mag * math.sin(rad)
        
        u_content = self.U_TEMPLATE.format(vx=vx, vy=vy, vz=vz)
        
        self._write_file("0/U", u_content)
        self._write_file("0/p", self.P_TEMPLATE)
        k_content = self.K_TEMPLATE
        omega_content = self.OMEGA_TEMPLATE
        nut_content = self.NUT_TEMPLATE
        if self.compute_profile is not None and self.compute_profile.is_local:
            k_content = k_content.replace("kLowReWallFunction", self.compute_profile.wall_function_k)
            omega_content = omega_content.replace(
                "omegaWallFunction",
                self.compute_profile.wall_function_omega,
            )
            nut_content = nut_content.replace(
                "nutLowReWallFunction",
                self.compute_profile.wall_function_nut,
            )
        self._write_file("0/k", k_content)
        self._write_file("0/omega", omega_content)
        self._write_file("0/nut", nut_content)

    def _write_constant_folder(self):
        self._write_file("constant/momentumTransport", self.MOMENTUM_TRANSPORT_TEMPLATE)
        transport_content = self.PHYSICAL_PROPERTIES_TEMPLATE.format(nu=self.nu)
        self._write_file("constant/physicalProperties", transport_content)

    def _write_system_folder(self):
        # Only write controlDict (and others if they changed, though the plan says only controlDict)
        rad = math.radians(self.aoa)
        drag_dir = f"({math.cos(rad):.6f} 0.0 {math.sin(rad):.6f})"
        lift_dir = f"({-math.sin(rad):.6f} 0.0 {math.cos(rad):.6f})"

        control_content = self.CONTROL_DICT_TEMPLATE.format(
            end_time=self.solver_settings['end_time'],
            velocity_mag=self.velocity_mag,
            l_ref=self.ref_length,
            a_ref=self.ref_area,
            lift_dir=lift_dir,
            drag_dir=drag_dir,
            rho=self.rho
        )
        if self.compute_profile is not None and self.compute_profile.is_local:
            yplus_block = """    yPlus
    {
        type            yPlus;
        libs            ("libfieldFunctionObjects.so");
        executeControl  timeStep;
        executeInterval 1;
        writeControl    timeStep;
        writeInterval   1;
        log             true;
    }
"""
            control_content = control_content.replace(
                "    }\n}\n// ************************************************************************* //",
                "    }\n" + yplus_block + "}\n// ************************************************************************* //",
                1,
            )
        self._write_file("system/controlDict", control_content)

    def _write_file(self, relative_path, content):
        path = os.path.join(self.case_dir, relative_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline='\n', encoding='utf-8') as f:  # FIXED: explicit UTF-8
            f.write(content)

    def generate_allrun_script(self):
        """
        Generate Allrun script for solver execution only
        """
        script = f"""#!/bin/bash
cd "$(dirname "$0")" || exit
source /opt/OpenFOAM/OpenFOAM-11/etc/bashrc || source /opt/openfoam11/etc/bashrc || source /usr/lib/openfoam/openfoam11/etc/bashrc || echo "Warning: OpenFOAM bashrc not found"

set -e
set -o pipefail
echo "Starting simulation for AoA {self.aoa}..."
rm -rf processor*
decomposePar -force | tee log.decomposePar
mpirun -np {self.n_cores} foamRun -parallel | tee log.foamRun
reconstructPar -latestTime | tee log.reconstructPar
echo "Simulation complete!"
"""
        
        script_path = os.path.join(self.case_dir, "Allrun")
        with open(script_path, 'w', newline='\n') as f:
            f.write(script)
        
        # Make executable
        os.chmod(script_path, 0o755)
        
        return script_path

    def _write_slurm_solve_script(self, nodelist="hpc-core-14", time="6:00:00"):  # FIXED: was 6-00:00:00 (6 days), reduced to 6h
        """FIXED: generates parallel SLURM solve script automatically"""
        OF_CMD = (
            "export LD_LIBRARY_PATH=/opt/openfoam11/platforms/linux64GccDPInt32Opt/lib:\\$LD_LIBRARY_PATH && "
            "source /opt/openfoam11/etc/bashrc >/dev/null 2>&1 || "
            "source /opt/OpenFOAM/OpenFOAM-11/etc/bashrc >/dev/null 2>&1 || "
            "source /usr/lib/openfoam/openfoam11/etc/bashrc >/dev/null 2>&1"
        )
        SINGULARITY = "singularity exec /home/adum/containers/ofv11s.sif bash -lc"

        # FIXED: replace '-' with 'm' in job name so negative AoA is valid SLURM job name
        job_name = f"of_aoa{self.aoa:.0f}".replace('-', 'm')

        script = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --output=log_solve.out
#SBATCH --error=log_solve.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node={self.n_cores}
#SBATCH --time={time}
#SBATCH --mem-per-cpu=5G
#SBATCH --nodelist={nodelist}
module purge
module load gnu9/9.4.0
module load openmpi4/4.1.1
module load singularity/3.7.1
cd "${{SLURM_SUBMIT_DIR:-$PWD}}"
set -e
set -o pipefail
export OMPI_MCA_btl_vader_single_copy_mechanism=none

OF_CMD="{OF_CMD}"

# FIXED: srun -n 1 za serijske faze, mpirun -n za paralelni solver
srun -n 1 {SINGULARITY} "$OF_CMD && decomposePar -force 2>&1 | tee log.decomposePar"
mpirun -n {self.n_cores} {SINGULARITY} "$OF_CMD && foamRun -parallel 2>&1 | tee log.solve"
srun -n 1 {SINGULARITY} "$OF_CMD && reconstructPar -latestTime 2>&1 | tee log.reconstructPar"
"""
        script_path = os.path.join(self.case_dir, "slurm_solve.sh")
        with open(script_path, 'w', newline='\n', encoding='utf-8') as f:  # FIXED: explicit UTF-8
            f.write(script)
        os.chmod(script_path, 0o755)


def run_polar(stl_path, base_dir, output_dir, angles, velocity, rho, nu, ref_area, ref_length, n_cores=32, mesh_settings=None, solver_settings=None):
    """
    Orchestrates a full polar sweep by generating the mesh once and reusing it.
    """
    # 1. Generate Base Mesh
    print(f"--- Step 1: Generating Base Mesh in {base_dir} ---")
    mesher = MeshGenerator(base_dir, stl_path)
    default_mesh = {
        'background_cell_size': 0.4,
        'surface_level_min': 3,
        'surface_level_max': 5,
        'feature_level': 5,
    }
    mesher.generate(mesh_settings or default_mesh, n_cores=n_cores, nu=nu)
    
    print(f"\nBASE CASE READY at: {base_dir}")
    print("ACTION REQUIRED: Please go to the base directory in WSL and run: ./Allmesh")
    input("After Allmesh finishes successfully, press Enter here to continue with solver setup...")

    # 2. Generate AoA Cases
    print(f"\n--- Step 2: Generating {len(angles)} AoA Case(s) ---")
    for aoa in angles:
        case_name = f"case_aoa_{aoa:.1f}"
        case_dir = os.path.join(output_dir, case_name)
        print(f"  > Setting up {case_name}...")
        
        generator = CaseGenerator(base_dir, case_dir)
        generator.generate_case(
            aoa=aoa,
            velocity_mag=velocity,
            rho=rho,
            nu=nu,
            solver_settings=solver_settings,
            ref_area=ref_area,
            ref_length=ref_length,
            n_cores=n_cores
        )
    
    print("\nAll cases generated. You can now run ./Allrun in each case directory.")

def generate_case(case_dir, stl_file, velocity, alpha, rho, nu, 
                  reference_area, reference_length, n_cores=32):
    """
    Top-level wrapper. Now calls run_polar for a single-angle sweep for compatibility.
    """
    # For backward compatibility, we treat this as a single-point polar
    base_dir = os.path.join(os.path.dirname(case_dir), "base_mesh")
    output_dir = os.path.dirname(case_dir)
    run_polar(
        stl_path=stl_file,
        base_dir=base_dir,
        output_dir=output_dir,
        angles=[alpha],
        velocity=velocity,
        rho=rho,
        nu=nu,
        ref_area=reference_area,
        ref_length=reference_length,
        n_cores=n_cores
    )
