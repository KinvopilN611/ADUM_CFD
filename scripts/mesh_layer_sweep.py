"""Compare wing surface-layer meshes without running CFD solves."""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import logging
import math
import os
import posixpath
import re
import shlex
import statistics
import subprocess
import sys
import time
import uuid
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for module_path in (ROOT, ROOT / "modules"):
    if str(module_path) not in sys.path:
        sys.path.insert(0, str(module_path))

from modules.openfoam_runner.case_generator import (
    CaseGenerator,
    DOMAIN_MAX,
    DOMAIN_MIN,
    MeshConfig,
    MeshGenerator,
    estimate_mesh_cells,
)
from modules.openfoam_runner.cluster_runner import ClusterConfig, ClusterRunner
from modules.openfoam_runner.parse_mesh_summary import (
    _patch_nfaces,
    layer_field_files,
    read_patch_scalar_field,
)
from modules.openfoam_runner.runner import parse_mesh_quality
from scripts.first_layer_stats import analyze_case, analyze_mesh_quality

logger = logging.getLogger("mesh_layer_sweep")

FEATURE_EDGE_ESTIMATE_NOTE = (
    "Feature-edge refinement uses the selected surface/feature levels and "
    "is independent of the planform objective AoA."
)


def _set_te_coefficient(wing: ParametricWing, coefficient: float) -> None:
    """Set the NACA trailing-edge coefficient on both wing sections."""
    for airfoil in (wing.airfoil_root, wing.airfoil_tip):
        if not isinstance(airfoil, NACA4Airfoil):
            raise TypeError(
                "TE coefficient sweep requires NACA 4-digit root and tip airfoils."
            )
        airfoil.te_thickness_coefficient = float(coefficient)

SWEEP_MAX_FINAL_CELLS = 4_000_000
SWEEP_FIRST_LAYER_THICKNESS = 1.3600575153079221e-05
SWEEP_BACKGROUND = (188, 50, 100)
V13_REFINEMENT_BOX_MIN = (-2.0, -1.0, -1.0)
V13_REFINEMENT_BOX_MAX = (12.0, 8.0, 1.0)
V13_CORE_CELL_SIZE_M = 0.4
V13_MIDDLE_X_CELL_SIZE_M = 75.0 / 188.0
V13_MAX_CELL_GROWTH = 1.15
CHECKMESH_MAX_NON_ORTHO = 90.0
RUNNER_MAX_NON_ORTHO = 70.0
LIMITED_RUNNER_MAX_NON_ORTHO = 80.0
LIMITED_RUNNER_MAX_FACES_GT_70 = 100
QUALITY_COUNT_FIELDS = (
    "non_ortho_faces_gt_60",
    "non_ortho_faces_gt_65",
    "non_ortho_faces_gt_70",
    "non_ortho_faces_gt_80",
    "skewness_faces_gt_4",
)

CSV_FIELDS = (
    "variant",
    "remote_case_dir",
    "status",
    "points_md5",
    "feature_angle",
    "n_grow",
    "max_face_thickness_ratio",
    "max_thick_to_medial_ratio",
    "feature_included_angle",
    "snappy_max_non_ortho",
    "checkmesh_max_non_ortho",
    "runner_max_non_ortho",
    "estimated_cells_raw",
    "actual_cells",
    "wing_surface_faces",
    "mean_face_edge_m",
    "n_surface_layers",
    "expansion_ratio",
    "total_stack_thickness_m",
    "final_layer_thickness_m",
    "wing_surface_extrusion_coverage",
    "average_layers",
    "fraction_faces_ge_10",
    "fraction_faces_ge_15",
    "fraction_faces_ge_20",
    "fraction_faces_full_requested_layers",
    "faces_by_layer_count_histogram",
    "faces_by_layer_count_log_section",
    "overall_achieved_thickness_m",
    "overall_achieved_thickness_percent",
    "inferred_first_layer_um_ge_0_75_requested",
    "inferred_cell_centre_y_plus_ge_0_75_requested",
    "inferred_first_layer_um_ge_0_50_requested",
    "inferred_cell_centre_y_plus_ge_0_50_requested",
    "inferred_first_layer_um_ge_0_35_requested",
    "inferred_cell_centre_y_plus_ge_0_35_requested",
    "max_non_ortho",
    "max_skewness",
    "non_ortho_faces_gt_60",
    "non_ortho_faces_gt_65",
    "non_ortho_faces_gt_70",
    "non_ortho_faces_gt_80",
    "skewness_faces_gt_4",
    "valid",
    "reasons",
    "mesh_wall_time_s",
    "first_cell_height_min_um",
    "first_cell_height_median_um",
    "first_cell_height_p90_um",
    "first_cell_height_reason",
    "first_layer_p50_um",
    "first_layer_p90_um",
    "first_layer_p99_um",
    "fraction_faces_le_3x_target",
    "actual_over_raw_estimate",
    "first_layer_p90_max_factor",
    "first_layer_p99_max_factor",
    "first_layer_stats_error",
    "layer_histogram_parse_note",
)


@dataclass(frozen=True)
class SweepVariant:
    name: str
    surface_levels: tuple[int, int]
    feature_level: int
    root_levels: tuple[int, int]
    overrides: tuple[tuple[str, Any], ...] = ()
    # Skip only when the raw (uncorrected) estimate exceeds this; bypasses the coarsening ladder.
    raw_estimate_limit: int | None = None
    block_mesh_layout: str | None = None
    near_shell_distance_m: float | None = None


V7_OVERRIDES = (
    ("layer_target_fraction", 0.5),
    ("near_shell_level", 7),
    ("feature_angle", 130.0),
    ("n_grow", 1),
    ("auto_layer_stack", False),
    ("first_layer_thickness", 1.36006e-5),
    ("n_surface_layers", 18),
    ("expansion_ratio", 1.2),
    ("max_thick_to_medial_ratio", 0.5),
)

V10_V13_V14_OVERRIDES = (
    ("layer_target_fraction", 0.5),
    ("near_shell_level", 7),
    ("feature_angle", 180.0),
    ("n_grow", 0),
    ("auto_layer_stack", False),
    ("first_layer_thickness", 1.36006e-5),
    ("n_surface_layers", 18),
    ("expansion_ratio", 1.2),
    ("max_thick_to_medial_ratio", 0.5),
)


VARIANTS = {
    variant.name: variant
    for variant in (
        SweepVariant("V0", (4, 6), 6, (3, 5)),
        SweepVariant("V1", (5, 7), 7, (4, 6)),
        SweepVariant("V1N", (5, 7), 7, (4, 6), (("snappy_overwrite", False),)),
        SweepVariant("V2", (5, 7), 7, (4, 6), (("layer_target_fraction", 0.5),)),
        SweepVariant("V2b", (5, 7), 7, (4, 6), (("layer_target_fraction", 0.25),)),
        SweepVariant(
            "V3", (5, 7), 7, (4, 6),
            (("layer_target_fraction", 0.5), ("feature_angle", 130.0), ("n_grow", 1)),
        ),
        SweepVariant(
            "V4", (5, 8), 8, (4, 7),
            (
                ("layer_target_fraction", 0.5),
                ("near_shell_level", 7),
                ("feature_angle", 130.0),
                ("n_grow", 1),
            ),
        ),
        SweepVariant(
            "V7", (5, 8), 8, (4, 7),
            V7_OVERRIDES,
        ),
        SweepVariant(
            "V13", (5, 8), 8, (4, 7),
            V10_V13_V14_OVERRIDES,
            block_mesh_layout="graded_multiblock",
        ),
        SweepVariant(
            "V14", (5, 8), 8, (4, 7),
            V10_V13_V14_OVERRIDES,
            near_shell_distance_m=0.030,
        ),
        SweepVariant(
            "V15", (5, 8), 8, (4, 7),
            V10_V13_V14_OVERRIDES,
            block_mesh_layout="graded_multiblock",
            near_shell_distance_m=0.030,
        ),
        SweepVariant(
            "V8", (5, 8), 8, (4, 7),
            (
                ("layer_target_fraction", 0.5),
                ("near_shell_level", 7),
                ("feature_angle", 130.0),
                ("n_grow", 1),
                ("max_thick_to_medial_ratio", 0.8),
            ),
        ),
        SweepVariant(
            "V9", (5, 8), 8, (4, 7),
            (
                ("layer_target_fraction", 0.5),
                ("near_shell_level", 7),
                ("feature_angle", 130.0),
                ("n_grow", 1),
                ("auto_layer_stack", False),
                ("first_layer_thickness", 1.36006e-5),
                ("n_surface_layers", 18),
                ("expansion_ratio", 1.2),
                ("max_thick_to_medial_ratio", 0.8),
            ),
        ),
        SweepVariant(
            "V10", (5, 8), 8, (4, 7),
            (
                ("layer_target_fraction", 0.5),
                ("near_shell_level", 7),
                ("feature_angle", 180.0),
                ("n_grow", 0),
                ("auto_layer_stack", False),
                ("first_layer_thickness", 1.36006e-5),
                ("n_surface_layers", 18),
                ("expansion_ratio", 1.2),
                ("max_thick_to_medial_ratio", 0.5),
            ),
        ),
        SweepVariant(
            "V11", (5, 8), 8, (4, 7),
            (
                ("layer_target_fraction", 0.5),
                ("near_shell_level", 7),
                ("feature_angle", 130.0),
                ("n_grow", 1),
                ("auto_layer_stack", False),
                ("first_layer_thickness", 1.36006e-5),
                ("n_surface_layers", 18),
                ("expansion_ratio", 1.2),
                ("max_thick_to_medial_ratio", 0.5),
                ("max_face_thickness_ratio", 0.9),
            ),
        ),
        SweepVariant(
            "V12", (5, 8), 8, (4, 7),
            (
                ("layer_target_fraction", 0.5),
                ("near_shell_level", 7),
                ("feature_angle", 180.0),
                ("n_grow", 0),
                ("auto_layer_stack", False),
                ("first_layer_thickness", 1.36006e-5),
                ("n_surface_layers", 18),
                ("expansion_ratio", 1.2),
                ("max_thick_to_medial_ratio", 0.5),
                ("max_face_thickness_ratio", 0.9),
            ),
        ),
        SweepVariant(
            "V3_no65", (5, 7), 7, (4, 6),
            (
                ("layer_target_fraction", 0.5),
                ("feature_angle", 130.0),
                ("n_grow", 1),
                ("max_non_ortho", 65),
            ),
        ),
        SweepVariant(
            "V5", (5, 7), 7, (4, 6),
            (
                ("feature_angle", 130.0),
                ("n_grow", 1),
                ("feature_included_angle", 180.0),
            ),
        ),
        SweepVariant(
            "V6", (5, 7), 7, (4, 6),
            (
                ("first_layer_thickness", 30e-6),
                ("n_surface_layers", 16),
                ("expansion_ratio", 1.24),
                ("auto_layer_stack", False),
                ("feature_angle", 130.0),
                ("n_grow", 1),
            ),
        ),
        SweepVariant(
            "F1", (4, 6), 8, (3, 5),
            (("feature_included_angle", 150.0), ("layer_target_fraction", 0.5)),
            raw_estimate_limit=8_000_000,
        ),
        SweepVariant(
            "F2", (5, 7), 9, (4, 6),
            (
                ("feature_included_angle", 150.0),
                ("layer_target_fraction", 0.5),
                ("feature_angle", 130.0),
                ("n_grow", 1),
            ),
            raw_estimate_limit=8_000_000,
        ),
    )
}

def build_variant_config(variant: SweepVariant) -> MeshConfig:
    config = MeshConfig(
        max_final_cells=variant.raw_estimate_limit or SWEEP_MAX_FINAL_CELLS,
        background_x=SWEEP_BACKGROUND[0],
        background_y=SWEEP_BACKGROUND[1],
        background_z=SWEEP_BACKGROUND[2],
        surface_level_min=variant.surface_levels[0],
        surface_level_max=variant.surface_levels[1],
        feature_level=variant.feature_level,
        wing_root_level_min=variant.root_levels[0],
        wing_root_level_max=variant.root_levels[1],
        first_layer_thickness=SWEEP_FIRST_LAYER_THICKNESS,
        final_layer_thickness=None,
        min_thickness=None,
    )
    for name, value in variant.overrides:
        setattr(config, name, value)
    config.revalidate()
    return config


def _geometric_series_sum(cell_count: int, growth: float) -> float:
    if math.isclose(growth, 1.0):
        return float(cell_count)
    return math.expm1(cell_count * math.log(growth)) / (growth - 1.0)


def _graded_outer_block(length: float, base_cell_size: float) -> tuple[int, float]:
    equivalent_cells = length / base_cell_size
    cell_count = None
    for candidate in range(1, math.ceil(equivalent_cells) + 1):
        if (
            candidate <= equivalent_cells + 1e-10
            and _geometric_series_sum(candidate, V13_MAX_CELL_GROWTH)
            >= equivalent_cells - 1e-10
        ):
            cell_count = candidate
            break
    if cell_count is None:
        raise ValueError(f"Could not grade a {length:g} m block from {base_cell_size:g} m")

    if math.isclose(equivalent_cells, cell_count, rel_tol=0.0, abs_tol=1e-10):
        return cell_count, 1.0
    low, high = 1.0, V13_MAX_CELL_GROWTH
    for _ in range(80):
        growth = (low + high) / 2.0
        if _geometric_series_sum(cell_count, growth) < equivalent_cells:
            low = growth
        else:
            high = growth
    return cell_count, (low + high) / 2.0


def _v13_axis_segments(
    axis: int,
) -> tuple[list[tuple[float, float, int, float]], tuple[float, float]]:
    domain_min = DOMAIN_MIN[axis]
    domain_max = DOMAIN_MAX[axis]
    core_cell_size = (
        V13_MIDDLE_X_CELL_SIZE_M if axis == 0 else V13_CORE_CELL_SIZE_M
    )
    core_min = max(
        domain_min,
        V13_REFINEMENT_BOX_MIN[axis] - core_cell_size,
    )
    core_max = min(
        domain_max,
        V13_REFINEMENT_BOX_MAX[axis] + core_cell_size,
    )
    if core_max <= core_min:
        raise ValueError(f"V13 uniform core has no cells along axis {axis}")

    if axis == 0:
        core_length = core_max - core_min
        core_cells = round(core_length / core_cell_size)
        core_length = core_cells * core_cell_size
        core_center = (
            V13_REFINEMENT_BOX_MIN[axis] + V13_REFINEMENT_BOX_MAX[axis]
        ) / 2.0
        core_min = core_center - core_length / 2.0
        core_max = core_center + core_length / 2.0
    else:
        core_cells_float = (core_max - core_min) / core_cell_size
        core_cells = round(core_cells_float)
        if not math.isclose(core_cells_float, core_cells, rel_tol=0.0, abs_tol=1e-10):
            raise ValueError(
                f"V13 uniform core length {core_max - core_min:g} m is not an integer "
                f"multiple of {core_cell_size:g} m along axis {axis}"
            )

    segments: list[tuple[float, float, int, float]] = []
    if core_min > domain_min:
        count, growth = _graded_outer_block(
            core_min - domain_min, core_cell_size
        )
        segments.append((domain_min, core_min, count, growth ** (-(count - 1))))
    segments.append((core_min, core_max, core_cells, 1.0))
    if core_max < domain_max:
        count, growth = _graded_outer_block(
            domain_max - core_max, core_cell_size
        )
        segments.append((core_max, domain_max, count, growth ** (count - 1)))
    return segments, (core_min, core_max)


def _v13_block_mesh_layout() -> dict[str, Any]:
    axes = [_v13_axis_segments(axis) for axis in range(3)]
    segments = [axis[0] for axis in axes]
    axis_divisions = tuple(sum(segment[2] for segment in axis) for axis in segments)
    return {
        "segments": segments,
        "core_bounds": tuple(axis[1] for axis in axes),
        "axis_divisions": axis_divisions,
        "background_cell_count": math.prod(axis_divisions),
    }


def _v13_block_mesh_dict() -> str:
    layout = _v13_block_mesh_layout()
    segments = layout["segments"]
    edges = [
        [axis_segments[0][0], *(segment[1] for segment in axis_segments)]
        for axis_segments in segments
    ]
    x_edges, y_edges, z_edges = edges
    n_x, n_y, n_z = (len(axis) for axis in segments)

    def vertex_id(i: int, j: int, k: int) -> int:
        return (k * len(y_edges) + j) * len(x_edges) + i

    vertices = [
        (x, y, z)
        for z in z_edges
        for y in y_edges
        for x in x_edges
    ]
    blocks = []
    patches: dict[str, list[tuple[int, int, int, int]]] = {
        "inlet": [],
        "outlet": [],
        "symmetry": [],
        "farfield": [],
    }
    for i, x_segment in enumerate(segments[0]):
        for j, y_segment in enumerate(segments[1]):
            for k, z_segment in enumerate(segments[2]):
                block_vertices = (
                    vertex_id(i, j, k),
                    vertex_id(i + 1, j, k),
                    vertex_id(i + 1, j + 1, k),
                    vertex_id(i, j + 1, k),
                    vertex_id(i, j, k + 1),
                    vertex_id(i + 1, j, k + 1),
                    vertex_id(i + 1, j + 1, k + 1),
                    vertex_id(i, j + 1, k + 1),
                )
                blocks.append(
                    "    hex ({}) ({} {} {}) simpleGrading ({:.12g} {:.12g} {:.12g})".format(
                        " ".join(map(str, block_vertices)),
                        x_segment[2],
                        y_segment[2],
                        z_segment[2],
                        x_segment[3],
                        y_segment[3],
                        z_segment[3],
                    )
                )
                if i == 0:
                    patches["inlet"].append(tuple(block_vertices[index] for index in (0, 4, 7, 3)))
                if i == n_x - 1:
                    patches["outlet"].append(tuple(block_vertices[index] for index in (1, 2, 6, 5)))
                if j == 0:
                    patches["symmetry"].append(tuple(block_vertices[index] for index in (0, 1, 5, 4)))
                if j == n_y - 1:
                    patches["farfield"].append(tuple(block_vertices[index] for index in (3, 7, 6, 2)))
                if k == 0:
                    patches["farfield"].append(tuple(block_vertices[index] for index in (0, 1, 2, 3)))
                if k == n_z - 1:
                    patches["farfield"].append(tuple(block_vertices[index] for index in (4, 5, 6, 7)))

    lines = [
        "FoamFile",
        "{",
        "    version 2.0;",
        "    format ascii;",
        "    class dictionary;",
        '    location "system";',
        "    object blockMeshDict;",
        "}",
        "",
        "convertToMeters 1;",
        "",
        "vertices",
        "(",
        *(
            f"    ({x:.15g} {y:.15g} {z:.15g})"
            for x, y, z in vertices
        ),
        ");",
        "",
        "blocks",
        "(",
        *blocks,
        ");",
        "",
        "edges ();",
        "",
        "boundary",
        "(",
    ]
    for patch, faces in patches.items():
        patch_type = "symmetry" if patch == "symmetry" else "patch"
        lines.extend(
            [
                f"    {patch}",
                "    {",
                f"        type {patch_type};",
                "        faces",
                "        (",
                *(
                    "            (" + " ".join(map(str, face)) + ")"
                    for face in faces
                ),
                "        );",
                "    }",
            ]
        )
    lines.extend([" );", "", "mergePatchPairs ();", ""])
    return "\n".join(lines)


def _variant_snappy_context(context: dict[str, Any], variant: SweepVariant) -> dict[str, Any]:
    if variant.near_shell_distance_m is not None:
        context["dist_near"] = f"{variant.near_shell_distance_m:.4f}"
    return context


def _render_variant_block_mesh_dict(
    variant: SweepVariant,
) -> str:
    if variant.block_mesh_layout == "graded_multiblock":
        return _v13_block_mesh_dict()
    cfg = build_variant_config(variant)
    domain = {
        "x_min": DOMAIN_MIN[0],
        "x_max": DOMAIN_MAX[0],
        "y_min": DOMAIN_MIN[1],
        "y_max": DOMAIN_MAX[1],
        "z_min": DOMAIN_MIN[2],
        "z_max": DOMAIN_MAX[2],
    }
    return CaseGenerator.BLOCK_MESH_DICT_TEMPLATE.format(
        nx=cfg.background_x,
        ny=cfg.background_y,
        nz=cfg.background_z,
        gx=cfg.block_grading[0],
        gy=cfg.block_grading[1],
        gz=cfg.block_grading[2],
        **domain,
    )


def _render_variant_snappy_hex_mesh_dict(
    variant: SweepVariant,
    geometry: dict[str, str],
    output_dir: Path,
) -> str:
    cfg = build_variant_config(variant)
    surface = geometry.get("surface")
    root = geometry.get("root")
    if not surface or not Path(surface).is_file():
        raise FileNotFoundError("wing_surface.stl not found for V15 dictionary diff")

    with tempfile.TemporaryDirectory(prefix="v15-dict-diff-") as temp_dir:
        temp_root = Path(temp_dir)
        tri_surface = temp_root / "constant" / "triSurface"
        tri_surface.mkdir(parents=True)
        shutil.copy2(surface, tri_surface / "wing_surface.stl")
        if root and Path(root).is_file():
            shutil.copy2(root, tri_surface / "wing_root.stl")

        generator = _SweepMeshGenerator(
            str(temp_root),
            {
                "surface": str(tri_surface / "wing_surface.stl"),
                "root": str(tri_surface / "wing_root.stl") if (tri_surface / "wing_root.stl").is_file() else None,
            },
            cfg,
            variant,
        )
        context = generator._snappy_template_context(
            cfg,
            add_layers=True,
            castellated_only=False,
        )
        return CaseGenerator.SNAPPY_HEX_MESH_DICT_TEMPLATE.format(**context)


def _print_dictionary_diff(label: str, before: str, after: str) -> None:
    diff = difflib.unified_diff(
        before.splitlines(),
        after.splitlines(),
        fromfile=f"{label} before",
        tofile=f"{label} after",
        lineterm="",
    )
    print(f"{label} diff:")
    print("\n".join(diff) or "(identical)")


def _print_v15_plan(
    geometry: dict[str, str],
    output_dir: Path,
) -> None:
    try:
        v13 = VARIANTS["V13"]
        v14 = VARIANTS["V14"]
        v15 = VARIANTS["V15"]

        v13_block = _render_variant_block_mesh_dict(v13)
        v14_block = _render_variant_block_mesh_dict(v14)
        v15_block = _render_variant_block_mesh_dict(v15)

        surface_value = geometry.get("surface")
        surface = Path(surface_value).resolve() if surface_value else None
        if surface is not None and surface.is_file():
            v13_snappy = _render_variant_snappy_hex_mesh_dict(v13, geometry, output_dir)
            v14_snappy = _render_variant_snappy_hex_mesh_dict(v14, geometry, output_dir)
            v15_snappy = _render_variant_snappy_hex_mesh_dict(v15, geometry, output_dir)
            _print_dictionary_diff("V15 snappyHexMeshDict vs V13", v13_snappy, v15_snappy)
            _print_dictionary_diff("V15 snappyHexMeshDict vs V14", v14_snappy, v15_snappy)
        else:
            print("V15 snappyHexMeshDict vs V13: dist_near 0.0300 m vs V13 geometry-derived distance")
            print("V15 snappyHexMeshDict vs V14: identical")
        _print_dictionary_diff("V15 blockMeshDict vs V13", v13_block, v15_block)
        _print_dictionary_diff("V15 blockMeshDict vs V14", v14_block, v15_block)

        if surface is not None and surface.name == "wing_surface.stl" and surface.parent.name == "triSurface":
            geometry_dir = surface.parent.parent.parent
        elif surface is not None and surface.name == "wing_surface.stl":
            geometry_dir = surface.parent
        elif surface is not None:
            geometry_dir = surface.parent
        else:
            geometry_dir = "<geometry-dir>"
        script_path = (ROOT / "scripts" / "mesh_layer_sweep.py").resolve()
        command = (
            f'"{sys.executable}" "{script_path}" --cluster --variants V15 '
            f'--cores 8 --geometry-dir "{geometry_dir}"'
        )
        print(f"V15 exact cluster command: {command}")
    except Exception as exc:
        print(f"WARNING: V15 dictionary diff report failed; continuing preflight: {exc}")


class _SweepMeshGenerator(MeshGenerator):
    def __init__(
        self,
        base_dir: str,
        stl_info: dict[str, str | None],
        mesh_config: MeshConfig,
        variant: SweepVariant,
    ) -> None:
        super().__init__(base_dir, stl_info, mesh_config)
        self.sweep_variant = variant

    def _write_block_mesh_dict(self, cfg: MeshConfig) -> None:
        if self.sweep_variant.block_mesh_layout == "graded_multiblock":
            self._write_file("system/blockMeshDict", _v13_block_mesh_dict())
            return
        super()._write_block_mesh_dict(cfg)

    def _snappy_template_context(
        self,
        cfg: MeshConfig,
        add_layers: bool,
        castellated_only: bool,
    ) -> dict[str, Any]:
        context = super()._snappy_template_context(cfg, add_layers, castellated_only)
        return _variant_snappy_context(context, self.sweep_variant)


def _effective_feature_included_angle(config: MeshConfig) -> float:
    return (
        config.feature_included_angle
        if config.feature_included_angle is not None
        else config.feature_angle
    )


def select_variant(
    geometry: dict[str, str],
    config: MeshConfig,
    allow_over_cap: bool = False,
):
    estimate = estimate_mesh_cells(geometry, config)
    if estimate["final"] > config.max_final_cells and not allow_over_cap:
        requested = (
            f"surface=({config.surface_level_min},{config.surface_level_max}), "
            f"feature={config.feature_level}, root=({config.wing_root_level_min},"
            f"{config.wing_root_level_max})"
        )
        return (
            estimate,
            None,
            f"requested {requested}; raw estimate {estimate['final']:,} exceeds "
            f"target {config.max_final_cells:,}; pass --allow-over-cap to run",
        )
    return estimate, config, None


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    field: (
                        json.dumps(row[field], sort_keys=True)
                        if isinstance(row.get(field), (dict, list))
                        else "NA" if row.get(field) is None else row.get(field, "NA")
                    )
                    for field in CSV_FIELDS
                }
            )


def _run_allmesh(case_dir: Path) -> bool:
    if os.name == "nt":
        wsl_dir = subprocess.run(
            ["wsl", "wslpath", "-a", str(case_dir)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        command = f"cd {shlex.quote(wsl_dir)} && bash Allmesh"
        result = subprocess.run(["wsl", "bash", "-lc", command], check=False)
    else:
        result = subprocess.run(["bash", "Allmesh"], cwd=case_dir, check=False)
    return result.returncode == 0


def _fraction_at_least(histogram: dict[str, int] | None, threshold: int) -> float | None:
    if not histogram:
        return None
    total = sum(histogram.values())
    return (
        sum(count for layers, count in histogram.items() if int(layers) >= threshold) / total
        if total else None
    )


def _first_layer_gate_reasons(
    stats: dict[str, Any] | None, target_um: float, config: MeshConfig
) -> list[str]:
    reasons = []
    for percentile, factor in (
        ("P90", config.first_layer_p90_max_factor),
        ("P99", config.first_layer_p99_max_factor),
    ):
        value = stats.get(f"{percentile.lower()}_um") if stats else None
        if value is None:
            reasons.append(f"first-layer h1 {percentile} value missing")
        elif value > target_um * factor:
            reasons.append(
                f"first-layer h1 {percentile} {value:.3f} um exceeds limit "
                f"{target_um * factor:.3f} um"
            )
    return reasons


def _non_ortho_gate_reasons(
    max_non_ortho: float | None,
    faces_gt_70: int | None,
    allow_limited_non_ortho: bool,
) -> list[str]:
    if max_non_ortho is None:
        return ["max non-orthogonality value missing"]
    if max_non_ortho <= RUNNER_MAX_NON_ORTHO:
        return []
    if not allow_limited_non_ortho:
        return [
            f"max non-orthogonality value {max_non_ortho:g} exceeds limit "
            f"{RUNNER_MAX_NON_ORTHO:g}"
        ]
    if max_non_ortho > LIMITED_RUNNER_MAX_NON_ORTHO:
        return [
            f"max non-orthogonality value {max_non_ortho:g} exceeds limit "
            f"{LIMITED_RUNNER_MAX_NON_ORTHO:g}"
        ]
    if faces_gt_70 is None:
        return ["count of faces with non-orthogonality > 70 is missing"]
    if faces_gt_70 > LIMITED_RUNNER_MAX_FACES_GT_70:
        return [
            f"faces with non-orthogonality > 70 count {faces_gt_70} exceeds limit "
            f"{LIMITED_RUNNER_MAX_FACES_GT_70}"
        ]
    return []


def _sweep_status(
    mesh_ran: bool,
    parse_failed: bool,
    is_cluster: bool,
    gate_reasons: list[str],
    poly_mesh_available: bool = True,
    h1_parsed: bool = False,
    checkmesh_parse_error: str | None = None,
) -> str:
    if is_cluster and not poly_mesh_available:
        return "CLUSTER_FAILED"
    if checkmesh_parse_error and poly_mesh_available and h1_parsed:
        return "MESH_OK_PARSE_FAILED"
    if is_cluster and not mesh_ran and not (
        poly_mesh_available and h1_parsed and gate_reasons
    ):
        return "CLUSTER_FAILED"
    if not mesh_ran:
        return "GATE_FAILED"
    if parse_failed or checkmesh_parse_error:
        return "MESH_OK_PARSE_FAILED"
    return "GATE_FAILED" if gate_reasons else "COMPLETE"


def _points_md5(case_dir: Path) -> str | None:
    points_path = case_dir / "constant" / "polyMesh" / "points"
    if not points_path.is_file():
        return None
    return hashlib.md5(points_path.read_bytes()).hexdigest()


def _infer_first_layer_and_y_plus(
    total_thickness: float | None,
    expansion_ratio: float,
    layer_count: int,
    friction_velocity: float = 1.0,
    kinematic_viscosity: float = 1.5e-5,
) -> tuple[float | None, float | None]:
    if total_thickness is None or total_thickness <= 0 or layer_count <= 0:
        return None, None
    if math.isclose(expansion_ratio, 1.0):
        first_layer = total_thickness / layer_count
    else:
        first_layer = total_thickness * (expansion_ratio - 1.0) / (
            expansion_ratio**layer_count - 1.0
        )
    return first_layer * 1e6, friction_velocity * (first_layer / 2.0) / kinematic_viscosity


def _parse_log_layer_histogram(log_text: str) -> tuple[dict[str, int] | None, str | None]:
    lines = log_text.splitlines()
    heading = re.compile(r"faces[- ]by[- ]layer[- ]count histogram|layer[- ]count histogram", re.I)
    for index, line in enumerate(lines):
        if not heading.search(line):
            continue
        histogram: dict[str, int] = {}
        for row in lines[index + 1:]:
            if not row.strip():
                if histogram:
                    break
                continue
            match = re.match(r"\s*(\d+)\s*[:=]\s*(\d+)\s*(?:faces?)?\s*$", row, re.I)
            if match:
                layer_count, face_count = match.groups()
            else:
                match = re.match(
                    r"\s*(\d+)\s+(?:layers?\s*[:=]\s*)?(\d+)\s+faces?\s*$",
                    row,
                    re.I,
                )
                if match:
                    layer_count, face_count = match.groups()
                else:
                    match = re.match(
                        r"\s*(\d+)\s+faces?\s+(?:with\s+)?(\d+)\s+layers?\s*$",
                        row,
                        re.I,
                    )
                    if not match:
                        if histogram:
                            break
                        continue
                    face_count, layer_count = match.groups()
            key = str(int(layer_count))
            histogram[key] = histogram.get(key, 0) + int(face_count)
        if histogram:
            return dict(sorted(histogram.items(), key=lambda item: int(item[0]))), line.strip()
    return None, None


def _layer_histogram_parse_note(log_text: str) -> str:
    lines = log_text.splitlines()
    summary_index = next(
        (
            index for index, line in enumerate(lines)
            if all(word in line.lower() for word in ("patch", "faces", "layers", "overall thickness"))
        ),
        None,
    )
    if summary_index is None:
        return (
            "Layer histogram unavailable: no per-face layer-count histogram section "
            "or aggregate patch layer summary was found in log.snappyHexMesh."
        )
    excerpt = [
        line.strip()
        for line in lines[summary_index:summary_index + 4]
        if line.strip()
    ]
    return (
        "Layer histogram unavailable: log.snappyHexMesh contains only an aggregate "
        "patch-layer table, not a per-face layer-count histogram. Log excerpt:\n"
        + "\n".join(excerpt)
    )


def _poly_mesh_available(case_dir: Path) -> bool:
    mesh_dir = Path(case_dir) / "constant" / "polyMesh"
    required = ("points", "faces", "owner", "neighbour", "boundary")
    return mesh_dir.is_dir() and all(
        (mesh_dir / name).is_file() or (mesh_dir / f"{name}.gz").is_file()
        for name in required
    )


def _checkmesh_parse_error(
    case_dir: Path,
    quality: dict[str, Any],
) -> str | None:
    log_path = Path(case_dir) / "log.checkMesh"
    if not log_path.is_file():
        return "log.checkMesh is missing"
    if log_path.stat().st_size == 0:
        return "log.checkMesh is empty (0 bytes)"

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    errors = []
    counts_path = Path(case_dir) / "log.meshQualityCounts"
    counts_text = ""
    if counts_path.is_file():
        counts_text = counts_path.read_text(encoding="utf-8", errors="replace")
        exit_match = re.search(r"(?m)^checkMesh_exit_code=(\d+)\s*$", counts_text)
        if exit_match and int(exit_match.group(1)) != 0:
            errors.append(f"checkMesh exited with code {exit_match.group(1)}")
    if (
        re.search(r"FOAM FATAL IO ERROR", log_text, re.IGNORECASE)
        and re.search(r"meshQualityDict", log_text, re.IGNORECASE)
    ):
        errors.append("checkMesh crashed reading meshQualityDict")
    elif re.search(r"FOAM FATAL (?:IO )?ERROR|FOAM exiting", log_text, re.IGNORECASE):
        errors.append("log.checkMesh contains an OpenFOAM fatal error")
    if quality.get("max_non_ortho") is None or quality.get("max_skewness") is None:
        missing = []
        if quality.get("max_non_ortho") is None:
            missing.append("max non-orthogonality")
        if quality.get("max_skewness") is None:
            missing.append("max skewness")
        errors.append("checkMesh values missing: " + " and ".join(missing))

    return "; ".join(errors) or None


def _quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _first_cell_height_stats(case_dir: Path, expansion_ratio: float) -> tuple[dict, str | None]:
    files = layer_field_files(case_dir)
    if not files:
        return {}, "nSurfaceLayers field is unavailable"

    heights = []
    for layer_path, root in files:
        thickness_path = layer_path.parent / "thickness"
        if not thickness_path.is_file():
            return {}, f"thickness field is unavailable beside {layer_path.parent}"
        patch_info = _patch_nfaces(root, "wing_surface")
        face_count = patch_info[1] if patch_info else None
        layers = read_patch_scalar_field(layer_path, "wing_surface", face_count)
        thickness = read_patch_scalar_field(thickness_path, "wing_surface", face_count)
        if layers is None or thickness is None or len(layers) != len(thickness):
            return {}, "could not parse matching wing_surface thickness and nSurfaceLayers values"
        for count, total_thickness in zip(layers, thickness):
            if count <= 0 or total_thickness <= 0:
                continue
            if math.isclose(expansion_ratio, 1.0):
                height = total_thickness / count
            else:
                height = total_thickness * (expansion_ratio - 1.0) / (
                    expansion_ratio ** round(count) - 1.0
                )
            if math.isfinite(height) and height > 0:
                heights.append(height * 1e6)

    if not heights:
        return {}, "no positive first-layer heights could be derived from the fields"
    return {
        "first_cell_height_min_um": min(heights),
        "first_cell_height_median_um": statistics.median(heights),
        "first_cell_height_p90_um": _quantile(heights, 0.90),
    }, None


def _base_row(
    variant: SweepVariant,
    config: MeshConfig,
    estimate: dict,
    status: str,
    reasons: str | None,
    allow_limited_non_ortho: bool = False,
) -> dict[str, Any]:
    return {
        "variant": variant.name,
        "remote_case_dir": "NA",
        "status": status,
        "points_md5": None,
        "feature_angle": config.feature_angle,
        "n_grow": config.n_grow,
        "max_face_thickness_ratio": config.max_face_thickness_ratio,
        "max_thick_to_medial_ratio": config.max_thick_to_medial_ratio,
        "feature_included_angle": _effective_feature_included_angle(config),
        "snappy_max_non_ortho": config.max_non_ortho,
        "checkmesh_max_non_ortho": CHECKMESH_MAX_NON_ORTHO,
        "runner_max_non_ortho": (
            LIMITED_RUNNER_MAX_NON_ORTHO
            if allow_limited_non_ortho
            else RUNNER_MAX_NON_ORTHO
        ),
        "estimated_cells_raw": estimate["final"],
        "first_layer_p90_max_factor": config.first_layer_p90_max_factor,
        "first_layer_p99_max_factor": config.first_layer_p99_max_factor,
        "n_surface_layers": config.n_surface_layers,
        "expansion_ratio": config.expansion_ratio,
        "total_stack_thickness_m": MeshGenerator._total_layer_thickness(
            config.first_layer_thickness, config.expansion_ratio, config.n_surface_layers
        ),
        "final_layer_thickness_m": config.final_layer_thickness,
        "valid": False if status == "SKIPPED" else None,
        "reasons": reasons,
    }


_KEEP_REMOTE_STATUSES = ("COMPLETE", "MESH_OK_PARSE_FAILED")


def _recover_completed_mesh(
    cluster_runner: ClusterRunner, remote_dir: str, case_dir: Path
) -> bool:
    """Fetch logs and polyMesh of a job that failed after meshing; True if the mesh finished."""
    try:
        required_logs = {"log.snappyHexMesh"}
        for name in (
            "log_mesh.out",
            "log_mesh.err",
            "log.snappyHexMesh",
            "log.blockMesh",
            "log.checkMesh",
            "log.meshQualityCounts",
            "log.meshQualityDict",
        ):
            try:
                cluster_runner.download_dir(
                    posixpath.join(remote_dir, name), str(case_dir / name)
                )
            except (OSError, RuntimeError, subprocess.SubprocessError):
                if name in required_logs:
                    raise
                logger.warning("Could not retrieve optional mesh log %s", name)
        cluster_runner.download_poly_mesh(remote_dir, str(case_dir))
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        logger.warning("Could not fetch logs of the failed job from %s: %s", remote_dir, exc)
        return False
    snappy_log = case_dir / "log.snappyHexMesh"
    return (
        snappy_log.is_file()
        and "Finished meshing" in snappy_log.read_text(encoding="utf-8", errors="replace")
        and _poly_mesh_available(case_dir)
    )


def _mesh_variant(
    variant: SweepVariant,
    geometry: dict[str, str],
    output_dir: Path,
    estimate: dict,
    selected: MeshConfig,
    n_cores: int,
    cluster_runner: ClusterRunner | None = None,
    remote_base_dir: str | None = None,
    allow_limited_non_ortho: bool = False,
) -> dict[str, Any]:
    case_dir = output_dir / variant.name
    if cluster_runner is not None:
        selected.collect_mesh_quality_counts = True
    generator = _SweepMeshGenerator(str(case_dir), geometry, selected, variant)
    start = time.perf_counter()
    run_error = None
    parse_failed = False
    if cluster_runner is None:
        generator.generate({}, n_cores=n_cores, nu=1.5e-5)
        try:
            mesh_ran = _run_allmesh(case_dir)
        except (OSError, subprocess.SubprocessError) as exc:
            mesh_ran = False
            run_error = f"mesh command could not run: {exc}"
    else:
        if not remote_base_dir:
            raise ValueError("remote_base_dir is required for cluster meshing.")
        try:
            generator.generate_mesh_with_target_cells(
                {},
                target_cells=selected.max_final_cells,
                n_cores=n_cores,
                cluster_runner=cluster_runner,
                remote_base_dir=remote_base_dir,
                download_poly_mesh=True,
            )
            mesh_ran = True
            parse_failed = not (case_dir / "mesh_summary.json").is_file()
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            mesh_ran = False
            run_error = f"cluster mesh failed: {exc}"
            if "failed on the cluster" in str(exc) and _recover_completed_mesh(
                cluster_runner, remote_base_dir, case_dir
            ):
                mesh_ran = True
                parse_failed = True
                run_error = None
    elapsed = time.perf_counter() - start

    quality = parse_mesh_quality(str(case_dir), selected)
    report = quality["report"]
    surface = report["patches"].get("wing_surface", {})
    faces = surface.get("faces")
    actual_cells = quality.get("n_cells") or None
    mesh_quality_stats = None
    mesh_quality_error = None
    try:
        mesh_quality_stats = analyze_mesh_quality(case_dir)
    except (OSError, ValueError, IndexError) as exc:
        mesh_quality_error = str(exc)
    max_non_ortho = (
        mesh_quality_stats["overall"]["max_deg"]
        if mesh_quality_stats is not None
        else quality.get("max_non_ortho")
    )
    max_skewness = (
        mesh_quality_stats["skewness"]["max"]
        if mesh_quality_stats is not None
        else quality.get("max_skewness")
    )
    area = 0.0
    if geometry.get("surface"):
        import trimesh

        area = float(trimesh.load_mesh(geometry["surface"], process=False).area)

    histogram = report.get("faces_with_layers_histogram")
    snappy_path = case_dir / "log.snappyHexMesh"
    snappy_text = (
        snappy_path.read_text(encoding="utf-8", errors="replace")
        if snappy_path.is_file()
        else ""
    )
    gate_reasons = []
    if mesh_quality_error:
        gate_reasons.append(
            f"local mesh-quality values could not be parsed: {mesh_quality_error}"
        )
    if actual_cells is None:
        gate_reasons.append("actual cell count value missing")
    if faces is None:
        gate_reasons.append("wing_surface face count value missing")
    check_path = case_dir / "log.checkMesh"
    if not check_path.is_file():
        gate_reasons.append("checkMesh pass value missing")
    else:
        check_text = check_path.read_text(encoding="utf-8", errors="replace")
        if not re.search(r"\bMesh OK\.", check_text) and not re.search(
            r"Failed\s+\d+\s+mesh checks?", check_text, re.IGNORECASE
        ):
            gate_reasons.append("checkMesh pass value missing")
        elif not report.get("check_mesh_passed"):
            gate_reasons.append("checkMesh pass value failed")
    faces_gt_70 = (
        mesh_quality_stats["overall"]["count_gt_70"]
        if mesh_quality_stats is not None
        else None
    )
    gate_reasons.extend(
        _non_ortho_gate_reasons(
            max_non_ortho, faces_gt_70, allow_limited_non_ortho
        )
    )
    if max_skewness is None:
        gate_reasons.append("max skewness value missing")
    elif max_skewness > 4.0:
        gate_reasons.append(f"max skewness value {max_skewness:g} exceeds limit 4")
    if not snappy_text:
        gate_reasons.append("snappyHexMesh completion value missing")
    elif "Finished meshing without any errors" not in snappy_text and not re.search(
        r"Finished meshing with\s+0\s+illegal faces", snappy_text
    ):
        gate_reasons.append("snappyHexMesh did not report a clean finish")

    target_um = selected.first_layer_thickness * 1e6
    first_layer_stats = None
    first_layer_error = None
    try:
        first_layer_stats = analyze_case(case_dir, target_um=target_um)
    except (OSError, ValueError, IndexError) as exc:
        first_layer_error = str(exc)
    if first_layer_stats is None:
        gate_reasons.append(f"first-layer h1 values could not be parsed: {first_layer_error}")
        gate_reasons.extend(_first_layer_gate_reasons(None, target_um, selected))
        first_layer_p50 = first_layer_p90 = first_layer_p99 = fraction_le_3x = None
    else:
        first_layer_p50 = first_layer_stats["overall"]["p50_um"]
        first_layer_p90 = first_layer_stats["overall"]["p90_um"]
        first_layer_p99 = first_layer_stats["overall"]["p99_um"]
        fraction_le_3x = first_layer_stats["overall"]["fraction_le_3x"]
        gate_reasons.extend(
            _first_layer_gate_reasons(
                {"p90_um": first_layer_p90, "p99_um": first_layer_p99},
                target_um,
                selected,
            )
        )

    checkmesh_parse_error = _checkmesh_parse_error(case_dir, quality)
    if checkmesh_parse_error:
        gate_reasons.append(f"checkMesh parse failed: {checkmesh_parse_error}")

    log_histogram, histogram_section = _parse_log_layer_histogram(
        snappy_text
    )
    histogram_note = None
    if not log_histogram and not histogram:
        histogram_note = _layer_histogram_parse_note(snappy_text)
    achieved_thickness = surface.get("overall_thickness_m")
    inferred = {}
    if log_histogram:
        requested = selected.n_surface_layers
        inferred["fraction_faces_full_requested_layers"] = (
            log_histogram.get(str(requested), 0) / sum(log_histogram.values())
            if sum(log_histogram.values())
            else None
        )
        for fraction in (0.75, 0.50, 0.35):
            layers_at_threshold = math.ceil(fraction * requested)
            first_um, y_plus = _infer_first_layer_and_y_plus(
                achieved_thickness,
                selected.expansion_ratio,
                layers_at_threshold,
            )
            suffix = f"{fraction:.2f}".replace(".", "_")
            inferred[f"inferred_first_layer_um_ge_{suffix}_requested"] = first_um
            inferred[f"inferred_cell_centre_y_plus_ge_{suffix}_requested"] = y_plus
    if parse_failed:
        gate_reasons.append("remote mesh summary step failed; parsed locally from fetched logs")
    poly_mesh_available = _poly_mesh_available(case_dir)
    if cluster_runner is not None and not poly_mesh_available:
        gate_reasons.append("constant/polyMesh was not downloaded")
    h1_parsed = first_layer_stats is not None
    status = _sweep_status(
        mesh_ran,
        parse_failed,
        cluster_runner is not None,
        gate_reasons,
        poly_mesh_available=poly_mesh_available,
        h1_parsed=h1_parsed,
        checkmesh_parse_error=checkmesh_parse_error,
    )
    if run_error:
        gate_reasons.insert(0, run_error)
    result = _base_row(
        variant,
        selected,
        estimate,
        status,
        "; ".join(gate_reasons) or None,
        allow_limited_non_ortho=allow_limited_non_ortho,
    )
    result.update({
        "remote_case_dir": (
            remote_base_dir
            if cluster_runner is not None and result["status"] in _KEEP_REMOTE_STATUSES
            else "NA"
        ),
        "actual_cells": actual_cells,
        "actual_over_raw_estimate": (
            actual_cells / estimate["final"]
            if actual_cells is not None and estimate["final"]
            else None
        ),
        "wing_surface_faces": faces,
        "mean_face_edge_m": math.sqrt(area / faces) if area > 0 and faces else None,
        "wing_surface_extrusion_coverage": quality.get("coverage_wing"),
        "average_layers": quality.get("avg_layers_wing"),
        "fraction_faces_ge_10": _fraction_at_least(histogram, 10),
        "fraction_faces_ge_15": _fraction_at_least(histogram, 15),
        "fraction_faces_ge_20": _fraction_at_least(histogram, 20),
        "fraction_faces_full_requested_layers": inferred.get(
            "fraction_faces_full_requested_layers"
        ),
        "faces_by_layer_count_histogram": log_histogram,
        "faces_by_layer_count_log_section": histogram_section,
        "overall_achieved_thickness_m": achieved_thickness,
        "overall_achieved_thickness_percent": surface.get("overall_thickness_percent"),
        "max_non_ortho": max_non_ortho,
        "max_skewness": max_skewness,
        "valid": status == "COMPLETE",
        "reasons": "; ".join(gate_reasons) or None,
        "mesh_wall_time_s": (
            elapsed if mesh_ran or cluster_runner is not None or not run_error else None
        ),
        "first_layer_p50_um": first_layer_p50,
        "first_layer_p90_um": first_layer_p90,
        "first_layer_p99_um": first_layer_p99,
        "fraction_faces_le_3x_target": fraction_le_3x,
        "first_layer_stats_error": first_layer_error,
        "layer_histogram_parse_note": histogram_note,
    })
    if mesh_quality_stats is None:
        result.update({name: None for name in QUALITY_COUNT_FIELDS})
    else:
        result.update({
            "non_ortho_faces_gt_60": mesh_quality_stats["overall"]["count_gt_60"],
            "non_ortho_faces_gt_65": mesh_quality_stats["overall"]["count_gt_65"],
            "non_ortho_faces_gt_70": mesh_quality_stats["overall"]["count_gt_70"],
            "non_ortho_faces_gt_80": mesh_quality_stats["overall"]["count_gt_80"],
            "skewness_faces_gt_4": mesh_quality_stats["skewness"]["count_gt_4"],
        })
    result.update(inferred)
    height_stats, height_error = _first_cell_height_stats(case_dir, selected.expansion_ratio)
    result.update(height_stats)
    result["first_cell_height_reason"] = height_error
    return result


def _geometry_from_directory(path: Path) -> dict[str, str]:
    if (path / "constant" / "triSurface").is_dir():
        path = path / "constant" / "triSurface"
    surface = path / "wing_surface.stl"
    root = path / "wing_root.stl"
    if not surface.is_file():
        raise FileNotFoundError(f"wing_surface.stl not found in {path}")
    return {
        "surface": str(surface.resolve()),
        "root": str(root.resolve()) if root.is_file() else None,
    }


def _preflight_variants(
    geometry: dict[str, str],
    output_dir: Path,
    allow_over_cap: bool = False,
    variant_names: tuple[str, ...] | None = None,
) -> dict[str, tuple[SweepVariant, MeshConfig, dict, MeshConfig | None, str | None]]:
    prepared = {}
    print(FEATURE_EDGE_ESTIMATE_NOTE)
    print("Preflight estimates (all named variants; no meshes started)")
    print("Variant | Estimated raw | Target | Requested levels | Effective layer/feature config | Decision")
    names = variant_names or tuple(VARIANTS)
    for name in names:
        variant = VARIANTS[name]
        config = build_variant_config(variant)
        generator = _SweepMeshGenerator(
            str(output_dir / variant.name), geometry, config, variant
        )
        generator._apply_layer_stack(generator.mesh_config)
        generator._apply_layer_profile(generator.mesh_config)
        generator._limit_layer_stack(generator.mesh_config)
        config = generator.mesh_config
        estimate, selected, reason = select_variant(geometry, config, allow_over_cap)
        requested_levels = (
            f"surface=({config.surface_level_min},{config.surface_level_max}), "
            f"feature={config.feature_level}, root=({config.wing_root_level_min},"
            f"{config.wing_root_level_max})"
        )
        effective = (
            f"first={config.first_layer_thickness:.3g} m, n={config.n_surface_layers}, "
            f"ER={config.expansion_ratio:.4g}, "
            f"stack={MeshGenerator._total_layer_thickness(config.first_layer_thickness, config.expansion_ratio, config.n_surface_layers) * 1000:.3f} mm, "
            f"feature_angle={config.feature_angle:g}, "
            f"n_grow={config.n_grow}, "
            f"max_face_thickness_ratio={config.max_face_thickness_ratio:g}, "
            f"max_thick_to_medial_ratio={config.max_thick_to_medial_ratio:g}, "
            f"feature_included_angle={_effective_feature_included_angle(config):.1f}, "
        )
        if config.surface_level_max > 7:
            print(f"{name}: estimate unreliable above level 7")
        print(
            f"{name} | {estimate['final']:,} | {config.max_final_cells:,} | "
            f"{requested_levels} | {effective} | {reason or 'run unchanged'}"
        )
        if variant.block_mesh_layout == "graded_multiblock":
            layout = _v13_block_mesh_layout()
            print(
                f"{name} expected blockMesh background cells: "
                f"{layout['background_cell_count']:,} "
                f"(axis divisions {layout['axis_divisions']}; "
                f"max adjacent growth {V13_MAX_CELL_GROWTH:g})"
            )
        if name == "V15":
            _print_v15_plan(geometry, output_dir)
        prepared[name] = (variant, config, estimate, selected, reason)
    return prepared


def run_sweep(
    geometry: dict[str, str],
    output_dir: Path,
    variant_names: tuple[str, ...] = ("V0", "V1"),
    n_cores: int = 8,
    cluster_runner: ClusterRunner | None = None,
    remote_base_dir: str | None = None,
    allow_over_cap: bool = False,
    allow_limited_non_ortho: bool = False,
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if cluster_runner is None:
        local_unsupported = [
            name for name in variant_names
            if not getattr(
                build_variant_config(VARIANTS[name]),
                "snappy_overwrite",
                True,
            )
        ]
        if local_unsupported:
            raise ValueError(
                f"Variants {local_unsupported} use snappy_overwrite=False, which is cluster-only."
            )
    preflight = _preflight_variants(
        geometry,
        output_dir,
        allow_over_cap,
        variant_names=variant_names,
    )
    results = []
    for name in variant_names:
        variant, config, estimate, selected, skip_reason = preflight[name]
        if skip_reason:
            row = _base_row(
                variant,
                config,
                estimate,
                "SKIPPED",
                skip_reason,
                allow_limited_non_ortho=allow_limited_non_ortho,
            )
        else:
            row = _mesh_variant(
                variant,
                geometry,
                output_dir,
                estimate,
                selected,
                n_cores,
                cluster_runner,
                posixpath.join(remote_base_dir, variant.name) if remote_base_dir else None,
                allow_limited_non_ortho=allow_limited_non_ortho,
            )
        row["points_md5"] = _points_md5(output_dir / variant.name)
        print(
            f"{variant.name} constant/polyMesh/points md5: "
            f"{row['points_md5'] or 'NA (not available)'}"
        )
        results.append(row)
        write_summary_csv(output_dir / "summary.csv", results)
        logger.info("%s: %s (%s)", variant.name, row["status"], row.get("reasons") or "no reported issues")

    (output_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _print_summary(results, allow_limited_non_ortho=allow_limited_non_ortho)
    return results


def _print_summary(
    rows: list[dict[str, Any]], allow_limited_non_ortho: bool = False
) -> None:
    headers = (
        "Variant", "Status", "feature_angle", "n_grow",
        "max_face_thickness_ratio", "max_thick_to_medial_ratio",
        "feature_included_angle", "points_md5",
        "snappy maxNonOrtho", "Actual/raw", "h1 P50 (um)", "P90", "P99",
        "Faces <=3x target", "Coverage*", "Avg layers*", "Faces", "Mean edge (m)",
        ">60", ">65", ">70", ">80", "Skew >4",
    )
    print(" | ".join(headers))
    runner_gate = (
        "80 if at most 100 faces exceed 70, otherwise 70"
        if allow_limited_non_ortho
        else "70"
    )
    print(
        "Quality metrics: checkMesh -allGeometry -constant; "
        "snappy maxNonOrtho is per variant (default 90); "
        f"runner non-orthogonality gate={runner_gate}."
    )
    print("Coverage* and average layers* are informational; mesh quality is gated by checkMesh and h1 limits.")
    print("-" * 300)
    for row in rows:
        coverage = row.get("wing_surface_extrusion_coverage")
        actual_raw = (
            "NA"
            if row.get("actual_cells") is None
            else (
                f'{row["actual_cells"]:,}/{row["estimated_cells_raw"]:,} '
                f'({row["actual_over_raw_estimate"]:.2f}x)'
            )
        )
        print(" | ".join((
            str(row["variant"]),
            str(row["status"]),
            str(row.get("feature_angle", "NA")),
            str(row.get("n_grow", "NA")),
            str(row.get("max_face_thickness_ratio", "NA")),
            str(row.get("max_thick_to_medial_ratio", "NA")),
            str(row.get("feature_included_angle", "NA")),
            str(row.get("points_md5", "NA") or "NA"),
            str(row.get("snappy_max_non_ortho", "NA")),
            actual_raw,
            "NA" if row.get("first_layer_p50_um") is None else f'{row["first_layer_p50_um"]:.2f}',
            "NA" if row.get("first_layer_p90_um") is None else f'{row["first_layer_p90_um"]:.2f}',
            "NA" if row.get("first_layer_p99_um") is None else f'{row["first_layer_p99_um"]:.2f}',
            "NA" if row.get("fraction_faces_le_3x_target") is None else f'{row["fraction_faces_le_3x_target"]:.1%}',
            "NA" if coverage is None else f"{coverage:.1%}",
            "NA" if row.get("average_layers") is None else f'{row["average_layers"]:.2f}',
            "NA" if row.get("wing_surface_faces") is None else str(row["wing_surface_faces"]),
            "NA" if row.get("mean_face_edge_m") is None else f'{row["mean_face_edge_m"]:.6g}',
            *(
                "NA" if row.get(field) is None else str(row[field])
                for field in QUALITY_COUNT_FIELDS
            ),
        )))
        if row.get("reasons"):
            print(f'  {row["reasons"]}')
        if row.get("layer_histogram_parse_note"):
            print(f'  {row["layer_histogram_parse_note"]}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--design-vector", nargs=9, type=float, metavar=(
        "SEMI_SPAN", "TAPER", "TWIST", "SWEEP", "ROOT_TC", "ROOT_MC", "ROOT_P", "TIP_TC", "TIP_MC",
    ))
    source.add_argument(
        "--geometry-dir", type=Path,
        help="Directory containing wing_surface.stl and optional wing_root.stl",
    )
    parser.add_argument("--target-area", type=float, default=0.3)
    parser.add_argument("--cores", type=int, default=8)
    parser.add_argument(
        "--cluster",
        action="store_true",
        help="Run mesh-only jobs through the existing SLURM cluster workflow.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=("V0", "V1"))
    parser.add_argument(
        "--allow-over-cap",
        action="store_true",
        help="Run named variants whose raw estimate exceeds their cell target; maxGlobalCells remains active.",
    )
    parser.add_argument(
        "--allow-limited-non-ortho",
        action="store_true",
        help=(
            "Allow max non-orthogonality up to 80 degrees when no more than 100 "
            "faces exceed 70 degrees; the default gate remains 70 degrees."
        ),
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    output_dir = args.output_dir or (
        ROOT / "results" / "mesh_sweep" / datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    )
    if args.geometry_dir:
        geometry = _geometry_from_directory(args.geometry_dir)
    else:
        from multi_fidelity_campaign import build_wing_from_vector, wing_to_stl

        wing = build_wing_from_vector(list(args.design_vector), target_area=args.target_area)
        stl_info = wing_to_stl(wing, output_dir / "geometry" / "wing.stl", target_area=args.target_area)
        if not stl_info:
            raise RuntimeError("OpenVSP failed to export the sweep geometry.")
        geometry = stl_info

    cluster_runner = None
    remote_base_dir = None
    if args.cluster:
        from multi_fidelity_campaign import DEFAULT_CLUSTER_CONFIG

        cluster_values = dict(DEFAULT_CLUSTER_CONFIG)
        cluster_values["node_list"] = "hpc-core-17"
        password = os.environ.get("OPENFOAM_CLUSTER_PASSWORD")
        if password:
            cluster_values.update({"ssh_key_path": "", "ssh_password": password})
        else:
            identity = Path.home() / ".ssh" / "id_rsa"
            if not identity.is_file():
                raise FileNotFoundError(
                    "Set OPENFOAM_CLUSTER_PASSWORD or provide the existing RSA SSH identity."
                )
            cluster_values.update({"ssh_key_path": str(identity), "ssh_password": ""})
        cluster_values["n_cores"] = args.cores
        cluster_config = ClusterConfig(**cluster_values)
        cluster_runner = ClusterRunner(cluster_config)
        if not cluster_runner.check_connectivity():
            raise ConnectionError("Could not authenticate to the configured mesh cluster.")
        remote_run_id = (
            datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
            + "_"
            + uuid.uuid4().hex[:8]
        )
        remote_base_dir = posixpath.join(
            cluster_config.remote_base_dir, "mesh_sweep", remote_run_id
        )

    run_sweep(
        geometry,
        output_dir,
        tuple(args.variants),
        n_cores=args.cores,
        cluster_runner=cluster_runner,
        remote_base_dir=remote_base_dir,
        allow_over_cap=args.allow_over_cap,
        allow_limited_non_ortho=args.allow_limited_non_ortho,
    )


if __name__ == "__main__":
    main()
