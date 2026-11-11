"""Compare wing surface-layer meshes without running CFD solves."""

from __future__ import annotations

import argparse
import csv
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
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for module_path in (ROOT, ROOT / "modules"):
    if str(module_path) not in sys.path:
        sys.path.insert(0, str(module_path))

from modules.openfoam_runner.case_generator import (
    FEATURE_EDGE_ESTIMATE_NOTE,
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
from scripts.first_layer_stats import analyze_case

logger = logging.getLogger("mesh_layer_sweep")

SWEEP_MAX_FINAL_CELLS = 4_000_000
SWEEP_FIRST_LAYER_THICKNESS = 1.3600575153079221e-05
SWEEP_BACKGROUND = (188, 50, 100)
CHECKMESH_MAX_NON_ORTHO = 90.0
RUNNER_MAX_NON_ORTHO = 70.0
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
    "feature_angle",
    "n_grow",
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


def _sweep_status(
    mesh_ran: bool,
    parse_failed: bool,
    is_cluster: bool,
    gate_reasons: list[str],
    poly_mesh_available: bool = True,
    layer_statistics_parsed: bool = False,
    checkmesh_parse_error: str | None = None,
) -> str:
    if is_cluster and (not mesh_ran or not poly_mesh_available):
        return "CLUSTER_FAILED"
    if not mesh_ran:
        return "GATE_FAILED"
    if parse_failed or (checkmesh_parse_error and layer_statistics_parsed):
        return "MESH_OK_PARSE_FAILED"
    return "GATE_FAILED" if gate_reasons else "COMPLETE"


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


def _parse_mesh_quality_counts(log_text: str) -> dict[str, int | None]:
    counts = {field: None for field in QUALITY_COUNT_FIELDS}
    for line in log_text.splitlines():
        match = re.match(
            r"\s*(non_ortho_faces_gt_(?:60|65|70|80)|skewness_faces_gt_4)=(\d+|NA)\s*$",
            line,
        )
        if match:
            field, value = match.groups()
            counts[field] = int(value) if value.isdigit() else None
    return counts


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
    collect_quality_counts: bool,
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
    if re.search(r"FOAM FATAL (?:IO )?ERROR|FOAM exiting", log_text, re.IGNORECASE):
        errors.append("log.checkMesh contains an OpenFOAM fatal error")
    if quality.get("max_non_ortho") is None or quality.get("max_skewness") is None:
        missing = []
        if quality.get("max_non_ortho") is None:
            missing.append("max non-orthogonality")
        if quality.get("max_skewness") is None:
            missing.append("max skewness")
        errors.append("checkMesh values missing: " + " and ".join(missing))

    if collect_quality_counts:
        if not counts_path.is_file():
            errors.append("log.meshQualityCounts is missing")
        elif not counts_text.strip():
            errors.append("log.meshQualityCounts is empty (0 bytes)")
        else:
            counts = _parse_mesh_quality_counts(counts_text)
            missing_counts = [name for name, value in counts.items() if value is None]
            if missing_counts:
                errors.append(
                    "mesh-quality count values missing: " + ", ".join(missing_counts)
                )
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
) -> dict[str, Any]:
    return {
        "variant": variant.name,
        "remote_case_dir": "NA",
        "status": status,
        "feature_angle": config.feature_angle,
        "n_grow": config.n_grow,
        "feature_included_angle": _effective_feature_included_angle(config),
        "snappy_max_non_ortho": config.max_non_ortho,
        "checkmesh_max_non_ortho": CHECKMESH_MAX_NON_ORTHO,
        "runner_max_non_ortho": RUNNER_MAX_NON_ORTHO,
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
            "log.checkMeshFields",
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
) -> dict[str, Any]:
    case_dir = output_dir / variant.name
    if cluster_runner is not None:
        selected.collect_mesh_quality_counts = True
    generator = MeshGenerator(str(case_dir), geometry, selected)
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
    for label, value, limit in (
        ("max non-orthogonality", quality.get("max_non_ortho"), 70.0),
        ("max skewness", quality.get("max_skewness"), 4.0),
    ):
        if value is None:
            gate_reasons.append(f"{label} value missing")
        elif value > limit:
            gate_reasons.append(f"{label} value {value:g} exceeds limit {limit:g}")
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

    checkmesh_parse_error = _checkmesh_parse_error(
        case_dir,
        quality,
        selected.collect_mesh_quality_counts,
    )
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
    layer_statistics_parsed = (
        faces is not None
        and quality.get("coverage_wing") is not None
        and quality.get("avg_layers_wing") is not None
    )
    status = _sweep_status(
        mesh_ran,
        parse_failed,
        cluster_runner is not None,
        gate_reasons,
        poly_mesh_available=poly_mesh_available,
        layer_statistics_parsed=layer_statistics_parsed,
        checkmesh_parse_error=checkmesh_parse_error,
    )
    if run_error:
        gate_reasons.insert(0, run_error)
    result = _base_row(variant, selected, estimate, status, "; ".join(gate_reasons) or None)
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
        "max_non_ortho": quality.get("max_non_ortho"),
        "max_skewness": quality.get("max_skewness"),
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
    quality_counts_path = case_dir / "log.meshQualityCounts"
    quality_counts_text = (
        quality_counts_path.read_text(encoding="utf-8", errors="replace")
        if quality_counts_path.is_file()
        else ""
    )
    result.update(_parse_mesh_quality_counts(quality_counts_text))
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
) -> dict[str, tuple[SweepVariant, MeshConfig, dict, MeshConfig | None, str | None]]:
    prepared = {}
    print(FEATURE_EDGE_ESTIMATE_NOTE)
    print("Preflight estimates (all named variants; no meshes started)")
    print("Variant | Estimated raw | Target | Requested levels | Effective layer/feature config | Decision")
    for name, variant in VARIANTS.items():
        config = build_variant_config(variant)
        generator = MeshGenerator(str(output_dir / variant.name), geometry, config)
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
            f"ER={config.expansion_ratio:.4g}, featureAngle={config.feature_angle:g}, "
            f"feature_included_angle={_effective_feature_included_angle(config):.1f}, "
            f"nGrow={config.n_grow}"
        )
        if config.surface_level_max > 7:
            print(f"{name}: estimate unreliable above level 7")
        print(
            f"{name} | {estimate['final']:,} | {config.max_final_cells:,} | "
            f"{requested_levels} | {effective} | {reason or 'run unchanged'}"
        )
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
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if cluster_runner is None:
        local_unsupported = [
            name for name in variant_names
            if not build_variant_config(VARIANTS[name]).snappy_overwrite
        ]
        if local_unsupported:
            raise ValueError(
                f"Variants {local_unsupported} use snappy_overwrite=False, which is cluster-only."
            )
    preflight = _preflight_variants(geometry, output_dir, allow_over_cap)
    results = []
    for name in variant_names:
        variant, config, estimate, selected, skip_reason = preflight[name]
        if skip_reason:
            row = _base_row(variant, config, estimate, "SKIPPED", skip_reason)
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
            )
        results.append(row)
        write_summary_csv(output_dir / "summary.csv", results)
        logger.info("%s: %s (%s)", variant.name, row["status"], row.get("reasons") or "no reported issues")

    (output_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _print_summary(results)
    return results


def _print_summary(rows: list[dict[str, Any]]) -> None:
    headers = (
        "Variant", "Status", "feature_angle", "n_grow", "feature_included_angle",
        "snappy maxNonOrtho", "Actual/raw", "h1 P50 (um)", "P90", "P99",
        "Faces <=3x target", "Coverage*", "Avg layers*", "Faces", "Mean edge (m)",
        ">60", ">65", ">70", ">80", "Skew >4",
    )
    print(" | ".join(headers))
    print(
        "Thresholds: checkMesh meshQualityDict maxNonOrtho=90; "
        "snappy maxNonOrtho is per variant (default 90); runner non-orthogonality gate=70."
    )
    print("Coverage* and average layers* are informational; mesh quality is gated by checkMesh and h1 limits.")
    print("-" * 230)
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
            str(row.get("feature_included_angle", "NA")),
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
        cluster_values["node_list"] = "hpc-core-3"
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
    )


if __name__ == "__main__":
    main()
