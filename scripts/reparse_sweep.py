"""Re-parse finished mesh-sweep case directories (e.g. on Z:) with the local parsers.

Read-only on the sweep directory: logs are parsed locally and the summary CSV is written to
--output-dir (default: results/mesh_sweep/reparse_<timestamp>/).
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.openfoam_runner.runner import parse_mesh_quality
from scripts.diagnose_v1_mesh import _checkmesh_metrics
from scripts.mesh_layer_sweep import (
    VARIANTS,
    _fraction_at_least,
    _parse_log_layer_histogram,
    build_variant_config,
    write_summary_csv,
)

_COMPARED_FIELDS = (
    "surface_level_min", "surface_level_max", "feature_level", "near_shell_level",
    "wing_root_level_min", "wing_root_level_max", "layer_target_fraction",
    "feature_angle", "n_grow", "feature_included_angle", "snappy_overwrite",
    "auto_layer_stack", "first_layer_thickness", "n_surface_layers", "expansion_ratio",
    "max_thick_to_medial_ratio",
)
_JOB_ID_PATTERN = re.compile(r"(?:Submitted batch job|SLURM_JOB_ID[=:]?)\s*(\d+)")


def variant_definition(name: str) -> str:
    variant = VARIANTS[name]
    overrides = ", ".join(f"{key}={value}" for key, value in variant.overrides) or "none"
    return (
        f"{name}: surface={variant.surface_levels}, feature={variant.feature_level}, "
        f"root={variant.root_levels}, overrides: {overrides}"
    )


def overrides_vs_v1(name: str) -> str:
    base = build_variant_config(VARIANTS["V1"])
    config = build_variant_config(VARIANTS[name])
    diffs = [
        f"{field}={getattr(config, field)}"
        for field in _COMPARED_FIELDS
        if getattr(config, field, None) != getattr(base, field, None)
    ]
    return ", ".join(diffs) or "none (is V1)"


def find_job_id(case_dir: Path) -> str:
    for pattern in ("log_mesh.out", "log_mesh.err", "diagnosis_job_*.out", "*.slurm"):
        for path in sorted(case_dir.glob(pattern)):
            match = _JOB_ID_PATTERN.search(path.read_text(encoding="utf-8", errors="replace"))
            if match:
                return match.group(1)
    return "NA"


def _wing_surface_area(case_dir: Path) -> float | None:
    stl = case_dir / "constant" / "triSurface" / "wing_surface.stl"
    if not stl.is_file():
        return None
    import trimesh

    return float(trimesh.load_mesh(str(stl), process=False).area)


def _solved_config(name: str, case_dir: Path):
    """Variant config with the layer stack solved as the sweep does (needs the case STL)."""
    from modules.openfoam_runner.case_generator import MeshGenerator

    config = build_variant_config(VARIANTS[name])
    stl = case_dir / "constant" / "triSurface" / "wing_surface.stl"
    if not stl.is_file():
        return config
    generator = MeshGenerator(str(case_dir), {"surface": str(stl), "root": None}, config)
    generator._apply_layer_stack(generator.mesh_config)
    generator._apply_layer_profile(generator.mesh_config)
    generator._limit_layer_stack(generator.mesh_config)
    return generator.mesh_config


def reparse_variant(case_dir: Path) -> dict[str, Any]:
    name = case_dir.name
    config = _solved_config(name, case_dir)
    quality = parse_mesh_quality(str(case_dir), config)
    report = quality["report"]
    surface = report["patches"].get("wing_surface", {})
    faces = surface.get("faces")
    area = _wing_surface_area(case_dir)

    snappy_log = case_dir / "log.snappyHexMesh"
    histogram, section = _parse_log_layer_histogram(
        snappy_log.read_text(encoding="utf-8", errors="replace") if snappy_log.is_file() else ""
    )
    check_log = case_dir / f"diagnosis_checkMesh_{name}.log"
    if not check_log.is_file():
        check_log = case_dir / "log.checkMesh"
    check = _checkmesh_metrics(check_log) if check_log.is_file() else {}

    stack = (
        config.first_layer_thickness
        * (config.expansion_ratio ** config.n_surface_layers - 1.0)
        / (config.expansion_ratio - 1.0)
        if not math.isclose(config.expansion_ratio, 1.0)
        else config.first_layer_thickness * config.n_surface_layers
    )
    reasons = [quality.get("reason")] if quality.get("reason") else []
    return {
        "variant": name,
        "job_id": find_job_id(case_dir),
        "overrides_vs_v1": overrides_vs_v1(name),
        "status": "REPARSED",
        "actual_cells": quality.get("n_cells") or None,
        "wing_surface_faces": faces,
        "mean_face_edge_m": math.sqrt(area / faces) if area and faces else None,
        "n_surface_layers": config.n_surface_layers,
        "expansion_ratio": config.expansion_ratio,
        "total_stack_thickness_m": stack,
        "final_layer_thickness_m": config.final_layer_thickness,
        "wing_surface_extrusion_coverage": quality.get("coverage_wing"),
        "average_layers": quality.get("avg_layers_wing"),
        "fraction_faces_ge_10": _fraction_at_least(histogram, 10),
        "fraction_faces_ge_15": _fraction_at_least(histogram, 15),
        "fraction_faces_ge_20": _fraction_at_least(histogram, 20),
        "faces_by_layer_count_histogram": histogram,
        "faces_by_layer_count_log_section": section,
        "overall_achieved_thickness_m": surface.get("overall_thickness_m"),
        "overall_achieved_thickness_percent": surface.get("overall_thickness_percent"),
        "max_non_ortho": check.get("max_non_ortho", quality.get("max_non_ortho")),
        "max_skewness": check.get("max_skewness", quality.get("max_skewness")),
        "valid": bool(quality.get("valid")),
        "reasons": "; ".join(reasons) or None,
        "failed_check_names": "; ".join(check.get("failed_check_names", [])) or "none",
    }


def _fmt(value: Any, spec: str = "") -> str:
    if value is None:
        return "NA"
    return format(value, spec) if spec else str(value)


def print_table(rows: list[dict[str, Any]]) -> None:
    headers = (
        "variant", "job id", "overrides vs V1", "cells", "wall faces", "mean edge (m)",
        "coverage", "avg layers", ">=10", ">=15", ">=20", "final stack (m)",
        "max non-ortho", "max skew", "failed checks",
    )
    print(" | ".join(headers))
    for row in rows:
        print(" | ".join((
            row["variant"], row["job_id"], row["overrides_vs_v1"],
            _fmt(row["actual_cells"], ","), _fmt(row["wing_surface_faces"]),
            _fmt(row["mean_face_edge_m"], ".5f"),
            _fmt(row["wing_surface_extrusion_coverage"], ".3f"),
            _fmt(row["average_layers"], ".2f"),
            _fmt(row["fraction_faces_ge_10"], ".3f"),
            _fmt(row["fraction_faces_ge_15"], ".3f"),
            _fmt(row["fraction_faces_ge_20"], ".3f"),
            _fmt(row["total_stack_thickness_m"], ".5f"),
            _fmt(row["max_non_ortho"], ".1f"), _fmt(row["max_skewness"], ".2f"),
            row["failed_check_names"],
        )))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep_dirs", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    rows = []
    for sweep_dir in args.sweep_dirs:
        for case_dir in sorted(p for p in sweep_dir.iterdir() if p.is_dir() and p.name in VARIANTS):
            rows.append(reparse_variant(case_dir))
    if not rows:
        raise SystemExit("No variant directories found in the given sweep directories.")

    output_dir = args.output_dir or (
        ROOT / "results" / "mesh_sweep" / f"reparse_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    write_summary_csv(output_dir / "summary.csv", rows)
    print(f"Summary CSV: {output_dir / 'summary.csv'}")
    print_table(rows)
    print("Variant definitions:")
    for name in sorted({row["variant"] for row in rows} | {"V0", "V1", "V2", "V3", "V4", "V5"}):
        print(" ", variant_definition(name))


if __name__ == "__main__":
    main()
