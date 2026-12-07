"""Report STL-only wing-section thickness and compare it with sweep layer stacks."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.openfoam_runner.case_generator import MeshGenerator
from modules.openfoam_runner.stl_geometry import Triangle, read_stl_triangles, triangle_bbox
from scripts.mesh_layer_sweep import VARIANTS, build_variant_config

SPAN_STATIONS = (0.1, 0.5, 0.9)
CHORD_STATIONS = tuple(index / 10 for index in range(1, 10))
COMPARE_VARIANTS = ("V4", "V7", "V8", "V9")


def _unique_points(points: list[tuple[float, float]], tolerance: float) -> list[tuple[float, float]]:
    unique = []
    for point in points:
        if not any(
            math.isclose(point[0], existing[0], abs_tol=tolerance)
            and math.isclose(point[1], existing[1], abs_tol=tolerance)
            for existing in unique
        ):
            unique.append(point)
    return unique


def _section_segments(
    triangles: list[Triangle], y: float, tolerance: float
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    segments = []
    for triangle in triangles:
        vertices = [triangle[key] for key in ("v1", "v2", "v3")]
        if all(math.isclose(vertex[1], y, abs_tol=tolerance) for vertex in vertices):
            points = [(vertex[0], vertex[2]) for vertex in vertices]
            segments.extend(
                (points[index], points[(index + 1) % len(points)])
                for index in range(len(points))
            )
            continue

        intersections = []
        for index in range(3):
            first = vertices[index]
            second = vertices[(index + 1) % 3]
            first_on_plane = math.isclose(first[1], y, abs_tol=tolerance)
            second_on_plane = math.isclose(second[1], y, abs_tol=tolerance)
            if first_on_plane:
                intersections.append((first[0], first[2]))
            if (first[1] < y < second[1]) or (second[1] < y < first[1]):
                fraction = (y - first[1]) / (second[1] - first[1])
                intersections.append(
                    (
                        first[0] + fraction * (second[0] - first[0]),
                        first[2] + fraction * (second[2] - first[2]),
                    )
                )
            elif second_on_plane:
                intersections.append((second[0], second[2]))

        points = _unique_points(intersections, tolerance)
        if len(points) == 2:
            segments.append((points[0], points[1]))
        elif len(points) > 2:
            segments.extend(
                (points[index], points[(index + 1) % len(points)])
                for index in range(len(points))
            )
    return segments


def section_thickness(
    triangles: list[Triangle], span_fraction: float, chord_fraction: float
) -> float:
    """Return vertical section thickness in STL units at normalized span and chord."""
    bounds = triangle_bbox(triangles)
    if bounds is None:
        raise ValueError("STL contains no triangles.")
    (_, y_min, _), (_, y_max, _) = bounds
    span = y_max - y_min
    if span <= 0:
        raise ValueError("STL has no spanwise extent along y.")
    if not 0.0 <= span_fraction <= 1.0 or not 0.0 <= chord_fraction <= 1.0:
        raise ValueError("Span and chord fractions must be between 0 and 1.")

    scale = max(
        1.0,
        *(abs(value) for triangle in triangles for key in ("v1", "v2", "v3") for value in triangle[key]),
    )
    tolerance = scale * 1e-10
    section_y = y_min + span_fraction * span
    segments = _section_segments(triangles, section_y, tolerance)
    if not segments:
        raise ValueError(f"No STL section intersects y/span={span_fraction:g}.")

    x_values = [point[0] for segment in segments for point in segment]
    chord_min, chord_max = min(x_values), max(x_values)
    chord = chord_max - chord_min
    if chord <= tolerance:
        raise ValueError(f"STL section at y/span={span_fraction:g} has no chordwise extent.")
    target_x = chord_min + chord_fraction * chord

    z_values = []
    for (x1, z1), (x2, z2) in segments:
        if math.isclose(x1, x2, abs_tol=tolerance):
            if math.isclose(target_x, x1, abs_tol=tolerance):
                z_values.extend((z1, z2))
            continue
        if min(x1, x2) - tolerance <= target_x <= max(x1, x2) + tolerance:
            fraction = (target_x - x1) / (x2 - x1)
            z_values.append(z1 + fraction * (z2 - z1))

    if len(z_values) < 2:
        raise ValueError(
            f"No upper/lower STL intersections at x/c={chord_fraction:g}, "
            f"y/span={span_fraction:g}."
        )
    return max(z_values) - min(z_values)


def _effective_stack_mm(name: str, stl_path: Path) -> float:
    config = build_variant_config(VARIANTS[name])
    generator = MeshGenerator(
        str(stl_path.parent), {"surface": str(stl_path), "root": None}, config
    )
    generator._apply_layer_stack(generator.mesh_config)
    generator._apply_layer_profile(generator.mesh_config)
    generator._limit_layer_stack(generator.mesh_config)
    return (
        MeshGenerator._total_layer_thickness(
            generator.mesh_config.first_layer_thickness,
            generator.mesh_config.expansion_ratio,
            generator.mesh_config.n_surface_layers,
        )
        * 1000
    )


def print_report(stl_path: Path) -> None:
    triangles = read_stl_triangles(str(stl_path))
    if not triangles:
        raise ValueError(f"STL contains no triangles: {stl_path}")
    stacks = {name: _effective_stack_mm(name, stl_path) for name in COMPARE_VARIANTS}

    print(
        "y/span | x/c | t (mm) | t/4 (mm) | t/2 (mm) | variant | "
        "stack (mm) | exceeds t/4 per side"
    )
    for span_fraction in SPAN_STATIONS:
        for chord_fraction in CHORD_STATIONS:
            thickness_mm = (
                section_thickness(triangles, span_fraction, chord_fraction) * 1000
            )
            quarter_mm = thickness_mm / 4
            half_mm = thickness_mm / 2
            for name, stack_mm in stacks.items():
                exceeds = "YES" if stack_mm > quarter_mm else "no"
                print(
                    f"{span_fraction:.1f} | {chord_fraction:.1f} | "
                    f"{thickness_mm:.4f} | {quarter_mm:.4f} | {half_mm:.4f} | "
                    f"{name} | {stack_mm:.4f} | {exceeds}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stl_path",
        type=Path,
        help="Path to wing_surface.stl (read-only; no mesh or cluster work is run).",
    )
    args = parser.parse_args()
    print_report(args.stl_path)


if __name__ == "__main__":
    main()
