"""Clean and remesh a half-wing STL while preserving its open root boundary."""

from __future__ import annotations

import argparse
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pymeshlab
import trimesh


SHORT_EDGE_MM = 0.5
TARGET_EDGE_MM = 3.0
FEATURE_ANGLE_DEG = 30.0
MAX_SURFACE_DEVIATION_MM = 0.05
SAMPLE_COUNT = 200_000
BOUNDARY_TOLERANCE_MM = 1e-7
REPORT_PERCENTILES = (0, 5, 25, 50, 75, 95, 100)


def _millimetres_per_unit(units: str) -> float:
    if units == "m":
        return 1000.0
    if units == "mm":
        return 1.0
    raise ValueError(f"Unsupported units {units!r}; expected 'm' or 'mm'.")


def _mesh_from_arrays(
    vertices: np.ndarray, faces: np.ndarray, *, process: bool = True
) -> trimesh.Trimesh:
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=process)


def _edge_data(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    edges = np.asarray(mesh.edges_unique, dtype=np.int64)
    lengths = np.asarray(mesh.edges_unique_length, dtype=np.float64)
    return edges, lengths


def _minimum_angles(mesh: trimesh.Trimesh) -> np.ndarray:
    triangles = np.asarray(mesh.triangles, dtype=np.float64)
    side_a = np.linalg.norm(triangles[:, 1] - triangles[:, 2], axis=1)
    side_b = np.linalg.norm(triangles[:, 0] - triangles[:, 2], axis=1)
    side_c = np.linalg.norm(triangles[:, 0] - triangles[:, 1], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_a = (side_b**2 + side_c**2 - side_a**2) / (2.0 * side_b * side_c)
        cos_b = (side_a**2 + side_c**2 - side_b**2) / (2.0 * side_a * side_c)
        cos_c = (side_a**2 + side_b**2 - side_c**2) / (2.0 * side_a * side_b)
    angles = np.degrees(
        np.arccos(np.clip(np.column_stack((cos_a, cos_b, cos_c)), -1.0, 1.0))
    )
    angles[~np.isfinite(angles)] = 0.0
    return angles.min(axis=1)


def _print_percentiles(
    label: str, values: np.ndarray, unit: str, scale_to_mm: float = 1.0
) -> None:
    if values.size == 0:
        print(f"  {label}: no values")
        return
    result = np.percentile(values, REPORT_PERCENTILES) * scale_to_mm
    rendered = ", ".join(
        f"p{percentile}={value:.6g}{unit}"
        for percentile, value in zip(REPORT_PERCENTILES, result)
    )
    print(f"  {label}: {rendered}")


def _print_short_edge_bins(
    mesh: trimesh.Trimesh,
    short_edge_threshold: float,
    scale_to_mm: float,
) -> None:
    edges, lengths = _edge_data(mesh)
    short_edges = edges[lengths < short_edge_threshold]
    print(
        f"  Edges < {short_edge_threshold * scale_to_mm:g} mm: {len(short_edges)}"
    )
    if len(short_edges) == 0:
        return

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    midpoint = vertices[short_edges].mean(axis=1)
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    chord = bounds[1, 0] - bounds[0, 0]
    span = bounds[1, 1] - bounds[0, 1]
    if chord <= 0.0 or span <= 0.0:
        raise ValueError("Cannot bin short edges: chord and span must be positive.")

    x_bins = np.clip(
        ((midpoint[:, 0] - bounds[0, 0]) / chord * 10).astype(int), 0, 9
    )
    y_bins = np.clip(
        ((midpoint[:, 1] - bounds[0, 1]) / span * 10).astype(int), 0, 9
    )
    counts = Counter(zip(x_bins.tolist(), y_bins.tolist()))
    for (x_bin, y_bin), count in sorted(counts.items()):
        print(
            f"    x/chord=[{x_bin / 10:.1f},{(x_bin + 1) / 10:.1f}), "
            f"y/span=[{y_bin / 10:.1f},{(y_bin + 1) / 10:.1f}): {count}"
        )


def print_mesh_report(
    label: str,
    mesh: trimesh.Trimesh,
    short_edge_threshold: float,
    scale_to_mm: float,
) -> None:
    _, edge_lengths = _edge_data(mesh)
    print(f"{label}:")
    print(f"  Triangles: {len(mesh.faces)}")
    _print_short_edge_bins(mesh, short_edge_threshold, scale_to_mm)
    _print_percentiles("Edge lengths", edge_lengths, " mm", scale_to_mm)
    _print_percentiles("Triangle minimum angles", _minimum_angles(mesh), " deg")


def _edge_topology(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    faces = np.asarray(mesh.faces, dtype=np.int64)
    face_edges = np.concatenate(
        (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0
    )
    face_edges.sort(axis=1)
    edges, counts = np.unique(face_edges, axis=0, return_counts=True)
    return edges, counts


def _boundary_edges(mesh: trimesh.Trimesh, scale_to_mm: float = 1.0) -> np.ndarray:
    edges, counts = _edge_topology(mesh)
    non_manifold = edges[counts > 2]
    if len(non_manifold):
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        bounds = np.asarray(mesh.bounds, dtype=np.float64)
        chord = float(bounds[1, 0] - bounds[0, 0])
        span = float(bounds[1, 1] - bounds[0, 1])
        details = []
        for edge in non_manifold:
            midpoint = vertices[edge].mean(axis=0)
            x_fraction = (midpoint[0] - bounds[0, 0]) / chord if chord > 0 else 0.0
            y_fraction = (midpoint[1] - bounds[0, 1]) / span if span > 0 else 0.0
            length_mm = np.linalg.norm(vertices[edge[1]] - vertices[edge[0]]) * scale_to_mm
            details.append(
                f"(x/chord={x_fraction:.6f}, y/span={y_fraction:.6f}, "
                f"length={length_mm:.9g} mm)"
            )
        raise ValueError(
            f"Mesh contains {len(non_manifold)} non-manifold edges: "
            + "; ".join(details)
        )
    return edges[counts == 1]


def _non_manifold_edge_count(mesh: trimesh.Trimesh) -> int:
    _, counts = _edge_topology(mesh)
    return int(np.count_nonzero(counts > 2))


def _root_boundary_edge_count(mesh: trimesh.Trimesh, tolerance: float) -> int:
    edges, counts = _edge_topology(mesh)
    boundary = edges[counts == 1]
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    on_root = np.all(np.abs(vertices[boundary, 1]) <= tolerance, axis=1)
    return int(np.count_nonzero(on_root))


def _repair_nonmanifold(
    mesh_set: pymeshlab.MeshSet, max_hole_edges: int, boundary_tolerance: float
) -> None:
    _apply_filter(
        mesh_set,
        "meshing_repair_non_manifold_edges",
        {"method"},
        method=0,
    )
    repaired = _trimesh_from_current(mesh_set)
    root_edges = _root_boundary_edge_count(repaired, boundary_tolerance)
    safe_max_hole_edges = min(max_hole_edges, root_edges - 1) if root_edges else 0
    if safe_max_hole_edges > 0:
        _apply_filter(
            mesh_set,
            "meshing_close_holes",
            {"maxholesize"},
            maxholesize=safe_max_hole_edges,
        )


def _validate_clean_faces(mesh: trimesh.Trimesh) -> None:
    faces = np.asarray(mesh.faces, dtype=np.int64)
    canonical_faces = np.sort(faces, axis=1)
    if len(np.unique(canonical_faces, axis=0)) != len(faces):
        raise ValueError("Duplicate faces remain after cleaning/remeshing.")
    if np.any(np.asarray(mesh.area_faces) <= 0.0):
        raise ValueError("Degenerate faces remain after cleaning/remeshing.")


def _boundary_signature(
    mesh: trimesh.Trimesh, scale_to_mm: float = 1.0
) -> set[tuple[tuple[float, ...], ...]]:
    boundary = _boundary_edges(mesh, scale_to_mm)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    signatures = set()
    for edge in boundary:
        endpoints = np.round(vertices[edge], decimals=8)
        endpoints = endpoints[np.lexsort(endpoints.T[::-1])]
        signatures.add(tuple(tuple(float(value) for value in row) for row in endpoints))
    return signatures


def _check_root_boundary(
    mesh: trimesh.Trimesh, tolerance: float, scale_to_mm: float = 1.0
) -> int:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if vertices.size == 0 or float(vertices[:, 1].min()) < 0.0:
        raise ValueError("Mesh extends below y = 0.")

    boundary = _boundary_edges(mesh, scale_to_mm)
    if len(boundary) == 0:
        raise ValueError("Mesh has no open root boundary.")
    boundary_vertices = np.unique(boundary)
    if not np.all(np.abs(vertices[boundary_vertices, 1]) <= tolerance):
        raise ValueError("Open edges exist away from the y = 0 root plane.")

    degrees = Counter(boundary.reshape(-1).tolist())
    if any(degree != 2 for degree in degrees.values()):
        raise ValueError("The root opening is not a closed boundary loop.")

    adjacency: dict[int, list[int]] = {}
    for first, second in boundary:
        adjacency.setdefault(int(first), []).append(int(second))
        adjacency.setdefault(int(second), []).append(int(first))
    unseen = set(adjacency)
    components = 0
    while unseen:
        components += 1
        stack = [unseen.pop()]
        while stack:
            for neighbor in adjacency[stack.pop()]:
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
    if components != 1:
        raise ValueError(f"Expected one root opening; found {components} boundary loops.")
    return len(boundary)


def _verify_filter(
    mesh_set: pymeshlab.MeshSet, filter_name: str, required_parameters: set[str]
) -> dict[str, Any]:
    if filter_name not in pymeshlab.filter_list():
        raise RuntimeError(f"Installed PyMeshLab does not provide {filter_name!r}.")
    parameters = mesh_set.filter_parameter_values(filter_name)
    missing = required_parameters.difference(parameters)
    if missing:
        raise RuntimeError(
            f"PyMeshLab filter {filter_name!r} lacks required parameters: "
            f"{', '.join(sorted(missing))}."
        )
    return parameters


def _apply_filter(
    mesh_set: pymeshlab.MeshSet,
    filter_name: str,
    required_parameters: set[str],
    **parameters: Any,
) -> None:
    available = _verify_filter(mesh_set, filter_name, required_parameters)
    unknown = set(parameters).difference(available)
    if unknown:
        raise RuntimeError(
            f"Unverified parameters for {filter_name!r}: {', '.join(sorted(unknown))}."
        )
    mesh_set.apply_filter(filter_name, **parameters)


def _trimesh_from_current(
    mesh_set: pymeshlab.MeshSet, *, process: bool = True
) -> trimesh.Trimesh:
    current = mesh_set.current_mesh()
    mesh = _mesh_from_arrays(
        np.asarray(current.vertex_matrix(), dtype=np.float64),
        np.asarray(current.face_matrix(), dtype=np.int64),
        process=process,
    )
    if len(mesh.faces) == 0:
        raise ValueError("STL contains no usable triangles.")
    return mesh


def _surface_deviations(
    source: trimesh.Trimesh, target: trimesh.Trimesh
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        points, _ = trimesh.sample.sample_surface(source, SAMPLE_COUNT, seed=0)
        _, distances, _ = trimesh.proximity.closest_point(target, points)
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "trimesh.proximity requires the optional 'rtree' package; "
            "install project requirements before remeshing."
        ) from exc

    chord = float(source.bounds[1, 0] - source.bounds[0, 0])
    if chord <= 0.0:
        raise ValueError("Cannot classify leading/trailing edges: chord is zero.")
    x_fraction = (points[:, 0] - source.bounds[0, 0]) / chord
    regions = np.column_stack((x_fraction <= 0.1, x_fraction >= 0.9))
    return points, np.asarray(distances, dtype=np.float64), regions


def _report_directional_deviations(
    label: str,
    distances: np.ndarray,
    regions: np.ndarray,
    scale_to_mm: float,
    tip_mask: np.ndarray | None = None,
) -> None:
    print(
        f"Maximum {label} surface deviation: "
        f"{distances.max(initial=0.0) * scale_to_mm:.9g} mm"
    )
    for name, mask in zip(("Leading edge", "Trailing edge"), regions.T):
        region_values = distances[mask]
        if len(region_values) == 0:
            raise ValueError(f"No samples landed in the {name.lower()} region.")
        print(
            f"  {label} {name.lower()} region deviation: "
            f"max={region_values.max() * scale_to_mm:.9g} mm, "
            f"p95={np.percentile(region_values, 95) * scale_to_mm:.9g} mm, "
            f"samples={len(region_values)}"
        )
    if tip_mask is not None and np.any(tip_mask):
        tip_values = distances[tip_mask]
        print(
            f"  {label} tip-exempt deviation: "
            f"max={tip_values.max() * scale_to_mm:.9g} mm, "
            f"p95={np.percentile(tip_values, 95) * scale_to_mm:.9g} mm, "
            f"samples={len(tip_values)}"
        )


def _tip_sample_mask(
    source: trimesh.Trimesh, points: np.ndarray, tip_exempt_fraction: float
) -> np.ndarray:
    span = float(source.bounds[1, 1] - source.bounds[0, 1])
    if span <= 0.0:
        raise ValueError("Cannot classify tip samples: span is zero.")
    y_fraction = (points[:, 1] - source.bounds[0, 1]) / span
    return y_fraction >= 1.0 - tip_exempt_fraction


def _gated_deviation_max(
    distances: np.ndarray, tip_mask: np.ndarray | None
) -> float:
    if tip_mask is None:
        return float(distances.max(initial=0.0))
    return float(distances[~tip_mask].max(initial=0.0))


def _bidirectional_deviation_summary(
    label: str, original: trimesh.Trimesh, result: trimesh.Trimesh, scale_to_mm: float
) -> None:
    for direction, source, target in (
        ("old->new", original, result),
        ("new->old", result, original),
    ):
        _, distances, _ = _surface_deviations(source, target)
        print(
            f"{label} {direction} deviation: "
            f"max={distances.max(initial=0.0) * scale_to_mm:.9g} mm, "
            f"p95={np.percentile(distances, 95) * scale_to_mm:.9g} mm"
        )


def _reproject_to_original(
    original: trimesh.Trimesh,
    result: trimesh.Trimesh,
    boundary_tolerance: float,
    scale_to_mm: float,
) -> None:
    _check_root_boundary(result, boundary_tolerance, scale_to_mm)
    boundary_signature = _boundary_signature(result, scale_to_mm)
    root_vertices = np.unique(_boundary_edges(result, scale_to_mm))
    movable = np.ones(len(result.vertices), dtype=bool)
    movable[root_vertices] = False
    try:
        nearest, _, _ = trimesh.proximity.closest_point(
            original, np.asarray(result.vertices[movable], dtype=np.float64)
        )
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "trimesh.proximity requires the optional 'rtree' package; "
            "install project requirements before reprojection."
        ) from exc
    result.vertices[movable] = nearest
    if _boundary_signature(result, scale_to_mm) != boundary_signature:
        raise ValueError("Reprojection changed the root boundary edges.")
    _check_root_boundary(result, boundary_tolerance, scale_to_mm)


def _report_cleanup_deviations(
    original: trimesh.Trimesh, cleaned: trimesh.Trimesh, scale_to_mm: float
) -> None:
    for label, source, target in (
        ("old->clean", original, cleaned),
        ("clean->old", cleaned, original),
    ):
        points, distances, _ = _surface_deviations(source, target)
        print(
            f"Cleanup stage {label} surface deviation: "
            f"max={distances.max(initial=0.0) * scale_to_mm:.9g} mm, "
            f"p95={np.percentile(distances, 95) * scale_to_mm:.9g} mm"
        )
        if label == "old->clean":
            _report_worst_deviations(
                original,
                points,
                distances,
                scale_to_mm,
                label="cleanup old->clean",
            )


def _report_worst_deviations(
    mesh: trimesh.Trimesh,
    points: np.ndarray,
    distances: np.ndarray,
    scale_to_mm: float,
    label: str = "old-to-new",
) -> None:
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    chord = float(bounds[1, 0] - bounds[0, 0])
    span = float(bounds[1, 1] - bounds[0, 1])
    if chord <= 0.0 or span <= 0.0:
        raise ValueError("Cannot locate deviation samples: chord/span must be positive.")
    indices = np.argsort(distances)[-5:][::-1]
    print(f"Worst {label} deviation samples (x/chord, y/span):")
    for rank, index in enumerate(indices, start=1):
        x_fraction = (points[index, 0] - bounds[0, 0]) / chord
        y_fraction = (points[index, 1] - bounds[0, 1]) / span
        print(
            f"  {rank}: ({x_fraction:.6f}, {y_fraction:.6f}), "
            f"deviation={distances[index] * scale_to_mm:.9g} mm"
        )


def _write_ascii_stl(path: Path, mesh: trimesh.Trimesh) -> None:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    with path.open("w", encoding="ascii", newline="\n") as output:
        output.write("solid wing_surface\n")
        for face in faces:
            triangle = vertices[face]
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            norm = float(np.linalg.norm(normal))
            if norm > 0.0:
                normal /= norm
            output.write(
                f"  facet normal {normal[0]:.9g} {normal[1]:.9g} {normal[2]:.9g}\n"
                "    outer loop\n"
            )
            for vertex in triangle:
                output.write(
                    f"      vertex {vertex[0]:.9g} {vertex[1]:.9g} {vertex[2]:.9g}\n"
                )
            output.write("    endloop\n  endfacet\n")
        output.write("endsolid wing_surface\n")


def process_stl(
    input_path: str | Path,
    *,
    report_only: bool = False,
    units: str = "m",
    merge_mm: float = 0.2,
    target_edge_mm: float = TARGET_EDGE_MM,
    feature_deg: float = FEATURE_ANGLE_DEG,
    max_hole_edges: int = 10,
    max_deviation_mm: float = MAX_SURFACE_DEVIATION_MM,
    reproject: bool = False,
    tip_exempt_fraction: float = 0.0,
) -> Path | None:
    source_path = Path(input_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Input STL does not exist: {source_path}")

    mesh_set = pymeshlab.MeshSet()
    mesh_set.load_new_mesh(str(source_path))
    original = _trimesh_from_current(mesh_set, process=False)
    scale_to_mm = _millimetres_per_unit(units)
    extent = float(np.max(original.extents))
    if units == "m" and extent > 10.0:
        raise ValueError(
            f"Input extent {extent:g} is too large for units=m; "
            "check --units (expected metre-scale dimensions)."
        )
    if units == "mm" and extent < 1.0:
        raise ValueError(
            f"Input extent {extent:g} is too small for units=mm; "
            "check --units (expected millimetre-scale dimensions)."
        )
    if merge_mm < 0.0:
        raise ValueError("--merge-mm must be greater than or equal to 0.")
    if max_hole_edges < 0:
        raise ValueError("--max-hole-edges must be greater than or equal to 0.")
    if max_deviation_mm <= 0.0:
        raise ValueError("--max-deviation-mm must be greater than 0.")
    if not 0.0 <= tip_exempt_fraction < 1.0:
        raise ValueError("--tip-exempt-fraction must be in the range [0, 1).")
    if max_deviation_mm > MAX_SURFACE_DEVIATION_MM:
        print(
            "WARNING: surface deviation limit exceeds 0.05 mm. "
            "The EXPERIMENT output must not be used in the BO pipeline."
        )
    if tip_exempt_fraction:
        print(
            f"WARNING: tip samples with y/span >= "
            f"{1.0 - tip_exempt_fraction:g} are excluded from deviation acceptance."
        )
    short_edge_threshold = SHORT_EDGE_MM / scale_to_mm
    merge_distance = merge_mm / scale_to_mm
    target_edge = target_edge_mm / scale_to_mm
    max_surface_deviation = max_deviation_mm / scale_to_mm
    strict_max_deviation = MAX_SURFACE_DEVIATION_MM / scale_to_mm
    boundary_tolerance = BOUNDARY_TOLERANCE_MM / scale_to_mm
    print_mesh_report(
        "Before", original, short_edge_threshold, scale_to_mm
    )
    if report_only:
        print("Report-only mode: no mesh changes or output file written.")
        return None

    if merge_mm > 0.0:
        _apply_filter(
            mesh_set,
            "meshing_merge_close_vertices",
            {"threshold"},
            threshold=pymeshlab.PureValue(merge_distance),
        )
    _apply_filter(mesh_set, "meshing_remove_null_faces", set())
    _apply_filter(mesh_set, "meshing_remove_duplicate_faces", set())
    _repair_nonmanifold(mesh_set, max_hole_edges, boundary_tolerance)
    cleaned = _trimesh_from_current(mesh_set)
    _validate_clean_faces(cleaned)
    _report_cleanup_deviations(original, cleaned, scale_to_mm)
    print(
        "Cleanup stage non-manifold edges after cleanup: "
        f"{_non_manifold_edge_count(cleaned)}"
    )
    _check_root_boundary(cleaned, boundary_tolerance, scale_to_mm)

    # The filter has no border-lock option, so remesh only faces away from the border.
    _apply_filter(mesh_set, "compute_selection_from_mesh_border", set())
    _apply_filter(
        mesh_set,
        "compute_selection_transfer_vertex_to_face",
        {"inclusive"},
        inclusive=False,
    )
    _apply_filter(
        mesh_set,
        "apply_selection_inverse",
        {"invfaces", "invverts"},
        invfaces=True,
        invverts=False,
    )

    remesh_parameters = {
        "iterations": 10,
        "adaptive": True,
        "targetlen": pymeshlab.PureValue(target_edge),
        "featuredeg": feature_deg,
        "checksurfdist": True,
        "maxsurfdist": pymeshlab.PureValue(max_surface_deviation / 2.0),
        "selectedonly": True,
    }
    _apply_filter(
        mesh_set,
        "meshing_isotropic_explicit_remeshing",
        set(remesh_parameters),
        **remesh_parameters,
    )
    result = _trimesh_from_current(mesh_set)
    print_mesh_report("After", result, short_edge_threshold, scale_to_mm)
    _validate_clean_faces(result)

    if reproject:
        _bidirectional_deviation_summary(
            "Before reprojection", original, result, scale_to_mm
        )
        _reproject_to_original(
            original, result, boundary_tolerance, scale_to_mm
        )
        _bidirectional_deviation_summary(
            "After reprojection", original, result, scale_to_mm
        )

    bounds_change = float(np.max(np.abs(original.bounds - result.bounds)))
    print(
        f"Maximum bounding-box change: {bounds_change * scale_to_mm:.9g} mm"
    )
    old_to_new_points, old_to_new_distances, old_to_new_regions = _surface_deviations(
        original, result
    )
    new_to_old_points, new_to_old_distances, new_to_old_regions = _surface_deviations(
        result, original
    )
    old_to_new_tip_mask = (
        _tip_sample_mask(original, old_to_new_points, tip_exempt_fraction)
        if tip_exempt_fraction
        else None
    )
    new_to_old_tip_mask = (
        _tip_sample_mask(result, new_to_old_points, tip_exempt_fraction)
        if tip_exempt_fraction
        else None
    )
    _report_directional_deviations(
        "Old-to-new",
        old_to_new_distances,
        old_to_new_regions,
        scale_to_mm,
        old_to_new_tip_mask,
    )
    _report_directional_deviations(
        "New-to-old",
        new_to_old_distances,
        new_to_old_regions,
        scale_to_mm,
        new_to_old_tip_mask,
    )
    _report_worst_deviations(
        original, old_to_new_points, old_to_new_distances, scale_to_mm
    )
    max_deviation = max(
        _gated_deviation_max(old_to_new_distances, old_to_new_tip_mask),
        _gated_deviation_max(new_to_old_distances, new_to_old_tip_mask),
    )

    failed = []
    old_boundary_count = _check_root_boundary(
        cleaned, boundary_tolerance, scale_to_mm
    )
    new_boundary_count = _check_root_boundary(
        result, boundary_tolerance, scale_to_mm
    )
    if old_boundary_count != new_boundary_count:
        failed.append(
            "remeshing changed the root boundary edge count "
            f"({old_boundary_count} -> {new_boundary_count})"
        )
    if _boundary_signature(cleaned, scale_to_mm) != _boundary_signature(
        result, scale_to_mm
    ):
        failed.append("remeshing changed the open root boundary edges")
    if max_deviation >= max_surface_deviation:
        failed.append(
            f"surface deviation {max_deviation * scale_to_mm:.9g} mm is not below "
            f"{max_deviation_mm:g} mm"
        )
    if bounds_change >= strict_max_deviation:
        failed.append(
            f"bounding-box change {bounds_change * scale_to_mm:.9g} mm is not below "
            f"{MAX_SURFACE_DEVIATION_MM:g} mm"
        )
    if failed:
        raise ValueError("Acceptance checks failed: " + "; ".join(failed))

    output_name = (
        "wing_surface_remeshed_EXPERIMENT.stl"
        if max_deviation_mm > MAX_SURFACE_DEVIATION_MM
        else "wing_surface_remeshed.stl"
    )
    output_path = source_path.with_name(output_name)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="ascii",
        newline="\n",
        dir=source_path.parent,
        prefix=".wing_surface_remeshed_",
        suffix=".stl",
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        _write_ascii_stl(temporary_path, result)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    print(f"Output written: {output_path}")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_stl", type=Path, help="Input half-wing STL")
    parser.add_argument(
        "--units",
        choices=("m", "mm"),
        default="m",
        help="Input STL coordinate units (default: m)",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Print input diagnostics without cleaning or writing an output",
    )
    parser.add_argument(
        "--merge-mm",
        type=float,
        default=0.2,
        help="Vertex merge distance in millimetres (default: 0.2)",
    )
    parser.add_argument(
        "--max-hole-edges",
        type=int,
        default=10,
        help="Maximum number of edges in a hole to close (default: 10)",
    )
    parser.add_argument(
        "--target-edge-mm",
        type=float,
        default=TARGET_EDGE_MM,
        help="Target remesh edge length in millimetres (default: 3.0)",
    )
    parser.add_argument(
        "--feature-deg",
        type=float,
        default=FEATURE_ANGLE_DEG,
        help="Feature angle in degrees (default: 30.0)",
    )
    parser.add_argument(
        "--max-deviation-mm",
        type=float,
        default=MAX_SURFACE_DEVIATION_MM,
        help="Maximum surface deviation in millimetres (default: 0.05)",
    )
    parser.add_argument(
        "--reproject",
        action="store_true",
        help="Reproject non-root vertices to the original surface after remeshing",
    )
    parser.add_argument(
        "--tip-exempt-fraction",
        type=float,
        default=0.0,
        help="Exclude the final span fraction from deviation acceptance (default: 0)",
    )
    args = parser.parse_args(argv)
    try:
        process_stl(
            args.input_stl,
            report_only=args.report_only,
            units=args.units,
            merge_mm=args.merge_mm,
            max_hole_edges=args.max_hole_edges,
            target_edge_mm=args.target_edge_mm,
            feature_deg=args.feature_deg,
            max_deviation_mm=args.max_deviation_mm,
            reproject=args.reproject,
            tip_exempt_fraction=args.tip_exempt_fraction,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
