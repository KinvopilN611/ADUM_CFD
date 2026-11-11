"""Diagnose completed V0/V1 meshes without running another mesh."""

from __future__ import annotations

import argparse
import base64
import csv
import getpass
import json
import math
import os
import re
import shlex
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
for module_path in (ROOT, ROOT / "modules"):
    if str(module_path) not in sys.path:
        sys.path.insert(0, str(module_path))

from modules.openfoam_runner.cluster_runner import ClusterConfig, ClusterRunner
from modules.openfoam_runner.parse_mesh_summary import (
    _patch_nfaces,
    read_patch_scalar_field,
)

VARIANTS = ("V0", "V1")
REGIONS = ("near_LE", "near_TE", "near_tip", "near_root", "interior")
DIAGNOSIS_FIELDS = (
    "variant",
    "set_name",
    "element_count",
    "centroid_x_m",
    "centroid_y_m",
    "centroid_z_m",
    "mean_span_fraction",
    "mean_x_chord_fraction",
    "near_LE_count",
    "near_LE_share",
    "near_TE_count",
    "near_TE_share",
    "near_tip_count",
    "near_tip_share",
    "near_root_count",
    "near_root_share",
    "interior_count",
    "interior_share",
    "checkmesh_failed_checks",
    "checkmesh_failed_check_names",
    "foam_valid",
    "strict_valid",
    "small_determinant_cells",
    "concave_cells",
    "low_quality_tet_faces",
    "small_interp_weight_faces",
    "snappy_overwrite",
    "severely_non_ortho_faces",
    "severely_non_ortho_faces",
    "highly_skew_faces",
    "max_non_ortho",
    "max_skewness",
    "wing_surface_faces",
    "layer_time_dirs",
    "selected_layer_time_dir",
    "layer_error",
    "faces_lt10_by_region",
    "faces_lt15_by_region",
    "faces_lt20_by_region",
    "first_layer_min_um",
    "first_layer_median_um",
    "first_layer_p90_um",
    "nonmanifold_stl_edges",
    "stl_edge_locations",
    "edge_region_counts",
    "write_flags",
)
UNSAFE_PATH = re.compile(r"""[\s'"\\;&|$`]""")
CHECKMESH_ARGS = (
    "checkMesh -allGeometry -allTopology -writeSets vtk -latestTime"
)


def parse_case_from_checkmesh(text: str) -> str | None:
    match = re.search(r"^\s*Case\s*:\s*(.*?)\s*$", text, re.MULTILINE)
    return match.group(1) if match else None


def validate_case_path(case_path: str, remote_base_dir: str) -> str:
    if not case_path or UNSAFE_PATH.search(case_path):
        raise ValueError(f"Unsafe remote case path: {case_path!r}")
    path = PurePosixPath(case_path)
    base = PurePosixPath(remote_base_dir)
    if not path.is_absolute() or not base.is_absolute():
        raise ValueError("Remote case and cluster base paths must be absolute POSIX paths.")
    if ".." in path.parts or path == base or base not in path.parents:
        raise ValueError(
            f"Remote case path must be a child of {remote_base_dir}: {case_path}"
        )
    return str(path)


def validate_case_pair(case_paths: dict[str, str]) -> None:
    if case_paths["V0"] == case_paths["V1"]:
        raise ValueError("V0 and V1 must resolve to different remote case directories.")


def _summary_rows(summary_path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of variant rows in {summary_path}.")
    return {
        row["variant"]: row
        for row in data
        if isinstance(row, dict) and row.get("variant") in VARIANTS
    }


def resolve_case_directories(
    summary_path: Path,
    remote_base_dir: str,
    explicit_cases: dict[str, str | None],
) -> tuple[dict[str, str], dict[str, str]]:
    rows = _summary_rows(summary_path)
    resolved: dict[str, str] = {}
    sources: dict[str, str] = {}
    for variant in VARIANTS:
        row = rows.get(variant, {})
        explicit = explicit_cases.get(variant)
        summary_case = row.get("remote_case_dir")
        log_path = summary_path.parent / variant / "log.checkMesh"
        tried = [
            f"--{variant.lower()}-case",
            "summary.json remote_case_dir",
            str(log_path),
        ]
        if explicit is not None:
            candidate, source = explicit, f"--{variant.lower()}-case"
        elif isinstance(summary_case, str) and summary_case not in {"", "NA"}:
            candidate, source = summary_case, "summary.json remote_case_dir"
        elif log_path.is_file():
            candidate = parse_case_from_checkmesh(
                log_path.read_text(encoding="utf-8", errors="replace")
            )
            source = f"saved local log.checkMesh: {log_path}"
            if not candidate:
                raise FileNotFoundError(
                    f"Could not resolve {variant} remote case directory; tried: "
                    + ", ".join(tried)
                    + f"; no Case line was found in {log_path}."
                )
        else:
            raise FileNotFoundError(
                f"Could not resolve {variant} remote case directory; tried: "
                + ", ".join(tried)
            )
        resolved[variant] = validate_case_path(candidate, remote_base_dir)
        sources[variant] = source

    validate_case_pair(resolved)
    return resolved, sources


def _foam_list_lines(path: Path):
    with path.open(encoding="ascii", errors="replace") as source:
        in_list = False
        for line in source:
            if not in_list and line.strip() == "(":
                in_list = True
                continue
            if in_list:
                if line.strip() == ")":
                    return
                yield line.strip()


def _patch_face_centroids(case_dir: Path, patch: str = "wing_surface") -> np.ndarray:
    patch_info = _patch_nfaces(case_dir, patch)
    if patch_info is None:
        raise FileNotFoundError(f"Missing {patch} patch in {case_dir / 'constant/polyMesh/boundary'}.")
    start_face, face_count = patch_info
    poly_mesh = case_dir / "constant" / "polyMesh"
    face_vertices: list[list[int]] = []
    point_indices: set[int] = set()
    for index, line in enumerate(_foam_list_lines(poly_mesh / "faces")):
        if index < start_face:
            continue
        if index >= start_face + face_count:
            break
        match = re.match(r"(\d+)\(([^)]*)\)", line)
        if not match:
            raise ValueError(f"Could not parse face {index} in {poly_mesh / 'faces'}.")
        vertices = [int(value) for value in match.group(2).split()]
        face_vertices.append(vertices)
        point_indices.update(vertices)

    points: dict[int, tuple[float, float, float]] = {}
    number_pattern = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
    for index, line in enumerate(_foam_list_lines(poly_mesh / "points")):
        if index not in point_indices:
            continue
        values = number_pattern.findall(line)
        if len(values) >= 3:
            points[index] = tuple(float(value) for value in values[:3])
        if len(points) == len(point_indices):
            break
    if len(points) != len(point_indices) or len(face_vertices) != face_count:
        raise ValueError(f"Incomplete wing_surface face geometry in {poly_mesh}.")
    return np.asarray(
        [
            np.mean([points[index] for index in vertices], axis=0)
            for vertices in face_vertices
        ],
        dtype=float,
    )


def _section_endpoints(triangles: np.ndarray, span: float) -> tuple[np.ndarray, np.ndarray] | None:
    intersections: list[np.ndarray] = []
    for first, second in ((0, 1), (1, 2), (2, 0)):
        a = triangles[:, first, :]
        b = triangles[:, second, :]
        ya, yb = a[:, 1], b[:, 1]
        crosses = (np.minimum(ya, yb) <= span) & (span <= np.maximum(ya, yb))
        crosses &= np.abs(yb - ya) > 1e-12
        if not np.any(crosses):
            continue
        t = (span - ya[crosses]) / (yb[crosses] - ya[crosses])
        intersections.append(
            a[crosses][:, (0, 2)] + t[:, None] * (b[crosses][:, (0, 2)] - a[crosses][:, (0, 2)])
        )
    if not intersections:
        return None
    section = np.unique(np.round(np.vstack(intersections), decimals=9), axis=0)
    if len(section) < 5:
        return None
    center = section.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov(section.T))
    axis = vectors[:, -1]
    if axis[0] < 0:
        axis = -axis
    projections = (section - center) @ axis
    chord = float(projections.max() - projections.min())
    if chord <= 0:
        return None
    edge_band = chord * 0.01
    leading = section[projections <= projections.min() + edge_band].mean(axis=0)
    trailing = section[projections >= projections.max() - edge_band].mean(axis=0)
    return leading, trailing


def _wing_profiles(mesh: trimesh.Trimesh, stations: int = 257) -> tuple[float, np.ndarray]:
    vertices = np.asarray(mesh.vertices, dtype=float)
    triangles = np.asarray(mesh.triangles, dtype=float)
    semi_span = float(vertices[:, 1].max())
    profile_rows = []
    for span in np.linspace(0.0, semi_span, stations):
        endpoints = _section_endpoints(triangles, float(span))
        if endpoints is not None:
            leading, trailing = endpoints
            profile_rows.append((span, *leading, *trailing))
    if len(profile_rows) < 2:
        raise ValueError("Could not derive local chord sections from wing_surface.stl.")
    return semi_span, np.asarray(profile_rows, dtype=float)


def tag_regions(
    centroids: np.ndarray,
    mesh: trimesh.Trimesh,
    profiles: tuple[float, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, tuple[float, np.ndarray]]:
    if profiles is None:
        profiles = _wing_profiles(mesh)
    semi_span, section_data = profiles
    coordinates = np.asarray(centroids, dtype=float)
    span = np.clip(coordinates[:, 1], section_data[0, 0], section_data[-1, 0])
    chord_values = np.column_stack(
        [
            np.interp(span, section_data[:, 0], section_data[:, column])
            for column in range(1, 5)
        ]
    )
    chord_vectors = chord_values[:, 2:4] - chord_values[:, 0:2]
    offsets = coordinates[:, (0, 2)] - chord_values[:, 0:2]
    chord_squared = np.sum(chord_vectors * chord_vectors, axis=1)
    x_chord = np.sum(offsets * chord_vectors, axis=1) / chord_squared
    span_fraction = coordinates[:, 1] / semi_span
    masks = {
        "near_LE": x_chord < 0.05,
        "near_TE": x_chord > 0.95,
        "near_tip": span_fraction > 0.97,
        "near_root": coordinates[:, 1] < 0.03 * semi_span,
    }
    tagged = np.zeros(len(coordinates), dtype=bool)
    for mask in masks.values():
        tagged |= mask
    masks["interior"] = ~tagged
    return masks, span_fraction, x_chord, profiles


def _vtk_set_centroids(path: Path) -> np.ndarray:
    tokens = path.read_text(encoding="utf-8", errors="replace").split()
    try:
        points_index = tokens.index("POINTS")
    except ValueError as exc:
        raise ValueError(f"No POINTS section in VTK set {path}.") from exc
    point_count = int(tokens[points_index + 1])
    point_start = points_index + 3
    points = np.asarray(
        [float(value) for value in tokens[point_start:point_start + point_count * 3]],
        dtype=float,
    ).reshape((-1, 3))
    cell_section = next(
        (name for name in ("POLYGONS", "CELLS") if name in tokens),
        None,
    )
    if cell_section is None:
        raise ValueError(f"No POLYGONS or CELLS section in VTK set {path}.")
    section_index = tokens.index(cell_section)
    cell_count = int(tokens[section_index + 1])
    cursor = section_index + 3
    centroids = []
    for _ in range(cell_count):
        vertex_count = int(tokens[cursor])
        cursor += 1
        if vertex_count == -1:
            face_count = int(tokens[cursor])
            cursor += 1
            indices = []
            for _ in range(face_count):
                points_in_face = int(tokens[cursor])
                cursor += 1
                indices.extend(
                    int(value) for value in tokens[cursor:cursor + points_in_face]
                )
                cursor += points_in_face
            indices = sorted(set(indices))
        else:
            indices = [int(value) for value in tokens[cursor:cursor + vertex_count]]
            cursor += vertex_count
        centroids.append(points[indices].mean(axis=0))
    return np.asarray(centroids, dtype=float)


def write_diagnosis_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=DIAGNOSIS_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    field: (
                        json.dumps(row[field], sort_keys=True)
                        if isinstance(row.get(field), (dict, list))
                        else "NA" if row.get(field) is None else row[field]
                    )
                    for field in DIAGNOSIS_FIELDS
                }
            )


def _time_order(path: Path) -> tuple[int, float | str]:
    try:
        return 1, float(path.name)
    except ValueError:
        return 0, path.name


def _layer_statistics(
    case_dir: Path,
    fields_dir: Path,
    mesh: trimesh.Trimesh,
    profiles: tuple[float, np.ndarray],
) -> dict[str, Any]:
    layer_files = sorted(fields_dir.rglob("nSurfaceLayers"))
    paired = [
        path for path in layer_files
        if (path.parent / "thickness").is_file()
    ]
    if not paired:
        return {
            "error": "nSurfaceLayers/thickness fields are absent or unpaired",
            "time_dirs": sorted({
                str(path.parent.relative_to(fields_dir))
                for path in layer_files
            }),
        }
    layer_path = max(paired, key=_time_order)
    time_dirs = sorted({
        str(path.parent.relative_to(fields_dir))
        for path in layer_files
    })
    patch_info = _patch_nfaces(case_dir, "wing_surface")
    face_count = patch_info[1] if patch_info else None
    layers = read_patch_scalar_field(layer_path, "wing_surface", face_count)
    thickness = read_patch_scalar_field(layer_path.parent / "thickness", "wing_surface", face_count)
    if layers is None or thickness is None or len(layers) != len(thickness):
        return {
            "error": f"could not parse matching layer fields in {layer_path.parent}",
            "time_dirs": time_dirs,
        }
    face_centroids = _patch_face_centroids(case_dir)
    if len(face_centroids) != len(layers):
        return {
            "error": "wing_surface layer fields do not match the local patch-face geometry",
            "time_dirs": time_dirs,
        }
    layer_values = np.asarray(layers, dtype=float)
    thickness_values = np.asarray(thickness, dtype=float)
    valid = (layer_values > 0) & (thickness_values > 0)
    ratio = _expansion_ratio(case_dir)
    if math.isclose(ratio, 1.0):
        first_height = thickness_values[valid] / layer_values[valid]
    else:
        first_height = (
            thickness_values[valid] * (ratio - 1.0)
            / (np.power(ratio, np.rint(layer_values[valid])) - 1.0)
        )
    masks, _, _, _ = tag_regions(face_centroids, mesh, profiles)
    result: dict[str, Any] = {
        "time_dirs": time_dirs,
        "selected_time_dir": str(layer_path.parent.relative_to(fields_dir)),
        "face_count": len(layer_values),
        "region_thresholds": {},
        "first_layer_min_um": float(first_height.min() * 1e6) if len(first_height) else None,
        "first_layer_median_um": float(np.median(first_height) * 1e6) if len(first_height) else None,
        "first_layer_p90_um": float(np.percentile(first_height, 90) * 1e6) if len(first_height) else None,
    }
    for threshold in (10, 15, 20):
        below = layer_values < threshold
        result["region_thresholds"][str(threshold)] = {
            region: int(np.count_nonzero(mask & below))
            for region, mask in masks.items()
        }
        result["region_thresholds"][str(threshold)]["total"] = int(np.count_nonzero(below))
    return result


def _expansion_ratio(case_dir: Path) -> float:
    path = case_dir / "system" / "snappyHexMeshDict"
    match = re.search(r"\bexpansionRatio\s+([-+\d.eE]+)\s*;", path.read_text(encoding="utf-8"))
    if not match:
        raise ValueError(f"No expansionRatio in {path}.")
    return float(match.group(1))


def _write_flags(case_dir: Path) -> str:
    path = case_dir / "system" / "snappyHexMeshDict"
    if not path.is_file():
        return "snappyHexMeshDict unavailable"
    match = re.search(
        r"\bwriteFlags\s*(\([^)]*\))\s*;",
        path.read_text(encoding="utf-8", errors="replace"),
        re.DOTALL,
    )
    return match.group(1).strip() if match else "writeFlags not set"


def _load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load_mesh(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"Could not load a triangle mesh from {path}.")
    return loaded


def _nonmanifold_edges(
    surface: trimesh.Trimesh,
    root_path: Path | None,
) -> np.ndarray:
    meshes = [surface]
    if root_path is not None and root_path.is_file():
        meshes.append(_load_mesh(root_path))
    combined = trimesh.util.concatenate(meshes)
    combined.merge_vertices(digits_vertex=6)
    edges = np.sort(np.asarray(combined.edges), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    return np.asarray(combined.vertices)[unique[counts != 2]].reshape((-1, 2, 3))


def _edge_locations(
    edges: np.ndarray,
    mesh: trimesh.Trimesh,
    profiles: tuple[float, np.ndarray],
) -> list[dict[str, Any]]:
    if not len(edges):
        return []
    midpoints = edges.mean(axis=1)
    masks, span_fraction, x_chord, _ = tag_regions(midpoints, mesh, profiles)
    return [
        {
            "midpoint_m": [float(value) for value in midpoint],
            "span_fraction": float(span_fraction[index]),
            "x_chord_fraction": float(x_chord[index]),
            "regions": [name for name, mask in masks.items() if mask[index]],
        }
        for index, midpoint in enumerate(midpoints)
    ]


def _edge_region_counts(
    centroids_by_set: dict[str, np.ndarray],
    mesh: trimesh.Trimesh,
    profiles: tuple[float, np.ndarray],
) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {"root_TE": {}, "tip_TE": {}}
    for edge_name, region_names in (
        ("root_TE", ("near_root", "near_TE")),
        ("tip_TE", ("near_tip", "near_TE")),
    ):
        for set_name, centroids in centroids_by_set.items():
            if not len(centroids):
                result[edge_name][set_name] = 0
                continue
            masks, _, _, _ = tag_regions(centroids, mesh, profiles)
            result[edge_name][set_name] = int(
                np.count_nonzero(masks[region_names[0]] & masks[region_names[1]])
            )
    return result


def _checkmesh_failure_names(text: str) -> list[str]:
    names = []
    lines = text.splitlines()
    for index, line in enumerate(lines):
        match = re.match(r"\s*\*\*\*(.*\S)\s*$", line)
        if not match:
            continue
        name = match.group(1).strip()
        for follow in lines[index + 1:]:
            stripped = follow.strip()
            if (
                not stripped
                or stripped.startswith(("*", "<<", "Failed", "Mesh", "Checking"))
                or re.search(r"\bOK\.?$", stripped)
            ):
                break
            name += " " + stripped
        names.append(name)
    return names


def _checkmesh_count(text: str, failure: str, ok: str) -> int | None:
    match = re.search(failure, text, re.IGNORECASE)
    if match:
        return int(match.group(1))
    if re.search(ok, text, re.IGNORECASE):
        return 0
    return None


def _foam_valid(path: Path) -> bool | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    return bool(re.search(r"\bMesh OK\b", text)) and not re.search(r"\bFailed\b", text)


def _saved_strict_valid(summary_csv: Path, variant: str) -> bool | None:
    if not summary_csv.is_file():
        return None
    with summary_csv.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row.get("variant") == variant:
                value = (row.get("valid") or "").strip().lower()
                return {"true": True, "false": False}.get(value)
    return None


def _checkmesh_metrics(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    failed = re.search(r"Failed\s+(\d+)\s+mesh checks?", text, re.IGNORECASE)
    failed_names = _checkmesh_failure_names(text)
    ortho = re.findall(r"Mesh non-orthogonality Max:\s*([\d.eE+-]+)", text)
    skew = re.findall(r"Max skewness\s*=\s*([\d.eE+-]+)", text)
    severe_ortho = re.findall(
        r"Number of severely non-orthogonal \(> 70 degrees\) faces:\s*(\d+)",
        text,
    )
    skew_faces = re.findall(r"(\d+) highly skew faces detected", text)
    return {
        "failed_checks": int(failed.group(1)) if failed else None,
        "failed_check_names": list(dict.fromkeys(failed_names)),
        "small_determinant_cells": _checkmesh_count(
            text, r"small determinant[^\n]*?number of cells:\s*(\d+)",
            r"small determinant[^\n]*\bOK\b",
        ),
        "concave_cells": _checkmesh_count(
            text, r"concave cells[^\n]*?number of cells:\s*(\d+)",
            r"concave cells[^\n]*\bOK\b",
        ),
        "low_quality_tet_faces": _checkmesh_count(
            text, r"low quality[^\n]*?tets?[^\n:]*:\s*(\d+)",
            r"decomposition tets[^\n]*\bOK\b",
        ),
        "small_interp_weight_faces": _checkmesh_count(
            text, r"small interpolation weights[^\n]*?number of faces:\s*(\d+)",
            r"small interpolation weights[^\n]*\bOK\b",
        ),
        "severely_non_ortho_faces": int(severe_ortho[-1]) if severe_ortho else None,
        "highly_skew_faces": int(skew_faces[-1]) if skew_faces else None,
        "max_non_ortho": float(ortho[-1]) if ortho else None,
        "max_skewness": float(skew[-1]) if skew else None,
    }


def _dictionary_block(text: str, name: str) -> str:
    match = re.search(rf"\b{re.escape(name)}\s*\{{", text)
    if not match:
        raise ValueError(f"{name} dictionary was not found in snappyHexMeshDict.")
    opening = text.find("{", match.start())
    depth = 0
    for index in range(opening, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[match.start():index + 1]
    raise ValueError(f"{name} dictionary has unbalanced braces in snappyHexMeshDict.")


def _print_layer_and_quality_controls(dict_path: Path) -> None:
    text = dict_path.read_text(encoding="utf-8", errors="replace")
    print(f"V1 addLayersControls from {dict_path}:")
    print(_dictionary_block(text, "addLayersControls"))
    print(f"V1 meshQualityControls from {dict_path}:")
    print(_dictionary_block(text, "meshQualityControls"))


def _layer_iteration_report(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    markers = [
        (index, int(match.group(1)))
        for index, line in enumerate(lines)
        if (match := re.search(r"Layer addition iteration\s+(\d+)", line))
    ]
    checks = {
        "nonOrtho>90": r"non-orthogonality > 90\s+degrees\s*:\s*(\d+)",
        "facePyramid": r"faces with face pyramid volume < 1e-30\s*:\s*(\d+)",
        "concavity>80": r"faces with concavity > 80\s+degrees\s*:\s*(\d+)",
        "skew": r"faces with skewness > 4\s+\(internal\) or 20\s+\(boundary\)\s*:\s*(\d+)",
        "interpolation": r"faces with interpolation weights \(0\.\.1\)\s+< 1e-06\s*:\s*(\d+)",
        "volumeRatio": r"faces with volume ratio of neighbour cells < 0\.01\s*:\s*(\d+)",
        "faceTwist": r"faces with face twist < 1e-30\s*:\s*(\d+)",
        "determinant": r"faces on cells with determinant < 1e-06\s*:\s*(\d+)",
    }
    report = []
    for index, (start, iteration) in enumerate(markers):
        end = (
            markers[index + 1][0]
            if index + 1 < len(markers)
            else next(
                (position for position in range(start + 1, len(lines))
                 if "Doing final balancing" in lines[position]),
                len(lines),
            )
        )
        block = lines[start:end]
        quality = {}
        for name, pattern in checks.items():
            values = [
                int(match.group(1))
                for line in block
                if (match := re.search(pattern, line))
            ]
            if values:
                quality[name] = {"peak": max(values), "last": values[-1]}
        extrusion = []
        for line in block:
            match = re.search(
                r"Extruding\s+(\d+)\s+out of\s+(\d+)\s+faces\s*"
                r"\(([\d.eE+-]+)%\).*?Removed extrusion at\s+(\d+)\s+faces",
                line,
            )
            if match:
                extrusion.append(
                    {
                        "extruded": int(match.group(1)),
                        "requested": int(match.group(2)),
                        "coverage_percent": float(match.group(3)),
                        "removed": int(match.group(4)),
                    }
                )
        report.append(
            {
                "iteration": iteration,
                "quality": quality,
                "extrusion": extrusion,
            }
        )
    return report


def _final_patch_table(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for index, line in enumerate(lines):
        if re.search(r"patch\s+faces\s+layers\s+overall thickness", line):
            table = []
            for row in lines[index:index + 12]:
                if table and not row.strip():
                    break
                if row.strip():
                    table.append(row.rstrip())
            return table
    return []


def _print_saved_sweep_rows(summary_path: Path) -> None:
    csv_path = summary_path.parent / "summary.csv"
    if not csv_path.is_file():
        print(f"Sweep CSV unavailable: {csv_path}")
        return
    with csv_path.open(newline="", encoding="utf-8") as source:
        rows = [row for row in csv.DictReader(source) if row.get("variant") in VARIANTS]
    print(f"Sweep CSV: {csv_path}")
    for row in rows:
        print(json.dumps(row, sort_keys=False))


def _snappy_overwrite(path: Path) -> bool | None:
    text = path.read_text(encoding="utf-8", errors="replace")
    command = re.search(r"^\s*Exec\s*:\s*snappyHexMesh\s*(.*?)\s*$", text, re.MULTILINE)
    if not command:
        return None
    return "-overwrite" in shlex.split(command.group(1))


def _set_rows(
    variant: str,
    centroids_by_set: dict[str, np.ndarray],
    mesh: trimesh.Trimesh,
    profiles: tuple[float, np.ndarray],
    metrics: dict[str, Any],
    layers: dict[str, Any],
    nonmanifold_count: int,
    edge_counts: dict[str, dict[str, int]],
    edge_locations: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    rows = []
    for set_name, centroids in centroids_by_set.items():
        masks, span_fraction, x_chord, _ = tag_regions(centroids, mesh, profiles)
        count = len(centroids)
        row = {
            "variant": variant,
            "set_name": set_name,
            "element_count": count,
            "centroid_x_m": float(centroids[:, 0].mean()) if count else None,
            "centroid_y_m": float(centroids[:, 1].mean()) if count else None,
            "centroid_z_m": float(centroids[:, 2].mean()) if count else None,
            "mean_span_fraction": float(span_fraction.mean()) if count else None,
            "mean_x_chord_fraction": float(x_chord.mean()) if count else None,
            "checkmesh_failed_checks": metrics["failed_checks"],
            "checkmesh_failed_check_names": metrics["failed_check_names"],
            "snappy_overwrite": layers.get("snappy_overwrite"),
            "severely_non_ortho_faces": metrics["severely_non_ortho_faces"],
            "highly_skew_faces": metrics["highly_skew_faces"],
            "foam_valid": metrics.get("foam_valid"),
            "strict_valid": metrics.get("strict_valid"),
            "small_determinant_cells": metrics.get("small_determinant_cells"),
            "concave_cells": metrics.get("concave_cells"),
            "low_quality_tet_faces": metrics.get("low_quality_tet_faces"),
            "small_interp_weight_faces": metrics.get("small_interp_weight_faces"),
            "max_non_ortho": metrics["max_non_ortho"],
            "max_skewness": metrics["max_skewness"],
            "wing_surface_faces": layers.get("face_count"),
            "layer_time_dirs": json.dumps(layers.get("time_dirs", [])),
            "selected_layer_time_dir": layers.get("selected_time_dir"),
            "layer_error": layers.get("error"),
            "faces_lt10_by_region": layers.get("region_thresholds", {}).get("10"),
            "faces_lt15_by_region": layers.get("region_thresholds", {}).get("15"),
            "faces_lt20_by_region": layers.get("region_thresholds", {}).get("20"),
            "first_layer_min_um": layers.get("first_layer_min_um"),
            "first_layer_median_um": layers.get("first_layer_median_um"),
            "first_layer_p90_um": layers.get("first_layer_p90_um"),
            "nonmanifold_stl_edges": nonmanifold_count,
            "stl_edge_locations": edge_locations,
            "edge_region_counts": edge_counts,
            "write_flags": layers.get("write_flags"),
        }
        for region in REGIONS:
            region_count = int(np.count_nonzero(masks[region]))
            row[f"{region}_count"] = region_count
            row[f"{region}_share"] = region_count / count if count else 0.0
        rows.append(row)
    return rows, centroids_by_set


def _safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(archive, "r:gz") as source:
        for member in source.getmembers():
            target = (destination / member.name).resolve()
            if root not in target.parents and target != root:
                raise ValueError(f"Unsafe archive member path: {member.name}")
            if not member.isfile():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            data = source.extractfile(member)
            if data is None:
                raise ValueError(f"Could not read archive member {member.name}")
            target.write_bytes(data.read())


def _diagnostic_script(config: ClusterConfig, variant: str, case_dir: str) -> str:
    job = f"diagnose_{variant}"
    set_tar = f"diagnosis_sets_{variant}.tar.gz"
    field_tar = f"diagnosis_fields_{variant}.tar.gz"
    manifest = f"diagnosis_fields_{variant}.txt"
    field_list = f"diagnosis_fields_{variant}.list0"
    file_list = f"diagnosis_sets_{variant}.list0"
    new_files = f"diagnosis_new_files_{variant}.txt"
    foam_help = f"diagnosis_foamToVTK_help_{variant}.txt"
    snappy_command = f"diagnosis_snappy_command_{variant}.txt"
    started_marker = f".diagnosis_started_{variant}"
    check_log = f"diagnosis_checkMesh_{variant}.log"
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job}",
        f"#SBATCH --output=diagnosis_job_{variant}.out",
        f"#SBATCH --error=diagnosis_job_{variant}.err",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        "#SBATCH --time=00:30:00",
        f"#SBATCH --mem-per-cpu={config.mem_per_cpu}",
    ]
    if config.node_list:
        lines.append(f"#SBATCH --nodelist={config.node_list}")
    lines.extend(["", "set -euo pipefail", "module purge"])
    lines.extend(f"module load {shlex.quote(module)}" for module in config.modules)
    lines.extend(
        [
            f"cd {shlex.quote(case_dir)}",
            "rm -f "
            + " ".join(
                shlex.quote(name)
                for name in (
                    set_tar,
                    field_tar,
                    manifest,
                    field_list,
                    file_list,
                    new_files,
                    foam_help,
                    snappy_command,
                    started_marker,
                )
            ),
            f"touch {shlex.quote(started_marker)}",
            "set +e",
        ]
    )
    openfoam_command = f"{config.of_source_cmd} && {CHECKMESH_ARGS}"

    def in_openfoam(command: str) -> str:
        if config.container_path:
            return (
                f"srun -n 1 singularity exec {shlex.quote(config.container_path)} "
                f"bash -lc {shlex.quote(command)}"
            )
        return f"bash -lc {shlex.quote(command)}"

    def tar_command(archive: str, file_list: str, null_input: bool = False) -> str:
        null_option = "--null " if null_input else ""
        command = (
            f"tar {null_option}-czf {shlex.quote(archive)} "
            f"-T {shlex.quote(file_list)}"
        )
        if config.container_path:
            return (
                f"singularity exec {shlex.quote(config.container_path)} "
                f"{command}"
            )
        return command

    run_command = in_openfoam(openfoam_command)
    foam_help_command = f"{config.of_source_cmd} && foamToVTK -help"
    set_conversion_script = f"""\
{config.of_source_cmd}
foam_help=$(foamToVTK -help 2>&1 || true)
if printf '%s\\n' "$foam_help" | grep -q -- '-faceSet'; then
    for set_path in constant/polyMesh/sets/*; do
        [ -f "$set_path" ] || continue
        set_name=${{set_path##*/}}
        case "$set_name" in
            *[Ff]aces|*[Ff]ace)
                foamToVTK -faceSet "$set_name" > "diagnosis_foamToVTK_${{set_name}}.log" 2>&1 || true
                ;;
            *[Cc]ells|*[Cc]ell)
                if printf '%s\\n' "$foam_help" | grep -q -- '-cellSet'; then
                    foamToVTK -cellSet "$set_name" > "diagnosis_foamToVTK_${{set_name}}.log" 2>&1 || true
                fi
                ;;
        esac
    done
fi
"""
    lines.extend(
        [
            f"{run_command} > {shlex.quote(check_log)} 2>&1",
            "checkmesh_status=$?",
            "set -e",
            'printf "checkMesh exit status: %s\\n" "$checkmesh_status"',
            f"{in_openfoam(foam_help_command)} > {shlex.quote(foam_help)} 2>&1 || true",
            f"cat {shlex.quote(foam_help)}",
            f"{in_openfoam(set_conversion_script)} || true",
            f"printf 'find %s -newer log.checkMesh -type f | head -200\\n' \"$PWD\" "
            f"> {shlex.quote(new_files)}",
            f"find \"$PWD\" -newer \"$PWD/log.checkMesh\" -type f | head -200 "
            f">> {shlex.quote(new_files)} || true",
            f"cat {shlex.quote(new_files)}",
            f": > {shlex.quote(file_list)}",
            f"for created_dir in postProcessing constant/polyMesh/sets VTK; do "
            f"if [ -d \"$created_dir\" ]; then find \"$created_dir\" -type f "
            f"-newer {shlex.quote(started_marker)} -print0 "
            f">> {shlex.quote(file_list)}; fi; done",
            f"if [ -s {shlex.quote(file_list)} ]; then "
            f"{tar_command(set_tar, file_list, null_input=True)}; "
            "else echo 'No files created under postProcessing, polyMesh/sets, or VTK' >&2; "
            "exit 2; fi",
            f"find . \\( -name nSurfaceLayers -o -name thickness "
            f"-o -name thicknessFraction \\) -type f -print | sort "
            f"> {shlex.quote(field_list)}",
            f"printf 'find %s \\\\( -name nSurfaceLayers -o -name thickness "
            f"-o -name thicknessFraction \\\\) -type f\\n' \"$PWD\" "
            f"> {shlex.quote(manifest)}",
            f"cat {shlex.quote(field_list)} >> {shlex.quote(manifest)}",
            f"if [ -s {shlex.quote(field_list)} ]; then "
            f"{tar_command(field_tar, field_list)}; "
            "else grep -m1 -E 'Exec +: +snappyHexMesh' log.snappyHexMesh "
            f"> {shlex.quote(snappy_command)} || "
            f"printf 'snappyHexMesh command unavailable in log.snappyHexMesh\\n' "
            f"> {shlex.quote(snappy_command)}; fi",
            f"grep -E '^[[:space:]]*writeFlags' "
            f"{shlex.quote('system/snappyHexMeshDict')} || echo 'writeFlags not set'",
            f"cat {shlex.quote(manifest)}",
            f"if [ -s {shlex.quote(snappy_command)} ]; then cat {shlex.quote(snappy_command)}; fi",
        ]
    )
    return "\n".join(lines) + "\n"


def _remote_plan(
    config: ClusterConfig,
    case_paths: dict[str, str],
) -> list[tuple[str, str]]:
    actions = []
    for variant in VARIANTS:
        case_dir = case_paths[variant]
        script_name = f"diagnose_{variant}.slurm"
        remote_script = str(PurePosixPath(case_dir) / script_name)
        script = _diagnostic_script(config, variant, case_dir)
        actions.extend(
            [
                (variant, f"test -d {shlex.quote(case_dir + '/constant/polyMesh')} "
                 f"&& ls {shlex.quote(case_dir)}"),
                (variant, f"UPLOAD generated SLURM script to {shlex.quote(remote_script)}"),
                (variant, script),
                (variant, f"cd {shlex.quote(case_dir)} && sbatch {shlex.quote(script_name)}"),
            ]
        )
        for filename in (
            "log.checkMesh",
            "log.snappyHexMesh",
            f"diagnosis_checkMesh_{variant}.log",
            f"diagnosis_sets_{variant}.tar.gz",
            f"diagnosis_fields_{variant}.txt",
            f"diagnosis_new_files_{variant}.txt",
            f"diagnosis_foamToVTK_help_{variant}.txt",
            f"diagnosis_fields_{variant}.tar.gz",
        ):
            actions.append((variant, f"SFTP GET {shlex.quote(case_dir + '/' + filename)}"))
        actions.append(
            (
                variant,
                f"SFTP GET IF PRESENT "
                f"{shlex.quote(case_dir + '/diagnosis_snappy_command_' + variant + '.txt')}",
            )
        )
    return actions


def _fetch_single(runner: ClusterRunner, remote_path: str, local_path: Path) -> None:
    if not runner.download_dir(remote_path, str(local_path)):
        raise RuntimeError(f"Could not fetch remote file {remote_path}.")


def _connect(config: ClusterConfig) -> ClusterRunner:
    try:
        password = os.environ["OPENFOAM_CLUSTER_PASSWORD"]
    except KeyError:
        password = getpass.getpass("Cluster password: ")
    config.ssh_key_path = ""
    config.ssh_password = password
    runner = ClusterRunner(config)
    if not runner.check_connectivity():
        raise ConnectionError("Could not authenticate to the configured mesh cluster.")
    return runner


def _run_remote_jobs(
    runner: ClusterRunner,
    config: ClusterConfig,
    case_paths: dict[str, str],
    work_dir: Path,
) -> dict[str, dict[str, Path]]:
    artifacts: dict[str, dict[str, Path]] = {}
    for variant in VARIANTS:
        case_dir = case_paths[variant]
        local_dir = work_dir / variant
        local_dir.mkdir(parents=True, exist_ok=True)
        artifacts[variant] = {}
        for filename in ("log.checkMesh", "log.snappyHexMesh"):
            target = local_dir / filename
            _fetch_single(
                runner,
                str(PurePosixPath(case_dir) / filename),
                target,
            )
            artifacts[variant][filename] = target

    for variant in VARIANTS:
        case_dir = case_paths[variant]
        script_name = f"diagnose_{variant}.slurm"
        remote_script = str(PurePosixPath(case_dir) / script_name)
        script = _diagnostic_script(config, variant, case_dir)
        encoded = base64.b64encode(script.encode("utf-8")).decode("ascii")
        upload_command = (
            f"printf %s {shlex.quote(encoded)} | base64 -d > "
            f"{shlex.quote(remote_script)} && chmod 700 {shlex.quote(remote_script)}"
        )
        uploaded = runner.run_remote(upload_command, timeout=30)
        if uploaded.returncode != 0:
            raise RuntimeError(f"Could not install the diagnostic SLURM script for {variant}.")
        job_id = runner.submit_job(case_dir, script_name)
        if not job_id:
            raise RuntimeError(f"Could not submit the {variant} checkMesh diagnostic job.")
        if not runner.wait_for_job(job_id, phase_name=f"{variant} checkMesh diagnostic"):
            raise RuntimeError(f"The {variant} checkMesh diagnostic job did not complete.")

        local_dir = work_dir / variant
        for filename in (
            f"diagnosis_checkMesh_{variant}.log",
            f"diagnosis_sets_{variant}.tar.gz",
            f"diagnosis_fields_{variant}.txt",
            f"diagnosis_new_files_{variant}.txt",
            f"diagnosis_foamToVTK_help_{variant}.txt",
        ):
            target = local_dir / filename
            _fetch_single(runner, str(PurePosixPath(case_dir) / filename), target)
            artifacts[variant][filename] = target
        snappy_command = f"diagnosis_snappy_command_{variant}.txt"
        remote_snappy_command = str(PurePosixPath(case_dir) / snappy_command)
        if runner.run_remote(
            f"test -f {shlex.quote(remote_snappy_command)}",
            timeout=30,
        ).returncode == 0:
            target = local_dir / snappy_command
            _fetch_single(runner, remote_snappy_command, target)
            artifacts[variant][snappy_command] = target
        fields_tar = f"diagnosis_fields_{variant}.tar.gz"
        remote_fields_tar = str(PurePosixPath(case_dir) / fields_tar)
        has_fields = runner.run_remote(
            f"test -f {shlex.quote(remote_fields_tar)}",
            timeout=30,
        )
        if has_fields.returncode == 0:
            target = local_dir / fields_tar
            _fetch_single(runner, remote_fields_tar, target)
            artifacts[variant][fields_tar] = target
    return artifacts


def _variant_diagnosis(
    variant: str,
    case_dir: Path,
    artifact_dir: Path,
    surface_path: Path,
    root_path: Path | None,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], dict[str, Any]]:
    surface_mesh = _load_mesh(surface_path)
    profiles = _wing_profiles(surface_mesh)
    edges = _nonmanifold_edges(surface_mesh, root_path)
    set_archive = artifact_dir / f"diagnosis_sets_{variant}.tar.gz"
    extracted_sets = artifact_dir / "sets"
    _safe_extract(set_archive, extracted_sets)
    set_files = sorted(
        path for path in extracted_sets.rglob("*.vtk")
        if re.search(r"(?:Faces|Cells)$", path.stem, re.IGNORECASE)
    )
    if not set_files:
        raise FileNotFoundError(
            f"No checkMesh face/cell VTK sets were found in {set_archive}."
        )
    metrics = _checkmesh_metrics(artifact_dir / f"diagnosis_checkMesh_{variant}.log")
    metrics["foam_valid"] = _foam_valid(case_dir / "log.checkMesh")
    metrics["strict_valid"] = _saved_strict_valid(case_dir.parent / "summary.csv", variant)
    fields_dir = artifact_dir / "fields"
    field_tar = artifact_dir / f"diagnosis_fields_{variant}.tar.gz"
    if field_tar.is_file():
        _safe_extract(field_tar, fields_dir)
        layers = _layer_statistics(case_dir, fields_dir, surface_mesh, profiles)
    else:
        manifest_path = artifact_dir / f"diagnosis_fields_{variant}.txt"
        manifest = manifest_path.read_text(encoding="utf-8", errors="replace").strip()
        layers = {
            "error": "nSurfaceLayers/thickness fields are absent",
            "time_dirs": sorted({
                Path(line.strip().removeprefix("./")).parent.as_posix()
                for line in manifest.splitlines()
                if line.strip() and not line.lstrip().startswith("find ")
            }),
        }
    layers["snappy_overwrite"] = _snappy_overwrite(
        artifact_dir / "log.snappyHexMesh"
    )
    layers["write_flags"] = _write_flags(case_dir)
    centroids_by_set = {
        path.stem: _vtk_set_centroids(path)
        for path in set_files
    }
    edge_counts = _edge_region_counts(centroids_by_set, surface_mesh, profiles)
    edge_locations = _edge_locations(edges, surface_mesh, profiles)
    rows, centroids_by_set = _set_rows(
        variant,
        centroids_by_set,
        surface_mesh,
        profiles,
        metrics,
        layers,
        len(edges),
        edge_counts,
        edge_locations,
    )
    if not rows:
        raise ValueError(f"No centroids were parsed from checkMesh sets in {set_archive}.")
    return rows, centroids_by_set, layers


def _print_table(rows: list[dict[str, Any]], layer_results: dict[str, dict[str, Any]]) -> None:
    headers = (
        "Variant", "Set", "Count", "Centroid xyz (m)", "Failed checks",
        "Overwrite", "Severe ortho faces", "Skew faces", "Max ortho", "Max skew",
        "LE%", "TE%", "Tip%", "Root%",
        "Interior%", "Layers <10/<15/<20", "Layer failures by region",
        "STL-edge overlap", "Nonmanifold STL edge locations",
    )
    print(" | ".join(headers))
    print("-" * 170)
    print("Region flags overlap; interior means none of LE, TE, tip, or root applies.")
    for row in rows:
        count = row.get("element_count", 0) or 0
        centroid_values = [
            row.get(f"centroid_{axis}_m") for axis in "xyz"
        ]
        centroid = ",".join(
            "NA" if value is None else f"{value:.5g}"
            for value in centroid_values
        )
        shares = [
            f"{100 * row.get(f'{region}_share', 0):.1f}%"
            for region in REGIONS
        ]
        layer_data = layer_results[row["variant"]]
        thresholds = layer_data.get("region_thresholds", {})
        layer_counts = "/".join(
            str(thresholds.get(str(threshold), {}).get("total", "NA"))
            for threshold in (10, 15, 20)
        )
        layer_regions = json.dumps(
            {
                threshold: thresholds.get(str(threshold), {})
                for threshold in (10, 15, 20)
            },
            sort_keys=True,
        )
        edge_overlap = json.dumps(row.get("edge_region_counts", {}), sort_keys=True)
        edge_locations = json.dumps(row.get("stl_edge_locations", []), sort_keys=True)
        print(
            f"{row['variant']} | {row['set_name']} | {count} | {centroid} | "
            f"{row.get('checkmesh_failed_checks', 'NA')} | "
            f"{row.get('snappy_overwrite', 'NA')} | "
            f"{row.get('severely_non_ortho_faces', 'NA')} | "
            f"{row.get('highly_skew_faces', 'NA')} | "
            f"{row.get('max_non_ortho', 'NA')} | {row.get('max_skewness', 'NA')} | "
            + " | ".join(shares)
            + f" | {layer_counts} | {layer_regions} | {edge_overlap} | {edge_locations}"
        )
    for variant in VARIANTS:
        layers = layer_results[variant]
        if layers.get("error"):
            print(
                f"{variant} layer fields: {layers['error']}; "
                f"snappy -overwrite={layers.get('snappy_overwrite')}; "
                f"writeFlags {layers['write_flags']}"
            )
        else:
            heights = [
                layers.get("first_layer_min_um"),
                layers.get("first_layer_median_um"),
                layers.get("first_layer_p90_um"),
            ]
            height_text = "/".join(
                "NA" if value is None else f"{value:.3f}"
                for value in heights
            )
            print(
                f"{variant} layer fields: directories={layers['time_dirs']}, "
                f"selected={layers['selected_time_dir']}, "
                f"snappy -overwrite={layers.get('snappy_overwrite')}, "
                f"first-cell um min/median/p90={height_text}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--v0-case")
    parser.add_argument("--v1-case")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    from multi_fidelity_campaign import DEFAULT_CLUSTER_CONFIG

    config = ClusterConfig(**DEFAULT_CLUSTER_CONFIG)
    config.node_list = "hpc-core-14"
    case_paths, sources = resolve_case_directories(
        args.summary,
        config.remote_base_dir,
        {"V0": args.v0_case, "V1": args.v1_case},
    )
    for variant in VARIANTS:
        print(f"{variant} case source: {sources[variant]}")

    if args.dry_run:
        for variant, command in _remote_plan(config, case_paths):
            print(f"{variant}: {command}")
        return

    runner = _connect(config)
    for variant in VARIANTS:
        case_dir = case_paths[variant]
        check_command = (
            f"test -d {shlex.quote(case_dir + '/constant/polyMesh')} "
            f"&& ls {shlex.quote(case_dir)}"
        )
        checked = runner.run_remote(check_command, timeout=30)
        if checked.returncode != 0:
            raise FileNotFoundError(
                f"Remote mesh is missing or inaccessible at {case_dir}/constant/polyMesh."
            )

    with tempfile.TemporaryDirectory(prefix="diagnose-v1-mesh-") as temp_name:
        work_dir = Path(temp_name)
        _run_remote_jobs(runner, config, case_paths, work_dir)
        for variant in VARIANTS:
            artifacts = work_dir / variant
            print(f"{variant} find <case> -newer log.checkMesh -type f | head -200:")
            print(
                (artifacts / f"diagnosis_new_files_{variant}.txt").read_text(
                    encoding="utf-8", errors="replace"
                )
            )
            print(f"{variant} foamToVTK -help:")
            print(
                (artifacts / f"diagnosis_foamToVTK_help_{variant}.txt").read_text(
                    encoding="utf-8", errors="replace"
                )
            )
            print(f"{variant} layer-field find output:")
            print(
                (artifacts / f"diagnosis_fields_{variant}.txt").read_text(
                    encoding="utf-8", errors="replace"
                )
            )
            snappy_command_path = artifacts / f"diagnosis_snappy_command_{variant}.txt"
            if snappy_command_path.is_file():
                print(f"{variant} snappy command used (no layer fields found):")
                print(snappy_command_path.read_text(encoding="utf-8", errors="replace"))
        all_rows = []
        layer_results = {}
        for variant in VARIANTS:
            local_case = args.summary.parent / variant
            surface_path = local_case / "constant" / "triSurface" / "wing_surface.stl"
            root_path = local_case / "constant" / "triSurface" / "wing_root.stl"
            if not surface_path.is_file():
                raise FileNotFoundError(f"Missing local wing_surface STL: {surface_path}")
            rows, _, layers = _variant_diagnosis(
                variant,
                local_case,
                work_dir / variant,
                surface_path,
                root_path if root_path.is_file() else None,
            )
            all_rows.extend(rows)
            layer_results[variant] = layers
        output_path = args.summary.parent / "diagnosis.csv"
        _print_saved_sweep_rows(args.summary)
        for variant in VARIANTS:
            artifacts = work_dir / variant
            check_metrics = _checkmesh_metrics(
                artifacts / f"diagnosis_checkMesh_{variant}.log"
            )
            print(f"{variant} checkMesh: {check_metrics}")
            print(
                f"{variant} failed check names: "
                f"{check_metrics['failed_check_names'] or 'NA (no named failure lines)'}"
            )
            snappy_path = artifacts / "log.snappyHexMesh"
            print(f"{variant} layer iterations: {_layer_iteration_report(snappy_path)}")
            print(f"{variant} final patch table:")
            print("\n".join(_final_patch_table(snappy_path)) or "not found")
        _print_layer_and_quality_controls(
            args.summary.parent / "V1" / "system" / "snappyHexMeshDict"
        )
        write_diagnosis_csv(output_path, all_rows)
        _print_table(all_rows, layer_results)
        print(f"CSV: {output_path}")


if __name__ == "__main__":
    main()
