"""Measure first-cell height from a case's polyMesh without OpenFOAM.

The case is read-only. CSV/VTK outputs are written to the required --output-dir, outside
the case directory. Mesh face normals are oriented from the patch face toward
the owner cell before evaluating h1 = 2 * n dot (cell centre - face centre).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
import re
from pathlib import Path
from typing import Any, Iterator

import numpy as np


_NUMBER = re.compile(rb"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_FACE = re.compile(rb"(\d+)\s*\(([^()]*)\)")
_HEADER = re.compile(rb"FoamFile\s*\{")


def _read_mesh_file(mesh_dir: Path, name: str) -> tuple[bytes, dict[str, Any], bytes]:
    path = mesh_dir / name
    if not path.is_file():
        path = mesh_dir / (name + ".gz")
    if not path.is_file():
        raise FileNotFoundError(f"Missing polyMesh/{name}[.gz] in {mesh_dir}")

    data = gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()
    header_match = _HEADER.search(data)
    if not header_match:
        raise ValueError(f"{path.name}: FoamFile header not found")
    opening = data.find(b"{", header_match.start())
    depth = 0
    header_end = -1
    for index in range(opening, len(data)):
        if data[index:index + 1] == b"{":
            depth += 1
        elif data[index:index + 1] == b"}":
            depth -= 1
            if depth == 0:
                header_end = index + 1
                break
    if header_end < 0:
        raise ValueError(f"{path.name}: incomplete FoamFile header")
    header = data[header_match.start():header_end]
    format_match = re.search(rb"\bformat\s+(ascii|binary)\s*;", header)
    if not format_match:
        raise ValueError(f"{path.name}: format is missing from FoamFile header")
    arch_match = re.search(rb'\barch\s+"([^"]+)"', header)
    arch = arch_match.group(1).decode("ascii") if arch_match else ""
    label_match = re.search(r"label=(32|64)", arch)
    scalar_match = re.search(r"scalar=(32|64)", arch)
    label_size = int(label_match.group(1)) // 8 if label_match else 4
    scalar_size = int(scalar_match.group(1)) // 8 if scalar_match else 8
    endian = "<" if "LSB" in arch else ">"

    cursor = header_end
    while cursor < len(data):
        while cursor < len(data) and data[cursor] in b" \t\r\n":
            cursor += 1
        if data[cursor:cursor + 2] == b"//":
            newline = data.find(b"\n", cursor)
            cursor = len(data) if newline < 0 else newline + 1
            continue
        if data[cursor:cursor + 2] == b"/*":
            closing = data.find(b"*/", cursor + 2)
            if closing < 0:
                raise ValueError(f"{path.name}: unterminated comment after FoamFile header")
            cursor = closing + 2
            continue
        break
    tail = data[cursor:]
    list_match = re.match(rb"(\d+)\s*\(", tail)
    if not list_match:
        raise ValueError(f"{path.name}: list count or opening parenthesis not found")
    count = int(list_match.group(1))
    payload_start = list_match.end()
    if tail[payload_start:payload_start + 2] == b"\r\n":
        payload_start += 2
    elif tail[payload_start:payload_start + 1] == b"\n":
        payload_start += 1
    else:
        raise ValueError(f"{path.name}: expected a line break after opening parenthesis")
    return data, {
        "format": format_match.group(1).decode("ascii"),
        "label_size": label_size,
        "scalar_size": scalar_size,
        "endian": endian,
        "count": count,
    }, tail[payload_start:]


def _numpy_dtype(kind: str, size: int, endian: str) -> np.dtype:
    if kind == "label":
        return np.dtype(endian + ("i4" if size == 4 else "i8"))
    return np.dtype(endian + ("f4" if size == 4 else "f8"))


def _read_numeric_list(mesh_dir: Path, name: str, components: int = 1) -> np.ndarray:
    _data, info, payload = _read_mesh_file(mesh_dir, name)
    count = info["count"] * components
    if info["format"] == "binary":
        dtype = _numpy_dtype(
            "scalar" if name == "points" else "label",
            info["scalar_size"] if name == "points" else info["label_size"],
            info["endian"],
        )
        values = np.frombuffer(payload, dtype=dtype, count=count)
    else:
        values = np.fromiter(
            (float(match.group()) for match in _NUMBER.finditer(payload)),
            dtype=np.float64,
            count=count,
        )
    if values.size != count:
        raise ValueError(f"polyMesh/{name}: expected {count} values, read {values.size}")
    if name == "points":
        return np.asarray(values, dtype=np.float64).reshape((-1, 3))
    return np.asarray(values, dtype=np.int64)


def _iter_face_rows(mesh_dir: Path) -> Iterator[tuple[int, list[int]]]:
    _data, info, payload = _read_mesh_file(mesh_dir, "faces")
    faces_read = 0
    if info["format"] == "ascii":
        face_index = 0
        for match in _FACE.finditer(payload):
            expected = int(match.group(1))
            vertices = np.fromstring(match.group(2).decode("ascii"), sep=" ", dtype=np.int64)
            if vertices.size != expected:
                raise ValueError(f"polyMesh/faces face {face_index}: vertex count mismatch")
            faces_read += 1
            yield face_index, vertices.tolist()
            face_index += 1
    else:
        width = info["label_size"]
        dtype = _numpy_dtype("label", width, info["endian"])
        offset = 0
        for face_index in range(info["count"]):
            if offset + width > len(payload):
                raise ValueError(f"polyMesh/faces: truncated binary face {face_index}")
            n_vertices = int(np.frombuffer(payload, dtype=dtype, count=1, offset=offset)[0])
            offset += width
            end = offset + n_vertices * width
            if end > len(payload):
                raise ValueError(f"polyMesh/faces: truncated vertex list for face {face_index}")
            vertices = np.frombuffer(payload, dtype=dtype, count=n_vertices, offset=offset)
            offset = end
            faces_read += 1
            yield face_index, vertices.astype(np.int64, copy=False).tolist()
    if faces_read != info["count"]:
        raise ValueError(f"polyMesh/faces: expected {info['count']} faces, read {faces_read}")


def _patch_range(mesh_dir: Path, patch: str) -> tuple[int, int]:
    _, _, payload = _read_mesh_file(mesh_dir, "boundary")
    text = payload.decode("utf-8", errors="replace")
    match = re.search(
        rf"(?m)^\s*{re.escape(patch)}\s*\{{(?P<body>[^}}]*)\}}",
        text,
    )
    if not match:
        raise ValueError(f"Patch {patch!r} was not found in polyMesh/boundary")
    start = re.search(r"\bstartFace\s+(\d+)\s*;", match.group("body"))
    count = re.search(r"\bnFaces\s+(\d+)\s*;", match.group("body"))
    if not start or not count:
        raise ValueError(f"Patch {patch!r} is missing startFace or nFaces")
    return int(start.group(1)), int(count.group(1))


def _face_geometry(vertices: np.ndarray, reference: np.ndarray):
    p0 = vertices[:, 0, :]
    area_vector = np.zeros((len(vertices), 3), dtype=np.float64)
    face_area = np.zeros(len(vertices), dtype=np.float64)
    cell_volume = np.zeros(len(vertices), dtype=np.float64)
    cell_moment = np.zeros_like(area_vector)

    for index in range(1, vertices.shape[1] - 1):
        a = vertices[:, index, :]
        b = vertices[:, index + 1, :]
        cross = np.cross(a - p0, b - p0)
        area_vector += cross * 0.5
        triangle_area = np.linalg.norm(cross, axis=1) * 0.5
        face_area += triangle_area

        ra = p0 - reference
        rb = a - reference
        rc = b - reference
        signed_volume = np.einsum("ij,ij->i", ra, np.cross(rb, rc)) / 6.0
        cell_volume += signed_volume
        cell_moment += (
            (reference + p0 + a + b) / 4.0
        ) * signed_volume[:, None]

    if np.any(face_area <= 0):
        raise ValueError("polyMesh contains a zero-area face")
    if vertices.shape[1] == 3:
        face_center = np.mean(vertices, axis=1)
    else:
        point_average = np.mean(vertices, axis=1)
        summed_area = np.zeros_like(area_vector)
        for index in range(vertices.shape[1]):
            current = vertices[:, index, :]
            following = vertices[:, (index + 1) % vertices.shape[1], :]
            summed_area += np.cross(following - current, point_average - current)
        summed_magnitude = np.linalg.norm(summed_area, axis=1)
        normal = np.zeros_like(summed_area)
        nonzero = summed_magnitude > np.finfo(np.float64).tiny
        normal[nonzero] = summed_area[nonzero] / summed_magnitude[nonzero, None]
        area_weight = np.zeros(len(vertices), dtype=np.float64)
        weighted_center = np.zeros_like(area_vector)
        for index in range(vertices.shape[1]):
            current = vertices[:, index, :]
            following = vertices[:, (index + 1) % vertices.shape[1], :]
            triangle_area = np.einsum(
                "ij,ij->i",
                np.cross(following - current, point_average - current),
                normal,
            )
            area_weight += triangle_area
            weighted_center += (
                current + following + point_average
            ) * triangle_area[:, None]
        face_center = point_average.copy()
        valid = area_weight > np.finfo(np.float64).tiny
        face_center[valid] = weighted_center[valid] / (3.0 * area_weight[valid, None])
    return area_vector, face_center, cell_volume, cell_moment


def _stats(values: np.ndarray, target_um: float, yplus_at_target: float) -> dict[str, Any]:
    if values.size == 0:
        return {"count": 0}
    percentiles = np.percentile(values, [5, 50, 90, 99, 100])
    return {
        "count": int(values.size),
        "p5_um": float(percentiles[0]),
        "p50_um": float(percentiles[1]),
        "p90_um": float(percentiles[2]),
        "p99_um": float(percentiles[3]),
        "max_um": float(percentiles[4]),
        "fraction_le_2x": float(np.mean(values <= 2 * target_um)),
        "fraction_le_3x": float(np.mean(values <= 3 * target_um)),
        "fraction_le_5x": float(np.mean(values <= 5 * target_um)),
        "fraction_le_10x": float(np.mean(values <= 10 * target_um)),
        "yplus_p50": float(np.percentile(values / target_um * yplus_at_target, 50)),
        "yplus_p90": float(np.percentile(values / target_um * yplus_at_target, 90)),
    }


def _bin_stats(
    coordinate: np.ndarray,
    values: np.ndarray,
    target_um: float,
    yplus_at_target: float,
) -> list[dict[str, Any]]:
    low, high = float(np.min(coordinate)), float(np.max(coordinate))
    indices = _bin_indices(coordinate)
    return [
        {
            "bin": index,
            "range": (low + (high - low) * index / 10, low + (high - low) * (index + 1) / 10),
            **_stats(values[indices == index], target_um, yplus_at_target),
        }
        for index in range(10)
    ]


def _bin_indices(coordinate: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Map coordinates to equal-width bins, matching the chordwise/spanwise reports."""
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    coordinate = np.asarray(coordinate, dtype=np.float64)
    if coordinate.size == 0:
        return np.empty(0, dtype=np.int64)
    low, high = float(np.min(coordinate)), float(np.max(coordinate))
    if math.isclose(low, high):
        return np.zeros(coordinate.size, dtype=np.int64)
    return np.clip(
        ((coordinate - low) / (high - low) * n_bins).astype(np.int64),
        0,
        n_bins - 1,
    )


def analyze_case(
    case_dir: Path,
    patch: str = "wing_surface",
    target_um: float = 13.6,
    yplus_at_target: float = 1.0,
) -> dict[str, Any]:
    """Return per-face h1 and aggregate bins from the case's reconstructed polyMesh."""
    if target_um <= 0 or yplus_at_target <= 0:
        raise ValueError("target_um and yplus_at_target must be positive")
    mesh_dir = Path(case_dir) / "constant" / "polyMesh"
    if not mesh_dir.is_dir():
        raise FileNotFoundError(f"constant/polyMesh not found in {case_dir}")

    points = _read_numeric_list(mesh_dir, "points", components=3)
    owner = _read_numeric_list(mesh_dir, "owner")
    neighbour = _read_numeric_list(mesh_dir, "neighbour")
    face_start, face_count = _patch_range(mesh_dir, patch)
    if face_start + face_count > owner.size:
        raise ValueError(f"Patch {patch!r} face range exceeds the owner list")
    n_cells = int(max(owner.max(initial=0), neighbour.max(initial=0))) + 1
    volumes = np.zeros(n_cells, dtype=np.float64)
    moments = np.zeros((n_cells, 3), dtype=np.float64)
    reference = np.mean(points, axis=0)

    patch_records = []
    row_batch = []
    index_batch = []

    def process_batch() -> None:
        if not row_batch:
            return
        lengths = np.asarray([len(row) for row in row_batch], dtype=np.int64)
        face_ids = np.asarray(index_batch, dtype=np.int64)
        for length in np.unique(lengths):
            positions = np.flatnonzero(lengths == length)
            ids = np.asarray([row_batch[i] for i in positions], dtype=np.int64)
            vertices = points[ids]
            area_vector, centers, face_volumes, face_moments = _face_geometry(vertices, reference)
            owner_ids = owner[face_ids[positions]]
            np.add.at(volumes, owner_ids, face_volumes)
            for axis in range(3):
                np.add.at(moments[:, axis], owner_ids, face_moments[:, axis])

            neighbor_positions = face_ids[positions] < neighbour.size
            if np.any(neighbor_positions):
                nids = neighbour[face_ids[positions][neighbor_positions]]
                np.add.at(volumes, nids, -face_volumes[neighbor_positions])
                for axis in range(3):
                    np.add.at(moments[:, axis], nids, -face_moments[neighbor_positions, axis])

            selected = (
                (face_ids[positions] >= face_start)
                & (face_ids[positions] < face_start + face_count)
            )
            for local_index in np.flatnonzero(selected):
                patch_records.append(
                    (
                        int(face_ids[positions[local_index]]),
                        ids[local_index].copy(),
                        centers[local_index].copy(),
                        area_vector[local_index].copy(),
                        int(owner_ids[local_index]),
                    )
                )
        row_batch.clear()
        index_batch.clear()

    for face_index, row in _iter_face_rows(mesh_dir):
        row_batch.append(row)
        index_batch.append(face_index)
        if len(row_batch) >= 30000:
            process_batch()
    process_batch()

    if not patch_records:
        raise ValueError(f"Patch {patch!r} has no faces")
    valid_cells = np.abs(volumes) > np.finfo(np.float64).eps
    cell_centers = np.full_like(moments, np.nan)
    cell_centers[valid_cells] = moments[valid_cells] / volumes[valid_cells, None]
    patch_records.sort(key=lambda record: record[0])

    face_vertices = [record[1] for record in patch_records]
    face_centers = np.asarray([record[2] for record in patch_records])
    area_vectors = np.asarray([record[3] for record in patch_records])
    owner_ids = np.asarray([record[4] for record in patch_records], dtype=np.int64)
    unit_normals = -area_vectors / np.linalg.norm(area_vectors, axis=1)[:, None]
    offsets = cell_centers[owner_ids] - face_centers
    projection = np.einsum("ij,ij->i", unit_normals, offsets)
    flip = projection < 0
    unit_normals[flip] *= -1.0
    projection[flip] *= -1.0
    h1_um = projection * 2.0e6
    if np.any(~np.isfinite(h1_um)) or np.any(h1_um <= 0):
        raise ValueError(f"Computed {int(np.sum(~np.isfinite(h1_um) | (h1_um <= 0)))} invalid h1 values")

    bbox_min = np.min(face_centers, axis=0)
    bbox_max = np.max(face_centers, axis=0)
    x_span = bbox_max[0] - bbox_min[0]
    y_span = bbox_max[1] - bbox_min[1]
    chordwise_xc = (
        np.zeros(face_centers.shape[0])
        if math.isclose(float(x_span), 0.0)
        else (face_centers[:, 0] - bbox_min[0]) / x_span
    )
    spanwise_fraction = (
        np.zeros(face_centers.shape[0])
        if math.isclose(float(y_span), 0.0)
        else (face_centers[:, 1] - bbox_min[1]) / y_span
    )
    return {
        "case_dir": Path(case_dir),
        "patch": patch,
        "target_um": target_um,
        "yplus_at_target": yplus_at_target,
        "face_centers": face_centers,
        "face_vertices": face_vertices,
        "h1_um": h1_um,
        "overall": _stats(h1_um, target_um, yplus_at_target),
        "chordwise": _bin_stats(chordwise_xc, h1_um, target_um, yplus_at_target),
        "spanwise": _bin_stats(spanwise_fraction, h1_um, target_um, yplus_at_target),
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "label_size": _read_mesh_file(mesh_dir, "owner")[1]["label_size"],
    }


_NON_ORTHO_THRESHOLDS = (60, 65, 70, 80)


def _non_ortho_stats(values: np.ndarray) -> dict[str, Any]:
    if values.size == 0:
        return {
            "count": 0,
            "mean_deg": None,
            "max_deg": None,
            **{f"count_gt_{threshold}": 0 for threshold in _NON_ORTHO_THRESHOLDS},
        }
    return {
        "count": int(values.size),
        "mean_deg": float(np.mean(values)),
        "max_deg": float(np.max(values)),
        **{
            f"count_gt_{threshold}": int(np.count_nonzero(values > threshold))
            for threshold in _NON_ORTHO_THRESHOLDS
        },
    }


def _face_skewness(
    vertices: np.ndarray,
    centers: np.ndarray,
    area_vectors: np.ndarray,
    owner_centers: np.ndarray,
    neighbour_centers: np.ndarray | None = None,
) -> np.ndarray:
    root_vsmall = math.sqrt(np.finfo(np.float64).tiny)
    centre_to_face = centers - owner_centers
    if neighbour_centers is None:
        area_magnitude = np.linalg.norm(area_vectors, axis=1)
        if np.any(area_magnitude <= 0):
            raise ValueError("polyMesh contains a zero-area boundary face")
        normal = area_vectors / (area_magnitude[:, None] + root_vsmall)
        delta = normal * np.einsum("ij,ij->i", normal, centre_to_face)[:, None]
        normalization = 0.4 * np.linalg.norm(delta, axis=1) + root_vsmall
    else:
        delta = neighbour_centers - owner_centers
        if np.any(np.linalg.norm(delta, axis=1) <= 0):
            raise ValueError("polyMesh contains coincident cell centres")
        normalization = 0.2 * np.linalg.norm(delta, axis=1) + root_vsmall

    denominator = np.einsum("ij,ij->i", area_vectors, delta) + root_vsmall
    skewness_vector = centre_to_face - (
        np.einsum("ij,ij->i", area_vectors, centre_to_face) / denominator
    )[:, None] * delta
    skewness_magnitude = np.linalg.norm(skewness_vector, axis=1)
    skewness_direction = skewness_vector / (
        skewness_magnitude[:, None] + root_vsmall
    )
    edge_distance = np.max(
        np.abs(
            np.einsum(
                "ij,ikj->ik",
                skewness_direction,
                vertices - centers[:, None, :],
            )
        ),
        axis=1,
    )
    normalization = np.maximum(normalization, edge_distance)
    values = skewness_magnitude / normalization
    if np.any(~np.isfinite(values)):
        raise ValueError("Computed a non-finite face skewness")
    return values


def _non_ortho_bins(coordinates: np.ndarray, angles: np.ndarray) -> list[dict[str, Any]]:
    indices = np.clip((coordinates * 10).astype(np.int64), 0, 9)
    return [
        {
            "bin": index,
            "range": (index / 10.0, (index + 1) / 10.0),
            **_non_ortho_stats(angles[indices == index]),
        }
        for index in range(10)
    ]


def analyze_mesh_quality(case_dir: Path, patch: str = "wing_surface") -> dict[str, Any]:
    """Measure all internal-face non-orthogonality using polyMesh geometry only.

    The aggregate covers every internal face. Bins and per-face outputs are
    limited to internal faces adjacent to cells on the selected boundary patch.
    """
    mesh_dir = Path(case_dir) / "constant" / "polyMesh"
    if not mesh_dir.is_dir():
        raise FileNotFoundError(f"constant/polyMesh not found in {case_dir}")

    points = _read_numeric_list(mesh_dir, "points", components=3)
    owner = _read_numeric_list(mesh_dir, "owner")
    neighbour = _read_numeric_list(mesh_dir, "neighbour")
    if neighbour.size > owner.size:
        raise ValueError("polyMesh/neighbour contains more faces than polyMesh/owner")
    face_start, face_count = _patch_range(mesh_dir, patch)
    if face_start + face_count > owner.size:
        raise ValueError(f"Patch {patch!r} face range exceeds the owner list")

    n_cells = int(max(owner.max(initial=0), neighbour.max(initial=0))) + 1
    center_sums = np.zeros((n_cells, 3), dtype=np.float64)
    face_counts = np.zeros(n_cells, dtype=np.int64)
    patch_centers = np.empty((face_count, 3), dtype=np.float64)
    patch_centers_seen = np.zeros(face_count, dtype=bool)
    reference = np.mean(points, axis=0)
    row_batch: list[list[int]] = []
    index_batch: list[int] = []

    def process_reference_batch() -> None:
        if not row_batch:
            return
        lengths = np.asarray([len(row) for row in row_batch], dtype=np.int64)
        face_ids = np.asarray(index_batch, dtype=np.int64)
        for length in np.unique(lengths):
            positions = np.flatnonzero(lengths == length)
            point_ids = np.asarray([row_batch[i] for i in positions], dtype=np.int64)
            _, centers, _, _ = _face_geometry(points[point_ids], reference)
            face_indices = face_ids[positions]
            owner_ids = owner[face_indices]
            np.add.at(center_sums, owner_ids, centers)
            np.add.at(face_counts, owner_ids, 1)
            internal_positions = face_indices < neighbour.size
            if np.any(internal_positions):
                neighbour_ids = neighbour[face_indices[internal_positions]]
                np.add.at(center_sums, neighbour_ids, centers[internal_positions])
                np.add.at(face_counts, neighbour_ids, 1)
            patch_positions = np.flatnonzero(
                (face_indices >= face_start) & (face_indices < face_start + face_count)
            )
            if patch_positions.size:
                local_indices = face_indices[patch_positions] - face_start
                patch_centers[local_indices] = centers[patch_positions]
                patch_centers_seen[local_indices] = True
        row_batch.clear()
        index_batch.clear()

    for face_index, row in _iter_face_rows(mesh_dir):
        row_batch.append(row)
        index_batch.append(face_index)
        if len(row_batch) >= 30000:
            process_reference_batch()
    process_reference_batch()
    if np.any(face_counts == 0):
        raise ValueError("polyMesh contains cells with no incident faces")
    if not np.all(patch_centers_seen):
        raise ValueError(f"Could not compute all face centres for patch {patch!r}")
    cell_references = center_sums / face_counts[:, None]

    pyramid_volumes = np.zeros(n_cells, dtype=np.float64)
    weighted_centers = np.zeros((n_cells, 3), dtype=np.float64)
    row_batch = []
    index_batch = []

    def process_cell_batch() -> None:
        if not row_batch:
            return
        lengths = np.asarray([len(row) for row in row_batch], dtype=np.int64)
        face_ids = np.asarray(index_batch, dtype=np.int64)
        for length in np.unique(lengths):
            positions = np.flatnonzero(lengths == length)
            point_ids = np.asarray([row_batch[i] for i in positions], dtype=np.int64)
            face_indices = face_ids[positions]
            owner_ids = owner[face_indices]
            area_vectors, centers, _, _ = _face_geometry(points[point_ids], reference)
            owner_volume = np.einsum(
                "ij,ij->i", area_vectors, centers - cell_references[owner_ids]
            )
            owner_pyramid_center = (
                0.75 * centers + 0.25 * cell_references[owner_ids]
            )
            np.add.at(pyramid_volumes, owner_ids, owner_volume)
            np.add.at(weighted_centers, owner_ids, owner_volume[:, None] * owner_pyramid_center)

            internal_positions = face_indices < neighbour.size
            if np.any(internal_positions):
                neighbour_ids = neighbour[face_indices[internal_positions]]
                neighbour_centers = centers[internal_positions]
                neighbour_areas = area_vectors[internal_positions]
                neighbour_volume = np.einsum(
                    "ij,ij->i",
                    neighbour_areas,
                    cell_references[neighbour_ids] - neighbour_centers,
                )
                neighbour_pyramid_center = (
                    0.75 * neighbour_centers + 0.25 * cell_references[neighbour_ids]
                )
                np.add.at(pyramid_volumes, neighbour_ids, neighbour_volume)
                np.add.at(
                    weighted_centers,
                    neighbour_ids,
                    neighbour_volume[:, None] * neighbour_pyramid_center,
                )
        row_batch.clear()
        index_batch.clear()

    for face_index, row in _iter_face_rows(mesh_dir):
        row_batch.append(row)
        index_batch.append(face_index)
        if len(row_batch) >= 30000:
            process_cell_batch()
    process_cell_batch()

    valid_cells = np.isfinite(pyramid_volumes) & (pyramid_volumes != 0)
    cell_centers = cell_references.copy()
    cell_centers[valid_cells] = (
        weighted_centers[valid_cells] / pyramid_volumes[valid_cells, None]
    )
    surface_cells = np.zeros(n_cells, dtype=bool)
    surface_cells[owner[face_start:face_start + face_count]] = True

    patch_min = np.min(patch_centers, axis=0)
    patch_max = np.max(patch_centers, axis=0)
    x_span = float(patch_max[0] - patch_min[0])
    y_span = float(patch_max[1] - patch_min[1])

    sum_cosine = 0.0
    min_cosine = 1.0
    counts_above = {threshold: 0 for threshold in _NON_ORTHO_THRESHOLDS}
    skewness_count_above_four = 0
    max_skewness = 0.0
    adjacent_centers: list[np.ndarray] = []
    adjacent_angles: list[np.ndarray] = []
    adjacent_face_ids: list[np.ndarray] = []
    adjacent_face_vertices: list[list[int]] = []
    row_batch = []
    index_batch = []

    def process_angle_batch() -> None:
        nonlocal sum_cosine, min_cosine, skewness_count_above_four, max_skewness
        if not row_batch:
            return
        lengths = np.asarray([len(row) for row in row_batch], dtype=np.int64)
        face_ids = np.asarray(index_batch, dtype=np.int64)
        for length in np.unique(lengths):
            positions = np.flatnonzero(lengths == length)
            point_ids = np.asarray([row_batch[i] for i in positions], dtype=np.int64)
            area_vectors, centers, _, _ = _face_geometry(points[point_ids], reference)
            face_indices = face_ids[positions]
            owner_ids = owner[face_indices]
            internal_positions = face_indices < neighbour.size
            batch_skewness = np.empty(face_indices.size, dtype=np.float64)
            if np.any(internal_positions):
                internal_owner_ids = owner_ids[internal_positions]
                neighbour_ids = neighbour[face_indices[internal_positions]]
                center_delta = cell_centers[neighbour_ids] - cell_centers[internal_owner_ids]
                if np.any(~np.isfinite(center_delta)):
                    raise ValueError("Could not compute a finite centre for an internal face cell")
                delta_magnitude = np.linalg.norm(center_delta, axis=1)
                area_magnitude = np.linalg.norm(area_vectors[internal_positions], axis=1)
                if np.any(delta_magnitude <= 0) or np.any(area_magnitude <= 0):
                    raise ValueError("polyMesh contains a degenerate internal face or cell-centre vector")
                cosine = np.einsum(
                    "ij,ij->i", center_delta, area_vectors[internal_positions]
                ) / (delta_magnitude * area_magnitude)
                angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
                if np.any(~np.isfinite(angles)):
                    raise ValueError("Computed a non-finite internal-face non-orthogonality angle")
                sum_cosine += float(np.sum(cosine))
                if cosine.size:
                    min_cosine = min(min_cosine, float(np.min(cosine)))
                for threshold in _NON_ORTHO_THRESHOLDS:
                    counts_above[threshold] += int(np.count_nonzero(angles > threshold))

                batch_skewness[internal_positions] = _face_skewness(
                    points[point_ids[internal_positions]],
                    centers[internal_positions],
                    area_vectors[internal_positions],
                    cell_centers[internal_owner_ids],
                    cell_centers[neighbour_ids],
                )
                adjacent = (
                    surface_cells[internal_owner_ids] | surface_cells[neighbour_ids]
                )
                if np.any(adjacent):
                    selected_positions = np.flatnonzero(adjacent)
                    selected_centers = centers[internal_positions][selected_positions]
                    adjacent_centers.append(selected_centers)
                    adjacent_angles.append(angles[selected_positions])
                    adjacent_face_ids.append(
                        face_indices[internal_positions][selected_positions]
                    )
                    adjacent_face_vertices.extend(
                        point_ids[internal_positions][position].tolist()
                        for position in selected_positions
                    )

            boundary_positions = ~internal_positions
            if np.any(boundary_positions):
                batch_skewness[boundary_positions] = _face_skewness(
                    points[point_ids[boundary_positions]],
                    centers[boundary_positions],
                    area_vectors[boundary_positions],
                    cell_centers[owner_ids[boundary_positions]],
                )
            if np.any(~np.isfinite(batch_skewness)):
                raise ValueError("Computed a non-finite face skewness")
            skewness_count_above_four += int(np.count_nonzero(batch_skewness > 4.0))
            if batch_skewness.size:
                max_skewness = max(max_skewness, float(np.max(batch_skewness)))
        row_batch.clear()
        index_batch.clear()

    for face_index, row in _iter_face_rows(mesh_dir):
        row_batch.append(row)
        index_batch.append(face_index)
        if len(row_batch) >= 30000:
            process_angle_batch()
    process_angle_batch()

    if adjacent_angles:
        selected_angles = np.concatenate(adjacent_angles)
        selected_centers = np.concatenate(adjacent_centers)
        selected_face_ids = np.concatenate(adjacent_face_ids)
    else:
        selected_angles = np.empty(0, dtype=np.float64)
        selected_centers = np.empty((0, 3), dtype=np.float64)
        selected_face_ids = np.empty(0, dtype=np.int64)
    if x_span:
        chordwise = (selected_centers[:, 0] - patch_min[0]) / x_span
    else:
        chordwise = np.zeros(selected_angles.size)
    if y_span:
        spanwise = (selected_centers[:, 1] - patch_min[1]) / y_span
    else:
        spanwise = np.zeros(selected_angles.size)

    return {
        "case_dir": Path(case_dir),
        "patch": patch,
        "internal_face_count": int(neighbour.size),
        "overall": {
            "count": int(neighbour.size),
            "mean_deg": (
                float(np.degrees(np.arccos(np.clip(sum_cosine / neighbour.size, -1.0, 1.0))))
                if neighbour.size
                else None
            ),
            "max_deg": (
                float(np.degrees(np.arccos(np.clip(min_cosine, -1.0, 1.0))))
                if neighbour.size
                else None
            ),
            **{f"count_gt_{threshold}": counts_above[threshold] for threshold in _NON_ORTHO_THRESHOLDS},
        },
        "skewness": {
            "count": int(owner.size),
            "max": max_skewness if owner.size else None,
            "count_gt_4": skewness_count_above_four,
        },
        "chordwise": _non_ortho_bins(chordwise, selected_angles),
        "spanwise": _non_ortho_bins(spanwise, selected_angles),
        "adjacent_face_count": int(selected_angles.size),
        "face_ids": selected_face_ids,
        "face_centers": selected_centers,
        "face_angles_deg": selected_angles,
        "face_vertices": adjacent_face_vertices,
        "output_scope": f"internal faces adjacent to {patch} cells",
        "label_size": _read_mesh_file(mesh_dir, "owner")[1]["label_size"],
    }


def write_mesh_quality_outputs(
    result: dict[str, Any], output_dir: Path, stem: str
) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{stem}_non_orthogonality.csv"
    vtk_path = output_dir / f"{stem}_non_orthogonality.vtk"
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("face_index", "x", "y", "z", "non_orthogonality_deg"))
        for face_id, center, angle in zip(
            result["face_ids"], result["face_centers"], result["face_angles_deg"]
        ):
            writer.writerow(
                (int(face_id), *center.tolist(), float(angle))
            )

    point_ids: dict[int, int] = {}
    vtk_points = []
    polygons = []
    for face in result["face_vertices"]:
        polygon = []
        for point_id in face:
            if point_id not in point_ids:
                point_ids[point_id] = len(vtk_points)
                vtk_points.append(point_id)
            polygon.append(point_ids[point_id])
        polygons.append(polygon)
    mesh_dir = result["case_dir"] / "constant" / "polyMesh"
    points = _read_numeric_list(mesh_dir, "points", components=3)
    with vtk_path.open("w", encoding="ascii", newline="\n") as output:
        output.write(
            "# vtk DataFile Version 3.0\n"
            "Internal-face non-orthogonality degrees\n"
            "ASCII\nDATASET POLYDATA\n"
        )
        output.write(f"POINTS {len(vtk_points)} double\n")
        for point_id in vtk_points:
            point = points[point_id]
            output.write(f"{point[0]:.12g} {point[1]:.12g} {point[2]:.12g}\n")
        output.write(
            f"POLYGONS {len(polygons)} {sum(len(face) + 1 for face in polygons)}\n"
        )
        for face in polygons:
            output.write(f"{len(face)} {' '.join(map(str, face))}\n")
        output.write(
            f"CELL_DATA {len(polygons)}\n"
            "SCALARS non_orthogonality_deg double 1\nLOOKUP_TABLE default\n"
        )
        for angle in result["face_angles_deg"]:
            output.write(f"{angle:.12g}\n")
    return csv_path, vtk_path


def write_outputs(result: dict[str, Any], output_dir: Path, stem: str) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{stem}_first_layer.csv"
    vtk_path = output_dir / f"{stem}_first_layer.vtk"
    centers = result["face_centers"]
    heights = result["h1_um"]
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("x", "y", "z", "h1_um"))
        for center, height in zip(centers, heights):
            writer.writerow((*center.tolist(), float(height)))

    point_ids = {}
    vtk_points = []
    polygons = []
    mesh_dir = result["case_dir"] / "constant" / "polyMesh"
    points = _read_numeric_list(mesh_dir, "points", components=3)
    for face in result["face_vertices"]:
        polygon = []
        for point_id in face:
            if int(point_id) not in point_ids:
                point_ids[int(point_id)] = len(vtk_points)
                vtk_points.append(points[int(point_id)])
            polygon.append(point_ids[int(point_id)])
        polygons.append(polygon)
    with vtk_path.open("w", encoding="ascii", newline="\n") as output:
        output.write("# vtk DataFile Version 3.0\nFirst-cell height in micrometres\nASCII\nDATASET POLYDATA\n")
        output.write(f"POINTS {len(vtk_points)} double\n")
        for point in vtk_points:
            output.write(f"{point[0]:.12g} {point[1]:.12g} {point[2]:.12g}\n")
        output.write(f"POLYGONS {len(polygons)} {sum(len(face) + 1 for face in polygons)}\n")
        for face in polygons:
            output.write(f"{len(face)} {' '.join(map(str, face))}\n")
        output.write(f"CELL_DATA {len(polygons)}\nSCALARS h1_um double 1\nLOOKUP_TABLE default\n")
        for height in heights:
            output.write(f"{height:.12g}\n")
    return csv_path, vtk_path


def _print_stats(label: str, stats: dict[str, Any]) -> None:
    if not stats.get("count"):
        print(f"{label}: no faces")
        return
    print(
        f"{label}: n={stats['count']} P5/P50/P90/P99/max="
        f"{stats['p5_um']:.3f}/{stats['p50_um']:.3f}/{stats['p90_um']:.3f}/"
        f"{stats['p99_um']:.3f}/{stats['max_um']:.3f} um; "
        f"<=2x/3x/5x/10x={stats['fraction_le_2x']:.1%}/"
        f"{stats['fraction_le_3x']:.1%}/{stats['fraction_le_5x']:.1%}/"
        f"{stats['fraction_le_10x']:.1%}; y+ proxy P50/P90="
        f"{stats['yplus_p50']:.3f}/{stats['yplus_p90']:.3f}"
    )


def _print_mesh_quality_stats(result: dict[str, Any]) -> None:
    overall = result["overall"]
    print(
        "Internal-face non-orthogonality: "
        f"n={overall['count']} max/mean={overall['max_deg']:.4f}/"
        f"{overall['mean_deg']:.4f} deg; "
        + ", ".join(
            f">{threshold}={overall[f'count_gt_{threshold}']}"
            for threshold in _NON_ORTHO_THRESHOLDS
        )
    )
    skewness = result["skewness"]
    print(
        "Face skewness: "
        f"n={skewness['count']} max={skewness['max']:.4f}; "
        f">4={skewness['count_gt_4']}"
    )
    print(
        f"Binned non-orthogonality uses {result['output_scope']} "
        f"(n={result['adjacent_face_count']}):"
    )
    for dimension, bins in (
        ("Chordwise x/c", result["chordwise"]),
        ("Spanwise y/span", result["spanwise"]),
    ):
        print(f"{dimension}:")
        for item in bins:
            low, high = item["range"]
            if item["count"]:
                print(
                    f"  {item['bin']}: {low:.1f}..{high:.1f} "
                    f"n={item['count']} max/mean={item['max_deg']:.3f}/"
                    f"{item['mean_deg']:.3f} deg"
                )
            else:
                print(f"  {item['bin']}: {low:.1f}..{high:.1f} n=0")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_dir", type=Path, help="Case directory containing constant/polyMesh")
    parser.add_argument("--patch", default="wing_surface")
    parser.add_argument("--target-um", type=float, default=13.6)
    parser.add_argument("--yplus-at-target", type=float, default=1.0)
    parser.add_argument(
        "--mesh-quality",
        action="store_true",
        help="Also compute internal-face non-orthogonality from polyMesh.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Separate directory for CSV and VTK outputs; the case directory is never modified.",
    )
    args = parser.parse_args()

    result = analyze_case(args.case_dir, args.patch, args.target_um, args.yplus_at_target)
    print(
        f"Case: {args.case_dir} | patch={args.patch} | "
        f"target={args.target_um:g} um | yplus_at_target={args.yplus_at_target:g} | "
        f"labelSize={result['label_size'] * 8}"
    )
    _print_stats("Overall", result["overall"])
    for dimension, bins in (
        ("Chordwise x/c", result["chordwise"]),
        ("Spanwise y/span", result["spanwise"]),
    ):
        print(f"{dimension} bins:")
        for item in bins:
            low, high = item["range"]
            _print_stats(f"  {item['bin']}: {low:.6g}..{high:.6g}", item)
    csv_path, vtk_path = write_outputs(result, args.output_dir, args.case_dir.name)
    print(f"CSV: {csv_path}")
    print(f"VTK: {vtk_path}")
    if args.mesh_quality:
        quality = analyze_mesh_quality(args.case_dir, args.patch)
        _print_mesh_quality_stats(quality)
        quality_csv, quality_vtk = write_mesh_quality_outputs(
            quality, args.output_dir, args.case_dir.name
        )
        print(f"Non-orthogonality CSV: {quality_csv}")
        print(f"Non-orthogonality VTK: {quality_vtk}")


if __name__ == "__main__":
    main()
