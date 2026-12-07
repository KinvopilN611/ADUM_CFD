"""Report poor mesh-quality locations from a local OpenFOAM polyMesh."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.openfoam_runner.stl_geometry import read_stl_triangles, triangle_bbox
from scripts.bad_face_vs_thickness import _build_span_buckets, _coordinate_scale
from scripts.first_layer_stats import (
    _face_geometry,
    _face_skewness,
    _iter_face_rows,
    _read_numeric_list,
)
from scripts.section_thickness import _section_segments


NON_ORTHOGONALITY_LIMIT_DEG = 70.0
CELL_SKEWNESS_LIMIT = 3.0
TE_DISTANCE_LIMIT_MM = 30.0
HISTOGRAM_BIN_COUNT = 10
SPAN_BUCKET_COUNT = 1024

FACE_FIELDS = (
    "face_id",
    "x",
    "y",
    "z",
    "non_orthogonality_deg",
    "x_c",
    "distance_to_te_mm",
    "span_fraction",
)
CELL_FIELDS = (
    "cell_id",
    "x",
    "y",
    "z",
    "cell_skewness",
    "x_c",
    "distance_to_te_mm",
    "span_fraction",
)


class WingCoordinates:
    """Map points to local chord coordinates from spanwise STL sections."""

    def __init__(self, surface_path: Path) -> None:
        triangles = read_stl_triangles(str(surface_path))
        bounds = triangle_bbox(triangles)
        if bounds is None:
            raise ValueError(f"Wing surface STL contains no triangles: {surface_path}")
        self.y_min = float(bounds[0][1])
        self.y_max = float(bounds[1][1])
        self.span = self.y_max - self.y_min
        if self.span <= 0:
            raise ValueError(f"Wing surface STL has no spanwise extent along y: {surface_path}")
        self.tolerance = _coordinate_scale(triangles) * 1e-10
        self.buckets = _build_span_buckets(
            triangles, self.y_min, self.y_max, self.tolerance
        )
        self._section_bounds: dict[float, tuple[float, float]] = {}

    def metrics(self, point: np.ndarray) -> tuple[float, float, float]:
        x, y = float(point[0]), float(point[1])
        section_y = min(self.y_max, max(self.y_min, y))
        chord_min, chord_max = self._section_bounds.get(section_y, (math.nan, math.nan))
        if not math.isfinite(chord_min):
            bucket_index = min(
                SPAN_BUCKET_COUNT - 1,
                max(0, int((section_y - self.y_min) / self.span * SPAN_BUCKET_COUNT)),
            )
            triangles = [record[0] for record in self.buckets[bucket_index]]
            sections = _section_segments(triangles, section_y, self.tolerance)
            if not sections:
                raise ValueError(f"No wing STL section found at span y={section_y:g}")
            section_x = [coordinate[0] for segment in sections for coordinate in segment]
            chord_min, chord_max = min(section_x), max(section_x)
            if chord_max <= chord_min:
                raise ValueError(f"Invalid local chord at span y={section_y:g}")
            self._section_bounds[section_y] = (chord_min, chord_max)

        chord = chord_max - chord_min
        return (
            (x - chord_min) / chord,
            abs(chord_max - x) * 1000.0,
            (y - self.y_min) / self.span,
        )


def _cell_centers(
    mesh_dir: Path,
    points: np.ndarray,
    owner: np.ndarray,
    neighbour: np.ndarray,
    n_cells: int,
) -> np.ndarray:
    center_sums = np.zeros((n_cells, 3), dtype=np.float64)
    face_counts = np.zeros(n_cells, dtype=np.int64)
    reference = np.mean(points, axis=0)
    row_batch: list[list[int]] = []
    index_batch: list[int] = []

    def accumulate_face_references() -> None:
        if not row_batch:
            return
        lengths = np.asarray([len(row) for row in row_batch], dtype=np.int64)
        face_ids = np.asarray(index_batch, dtype=np.int64)
        for length in np.unique(lengths):
            positions = np.flatnonzero(lengths == length)
            point_ids = np.asarray([row_batch[i] for i in positions], dtype=np.int64)
            _, face_centers, _, _ = _face_geometry(points[point_ids], reference)
            indices = face_ids[positions]
            owner_ids = owner[indices]
            np.add.at(center_sums, owner_ids, face_centers)
            np.add.at(face_counts, owner_ids, 1)
            internal = indices < neighbour.size
            if np.any(internal):
                neighbour_ids = neighbour[indices[internal]]
                np.add.at(center_sums, neighbour_ids, face_centers[internal])
                np.add.at(face_counts, neighbour_ids, 1)
        row_batch.clear()
        index_batch.clear()

    for face_index, row in _iter_face_rows(mesh_dir):
        row_batch.append(row)
        index_batch.append(face_index)
        if len(row_batch) >= 30_000:
            accumulate_face_references()
    accumulate_face_references()
    if np.any(face_counts == 0):
        raise ValueError("polyMesh contains cells with no incident faces")

    cell_references = center_sums / face_counts[:, None]
    del center_sums, face_counts
    pyramid_volumes = np.zeros(n_cells, dtype=np.float64)
    weighted_centers = np.zeros((n_cells, 3), dtype=np.float64)
    row_batch = []
    index_batch = []

    def accumulate_cell_centers() -> None:
        if not row_batch:
            return
        lengths = np.asarray([len(row) for row in row_batch], dtype=np.int64)
        face_ids = np.asarray(index_batch, dtype=np.int64)
        for length in np.unique(lengths):
            positions = np.flatnonzero(lengths == length)
            point_ids = np.asarray([row_batch[i] for i in positions], dtype=np.int64)
            indices = face_ids[positions]
            owner_ids = owner[indices]
            area_vectors, face_centers, _, _ = _face_geometry(points[point_ids], reference)
            owner_volume = np.einsum(
                "ij,ij->i", area_vectors, face_centers - cell_references[owner_ids]
            )
            owner_pyramid_centers = (
                0.75 * face_centers + 0.25 * cell_references[owner_ids]
            )
            np.add.at(pyramid_volumes, owner_ids, owner_volume)
            np.add.at(
                weighted_centers,
                owner_ids,
                owner_volume[:, None] * owner_pyramid_centers,
            )

            internal = indices < neighbour.size
            if np.any(internal):
                neighbour_ids = neighbour[indices[internal]]
                neighbour_face_centers = face_centers[internal]
                neighbour_areas = area_vectors[internal]
                neighbour_volume = np.einsum(
                    "ij,ij->i",
                    neighbour_areas,
                    cell_references[neighbour_ids] - neighbour_face_centers,
                )
                neighbour_pyramid_centers = (
                    0.75 * neighbour_face_centers
                    + 0.25 * cell_references[neighbour_ids]
                )
                np.add.at(pyramid_volumes, neighbour_ids, neighbour_volume)
                np.add.at(
                    weighted_centers,
                    neighbour_ids,
                    neighbour_volume[:, None] * neighbour_pyramid_centers,
                )
        row_batch.clear()
        index_batch.clear()

    for face_index, row in _iter_face_rows(mesh_dir):
        row_batch.append(row)
        index_batch.append(face_index)
        if len(row_batch) >= 30_000:
            accumulate_cell_centers()
    accumulate_cell_centers()

    valid = np.isfinite(pyramid_volumes) & (pyramid_volumes != 0)
    centers = cell_references.copy()
    centers[valid] = weighted_centers[valid] / pyramid_volumes[valid, None]
    if not np.all(np.isfinite(centers)):
        raise ValueError("Computed non-finite cell centres from polyMesh")
    return centers


def _quality_records(
    mesh_dir: Path,
    points: np.ndarray,
    owner: np.ndarray,
    neighbour: np.ndarray,
    cell_centers: np.ndarray,
    wing: WingCoordinates,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    cell_skewness = np.zeros(cell_centers.shape[0], dtype=np.float64)
    bad_faces: list[dict[str, Any]] = []
    reference = np.mean(points, axis=0)
    row_batch: list[list[int]] = []
    index_batch: list[int] = []

    def process_batch() -> None:
        if not row_batch:
            return
        lengths = np.asarray([len(row) for row in row_batch], dtype=np.int64)
        face_ids = np.asarray(index_batch, dtype=np.int64)
        for length in np.unique(lengths):
            positions = np.flatnonzero(lengths == length)
            point_ids = np.asarray([row_batch[i] for i in positions], dtype=np.int64)
            face_indices = face_ids[positions]
            area_vectors, face_centers, _, _ = _face_geometry(points[point_ids], reference)
            owner_ids = owner[face_indices]
            internal = face_indices < neighbour.size
            face_skewness = np.empty(face_indices.size, dtype=np.float64)

            if np.any(internal):
                internal_owner_ids = owner_ids[internal]
                neighbour_ids = neighbour[face_indices[internal]]
                center_delta = cell_centers[neighbour_ids] - cell_centers[internal_owner_ids]
                delta_magnitude = np.linalg.norm(center_delta, axis=1)
                area_magnitude = np.linalg.norm(area_vectors[internal], axis=1)
                if np.any(delta_magnitude <= 0) or np.any(area_magnitude <= 0):
                    raise ValueError(
                        "polyMesh contains a degenerate internal face or cell-centre vector"
                    )
                cosine = np.einsum(
                    "ij,ij->i", center_delta, area_vectors[internal]
                ) / (delta_magnitude * area_magnitude)
                angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
                if np.any(~np.isfinite(angles)):
                    raise ValueError("Computed a non-finite internal-face angle")

                internal_skewness = _face_skewness(
                    points[point_ids[internal]],
                    face_centers[internal],
                    area_vectors[internal],
                    cell_centers[internal_owner_ids],
                    cell_centers[neighbour_ids],
                )
                face_skewness[internal] = internal_skewness
                np.maximum.at(cell_skewness, internal_owner_ids, internal_skewness)
                np.maximum.at(cell_skewness, neighbour_ids, internal_skewness)

                bad_positions = np.flatnonzero(angles > NON_ORTHOGONALITY_LIMIT_DEG)
                for position in bad_positions:
                    local_position = np.flatnonzero(internal)[position]
                    center = face_centers[local_position]
                    x_c, distance_to_te_mm, span_fraction = wing.metrics(center)
                    bad_faces.append(
                        {
                            "face_id": int(face_indices[local_position]),
                            "x": float(center[0]),
                            "y": float(center[1]),
                            "z": float(center[2]),
                            "non_orthogonality_deg": float(angles[position]),
                            "x_c": x_c,
                            "distance_to_te_mm": distance_to_te_mm,
                            "span_fraction": span_fraction,
                        }
                    )

            boundary = ~internal
            if np.any(boundary):
                boundary_skewness = _face_skewness(
                    points[point_ids[boundary]],
                    face_centers[boundary],
                    area_vectors[boundary],
                    cell_centers[owner_ids[boundary]],
                )
                face_skewness[boundary] = boundary_skewness
                np.maximum.at(cell_skewness, owner_ids[boundary], boundary_skewness)

            if np.any(~np.isfinite(face_skewness)):
                raise ValueError("Computed a non-finite face skewness")
        row_batch.clear()
        index_batch.clear()

    for face_index, row in _iter_face_rows(mesh_dir):
        row_batch.append(row)
        index_batch.append(face_index)
        if len(row_batch) >= 30_000:
            process_batch()
    process_batch()
    return bad_faces, cell_skewness


def _histogram(values: list[float]) -> list[dict[str, float | int]]:
    if not values:
        return []
    samples = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(samples)):
        raise ValueError("Cannot histogram non-finite quality coordinates")
    histogram_range = None
    low, high = float(np.min(samples)), float(np.max(samples))
    if high - low <= max(abs(low), abs(high), 1.0) * 1e-12:
        center = (low + high) / 2.0
        margin = max(abs(center) * 0.05, 1e-6)
        histogram_range = (center - margin, center + margin)
    counts, edges = np.histogram(
        samples, bins=HISTOGRAM_BIN_COUNT, range=histogram_range
    )
    return [
        {
            "bin_low": float(edges[index]),
            "bin_high": float(edges[index + 1]),
            "count": int(counts[index]),
        }
        for index in range(HISTOGRAM_BIN_COUNT)
    ]


def analyze_case(case_dir: Path) -> dict[str, Any]:
    case_dir = Path(case_dir)
    mesh_dir = case_dir / "constant" / "polyMesh"
    if not mesh_dir.is_dir():
        raise FileNotFoundError(f"constant/polyMesh not found in {case_dir}")
    surface_path = case_dir / "constant" / "triSurface" / "wing_surface.stl"
    if not surface_path.is_file():
        raise FileNotFoundError(f"Wing surface STL not found: {surface_path}")

    points = _read_numeric_list(mesh_dir, "points", components=3)
    owner = _read_numeric_list(mesh_dir, "owner")
    neighbour = _read_numeric_list(mesh_dir, "neighbour")
    if owner.size == 0:
        raise ValueError("polyMesh/owner contains no cell faces")
    if neighbour.size > owner.size:
        raise ValueError("polyMesh/neighbour contains more faces than polyMesh/owner")
    n_cells = int(max(owner.max(), neighbour.max(initial=0))) + 1

    centers = _cell_centers(mesh_dir, points, owner, neighbour, n_cells)
    wing = WingCoordinates(surface_path)
    bad_faces, cell_skewness = _quality_records(
        mesh_dir, points, owner, neighbour, centers, wing
    )
    bad_cell_ids = np.flatnonzero(cell_skewness > CELL_SKEWNESS_LIMIT)
    bad_cells = []
    for cell_id in bad_cell_ids:
        center = centers[cell_id]
        x_c, distance_to_te_mm, span_fraction = wing.metrics(center)
        bad_cells.append(
            {
                "cell_id": int(cell_id),
                "x": float(center[0]),
                "y": float(center[1]),
                "z": float(center[2]),
                "cell_skewness": float(cell_skewness[cell_id]),
                "x_c": x_c,
                "distance_to_te_mm": distance_to_te_mm,
                "span_fraction": span_fraction,
            }
        )

    histograms = {}
    for entity, rows in (("bad_faces", bad_faces), ("bad_cells", bad_cells)):
        histograms[entity] = {
            variable: _histogram([float(row[field]) for row in rows])
            for variable, field in (
                ("x_c", "x_c"),
                ("distance_to_te_mm", "distance_to_te_mm"),
                ("span_fraction", "span_fraction"),
            )
        }

    near_te_count = sum(
        row["distance_to_te_mm"] <= TE_DISTANCE_LIMIT_MM for row in bad_faces
    )
    return {
        "case_dir": case_dir,
        "internal_face_count": int(neighbour.size),
        "cell_count": n_cells,
        "bad_faces": bad_faces,
        "bad_cells": bad_cells,
        "near_te_bad_face_count": near_te_count,
        "near_te_bad_face_percent": (
            100.0 * near_te_count / len(bad_faces) if bad_faces else None
        ),
        "histograms": histograms,
    }


def format_report(result: dict[str, Any]) -> str:
    bad_faces = result["bad_faces"]
    bad_cells = result["bad_cells"]
    percent = result["near_te_bad_face_percent"]
    near_te = "N/A" if percent is None else f"{percent:.2f}%"
    lines = [
        f"Bad mesh quality locations: {result['case_dir']}",
        f"Internal faces: {result['internal_face_count']:,}",
        f"Cells: {result['cell_count']:,}",
        f"Bad non-orthogonal faces (> {NON_ORTHOGONALITY_LIMIT_DEG:g} deg): "
        f"{len(bad_faces):,}",
        f"Bad cells (maximum incident-face skewness > {CELL_SKEWNESS_LIMIT:g}): "
        f"{len(bad_cells):,}",
        f"Bad faces within {TE_DISTANCE_LIMIT_MM:g} mm chordwise distance of the local TE: "
        f"{result['near_te_bad_face_count']:,} / {len(bad_faces):,} ({near_te})",
        "TE distance is absolute chordwise x-distance to the local trailing edge; "
        "section coordinates are clamped to the wing root/tip outside its span.",
        "Span fraction is normalized over the STL y extent and is not clamped.",
    ]
    for entity, label in (("bad_faces", "Bad faces"), ("bad_cells", "Bad cells")):
        for variable, unit in (
            ("x_c", "x/c"),
            ("distance_to_te_mm", "mm"),
            ("span_fraction", "unitless"),
        ):
            lines.extend(
                [
                    "",
                    f"{label} histogram: {variable} ({unit})",
                    f"{'Bin low':>14} {'Bin high':>14} {'Count':>12}",
                    f"{'-' * 14} {'-' * 14} {'-' * 12}",
                ]
            )
            rows = result["histograms"][entity][variable]
            if not rows:
                lines.append(f"{'No samples':>42}")
            else:
                lines.extend(
                    f"{row['bin_low']:>14.6g} {row['bin_high']:>14.6g} "
                    f"{row['count']:>12,}"
                    for row in rows
                )
    return "\n".join(lines)


def write_outputs(result: dict[str, Any], output_dir: Path) -> tuple[Path, ...]:
    output_dir = Path(output_dir).resolve()
    case_dir = Path(result["case_dir"]).resolve()
    if output_dir == case_dir or case_dir in output_dir.parents:
        raise ValueError("--output-dir must be outside the case directory")
    output_dir.mkdir(parents=True, exist_ok=True)

    face_path = output_dir / "bad_non_orthogonal_faces.csv"
    with face_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=FACE_FIELDS)
        writer.writeheader()
        writer.writerows(result["bad_faces"])

    cell_path = output_dir / "bad_skewness_cells.csv"
    with cell_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=CELL_FIELDS)
        writer.writeheader()
        writer.writerows(result["bad_cells"])

    histogram_path = output_dir / "bad_quality_histograms.csv"
    with histogram_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=("entity", "variable", "bin_low", "bin_high", "count"),
        )
        writer.writeheader()
        for entity, variables in result["histograms"].items():
            for variable, rows in variables.items():
                for row in rows:
                    writer.writerow({"entity": entity, "variable": variable, **row})

    report_path = output_dir / "bad_quality_report.txt"
    report_path.write_text(format_report(result) + "\n", encoding="utf-8")
    return face_path, cell_path, histogram_path, report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case_dir", type=Path, help="Case directory containing constant/polyMesh"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Separate directory for CSV and text reports; the case is never modified.",
    )
    args = parser.parse_args()

    result = analyze_case(args.case_dir)
    print(format_report(result))
    for path in write_outputs(result, args.output_dir):
        print(f"Wrote: {path}")


if __name__ == "__main__":
    main()
