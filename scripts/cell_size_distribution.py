"""Summarize cell sizes and locations from a local OpenFOAM polyMesh.

The case is read-only. The wing-surface distance is measured from each cell
centre to the nearest vertex in ``constant/triSurface/wing_surface.stl``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.spatial import cKDTree

if __package__:
    from .first_layer_stats import _face_geometry, _iter_face_rows, _read_numeric_list
else:
    from first_layer_stats import _face_geometry, _iter_face_rows, _read_numeric_list


_SIZE_LIMITS_MM = np.array([0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128], dtype=np.float64)
_SIZE_LABELS_MM = (
    "under 0.25",
    "0.25-0.5",
    "0.5-1",
    "1-2",
    "2-4",
    "4-8",
    "8-16",
    "16-32",
    "32-64",
    "64-128",
    "128 and larger",
)
_DISTANCE_LIMITS_MM = np.array([5, 20, 65.7, 197, 500, 2000], dtype=np.float64)
_DISTANCE_LABELS_MM = (
    "0-5",
    ">5-20",
    ">20-65.7",
    ">65.7-197",
    ">197-500",
    ">500-2000",
    ">2000",
)
_WAKE_MIN = np.array([-0.05, -0.05, -0.15], dtype=np.float64)
_WAKE_MAX = np.array([0.75, 0.85, 0.15], dtype=np.float64)


def _cell_volumes_and_centers(mesh_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    points = _read_numeric_list(mesh_dir, "points", components=3)
    owner = _read_numeric_list(mesh_dir, "owner")
    neighbour = _read_numeric_list(mesh_dir, "neighbour")
    if owner.size == 0:
        raise ValueError("polyMesh/owner contains no cell faces")

    n_cells = int(max(owner.max(), neighbour.max(initial=0))) + 1
    volumes = np.zeros(n_cells, dtype=np.float64)
    moments = np.zeros((n_cells, 3), dtype=np.float64)
    reference = np.mean(points, axis=0)
    row_batch: list[list[int]] = []
    index_batch: list[int] = []

    def process_batch() -> None:
        if not row_batch:
            return
        lengths = np.asarray([len(row) for row in row_batch], dtype=np.int64)
        batch_face_ids = np.asarray(index_batch, dtype=np.int64)
        for length in np.unique(lengths):
            positions = np.flatnonzero(lengths == length)
            point_ids = np.asarray([row_batch[i] for i in positions], dtype=np.int64)
            vertices = points[point_ids]
            _area_vectors, _centers, face_volumes, face_moments = _face_geometry(
                vertices, reference
            )
            face_ids = batch_face_ids[positions]
            owner_ids = owner[face_ids]
            np.add.at(volumes, owner_ids, face_volumes)
            for axis in range(3):
                np.add.at(moments[:, axis], owner_ids, face_moments[:, axis])

            has_neighbour = face_ids < neighbour.size
            if np.any(has_neighbour):
                neighbour_ids = neighbour[face_ids[has_neighbour]]
                np.add.at(volumes, neighbour_ids, -face_volumes[has_neighbour])
                for axis in range(3):
                    np.add.at(
                        moments[:, axis],
                        neighbour_ids,
                        -face_moments[has_neighbour, axis],
                    )
        row_batch.clear()
        index_batch.clear()

    for face_index, row in _iter_face_rows(mesh_dir):
        row_batch.append(row)
        index_batch.append(face_index)
        if len(row_batch) >= 30_000:
            process_batch()
    process_batch()

    invalid = ~np.isfinite(volumes) | (volumes <= 0)
    if np.any(invalid):
        raise ValueError(f"Computed invalid volumes for {int(np.count_nonzero(invalid))} cells")
    centers = moments / volumes[:, None]
    if not np.all(np.isfinite(centers)):
        raise ValueError("Computed non-finite cell centres from polyMesh")
    return volumes, centers


def analyze_case(case_dir: Path) -> dict[str, Any]:
    case_dir = Path(case_dir)
    mesh_dir = case_dir / "constant" / "polyMesh"
    if not mesh_dir.is_dir():
        raise FileNotFoundError(f"constant/polyMesh not found in {case_dir}")

    surface_path = case_dir / "constant" / "triSurface" / "wing_surface.stl"
    if not surface_path.is_file():
        raise FileNotFoundError(f"Wing surface STL not found: {surface_path}")

    volumes, centers = _cell_volumes_and_centers(mesh_dir)
    surface = trimesh.load_mesh(surface_path, process=False, force="mesh")
    surface_vertices = np.asarray(surface.vertices, dtype=np.float64)
    if (
        surface_vertices.ndim != 2
        or surface_vertices.shape[1] != 3
        or surface_vertices.shape[0] == 0
        or not np.all(np.isfinite(surface_vertices))
    ):
        raise ValueError(f"{surface_path} contains no finite 3D vertices")

    equivalent_sizes_mm = np.cbrt(volumes) * 1000.0
    size_bins = np.searchsorted(_SIZE_LIMITS_MM, equivalent_sizes_mm, side="right")
    size_counts = np.bincount(size_bins, minlength=len(_SIZE_LABELS_MM))
    size_volumes = np.bincount(
        size_bins, weights=volumes, minlength=len(_SIZE_LABELS_MM)
    )

    distances_mm = cKDTree(surface_vertices).query(centers, k=1)[0] * 1000.0
    distance_bins = np.searchsorted(_DISTANCE_LIMITS_MM, distances_mm, side="left")
    distance_counts = np.bincount(distance_bins, minlength=len(_DISTANCE_LABELS_MM))

    inside_wake = np.all((centers >= _WAKE_MIN) & (centers <= _WAKE_MAX), axis=1)
    return {
        "case_dir": case_dir,
        "cell_count": int(volumes.size),
        "total_volume_m3": float(np.sum(volumes)),
        "size_bins": [
            {
                "bin": label,
                "cell_count": int(size_counts[index]),
                "total_volume_m3": float(size_volumes[index]),
            }
            for index, label in enumerate(_SIZE_LABELS_MM)
        ],
        "distance_bins": [
            {"bin": label, "cell_count": int(distance_counts[index])}
            for index, label in enumerate(_DISTANCE_LABELS_MM)
        ],
        "wake_counts": {
            "inside": int(np.count_nonzero(inside_wake)),
            "outside": int(np.count_nonzero(~inside_wake)),
        },
    }


def format_report(result: dict[str, Any]) -> str:
    lines = [
        f"Cell size distribution: {result['case_dir']}",
        f"Cell count: {result['cell_count']:,}",
        f"Total volume: {result['total_volume_m3']:.9g} m^3",
        "",
        "Equivalent edge length (size bins use lower-inclusive cutoffs)",
        f"{'Bin (mm)':<20} {'Cell count':>14} {'Total volume (m^3)':>22}",
        f"{'-' * 20} {'-' * 14} {'-' * 22}",
    ]
    for row in result["size_bins"]:
        lines.append(
            f"{row['bin']:<20} {row['cell_count']:>14,} "
            f"{row['total_volume_m3']:>22.9g}"
        )

    lines.extend(
        [
            "",
            "Distance to nearest wing_surface.stl vertex (upper bounds inclusive)",
            f"{'Distance bin (mm)':<20} {'Cell count':>14}",
            f"{'-' * 20} {'-' * 14}",
        ]
    )
    for row in result["distance_bins"]:
        lines.append(f"{row['bin']:<20} {row['cell_count']:>14,}")

    lines.extend(
        [
            "",
            "WakeBox cell centres (inclusive bounds: "
            "min -0.05 -0.05 -0.15, max 0.75 0.85 0.15 m)",
            f"{'Region':<20} {'Cell count':>14}",
            f"{'-' * 20} {'-' * 14}",
            f"{'Inside':<20} {result['wake_counts']['inside']:>14,}",
            f"{'Outside':<20} {result['wake_counts']['outside']:>14,}",
        ]
    )
    return "\n".join(lines)


def write_outputs(result: dict[str, Any], output_dir: Path) -> tuple[Path, ...]:
    output_dir = Path(output_dir).resolve()
    case_dir = Path(result["case_dir"]).resolve()
    if output_dir == case_dir or case_dir in output_dir.parents:
        raise ValueError("--output-dir must be outside the case directory")
    output_dir.mkdir(parents=True, exist_ok=True)

    size_csv = output_dir / "equivalent_size_bins.csv"
    with size_csv.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output, fieldnames=("bin_mm", "cell_count", "total_volume_m3")
        )
        writer.writeheader()
        for row in result["size_bins"]:
            writer.writerow(
                {
                    "bin_mm": row["bin"],
                    "cell_count": row["cell_count"],
                    "total_volume_m3": row["total_volume_m3"],
                }
            )

    distance_csv = output_dir / "surface_distance_bins.csv"
    with distance_csv.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=("bin_mm", "cell_count"))
        writer.writeheader()
        for row in result["distance_bins"]:
            writer.writerow({"bin_mm": row["bin"], "cell_count": row["cell_count"]})

    wake_csv = output_dir / "wake_box_counts.csv"
    with wake_csv.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=("region", "cell_count"))
        writer.writeheader()
        for region, count in result["wake_counts"].items():
            writer.writerow({"region": region, "cell_count": count})

    report_path = output_dir / "cell_size_distribution.txt"
    report_path.write_text(format_report(result) + "\n", encoding="utf-8")
    return size_csv, distance_csv, wake_csv, report_path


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
