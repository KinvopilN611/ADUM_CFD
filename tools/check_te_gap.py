"""Measure trailing-edge gap and base triangulation in one or more wing STLs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import trimesh

DEFAULT_STATIONS = (0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.97, 0.99)
TE_CHORDWISE_TOLERANCE = 1.0e-4
DEFAULT_MERGE_TOLERANCES = (1.0e-9, 1.0e-8, 1.0e-7, 1.0e-6, 1.0e-5)


def load_stl_mesh(stl_paths: Sequence[Path]) -> trimesh.Trimesh:
    """Load one STL or combine split patches, merging coincident vertices."""
    if not stl_paths:
        raise ValueError("At least one STL path is required.")

    meshes = []
    for path in stl_paths:
        if not path.is_file():
            raise FileNotFoundError(f"STL not found: {path}")
        loaded = trimesh.load_mesh(str(path), process=True)
        if isinstance(loaded, trimesh.Scene):
            loaded = loaded.to_geometry()
        if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
            raise ValueError(f"STL contains no triangles: {path}")
        meshes.append(loaded)

    mesh = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
    mesh.process(validate=True)
    if len(mesh.faces) == 0:
        raise ValueError("STL contains no usable triangles.")
    return mesh


def _section_measurement(mesh: trimesh.Trimesh, span_fraction: float) -> dict[str, float]:
    bounds = mesh.bounds
    y_min, y_max = float(bounds[0, 1]), float(bounds[1, 1])
    y = y_min + span_fraction * (y_max - y_min)
    section = mesh.section(
        plane_origin=(0.0, y, 0.0),
        plane_normal=(0.0, 1.0, 0.0),
    )
    if section is None or len(section.vertices) < 2:
        raise ValueError(f"No wing section intersects span station {span_fraction:.3f}.")

    vertices = np.asarray(section.vertices, dtype=np.float64)
    points = vertices[:, (0, 2)]
    _, eigenvectors = np.linalg.eigh(np.cov(points, rowvar=False))
    chord_axis = eigenvectors[:, -1]
    if chord_axis[0] < 0.0:
        chord_axis = -chord_axis
    thickness_axis = np.asarray((-chord_axis[1], chord_axis[0]))
    chordwise = points @ chord_axis
    te_projection = float(chordwise.max())
    chord = te_projection - float(chordwise.min())
    if not np.isfinite(chord) or chord <= 0.0:
        raise ValueError(f"Invalid local chord at span station {span_fraction:.3f}.")

    x_tolerance = max(TE_CHORDWISE_TOLERANCE * chord, np.finfo(np.float64).eps)
    te_points = points[chordwise >= te_projection - x_tolerance]
    gap = float(np.ptp(te_points @ thickness_axis))
    te_center = te_points.mean(axis=0)
    return {
        "span_fraction": float(span_fraction),
        "span_position_m": y,
        "chord_m": chord,
        "gap_m": gap,
        "gap_fraction": gap / chord,
        "te_center_xz": (float(te_center[0]), float(te_center[1])),
        "chord_axis_xz": (float(chord_axis[0]), float(chord_axis[1])),
    }


def _te_base_triangle_count(mesh: trimesh.Trimesh) -> int:
    fractions = np.linspace(0.01, 0.99, 33)
    measurements = [_section_measurement(mesh, float(fraction)) for fraction in fractions]
    y_samples = np.asarray([item["span_position_m"] for item in measurements])
    te_centres = np.asarray([item["te_center_xz"] for item in measurements])
    chord_axes = np.asarray([item["chord_axis_xz"] for item in measurements])
    chord_samples = np.asarray([item["chord_m"] for item in measurements])

    face_vertices = mesh.vertices[mesh.faces]
    vertex_y = face_vertices[:, :, 1]
    te_center = np.stack(
        [np.interp(vertex_y, y_samples, te_centres[:, axis]) for axis in range(2)],
        axis=-1,
    )
    chord_axis = np.stack(
        [np.interp(vertex_y, y_samples, chord_axes[:, axis]) for axis in range(2)],
        axis=-1,
    )
    chord_axis /= np.linalg.norm(chord_axis, axis=-1, keepdims=True)
    thickness_axis = np.stack((-chord_axis[:, :, 1], chord_axis[:, :, 0]), axis=-1)
    offsets = face_vertices[:, :, (0, 2)] - te_center
    chordwise_offset = np.sum(offsets * chord_axis, axis=-1)
    thickness_offset = np.sum(offsets * thickness_axis, axis=-1)
    chord = np.interp(vertex_y, y_samples, chord_samples)
    on_te_base = np.all(
        np.abs(chordwise_offset) <= TE_CHORDWISE_TOLERANCE * chord,
        axis=1,
    )
    spans_gap = np.ptp(thickness_offset, axis=1) > np.finfo(np.float64).eps
    return int(np.count_nonzero(on_te_base & spans_gap))


def analyze_te_gap(
    mesh: trimesh.Trimesh,
    stations: Sequence[float] = DEFAULT_STATIONS,
) -> dict[str, Any]:
    """Measure TE gap at span stations and count triangles forming the TE base."""
    bounds = mesh.bounds
    if float(bounds[1, 1] - bounds[0, 1]) <= 0.0:
        raise ValueError("STL span must be greater than zero.")
    measurements = [_section_measurement(mesh, station) for station in stations]
    if not measurements:
        raise ValueError("At least one span station is required.")

    gaps = [item["gap_m"] for item in measurements]
    fractions = [item["gap_fraction"] for item in measurements]
    return {
        "stations": measurements,
        "min_gap_m": min(gaps),
        "mean_gap_m": float(np.mean(gaps)),
        "min_gap_fraction": min(fractions),
        "mean_gap_fraction": float(np.mean(fractions)),
        "te_base_triangles": _te_base_triangle_count(mesh),
        "watertight": bool(mesh.is_watertight),
    }


def predict_naca_te_gap(te_thickness_coefficient: float, thickness_ratio: float, chord: float) -> float:
    """Return full NACA 4-digit TE gap from its polynomial endpoint."""
    return 10.0 * thickness_ratio * (0.1036 + te_thickness_coefficient) * chord


def _boundary_report(
    stl_paths: Sequence[Path],
    merge_tolerance: float,
) -> dict[str, Any]:
    """Count boundary edges after quantizing STL vertices at a merge tolerance."""
    meshes = []
    for path in stl_paths:
        loaded = trimesh.load_mesh(str(path), process=False)
        if isinstance(loaded, trimesh.Scene):
            loaded = loaded.to_geometry()
        if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
            raise ValueError(f"STL contains no triangles: {path}")
        meshes.append(loaded)
    mesh = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    quantized = np.rint(vertices / merge_tolerance).astype(np.int64)
    edge_occurrences: dict[tuple[tuple[int, int, int], tuple[int, int, int]], list[tuple[int, int]]] = {}
    for face in faces:
        for start, end in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            a = tuple(int(value) for value in quantized[start])
            b = tuple(int(value) for value in quantized[end])
            key = (a, b) if a <= b else (b, a)
            edge_occurrences.setdefault(key, []).append((int(start), int(end)))

    bounds = mesh.bounds
    y_min, y_max = float(bounds[0, 1]), float(bounds[1, 1])
    surface_measurements = [
        _section_measurement(mesh, float(fraction))
        for fraction in np.linspace(0.02, 0.98, 49)
    ]
    station_y = np.asarray([item["span_position_m"] for item in surface_measurements])
    te_centres = np.asarray([item["te_center_xz"] for item in surface_measurements])
    chord_axes = np.asarray([item["chord_axis_xz"] for item in surface_measurements])
    chords = np.asarray([item["chord_m"] for item in surface_measurements])

    def empty_regions() -> dict[str, list[float]]:
        return {
            "root seam": [0.0, 0.0],
            "tip": [0.0, 0.0],
            "TE base": [0.0, 0.0],
            "other": [0.0, 0.0],
        }

    def empty_spans(regions: dict[str, list[float]]) -> dict[str, list[float]]:
        return {name: [] for name in regions}

    boundary_regions = empty_regions()
    nonmanifold_regions = empty_regions()
    boundary_spans = empty_spans(boundary_regions)
    nonmanifold_spans = empty_spans(nonmanifold_regions)
    boundary_chords = empty_spans(boundary_regions)
    nonmanifold_chords = empty_spans(nonmanifold_regions)

    def classify(endpoints: np.ndarray) -> tuple[str, float]:
        midpoint = endpoints.mean(axis=0)
        if np.max(np.abs(endpoints[:, 1] - y_min)) <= merge_tolerance * 2.0:
            region = "root seam"
        elif np.max(np.abs(endpoints[:, 1] - y_max)) <= merge_tolerance * 2.0:
            region = "tip"
        else:
            region = ""
        y = float(midpoint[1])
        center = np.asarray([
            np.interp(y, station_y, te_centres[:, axis]) for axis in range(2)
        ])
        axis = np.asarray([
            np.interp(y, station_y, chord_axes[:, axis]) for axis in range(2)
        ])
        axis /= np.linalg.norm(axis)
        chord = float(np.interp(y, station_y, chords))
        offset = endpoints[:, (0, 2)] - center
        near_te = np.all(
            np.abs(offset @ axis) <= max(TE_CHORDWISE_TOLERANCE * chord, merge_tolerance * 2.0)
        )
        if not region:
            region = "TE base" if near_te else "other"
        chord_fraction = float(1.0 + np.mean(offset @ axis) / chord)
        return region, chord_fraction

    for occurrences in edge_occurrences.values():
        if len(occurrences) == 2:
            continue
        start, end = occurrences[0]
        endpoints = vertices[[start, end]]
        midpoint = endpoints.mean(axis=0)
        length = float(np.linalg.norm(endpoints[1] - endpoints[0]))
        if len(occurrences) == 1:
            regions, span_regions = boundary_regions, boundary_spans
        else:
            regions, span_regions = nonmanifold_regions, nonmanifold_spans
            chord_regions = nonmanifold_chords
        if len(occurrences) == 1:
            chord_regions = boundary_chords
        region, chord_fraction = classify(endpoints)
        regions[region][0] += 1
        regions[region][1] += length
        span_regions[region].append(float(midpoint[1]))
        chord_regions[region].append(chord_fraction)

    total_edges = int(sum(values[0] for values in boundary_regions.values()))
    total_length = float(sum(values[1] for values in boundary_regions.values()))
    nonmanifold_edges = int(sum(values[0] for values in nonmanifold_regions.values()))
    nonmanifold_length = float(sum(values[1] for values in nonmanifold_regions.values()))

    def format_regions(regions, span_regions, chord_regions):
        return {
            name: {
                "edges": int(values[0]),
                "length_m": float(values[1]),
                "span_min_m": min(span_regions[name]) if span_regions[name] else None,
                "span_max_m": max(span_regions[name]) if span_regions[name] else None,
                "chord_min_fraction": min(chord_regions[name]) if chord_regions[name] else None,
                "chord_max_fraction": max(chord_regions[name]) if chord_regions[name] else None,
            }
            for name, values in regions.items()
        }

    return {
        "merge_tolerance": merge_tolerance,
        "boundary_edges": total_edges,
        "boundary_length_m": total_length,
        "boundary_regions": format_regions(boundary_regions, boundary_spans, boundary_chords),
        "nonmanifold_edges": nonmanifold_edges,
        "nonmanifold_length_m": nonmanifold_length,
        "nonmanifold_regions": format_regions(nonmanifold_regions, nonmanifold_spans, nonmanifold_chords),
        "watertight_by_edges": total_edges == 0 and nonmanifold_edges == 0,
    }


def _target_passes(
    report: dict[str, Any],
    expected_fraction: float | None,
    tolerance_fraction: float,
) -> bool | None:
    if expected_fraction is None:
        return None
    return all(
        abs(item["gap_fraction"] - expected_fraction) <= tolerance_fraction
        for item in report["stations"]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stl", nargs="+", type=Path, help="STL path(s); pass split patches together")
    parser.add_argument("--te-thickness-frac", type=float)
    parser.add_argument("--tolerance-frac", type=float, default=5.0e-4)
    parser.add_argument(
        "--design-vector",
        nargs=9,
        type=float,
        metavar=("SEMI_SPAN", "TAPER", "TWIST", "SWEEP", "ROOT_TC", "ROOT_MC", "ROOT_P", "TIP_TC", "TIP_MC"),
        help="9-parameter wing design vector used to predict spanwise NACA TE gap",
    )
    parser.add_argument("--target-area", type=float, default=0.3)
    parser.add_argument("--te-thickness-coefficient", type=float, default=-0.1015)
    args = parser.parse_args(argv)
    if args.te_thickness_frac is not None and args.te_thickness_frac <= 0.0:
        parser.error("--te-thickness-frac must be greater than zero.")
    if args.tolerance_frac <= 0.0:
        parser.error("--tolerance-frac must be greater than zero.")

    mesh = load_stl_mesh(args.stl)
    report = analyze_te_gap(mesh)
    if args.design_vector is not None:
        semi_span, taper, _, _, root_tc, _, _, tip_tc, _ = args.design_vector
        if semi_span <= 0.0 or taper <= 0.0 or args.target_area <= 0.0:
            parser.error("SEMI_SPAN, TAPER, and --target-area must be greater than zero.")
        root_chord = args.target_area / (semi_span * (1.0 + taper))
        tip_chord = root_chord * taper
    else:
        root_tc = tip_tc = root_chord = tip_chord = None

    for item in report["stations"]:
        output = (
            f"span={item['span_fraction']:.0%} chord={item['chord_m']:.6g} m "
            f"measured gap={item['gap_m']:.6g} m ({item['gap_fraction']:.6%} chord)"
        )
        if args.design_vector is not None:
            eta = item["span_fraction"]
            thickness_ratio = root_tc + eta * (tip_tc - root_tc)
            chord = root_chord + eta * (tip_chord - root_chord)
            predicted_gap = predict_naca_te_gap(
                args.te_thickness_coefficient,
                thickness_ratio,
                chord,
            )
            output += (
                f" predicted={predicted_gap:.6g} m "
                f"(t={thickness_ratio:.6g}, chord={chord:.6g} m)"
            )
        print(output)
    print(
        f"TE gap min/mean: {report['min_gap_m']:.6g}/{report['mean_gap_m']:.6g} m; "
        f"{report['min_gap_fraction']:.6%}/{report['mean_gap_fraction']:.6%} chord"
    )
    print(f"Triangles on TE base: {report['te_base_triangles']}")
    print(f"Watertight: {'yes' if report['watertight'] else 'no'}")
    for tolerance in DEFAULT_MERGE_TOLERANCES:
        boundary = _boundary_report(args.stl, tolerance)
        print(
            f"merge tolerance={tolerance:.1e} m: boundary edges={boundary['boundary_edges']} "
            f"total length={boundary['boundary_length_m']:.6g} m; "
            f"nonmanifold edges={boundary['nonmanifold_edges']} "
            f"total length={boundary['nonmanifold_length_m']:.6g} m; "
            f"watertight={boundary['watertight_by_edges']}"
        )
        for region, stats in boundary["boundary_regions"].items():
            if stats["edges"]:
                print(
                    f"  boundary {region}: {stats['edges']} edges, {stats['length_m']:.6g} m, "
                    f"span={stats['span_min_m']:.6g}..{stats['span_max_m']:.6g} m, "
                    f"x/c={stats['chord_min_fraction']:.6g}..{stats['chord_max_fraction']:.6g}"
                )
        for region, stats in boundary["nonmanifold_regions"].items():
            if stats["edges"]:
                print(
                    f"  nonmanifold {region}: {stats['edges']} edges, {stats['length_m']:.6g} m, "
                    f"span={stats['span_min_m']:.6g}..{stats['span_max_m']:.6g} m, "
                    f"x/c={stats['chord_min_fraction']:.6g}..{stats['chord_max_fraction']:.6g}"
                )

    passed = _target_passes(report, args.te_thickness_frac, args.tolerance_frac)
    if passed is None:
        print("TE thickness target: not supplied (baseline measurement only)")
    else:
        result = "PASS" if passed else "FAIL"
        print(
            f"TE thickness target {args.te_thickness_frac:.6%} +/- "
            f"{args.tolerance_frac:.6%}: {result}"
        )
        if not passed:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
