import math
from pathlib import Path

import numpy as np
import pytest
import trimesh
import tools.remesh_stl as remesh_stl

from tools.remesh_stl import (
    MAX_SURFACE_DEVIATION_MM,
    SAMPLE_COUNT,
    _boundary_edges,
    _boundary_signature,
    _gated_deviation_max,
    _minimum_angles,
    main,
    process_stl,
    _reproject_to_original,
)


def _extruded_airfoil(
    scale: float = 1.0, *, non_manifold_tip: bool = False
) -> trimesh.Trimesh:
    chord = 100.0
    x = np.linspace(0.0, 1.0, 65)
    thickness = (
        5.0
        * 0.12
        * (
            0.2969 * np.sqrt(x)
            - 0.1260 * x
            - 0.3516 * x**2
            + 0.2843 * x**3
            - 0.1015 * x**4
        )
        * chord
    )
    contour = np.vstack(
        (
            np.column_stack((x[::-1], thickness[::-1])),
            np.column_stack((x[1:-1], -thickness[1:-1])),
        )
    )
    span_stations = (0.0, 0.21, 5.0, 15.0, 30.0)
    ring_size = len(contour)
    vertices = np.array(
        [
            (x_coord * chord, span, z_coord)
            for span in span_stations
            for x_coord, z_coord in contour
        ],
        dtype=np.float64,
    )
    faces = []
    for station in range(len(span_stations) - 1):
        for index in range(ring_size):
            next_index = (index + 1) % ring_size
            a = station * ring_size + index
            b = station * ring_size + next_index
            c = (station + 1) * ring_size + next_index
            d = (station + 1) * ring_size + index
            faces.extend(((a, b, c), (a, c, d)))

    tip_center = len(vertices)
    vertices = np.vstack((vertices, (50.0, span_stations[-1], 0.0)))
    tip_start = (len(span_stations) - 1) * ring_size
    for index in range(ring_size):
        faces.append(
            (
                tip_center,
                tip_start + index,
                tip_start + (index + 1) % ring_size,
            )
        )

    if non_manifold_tip:
        edge_vertex = tip_start + 20
        midpoint = (vertices[tip_center] + vertices[edge_vertex]) / 2.0
        extra_points = (
            midpoint + np.array((0.0, -0.001, 0.0)),
            midpoint + np.array((0.0, 0.0, 0.001)),
            midpoint + np.array((0.0, -0.001, 0.001)),
        )
        for point in extra_points:
            new_vertex = len(vertices)
            vertices = np.vstack((vertices, point))
            faces.append((tip_center, edge_vertex, new_vertex))

    mesh = trimesh.Trimesh(
        vertices=vertices * scale,
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    return mesh


def _write_ascii_stl(path: Path, mesh: trimesh.Trimesh) -> None:
    with path.open("w", encoding="ascii") as output:
        output.write("solid synthetic_airfoil\n")
        triangles = list(mesh.triangles)
        first_triangle = triangles[0]
        degenerate = np.array((first_triangle[0], first_triangle[0], first_triangle[1]))
        triangles.extend((first_triangle, degenerate))
        for triangle in triangles:
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            norm = np.linalg.norm(normal)
            if norm:
                normal /= norm
            output.write(
                f"  facet normal {normal[0]} {normal[1]} {normal[2]}\n"
                "    outer loop\n"
            )
            for vertex in triangle:
                output.write(f"      vertex {vertex[0]} {vertex[1]} {vertex[2]}\n")
            output.write("    endloop\n  endfacet\n")
        output.write("endsolid synthetic_airfoil\n")


def test_minimum_angle_reports_sliver_triangles():
    mesh = trimesh.Trimesh(
        vertices=np.array(((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (0.01, 0.01, 0.0))),
        faces=np.array(((0, 1, 2),)),
        process=False,
    )

    assert _minimum_angles(mesh)[0] < 1.0


def test_report_only_does_not_write_output(tmp_path, capsys):
    source = tmp_path / "synthetic.stl"
    _write_ascii_stl(source, _extruded_airfoil())

    result = process_stl(source, report_only=True, units="mm")

    assert result is None
    assert not (tmp_path / "wing_surface_remeshed.stl").exists()
    assert "Edges < 0.5 mm:" in capsys.readouterr().out


def test_remeshes_synthetic_extruded_airfoil_with_slivers(
    tmp_path, monkeypatch, capsys
):
    source = tmp_path / "synthetic.stl"
    _write_ascii_stl(source, _extruded_airfoil())

    apply_filter = remesh_stl._apply_filter
    remesh_parameters = {}

    def capture_filter(mesh_set, filter_name, required_parameters, **parameters):
        if filter_name == "meshing_merge_close_vertices":
            remesh_parameters["merge_threshold"] = parameters["threshold"]
        elif filter_name == "meshing_isotropic_explicit_remeshing":
            remesh_parameters.update(parameters)
        return apply_filter(mesh_set, filter_name, required_parameters, **parameters)

    monkeypatch.setattr("tools.remesh_stl._apply_filter", capture_filter)
    result = process_stl(
        source,
        units="mm",
        merge_mm=0.15,
        target_edge_mm=2.5,
        feature_deg=24.0,
        max_deviation_mm=0.06,
    )

    assert result == tmp_path / "wing_surface_remeshed_EXPERIMENT.stl"
    assert result.is_file()
    assert result.read_text(encoding="ascii").startswith("solid wing_surface\n")
    output = trimesh.load_mesh(result, process=True)
    assert np.all(output.vertices[:, 1] >= -1e-7)
    assert math.isclose(output.bounds[0, 1], 0.0, abs_tol=1e-7)
    assert len(output.faces) > 0
    assert len(np.unique(np.sort(output.faces, axis=1), axis=0)) == len(output.faces)
    assert np.all(output.area_faces > 0.0)
    assert remesh_parameters["merge_threshold"].value() == pytest.approx(0.15)
    assert remesh_parameters["targetlen"].value() == pytest.approx(2.5)
    assert remesh_parameters["featuredeg"] == 24.0
    report = capsys.readouterr().out
    assert "Maximum Old-to-new surface deviation:" in report
    assert "Maximum New-to-old surface deviation:" in report
    assert "Old-to-new leading edge region deviation:" in report
    assert "New-to-old trailing edge region deviation:" in report
    assert "Worst old-to-new deviation samples (x/chord, y/span):" in report
    assert "Cleanup stage old->clean surface deviation: max=" in report
    assert "Cleanup stage clean->old surface deviation: max=" in report
    assert "Cleanup stage non-manifold edges after cleanup: 0" in report
    assert "Worst cleanup old->clean deviation samples (x/chord, y/span):" in report
    assert "must not be used in the BO pipeline" in report
    cleanup_worst_section = report.split(
        "Worst cleanup old->clean deviation samples (x/chord, y/span):\n", 1
    )[1].split("Worst old-to-new deviation samples (x/chord, y/span):", 1)[0]
    assert sum(
        line.startswith(("  1: ", "  2: ", "  3: ", "  4: ", "  5: "))
        for line in cleanup_worst_section.splitlines()
    ) == 5


def test_symmetric_deviation_check_blocks_output(tmp_path, monkeypatch, capsys):
    source = tmp_path / "synthetic.stl"
    _write_ascii_stl(source, _extruded_airfoil())
    calls = 0

    def directional_deviations(source_mesh, _target):
        nonlocal calls
        calls += 1
        points = np.repeat(source_mesh.vertices[:1], SAMPLE_COUNT, axis=0)
        regions = np.zeros((SAMPLE_COUNT, 2), dtype=bool)
        regions[: SAMPLE_COUNT // 2, 0] = True
        regions[SAMPLE_COUNT // 2 :, 1] = True
        distances = np.zeros(SAMPLE_COUNT)
        if calls == 4:
            distances[:] = MAX_SURFACE_DEVIATION_MM
        return points, distances, regions

    monkeypatch.setattr("tools.remesh_stl._surface_deviations", directional_deviations)
    with pytest.raises(ValueError, match="Acceptance checks failed"):
        process_stl(source, units="mm")

    report = capsys.readouterr().out
    assert calls == 4
    assert "Maximum New-to-old surface deviation: 0.05 mm" in report
    assert not (tmp_path / "wing_surface_remeshed.stl").exists()


def test_tip_exempt_samples_are_reported_and_excluded_from_gate(
    tmp_path, monkeypatch, capsys
):
    source = tmp_path / "synthetic_tip.stl"
    _write_ascii_stl(source, _extruded_airfoil())
    calls = 0

    def directional_deviations(source_mesh, _target):
        nonlocal calls
        calls += 1
        points = np.repeat(source_mesh.vertices[:1], SAMPLE_COUNT, axis=0)
        if calls == 4:
            points[:, 1] = source_mesh.bounds[1, 1]
        regions = np.zeros((SAMPLE_COUNT, 2), dtype=bool)
        regions[: SAMPLE_COUNT // 2, 0] = True
        regions[SAMPLE_COUNT // 2 :, 1] = True
        distances = np.zeros(SAMPLE_COUNT)
        if calls == 4:
            distances[:] = MAX_SURFACE_DEVIATION_MM
        return points, distances, regions

    monkeypatch.setattr("tools.remesh_stl._surface_deviations", directional_deviations)
    result = process_stl(source, units="mm", tip_exempt_fraction=0.5)

    report = capsys.readouterr().out
    assert result == tmp_path / "wing_surface_remeshed.stl"
    assert "WARNING: tip samples" in report
    assert "New-to-old tip-exempt deviation:" in report


def test_reproject_preserves_root_boundary_and_projects_other_vertices():
    original = _extruded_airfoil()
    result = original.copy()
    boundary = _boundary_edges(result)
    root_vertices = np.unique(boundary)
    original_root_positions = result.vertices[root_vertices].copy()
    movable = np.ones(len(result.vertices), dtype=bool)
    movable[root_vertices] = False
    result.vertices[movable, 2] += 0.1
    boundary_signature = _boundary_signature(result)

    _reproject_to_original(original, result, boundary_tolerance=1e-7, scale_to_mm=1.0)

    assert np.array_equal(result.vertices[root_vertices], original_root_positions)
    assert _boundary_signature(result) == boundary_signature
    _, distances, _ = trimesh.proximity.closest_point(
        original, result.vertices[movable]
    )
    assert np.max(distances) < 1e-6


def test_cleanup_report_precedes_non_manifold_failure(tmp_path, monkeypatch, capsys):
    source = tmp_path / "non_manifold.stl"
    _write_ascii_stl(source, _extruded_airfoil())
    original_loader = remesh_stl._trimesh_from_current
    non_manifold_mesh = trimesh.Trimesh(
        vertices=np.array(
            (
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 1.0, 1.0),
                (0.0, 1.0, 2.0),
            )
        ),
        faces=np.array(((0, 1, 2), (1, 0, 3), (0, 1, 4))),
        process=False,
    )

    def load_non_manifold_after_cleanup(mesh_set, *, process=True):
        if process:
            return non_manifold_mesh
        return original_loader(mesh_set, process=process)

    def zero_deviations(source_mesh, _target):
        points = np.repeat(source_mesh.vertices[:1], SAMPLE_COUNT, axis=0)
        regions = np.zeros((SAMPLE_COUNT, 2), dtype=bool)
        regions[: SAMPLE_COUNT // 2, 0] = True
        regions[SAMPLE_COUNT // 2 :, 1] = True
        return points, np.zeros(SAMPLE_COUNT), regions

    monkeypatch.setattr("tools.remesh_stl._surface_deviations", zero_deviations)
    monkeypatch.setattr(
        "tools.remesh_stl._trimesh_from_current", load_non_manifold_after_cleanup
    )
    with pytest.raises(
        ValueError,
        match=r"non-manifold edges.*x/chord=0.500000, y/span=0.000000, length=1 mm",
    ):
        process_stl(source, units="mm")

    output = capsys.readouterr().out
    assert "Cleanup stage old->clean surface deviation: max=" in output
    assert "Cleanup stage clean->old surface deviation: max=" in output
    assert "Cleanup stage non-manifold edges after cleanup: 1" in output


def test_non_manifold_error_includes_normalized_position_and_mm_length():
    mesh = trimesh.Trimesh(
        vertices=np.array(
            (
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, -1.0, 0.0),
                (0.0, 0.0, 1.0),
            )
        ),
        faces=np.array(((0, 1, 2), (1, 0, 3), (0, 1, 4))),
        process=False,
    )

    with pytest.raises(
        ValueError,
        match=r"x/chord=0.500000, y/span=0.500000, length=1000 mm",
    ):
        _boundary_edges(mesh, scale_to_mm=1000.0)


def test_cli_passes_remesh_options(tmp_path, monkeypatch):
    input_path = tmp_path / "wing.stl"
    passed = {}

    def fake_process_stl(path, **kwargs):
        passed["path"] = path
        passed.update(kwargs)

    monkeypatch.setattr("tools.remesh_stl.process_stl", fake_process_stl)

    assert (
        main(
            [
                str(input_path),
                "--units",
                "mm",
                "--merge-mm",
                "0.15",
                "--max-hole-edges",
                "8",
                "--target-edge-mm",
                "2.25",
                "--feature-deg",
                "27.5",
                "--max-deviation-mm",
                "0.06",
                "--reproject",
                "--tip-exempt-fraction",
                "0.1",
            ]
        )
        == 0
    )
    assert passed == {
        "path": input_path,
        "report_only": False,
        "units": "mm",
        "merge_mm": 0.15,
        "max_hole_edges": 8,
        "target_edge_mm": 2.25,
        "feature_deg": 27.5,
        "max_deviation_mm": 0.06,
        "reproject": True,
        "tip_exempt_fraction": 0.1,
    }


def test_metre_report_matches_millimetre_edge_counts_and_bins(tmp_path, capsys):
    mm_source = tmp_path / "synthetic_mm.stl"
    metre_source = tmp_path / "synthetic_m.stl"
    _write_ascii_stl(mm_source, _extruded_airfoil())
    _write_ascii_stl(metre_source, _extruded_airfoil(scale=0.001))

    process_stl(mm_source, report_only=True, units="mm")
    mm_report = capsys.readouterr().out
    process_stl(metre_source, report_only=True, units="m")
    metre_report = capsys.readouterr().out

    def short_edge_report(report):
        lines = report.splitlines()
        start = lines.index("  Edges < 0.5 mm: 128")
        end = next(
            index
            for index in range(start + 1, len(lines))
            if lines[index].startswith("  Edge lengths:")
        )
        return lines[start:end]

    assert short_edge_report(metre_report) == short_edge_report(mm_report)


@pytest.mark.parametrize(
    ("scale", "units", "message"),
    (
        (1.0, "m", "too large for units=m"),
        (0.001, "mm", "too small for units=mm"),
    ),
)
def test_rejects_units_that_conflict_with_bbox(tmp_path, scale, units, message):
    source = tmp_path / "synthetic.stl"
    _write_ascii_stl(source, _extruded_airfoil(scale=scale))

    with pytest.raises(ValueError, match=message):
        process_stl(source, units=units)


def test_repairs_four_face_tip_edge_and_keeps_root_open(tmp_path, capsys):
    source = tmp_path / "non_manifold_tip.stl"
    _write_ascii_stl(source, _extruded_airfoil(non_manifold_tip=True))

    result = process_stl(source, units="mm")

    report = capsys.readouterr().out
    assert "Cleanup stage non-manifold edges after cleanup: 0" in report
    output = trimesh.load_mesh(result, process=True)
    boundary_edges = _boundary_edges(output)
    boundary_vertices = np.unique(boundary_edges)
    assert np.all(np.abs(output.vertices[boundary_vertices, 1]) < 1e-7)
    assert len(boundary_edges) > 0


def test_zero_merge_skips_merge_filter(tmp_path, monkeypatch):
    source = tmp_path / "no_merge.stl"
    _write_ascii_stl(source, _extruded_airfoil())
    apply_filter = remesh_stl._apply_filter
    applied_filters = []

    def capture_filter(mesh_set, filter_name, required_parameters, **parameters):
        applied_filters.append(filter_name)
        return apply_filter(mesh_set, filter_name, required_parameters, **parameters)

    monkeypatch.setattr("tools.remesh_stl._apply_filter", capture_filter)
    process_stl(source, units="mm", merge_mm=0.0)

    assert "meshing_merge_close_vertices" not in applied_filters
