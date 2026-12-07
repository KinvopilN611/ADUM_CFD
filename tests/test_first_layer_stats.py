from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

from scripts.first_layer_stats import (
    _face_skewness,
    _iter_face_rows,
    _read_numeric_list,
    analyze_case,
    analyze_mesh_quality,
    write_mesh_quality_outputs,
    write_outputs,
)


def _foam_file(path: Path, header_class: str, values: str, count: int) -> None:
    path.write_text(
        "FoamFile\n{\n format ascii;\n class %s;\n}\n%d\n(\n%s\n)\n"
        % (header_class, count, values),
        encoding="ascii",
    )


def _synthetic_three_layer_case(case_dir: Path) -> Path:
    mesh = case_dir / "constant" / "polyMesh"
    mesh.mkdir(parents=True)
    thicknesses = (13.6e-6, 20e-6, 30e-6)
    shear = np.tan(np.deg2rad(65.5))
    z_values = [0.0]
    for thickness in thicknesses:
        z_values.append(z_values[-1] + thickness)
    points = []
    for z in z_values:
        x_shift = shear * z
        points.extend(
            (
                (x_shift, 0, z),
                (1 + x_shift, 0, z),
                (1 + x_shift, 1, z),
                (x_shift, 1, z),
            )
        )
    _foam_file(
        mesh / "points",
        "vectorField",
        "\n".join(f"({x} {y} {z:.12g})" for x, y, z in points),
        len(points),
    )

    internal_faces = []
    boundary_faces = [("wing_surface", 0, [3, 2, 1, 0])]
    boundary_owners = [0]
    for cell in range(3):
        bottom = 4 * cell
        top = bottom + 4
        if cell < 2:
            internal_faces.append([top, top + 1, top + 2, top + 3])
        boundary_faces.extend(
            [
                ("walls", cell, [bottom + 3, bottom, top, top + 3]),
                ("walls", cell, [bottom + 1, bottom + 2, top + 2, top + 1]),
                ("walls", cell, [bottom, bottom + 1, top + 1, top]),
                ("walls", cell, [bottom + 2, bottom + 3, top + 3, top + 2]),
            ]
        )
    boundary_faces.append(("top", 2, [12, 13, 14, 15]))
    boundary_owners.extend([cell for _, cell, _ in boundary_faces[1:]])

    faces = internal_faces + [face for _, _, face in boundary_faces]
    owners = [0, 1] + boundary_owners
    _foam_file(
        mesh / "faces",
        "faceList",
        "\n".join(f"{len(face)}({' '.join(map(str, face))})" for face in faces),
        len(faces),
    )
    _foam_file(mesh / "owner", "labelList", "\n".join(map(str, owners)), len(owners))
    _foam_file(mesh / "neighbour", "labelList", "1\n2", 2)

    boundary_text = """wing_surface
{
    type wall;
    nFaces 1;
    startFace 2;
}
walls
{
    type wall;
    nFaces 12;
    startFace 3;
}
top
{
    type wall;
    nFaces 1;
    startFace 15;
}
"""
    _foam_file(mesh / "boundary", "polyBoundaryMesh", boundary_text, 3)
    return case_dir


def test_three_layer_flat_plate_first_cell_height_and_outputs(tmp_path: Path) -> None:
    case_dir = _synthetic_three_layer_case(tmp_path / "synthetic")
    result = analyze_case(case_dir, target_um=13.6)

    assert result["label_size"] == 4
    assert result["overall"]["count"] == 1
    assert np.isclose(result["overall"]["p50_um"], 13.6, atol=1e-6)
    assert np.isclose(result["overall"]["p90_um"], 13.6, atol=1e-6)
    assert np.isclose(result["overall"]["fraction_le_2x"], 1.0)
    assert np.isclose(result["overall"]["yplus_p50"], 1.0, atol=1e-6)
    assert len(result["chordwise"]) == len(result["spanwise"]) == 10

    csv_path, vtk_path = write_outputs(result, tmp_path / "output", "synthetic")
    assert csv_path.read_text(encoding="utf-8").splitlines()[0] == "x,y,z,h1_um"
    vtk = vtk_path.read_text(encoding="ascii")
    assert "DATASET POLYDATA" in vtk
    assert "SCALARS h1_um double 1" in vtk


def test_internal_face_non_orthogonality_and_outputs(tmp_path: Path) -> None:
    case_dir = _synthetic_three_layer_case(tmp_path / "skewed")
    result = analyze_mesh_quality(case_dir)

    assert result["internal_face_count"] == 2
    assert result["overall"]["count"] == 2
    assert np.isclose(result["overall"]["max_deg"], 65.5, atol=1e-6)
    assert np.isclose(result["overall"]["mean_deg"], 65.5, atol=1e-6)
    assert result["overall"]["count_gt_60"] == 2
    assert result["overall"]["count_gt_65"] == 2
    assert result["overall"]["count_gt_70"] == 0
    assert result["overall"]["count_gt_80"] == 0
    assert result["skewness"]["count"] == 16
    assert result["skewness"]["max"] is not None
    assert result["skewness"]["count_gt_4"] == 6
    assert result["adjacent_face_count"] == 1
    assert len(result["chordwise"]) == len(result["spanwise"]) == 10
    assert sum(item["count"] for item in result["chordwise"]) == 1

    csv_path, vtk_path = write_mesh_quality_outputs(result, tmp_path / "quality", "skewed")
    assert csv_path.read_text(encoding="utf-8").splitlines()[0] == (
        "face_index,x,y,z,non_orthogonality_deg"
    )
    vtk = vtk_path.read_text(encoding="ascii")
    assert "DATASET POLYDATA" in vtk
    assert "POLYGONS 1" in vtk
    assert "SCALARS non_orthogonality_deg double 1" in vtk


def test_internal_face_skewness_counts_values_above_four() -> None:
    vertices = np.array(
        [[[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0],
          [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]]]
    )
    skewness = _face_skewness(
        vertices,
        np.array([[0.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 1.0]]),
        np.array([[0.0, 0.0, -1.0]]),
        np.array([[10.0, 0.0, 0.1]]),
    )

    assert skewness[0] > 4.0


def test_reads_compressed_ascii_poly_mesh_file(tmp_path: Path) -> None:
    case_dir = _synthetic_three_layer_case(tmp_path / "compressed")
    points = case_dir / "constant" / "polyMesh" / "points"
    compressed = points.with_name("points.gz")
    with points.open("rb") as source, gzip.open(compressed, "wb") as target:
        target.write(source.read())
    points.unlink()

    result = analyze_case(case_dir)
    assert np.isclose(result["overall"]["p50_um"], 13.6, atol=1e-6)


def test_reads_binary_mesh_with_64_bit_labels(tmp_path: Path) -> None:
    case_dir = _synthetic_three_layer_case(tmp_path / "binary")
    mesh = case_dir / "constant" / "polyMesh"
    points = _read_numeric_list(mesh, "points", components=3)
    owner = _read_numeric_list(mesh, "owner")
    neighbour = _read_numeric_list(mesh, "neighbour")
    faces = [row for _, row in _iter_face_rows(mesh)]

    def write_binary(name: str, class_name: str, count: int, payload: bytes) -> None:
        (mesh / name).write_bytes(
            (
                'FoamFile\n{\n format binary;\n class %s;\n'
                ' arch "LSB;label=64;scalar=64";\n}\n%d\n(\n'
                % (class_name, count)
            ).encode("ascii")
            + payload
            + b"\n)\n"
        )

    write_binary("points", "vectorField", len(points), points.astype("<f8").tobytes())
    write_binary("owner", "labelList", len(owner), owner.astype("<i8").tobytes())
    write_binary(
        "neighbour", "labelList", len(neighbour), neighbour.astype("<i8").tobytes()
    )
    face_payload = b"".join(
        np.asarray([len(face), *face], dtype="<i8").tobytes() for face in faces
    )
    write_binary("faces", "faceList", len(faces), face_payload)

    result = analyze_case(case_dir)
    assert result["label_size"] == 8
    assert np.isclose(result["overall"]["p50_um"], 13.6, atol=1e-6)
