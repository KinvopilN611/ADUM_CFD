import csv
import math
from pathlib import Path

import numpy as np

from scripts.bad_quality_faces import analyze_case, write_outputs


def _foam_file(path: Path, header_class: str, values: str, count: int) -> None:
    path.write_text(
        "FoamFile\n{\n format ascii;\n class %s;\n}\n%d\n(\n%s\n)\n"
        % (header_class, count, values),
        encoding="ascii",
    )


def _synthetic_sheared_case(case_dir: Path) -> Path:
    mesh_dir = case_dir / "constant" / "polyMesh"
    mesh_dir.mkdir(parents=True)

    thicknesses = (13.6e-6, 20e-6, 30e-6)
    shear = math.tan(math.radians(75.0))
    z_values = [0.0]
    for thickness in thicknesses:
        z_values.append(z_values[-1] + thickness)
    points = []
    for z in z_values:
        x_shift = shear * z
        points.extend(
            (
                (x_shift, 0, z),
                (0.02 + x_shift, 0, z),
                (0.02 + x_shift, 1, z),
                (x_shift, 1, z),
            )
        )
    _foam_file(
        mesh_dir / "points",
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
    boundary_owners.extend(cell for _, cell, _ in boundary_faces[1:])
    faces = internal_faces + [face for _, _, face in boundary_faces]

    _foam_file(
        mesh_dir / "faces",
        "faceList",
        "\n".join(f"{len(face)}({' '.join(map(str, face))})" for face in faces),
        len(faces),
    )
    owners = [0, 1] + boundary_owners
    _foam_file(mesh_dir / "owner", "labelList", "\n".join(map(str, owners)), len(owners))
    _foam_file(mesh_dir / "neighbour", "labelList", "1\n2", 2)

    surface_dir = case_dir / "constant" / "triSurface"
    surface_dir.mkdir(parents=True)
    (surface_dir / "wing_surface.stl").write_text(
        """solid wing_surface
facet normal 0 0 1
 outer loop
  vertex 0 0 0
  vertex 0.02 0 0
  vertex 0.02 1 0
 endloop
endfacet
facet normal 0 0 1
 outer loop
  vertex 0 0 0
  vertex 0.02 1 0
  vertex 0 1 0
 endloop
endfacet
endsolid wing_surface
""",
        encoding="ascii",
    )
    return case_dir


def test_bad_quality_rows_histograms_and_te_percentage(tmp_path: Path) -> None:
    case_dir = _synthetic_sheared_case(tmp_path / "synthetic")

    result = analyze_case(case_dir)

    assert result["internal_face_count"] == 2
    assert len(result["bad_faces"]) == 2
    assert all(
        np.isclose(row["non_orthogonality_deg"], 75.0, atol=1e-6)
        for row in result["bad_faces"]
    )
    assert result["bad_cells"]
    assert all(row["cell_skewness"] > 3.0 for row in result["bad_cells"])
    assert result["near_te_bad_face_count"] == 2
    assert result["near_te_bad_face_percent"] == 100.0
    for entity, count in (
        ("bad_faces", len(result["bad_faces"])),
        ("bad_cells", len(result["bad_cells"])),
    ):
        for variable in ("x_c", "distance_to_te_mm", "span_fraction"):
            assert sum(
                row["count"] for row in result["histograms"][entity][variable]
            ) == count

    output_paths = write_outputs(result, tmp_path / "report")
    assert [path.name for path in output_paths] == [
        "bad_non_orthogonal_faces.csv",
        "bad_skewness_cells.csv",
        "bad_quality_histograms.csv",
        "bad_quality_report.txt",
    ]
    with output_paths[0].open(newline="", encoding="utf-8") as source:
        face_rows = list(csv.DictReader(source))
    assert len(face_rows) == 2
    assert "100.00%" in output_paths[3].read_text(encoding="utf-8")
