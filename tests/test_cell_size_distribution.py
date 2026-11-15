import csv
import math
from pathlib import Path

from scripts.cell_size_distribution import analyze_case, write_outputs


def _write_poly_mesh(case_dir: Path) -> None:
    mesh_dir = case_dir / "constant" / "polyMesh"
    mesh_dir.mkdir(parents=True)

    def write_list(name: str, class_name: str, count: int, rows: str) -> None:
        (mesh_dir / name).write_text(
            f"""FoamFile
{{
    version 2.0;
    format ascii;
    class {class_name};
    object {name};
}}
{count}
(
{rows}
)
""",
            encoding="ascii",
        )

    points = (
        "(0.1 0.1 0)",
        "(0.2 0.1 0)",
        "(0.2 0.2 0)",
        "(0.1 0.2 0)",
        "(0.1 0.1 0.1)",
        "(0.2 0.1 0.1)",
        "(0.2 0.2 0.1)",
        "(0.1 0.2 0.1)",
    )
    faces = (
        "4(0 3 2 1)",
        "4(4 5 6 7)",
        "4(0 1 5 4)",
        "4(1 2 6 5)",
        "4(2 3 7 6)",
        "4(3 0 4 7)",
    )
    write_list("points", "vectorField", 8, "\n".join(points))
    write_list("faces", "faceList", 6, "\n".join(faces))
    write_list("owner", "labelList", 6, "\n".join("0" for _ in faces))
    write_list("neighbour", "labelList", 0, "")

    surface_dir = case_dir / "constant" / "triSurface"
    surface_dir.mkdir(parents=True)
    (surface_dir / "wing_surface.stl").write_text(
        """solid wing_surface
facet normal 0 0 1
 outer loop
  vertex 0.15 0.15 0
  vertex 0.16 0.15 0
  vertex 0.15 0.16 0
 endloop
endfacet
endsolid wing_surface
""",
        encoding="ascii",
    )


def test_analyze_case_reports_sizes_distances_and_wake_counts(tmp_path: Path) -> None:
    case_dir = tmp_path / "case"
    _write_poly_mesh(case_dir)

    result = analyze_case(case_dir)

    assert result["cell_count"] == 1
    assert math.isclose(result["total_volume_m3"], 0.001, rel_tol=1e-12)
    assert result["size_bins"][9]["bin"] == "64-128"
    assert result["size_bins"][9]["cell_count"] == 1
    assert math.isclose(result["size_bins"][9]["total_volume_m3"], 0.001)
    assert result["distance_bins"][2] == {"bin": ">20-65.7", "cell_count": 1}
    assert result["wake_counts"] == {"inside": 1, "outside": 0}

    output_dir = tmp_path / "report"
    outputs = write_outputs(result, output_dir)
    assert [path.name for path in outputs] == [
        "equivalent_size_bins.csv",
        "surface_distance_bins.csv",
        "wake_box_counts.csv",
        "cell_size_distribution.txt",
    ]
    with (output_dir / "equivalent_size_bins.csv").open(
        newline="", encoding="utf-8"
    ) as source:
        size_rows = list(csv.DictReader(source))
    assert size_rows[9]["cell_count"] == "1"
    assert "Total volume: 0.001 m^3" in (output_dir / "cell_size_distribution.txt").read_text(
        encoding="utf-8"
    )
