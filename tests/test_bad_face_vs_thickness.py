import csv
from pathlib import Path

import pytest

from modules.openfoam_runner.stl_geometry import Triangle, write_ascii_stl
from scripts.bad_face_vs_thickness import analyze_faces, format_report, main


def _write_tapered_wedge(path: Path) -> Path:
    triangles: list[Triangle] = []
    for z in (-0.00025, 0.00025):
        root_le = (0.0, 0.0, z)
        root_te = (0.006, 0.0, z)
        tip_te = (0.003, 1.0, z)
        tip_le = (0.0, 1.0, z)
        triangles.extend(
            (
                {
                    "norm": (0.0, 0.0, 1.0),
                    "v1": root_le,
                    "v2": root_te,
                    "v3": tip_te,
                },
                {
                    "norm": (0.0, 0.0, 1.0),
                    "v1": root_le,
                    "v2": tip_te,
                    "v3": tip_le,
                },
            )
        )
    write_ascii_stl(str(path), "tapered_wedge", triangles)
    return path


def test_face_metrics_on_synthetic_tapered_wedge(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    stl_path = _write_tapered_wedge(tmp_path / "wing_surface.stl")
    csv_path = tmp_path / "first_layer.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("x", "y", "z", "h1_um"))
        writer.writerows(
            (
                (0.0042, 0.25, 0.0, 50.0),
                (0.00105, 0.25, 0.0, 20.0),
                (0.003, 0.75, 0.0, 41.0),
                (0.00075, 0.75, 0.0, 40.8),
            )
        )

    samples = analyze_faces(csv_path, stl_path)
    assert [sample.bad for sample in samples] == [True, False, True, False]
    assert [sample.thickness_mm for sample in samples] == pytest.approx([0.5] * 4)
    assert [sample.chord_mm for sample in samples] == pytest.approx(
        [5.25, 5.25, 3.75, 3.75]
    )
    assert [sample.x_c for sample in samples] == pytest.approx([0.8, 0.2, 0.8, 0.2])
    assert [sample.distance_to_te_mm for sample in samples] == pytest.approx(
        [1.05, 4.2, 0.75, 3.0]
    )

    report = format_report(samples)
    assert "Faces: 4 total; 2 bad; 2 good" in report
    assert "Local absolute thickness" in report
    assert "Absolute distance to trailing edge" in report
    assert "Chord fraction x/c" in report
    assert "Local thickness at 50% bad: 0.500 mm" in report

    output_dir = tmp_path / "report"
    monkeypatch.setattr(
        "sys.argv",
        [
            "bad_face_vs_thickness.py",
            "--csv",
            str(csv_path),
            "--stl",
            str(stl_path),
            "--output-dir",
            str(output_dir),
        ],
    )
    main()
    printed = capsys.readouterr().out
    saved_report = (output_dir / "bad_face_vs_thickness.txt").read_text(
        encoding="utf-8"
    )
    assert "Faces: 4 total; 2 bad; 2 good" in printed
    assert saved_report in printed
