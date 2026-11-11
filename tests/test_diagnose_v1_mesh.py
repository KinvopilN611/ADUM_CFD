from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from scripts import diagnose_v1_mesh
from modules.openfoam_runner.cluster_runner import ClusterConfig


REMOTE_BASE = "/home/adum/openfoam_test"


def _write_summary(path: Path, include_remote_paths: bool) -> None:
    rows = []
    for variant in ("V0", "V1"):
        row = {"variant": variant}
        if include_remote_paths:
            row["remote_case_dir"] = f"{REMOTE_BASE}/mesh_sweep/run/{variant}"
        rows.append(row)
    path.write_text(json.dumps(rows), encoding="utf-8")


def test_parse_case_from_checkmesh_header() -> None:
    text = (
        "Build : OpenFOAM\n"
        "Exec : checkMesh\n"
        f"Case : {REMOTE_BASE}/mesh_sweep/run/V1\n"
        "nProcs : 1\n"
    )

    assert diagnose_v1_mesh.parse_case_from_checkmesh(text) == (
        f"{REMOTE_BASE}/mesh_sweep/run/V1"
    )


@pytest.mark.parametrize(
    "path",
    [
        "/home/adum/openfoam_test/a b",
        "/home/adum/openfoam_test/a'b",
        '/home/adum/openfoam_test/a"b',
        "/home/adum/openfoam_test/a;b",
        "/home/adum/openfoam_test/a&b",
        "/home/adum/openfoam_test/a|b",
        "/home/adum/openfoam_test/a$b",
        "/home/adum/openfoam_test/a`b",
        r"/home/adum/openfoam_test\a",
        "/elsewhere/case",
        "/home/adum/openfoam_test/../outside",
    ],
)
def test_rejects_unsafe_or_out_of_base_case_paths(path: str) -> None:
    with pytest.raises(ValueError):
        diagnose_v1_mesh.validate_case_path(path, REMOTE_BASE)


def test_rejects_same_case_for_both_variants() -> None:
    case = f"{REMOTE_BASE}/mesh_sweep/run/V1"

    with pytest.raises(ValueError, match="different remote case directories"):
        diagnose_v1_mesh.validate_case_pair({"V0": case, "V1": case})


def test_resolves_remote_case_dirs_from_summary_when_present(tmp_path: Path) -> None:
    summary = tmp_path / "summary.json"
    _write_summary(summary, include_remote_paths=True)

    cases, sources = diagnose_v1_mesh.resolve_case_directories(
        summary,
        REMOTE_BASE,
        {"V0": None, "V1": None},
    )

    assert cases == {
        "V0": f"{REMOTE_BASE}/mesh_sweep/run/V0",
        "V1": f"{REMOTE_BASE}/mesh_sweep/run/V1",
    }
    assert sources == {
        "V0": "summary.json remote_case_dir",
        "V1": "summary.json remote_case_dir",
    }


def test_explicit_case_arguments_take_precedence(tmp_path: Path) -> None:
    summary = tmp_path / "summary.json"
    _write_summary(summary, include_remote_paths=True)
    explicit = {
        "V0": f"{REMOTE_BASE}/manual/V0",
        "V1": f"{REMOTE_BASE}/manual/V1",
    }

    cases, sources = diagnose_v1_mesh.resolve_case_directories(
        summary,
        REMOTE_BASE,
        explicit,
    )

    assert cases == explicit
    assert sources == {
        "V0": "--v0-case",
        "V1": "--v1-case",
    }


def test_resolves_legacy_summary_from_saved_checkmesh_logs(tmp_path: Path) -> None:
    summary = tmp_path / "summary.json"
    _write_summary(summary, include_remote_paths=False)
    expected = {}
    for variant in ("V0", "V1"):
        case = f"{REMOTE_BASE}/mesh_sweep/legacy/{variant}"
        log_path = tmp_path / variant / "log.checkMesh"
        log_path.parent.mkdir()
        log_path.write_text(f"Exec : checkMesh\nCase : {case}\n", encoding="utf-8")
        expected[variant] = case

    cases, sources = diagnose_v1_mesh.resolve_case_directories(
        summary,
        REMOTE_BASE,
        {"V0": None, "V1": None},
    )

    assert cases == expected
    assert all("saved local log.checkMesh" in source for source in sources.values())


def test_missing_case_path_error_lists_resolution_sources(tmp_path: Path) -> None:
    summary = tmp_path / "summary.json"
    _write_summary(summary, include_remote_paths=False)

    with pytest.raises(FileNotFoundError, match="summary.json remote_case_dir"):
        diagnose_v1_mesh.resolve_case_directories(
            summary,
            REMOTE_BASE,
            {"V0": None, "V1": None},
        )


def test_region_tags_use_local_stl_chord_and_span() -> None:
    mesh = trimesh.creation.box(extents=(1.0, 1.0, 0.1))
    mesh.apply_translation((0.0, 0.5, 0.0))
    centroids = np.asarray(
        [
            (-0.48, 0.50, 0.0),
            (0.48, 0.50, 0.0),
            (0.00, 0.98, 0.0),
            (0.00, 0.01, 0.0),
            (0.00, 0.50, 0.0),
        ]
    )

    regions, span_fraction, x_chord, _ = diagnose_v1_mesh.tag_regions(centroids, mesh)

    assert regions["near_LE"].tolist() == [True, False, False, False, False]
    assert regions["near_TE"].tolist() == [False, True, False, False, False]
    assert regions["near_tip"].tolist() == [False, False, True, False, False]
    assert regions["near_root"].tolist() == [False, False, False, True, False]
    assert regions["interior"].tolist() == [False, False, False, False, True]
    assert x_chord[0] < 0.05 and x_chord[1] > 0.95
    assert span_fraction[2] > 0.97


def test_diagnosis_csv_serializes_region_counts_and_missing_values(tmp_path: Path) -> None:
    path = tmp_path / "diagnosis.csv"
    diagnose_v1_mesh.write_diagnosis_csv(
        path,
        [
            {
                "variant": "V1",
                "set_name": "skewFaces",
                "element_count": 2,
                "faces_lt10_by_region": {"near_TE": 1, "interior": 1},
            }
        ],
    )

    with path.open(newline="", encoding="utf-8") as source:
        row = next(csv.DictReader(source))

    assert row["variant"] == "V1"
    assert row["faces_lt10_by_region"] == '{"interior": 1, "near_TE": 1}'
    assert row["first_layer_median_um"] == "NA"


V0_CHECKMESH = """\
Checking geometry...
    Mesh non-orthogonality Max: 84.6 average: 11.2
   *Number of severely non-orthogonal (> 70 degrees) faces: 5120.
    Non-orthogonality check OK.
  <<Writing 5120 non-orthogonal faces to set nonOrthoFaces
 ***Max skewness = 4.31, 3 highly skew faces detected which may impair the quality of the results
  <<Writing 3 skew faces to set skewFaces
 ***Concave cells (using face planes) found, number of cells: 12
  <<Writing 12 concave cells to set concaveCells
 ***Faces with small interpolation weights (< 0.05) found, number of faces: 4
  <<Writing 4 faces with small interpolation weights to set lowWeightFaces
 ***Number of faces with low quality or negative decomposition tets: 7
  <<Writing 7 faces to set lowQualityTetFaces
    Coupled point location match (average 0) OK.

Failed 4 mesh checks.
"""

V1_CHECKMESH = V0_CHECKMESH.replace(
    "    Coupled point",
    " ***Cells with small determinant (< 0.001) found, number of cells: 2\n"
    "  <<Writing 2 cells with small determinant to set lowDeterminantCells\n"
    "    Coupled point",
).replace("Failed 4", "Failed 5")


def test_checkmesh_names_from_v0_and_v1_logs(tmp_path: Path) -> None:
    v0 = tmp_path / "v0.log"
    v1 = tmp_path / "v1.log"
    v0.write_text(V0_CHECKMESH, encoding="utf-8")
    v1.write_text(V1_CHECKMESH, encoding="utf-8")

    m0 = diagnose_v1_mesh._checkmesh_metrics(v0)
    m1 = diagnose_v1_mesh._checkmesh_metrics(v1)

    assert len(m0["failed_check_names"]) == 4 and m0["failed_checks"] == 4
    assert len(m1["failed_check_names"]) == 5 and m1["failed_checks"] == 5
    assert m1["failed_check_names"][0].startswith("Max skewness = 4.31")
    assert (m0["small_determinant_cells"], m1["small_determinant_cells"]) == (None, 2)
    assert (m1["concave_cells"], m1["low_quality_tet_faces"]) == (12, 7)
    assert m1["small_interp_weight_faces"] == 4


def test_checkmesh_name_joins_wrapped_continuation_lines() -> None:
    text = (
        " ***Faces with small interpolation weights\n"
        "     (< 0.05) found, number of faces: 4\n"
        "  <<Writing 4 faces to set lowWeightFaces\n"
        "Failed 1 mesh checks.\n"
    )

    assert diagnose_v1_mesh._checkmesh_failure_names(text) == [
        "Faces with small interpolation weights (< 0.05) found, number of faces: 4"
    ]


def test_foam_valid_and_saved_strict_valid(tmp_path: Path) -> None:
    ok, bad, missing = tmp_path / "ok.log", tmp_path / "bad.log", tmp_path / "none.log"
    ok.write_text("Mesh OK.\n", encoding="utf-8")
    bad.write_text(V1_CHECKMESH, encoding="utf-8")
    summary = tmp_path / "summary.csv"
    summary.write_text("variant,valid\nV0,False\nV1,True\n", encoding="utf-8")

    assert diagnose_v1_mesh._foam_valid(ok) is True
    assert diagnose_v1_mesh._foam_valid(bad) is False
    assert diagnose_v1_mesh._foam_valid(missing) is None
    assert diagnose_v1_mesh._saved_strict_valid(summary, "V0") is False
    assert diagnose_v1_mesh._saved_strict_valid(summary, "V1") is True
    assert diagnose_v1_mesh._saved_strict_valid(summary, "V9") is None


def test_snappy_exec_grep_matches_multi_space_log_line() -> None:
    config = ClusterConfig(remote_base_dir=REMOTE_BASE, container_path=None)

    script = diagnose_v1_mesh._diagnostic_script(config, "V1", f"{REMOTE_BASE}/m/V1")

    assert "grep -m1 -E 'Exec +: +snappyHexMesh' log.snappyHexMesh" in script


def test_snappy_control_extractor_includes_nested_relaxed_dictionary() -> None:
    rendered = (
        "addLayersControls { nSurfaceLayers 20; }\n"
        "meshQualityControls { maxNonOrtho 70; relaxed { maxNonOrtho 75; } }"
    )

    block = diagnose_v1_mesh._dictionary_block(rendered, "meshQualityControls")

    assert "relaxed { maxNonOrtho 75; }" in block


def test_remote_diagnostic_script_lists_new_files_and_converts_failed_sets() -> None:
    config = ClusterConfig(
        remote_base_dir=REMOTE_BASE,
        container_path="/opt/openfoam/openfoam11.sif",
        of_source_cmd="source /opt/openfoam/etc/bashrc",
    )

    script = diagnose_v1_mesh._diagnostic_script(
        config, "V1", f"{REMOTE_BASE}/mesh_sweep/run/V1"
    )

    assert "find %s -newer log.checkMesh -type f | head -200" in script
    assert "foamToVTK -faceSet" in script
    assert "foamToVTK -cellSet" in script
    assert "-name nSurfaceLayers -o -name thickness" in script
    assert "singularity exec /opt/openfoam/openfoam11.sif tar --null -czf" in script
    assert "singularity exec /opt/openfoam/openfoam11.sif tar -czf" in script
