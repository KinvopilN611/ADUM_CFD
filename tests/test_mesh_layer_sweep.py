from __future__ import annotations

import csv
import math
from pathlib import Path

from modules.openfoam_runner.case_generator import (
    MeshConfig,
    MeshGenerator,
    compute_mesh_config_hash,
    estimate_mesh_cells,
)
from modules.openfoam_runner.stl_geometry import Triangle, write_ascii_stl
from scripts import mesh_layer_sweep


def _write_wing_stl(path: Path) -> Path:
    triangles: list[Triangle] = [
        {
            "norm": (0.0, 0.0, 1.0),
            "v1": (0.0, 0.0, 0.0),
            "v2": (0.4, 0.0, 0.0),
            "v3": (0.4, 1.0, 0.0),
        },
        {
            "norm": (0.0, 0.0, 1.0),
            "v1": (0.0, 0.0, 0.0),
            "v2": (0.4, 1.0, 0.0),
            "v3": (0.0, 1.0, 0.0),
        },
    ]
    write_ascii_stl(str(path), "wing_surface", triangles)
    return path


def _rendered_dict(
    tmp_path: Path,
    stl_path: Path,
    config: MeshConfig,
    prepare_layer_stack: bool = False,
) -> str:
    case_dir = tmp_path / f"case-{config.near_shell_level}"
    generator = MeshGenerator(str(case_dir), {"surface": str(stl_path), "root": None}, config)
    generator._create_directory_structure()
    generator._copy_geometry()
    if prepare_layer_stack:
        generator._apply_layer_stack(generator.mesh_config)
        generator._apply_layer_profile(generator.mesh_config)
        generator._limit_layer_stack(generator.mesh_config)
    generator._write_mesh_configs()
    return (case_dir / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")


def test_none_near_shell_level_preserves_old_estimate_and_rendering(tmp_path: Path) -> None:
    stl_path = _write_wing_stl(tmp_path / "wing_surface.stl")
    default = MeshConfig(
        background_x=188,
        background_y=50,
        background_z=100,
        surface_level_min=4,
        surface_level_max=6,
        near_shell_level=None,
    )
    explicit_current = MeshConfig(
        background_x=188,
        background_y=50,
        background_z=100,
        surface_level_min=4,
        surface_level_max=6,
        near_shell_level=6,
    )

    assert estimate_mesh_cells(str(stl_path), default) == estimate_mesh_cells(
        str(stl_path), explicit_current
    )
    assert _rendered_dict(tmp_path, stl_path, default) == _rendered_dict(
        tmp_path, stl_path, explicit_current
    )


def test_integer_near_shell_level_controls_estimate_and_rendering(tmp_path: Path) -> None:
    stl_path = _write_wing_stl(tmp_path / "wing_surface.stl")
    default = MeshConfig(
        background_x=188,
        background_y=50,
        background_z=100,
        surface_level_min=4,
        surface_level_max=6,
    )
    overridden = MeshConfig(
        background_x=188,
        background_y=50,
        background_z=100,
        surface_level_min=4,
        surface_level_max=6,
        near_shell_level=5,
    )

    assert estimate_mesh_cells(str(stl_path), default) != estimate_mesh_cells(
        str(stl_path), overridden
    )
    rendered = _rendered_dict(tmp_path, stl_path, overridden)
    assert "levels ((0.1000 5) (0.3000 4));" in rendered


def test_default_near_shell_level_preserves_cache_hash() -> None:
    default = MeshConfig(surface_level_max=6)
    explicitly_current = MeshConfig(surface_level_max=6, near_shell_level=6)
    overridden = MeshConfig(surface_level_max=6, near_shell_level=5)

    assert compute_mesh_config_hash(default) == compute_mesh_config_hash(explicitly_current)
    assert compute_mesh_config_hash(default) != compute_mesh_config_hash(overridden)


def test_sweep_variant_overrides_render_without_production_default_changes(tmp_path: Path) -> None:
    stl_path = _write_wing_stl(tmp_path / "wing_surface.stl")
    expected = {
        "V0": ("level (4 6);", "level 6;", "levels ((0.1000 6)"),
        "V1": ("level (5 7);", "level 7;", "levels ((0.1000 7)"),
        "V2": ("level (5 7);", "level 7;"),
        "V2b": ("level (5 7);", "level 7;"),
        "V3": ("level (5 7);", "featureAngle        130.0;", "nGrow               1;"),
        "V4": (
            "level (5 8);", "level 8;", "levels ((0.1000 7)",
            "featureAngle        130.0;", "nGrow               1;",
        ),
        "V3_no65": (
            "level (5 7);", "maxNonOrtho         65;", "featureAngle        130.0;",
            "nGrow               1;",
        ),
    }

    for name, snippets in expected.items():
        config = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS[name])
        assert config.max_final_cells == 4_000_000
        assert (config.background_x, config.background_y, config.background_z) == (188, 50, 100)
        assert config.first_layer_thickness == mesh_layer_sweep.SWEEP_FIRST_LAYER_THICKNESS
        rendered = _rendered_dict(tmp_path, stl_path, config, prepare_layer_stack=True)
        for snippet in snippets:
            assert snippet in rendered
        if name in {"V2", "V2b", "V3", "V4"}:
            target_final = config.layer_target_fraction * config.local_wall_cell_size()
            rendered_final = next(
                float(line.split()[1].rstrip(";"))
                for line in rendered.splitlines()
                if line.strip().startswith("finalLayerThickness ")
            )
            assert math.isclose(rendered_final, target_final, rel_tol=1e-12)
        if name == "V2b":
            assert config.layer_target_fraction == 0.25

    assert mesh_layer_sweep.VARIANTS["V2"].overrides == (("layer_target_fraction", 0.5),)
    assert mesh_layer_sweep.VARIANTS["V2b"].overrides == (("layer_target_fraction", 0.25),)

    assert MeshConfig().max_final_cells == 6_000_000
    assert MeshConfig().max_non_ortho == 90


def _features_dict(tmp_path: Path, stl_path: Path, name: str, config: MeshConfig) -> str:
    case_dir = tmp_path / name
    generator = MeshGenerator(str(case_dir), {"surface": str(stl_path), "root": None}, config)
    generator._create_directory_structure()
    generator._copy_geometry()
    generator._write_mesh_configs()
    return (case_dir / "system" / "surfaceFeaturesDict").read_text(encoding="utf-8")


def test_feature_included_angle_default_and_override(tmp_path: Path) -> None:
    stl_path = _write_wing_stl(tmp_path / "wing_surface.stl")
    default = _features_dict(tmp_path, stl_path, "a", MeshConfig(feature_angle=150.0))
    explicit = _features_dict(
        tmp_path, stl_path, "b",
        MeshConfig(feature_angle=150.0, feature_included_angle=150.0),
    )
    override = _features_dict(
        tmp_path, stl_path, "c",
        MeshConfig(feature_angle=150.0, feature_included_angle=120.0),
    )

    assert "includedAngle       150.0;" in default
    assert default == explicit
    assert override == default.replace("includedAngle       150.0;", "includedAngle       120.0;")
    assert compute_mesh_config_hash(MeshConfig()) == compute_mesh_config_hash(
        MeshConfig(feature_included_angle=None, snappy_overwrite=True)
    )
    assert compute_mesh_config_hash(MeshConfig()) != compute_mesh_config_hash(
        MeshConfig(feature_included_angle=120.0)
    )
    assert compute_mesh_config_hash(MeshConfig()) != compute_mesh_config_hash(
        MeshConfig(snappy_overwrite=False)
    )


def test_feature_edge_estimate_note_is_logged(caplog, tmp_path: Path) -> None:
    import logging

    stl_path = _write_wing_stl(tmp_path / "wing_surface.stl")
    config = MeshConfig(surface_level_min=2, surface_level_max=3, feature_level=5)
    with caplog.at_level(logging.INFO):
        estimate_mesh_cells({"surface": str(stl_path), "root": None}, config)
    assert any("feature-edge refinement is not modelled" in m for m in caplog.messages)


def test_feature_variants_use_raw_estimate_limit(monkeypatch) -> None:
    f1 = mesh_layer_sweep.VARIANTS["F1"]
    f2 = mesh_layer_sweep.VARIANTS["F2"]
    assert (f1.surface_levels, f1.feature_level) == ((4, 6), 8)
    assert (f2.surface_levels, f2.feature_level) == ((5, 7), 9)
    for variant in (f1, f2):
        config = mesh_layer_sweep.build_variant_config(variant)
        assert config.feature_included_angle == 150.0
        assert config.layer_target_fraction == 0.5
        assert config.max_final_cells == 8_000_000

    config = mesh_layer_sweep.build_variant_config(f1)
    monkeypatch.setattr(mesh_layer_sweep, "estimate_mesh_cells", lambda *_: {"final": 8_000_001})
    _, selected, reason = mesh_layer_sweep.select_variant({}, config)
    assert selected is None and "raw estimate 8,000,001" in reason
    _, selected, reason = mesh_layer_sweep.select_variant({}, config, allow_over_cap=True)
    assert selected is config and reason is None
    monkeypatch.setattr(mesh_layer_sweep, "estimate_mesh_cells", lambda *_: {"final": 8_000_000})
    _, selected, reason = mesh_layer_sweep.select_variant({}, config)
    assert selected is config and reason is None


def test_preflight_prints_effective_included_angle_for_feature_variants(
    monkeypatch, capsys, tmp_path: Path
) -> None:
    monkeypatch.setattr(mesh_layer_sweep, "estimate_mesh_cells", lambda *_: {"final": 1})
    mesh_layer_sweep._preflight_variants(
        {"surface": "unused", "root": None}, tmp_path
    )
    output = capsys.readouterr().out
    assert "F1 |" in output and "feature_included_angle=150.0" in output
    assert "F2 |" in output and "feature_included_angle=150.0" in output


def test_v6_keeps_requested_first_layer_stack_and_features() -> None:
    config = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V6"])
    thickness = MeshGenerator._total_layer_thickness(
        config.first_layer_thickness, config.expansion_ratio, config.n_surface_layers
    )
    assert (config.surface_level_min, config.surface_level_max, config.feature_level) == (5, 7, 7)
    assert config.first_layer_thickness == 30e-6
    assert config.n_surface_layers == 16
    assert config.expansion_ratio == 1.24
    assert config.feature_angle == 130.0 and config.n_grow == 1
    assert 0.0035 < thickness < 0.0042


def test_v4_v6_f2_inherit_v3_features_and_v3_no65_only_changes_snappy_limit() -> None:
    for name in ("V4", "V6", "F2"):
        config = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS[name])
        assert config.feature_angle == 130.0
        assert config.n_grow == 1
    v3 = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V3"])
    no65 = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V3_no65"])
    assert no65.max_non_ortho == 65
    assert no65.feature_angle == v3.feature_angle
    assert no65.n_grow == v3.n_grow
    assert (
        no65.surface_level_min,
        no65.surface_level_max,
        no65.feature_level,
        no65.wing_root_level_min,
        no65.wing_root_level_max,
    ) == (
        v3.surface_level_min,
        v3.surface_level_max,
        v3.feature_level,
        v3.wing_root_level_min,
        v3.wing_root_level_max,
    )
    assert compute_mesh_config_hash(MeshConfig(max_non_ortho=90)) == compute_mesh_config_hash(
        MeshConfig()
    )
    assert compute_mesh_config_hash(
        MeshConfig(collect_mesh_quality_counts=False)
    ) == compute_mesh_config_hash(MeshConfig())
    assert compute_mesh_config_hash(
        MeshConfig(collect_mesh_quality_counts=True)
    ) != compute_mesh_config_hash(MeshConfig())
    assert compute_mesh_config_hash(no65) != compute_mesh_config_hash(v3)


def test_histogram_note_explains_aggregate_v3_log_excerpt() -> None:
    note = mesh_layer_sweep._layer_histogram_parse_note(
        "patch        faces    layers   overall thickness\n"
        "                               [m]       [%]\n"
        "-----        -----    ------   ---       ---\n"
        "wing_surface 31400    10.5     0.00647   81.1\n"
    )
    assert "only an aggregate patch-layer table" in note
    assert "wing_surface 31400    10.5" in note


def test_mesh_quality_counts_parse_and_keep_missing_values_distinct() -> None:
    counts = mesh_layer_sweep._parse_mesh_quality_counts(
        "non_ortho_faces_gt_60=12\n"
        "non_ortho_faces_gt_65=NA\n"
        "non_ortho_faces_gt_70=4\n"
        "non_ortho_faces_gt_80=1\n"
        "skewness_faces_gt_4=7\n"
    )
    assert counts == {
        "non_ortho_faces_gt_60": 12,
        "non_ortho_faces_gt_65": None,
        "non_ortho_faces_gt_70": 4,
        "non_ortho_faces_gt_80": 1,
        "skewness_faces_gt_4": 7,
    }


def test_summary_prints_effective_features_and_quality_thresholds(capsys) -> None:
    mesh_layer_sweep._print_summary(
        [{
            "variant": "V3_no65",
            "status": "GATE_FAILED",
            "feature_angle": 130.0,
            "n_grow": 1,
            "feature_included_angle": 130.0,
            "snappy_max_non_ortho": 65,
            "actual_cells": 10,
            "estimated_cells_raw": 20,
            "actual_over_raw_estimate": 0.5,
            "non_ortho_faces_gt_60": 2,
            "non_ortho_faces_gt_65": 1,
            "non_ortho_faces_gt_70": 0,
            "non_ortho_faces_gt_80": 0,
            "skewness_faces_gt_4": 3,
        }]
    )
    output = capsys.readouterr().out
    assert "checkMesh meshQualityDict maxNonOrtho=90" in output
    assert "runner non-orthogonality gate=70" in output
    assert "V3_no65 | GATE_FAILED | 130.0 | 1 | 130.0 | 65" in output
    assert "| 2 | 1 | 0 | 0 | 3" in output


def test_first_layer_gate_distinguishes_missing_from_exceeding_values() -> None:
    config = MeshConfig(first_layer_p90_max_factor=3.0, first_layer_p99_max_factor=10.0)
    assert mesh_layer_sweep._first_layer_gate_reasons(None, 13.6, config) == [
        "first-layer h1 P90 value missing",
        "first-layer h1 P99 value missing",
    ]
    assert mesh_layer_sweep._first_layer_gate_reasons(
        {"p90_um": 40.81, "p99_um": 136.1}, 13.6, config
    ) == [
        "first-layer h1 P90 40.810 um exceeds limit 40.800 um",
        "first-layer h1 P99 136.100 um exceeds limit 136.000 um",
    ]
    assert mesh_layer_sweep._first_layer_gate_reasons(
        {"p90_um": 40.8, "p99_um": 136.0}, 13.6, config
    ) == []


def test_sweep_status_has_only_requested_values() -> None:
    statuses = {
        mesh_layer_sweep._sweep_status(True, False, False, []),
        mesh_layer_sweep._sweep_status(True, False, False, ["gate"]),
        mesh_layer_sweep._sweep_status(True, True, True, []),
        mesh_layer_sweep._sweep_status(False, False, True, []),
        mesh_layer_sweep._sweep_status(False, False, False, []),
        mesh_layer_sweep._sweep_status(
            True,
            False,
            True,
            [],
            poly_mesh_available=True,
            layer_statistics_parsed=True,
            checkmesh_parse_error="log.checkMesh is empty",
        ),
        mesh_layer_sweep._sweep_status(
            True,
            False,
            True,
            [],
            poly_mesh_available=False,
            layer_statistics_parsed=True,
            checkmesh_parse_error="log.checkMesh is missing",
        ),
    }
    assert statuses == {
        "COMPLETE",
        "GATE_FAILED",
        "MESH_OK_PARSE_FAILED",
        "CLUSTER_FAILED",
    }
    assert mesh_layer_sweep._sweep_status(
        True,
        False,
        True,
        [],
        poly_mesh_available=True,
        layer_statistics_parsed=True,
        checkmesh_parse_error="log.checkMesh is empty",
    ) == "MESH_OK_PARSE_FAILED"
    assert mesh_layer_sweep._sweep_status(
        True,
        False,
        True,
        [],
        poly_mesh_available=False,
        layer_statistics_parsed=True,
        checkmesh_parse_error="log.checkMesh is missing",
    ) == "CLUSTER_FAILED"


def test_checkmesh_parse_error_names_missing_empty_and_nonzero_logs(tmp_path: Path) -> None:
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    quality = {"max_non_ortho": None, "max_skewness": None}

    assert mesh_layer_sweep._checkmesh_parse_error(case_dir, quality, False) == (
        "log.checkMesh is missing"
    )

    check_log = case_dir / "log.checkMesh"
    check_log.write_text("", encoding="utf-8")
    assert mesh_layer_sweep._checkmesh_parse_error(case_dir, quality, False) == (
        "log.checkMesh is empty (0 bytes)"
    )

    check_log.write_text("FOAM FATAL IO ERROR: invalid dictionary\n", encoding="utf-8")
    (case_dir / "log.meshQualityCounts").write_text(
        "checkMesh_exit_code=1\n", encoding="utf-8"
    )
    reason = mesh_layer_sweep._checkmesh_parse_error(case_dir, quality, False)
    assert reason == (
        "checkMesh exited with code 1; "
        "log.checkMesh contains an OpenFOAM fatal error; "
        "checkMesh values missing: max non-orthogonality and max skewness"
    )


def test_named_variants_are_never_coarsened_and_over_cap_is_opt_in(monkeypatch) -> None:
    config = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V1"])
    requested_levels = (
        config.surface_level_min,
        config.surface_level_max,
        config.feature_level,
        config.wing_root_level_min,
        config.wing_root_level_max,
    )
    monkeypatch.setattr(mesh_layer_sweep, "estimate_mesh_cells", lambda *_: {"final": 4_000_001})

    estimate, selected, reason = mesh_layer_sweep.select_variant({}, config)
    assert estimate["final"] == 4_000_001
    assert selected is None
    assert "surface=(5,7)" in reason and "4,000,001" in reason and "4,000,000" in reason
    _, selected, reason = mesh_layer_sweep.select_variant({}, config, allow_over_cap=True)
    assert selected is config and reason is None
    assert requested_levels == (
        config.surface_level_min,
        config.surface_level_max,
        config.feature_level,
        config.wing_root_level_min,
        config.wing_root_level_max,
    )


def test_v5_changes_layer_settings_but_keeps_v1_included_angle(tmp_path: Path) -> None:
    stl_path = _write_wing_stl(tmp_path / "wing_surface.stl")
    v1 = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V1"])
    v5 = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V5"])

    assert (v5.surface_level_min, v5.surface_level_max, v5.feature_level) == (5, 7, 7)
    assert (v5.feature_angle, v5.n_grow) == (130.0, 1)
    assert _features_dict(tmp_path, stl_path, "v1", v1) == _features_dict(
        tmp_path, stl_path, "v5", v5
    )
    assert "featureAngle        130.0;" in _rendered_dict(
        tmp_path, stl_path, v5, prepare_layer_stack=True
    )


def _mesh_slurm(
    tmp_path: Path,
    container: str | None,
    snappy_overwrite: bool,
    collect_mesh_quality_counts: bool = False,
) -> tuple[str, Path]:
    from modules.openfoam_runner.cluster_runner import ClusterConfig, ClusterRunner

    runner = ClusterRunner(ClusterConfig(container_path=container))
    runner.generate_mesh_slurm(
        str(tmp_path), 4, snappy_overwrite, collect_mesh_quality_counts
    )
    return (tmp_path / "mesh.slurm").read_text(encoding="utf-8"), tmp_path


def test_snappy_overwrite_false_only_changes_script_when_requested(tmp_path: Path) -> None:
    for container in ("/opt/of.sif", None):
        default, default_dir = _mesh_slurm(tmp_path / f"d{bool(container)}", container, True)
        no_overwrite, no_dir = _mesh_slurm(tmp_path / f"n{bool(container)}", container, False)

        assert "snappyHexMesh -overwrite -parallel" in default
        assert "reconstructPar -constant" in default
        assert not (default_dir / "promote_final_mesh.sh").exists()
        assert not (default_dir / "mesh_quality_diagnostics.sh").exists()
        assert "-overwrite" not in no_overwrite
        assert "snappyHexMesh -parallel" in no_overwrite
        assert "bash promote_final_mesh.sh" in no_overwrite
        assert "reconstructPar -constant" not in no_overwrite
        promote = (no_dir / "promote_final_mesh.sh").read_text(encoding="utf-8")
        assert "reconstructPar -latestTime" in promote
        assert 'cp -r "$LATEST/polyMesh" constant/polyMesh' in promote
        assert 'cp -r "$p/$LATEST/polyMesh" "$p/constant/polyMesh"' in promote


def test_quality_diagnostics_are_opt_in_and_count_thresholds(tmp_path: Path) -> None:
    for container in ("/opt/of.sif", None):
        script, case_dir = _mesh_slurm(
            tmp_path / f"quality-{bool(container)}",
            container,
            True,
            collect_mesh_quality_counts=True,
        )
        diagnostics = (case_dir / "mesh_quality_diagnostics.sh").read_text(
            encoding="utf-8"
        )

        assert "bash mesh_quality_diagnostics.sh" in script
        assert "checkMesh -allGeometry -constant -writeFields '(nonOrthoAngle skewness)'" in diagnostics
        assert "checkMesh -allGeometry -constant -meshQuality" in diagnostics
        assert "write_quality_dict 90 1e30 1e30" in diagnostics
        assert "object meshQualityDict;" in diagnostics
        assert "checkMesh_exit_code=$checkmesh_rc" in diagnostics
        assert '${label}_exit_code=$checkmesh_rc' in diagnostics
        assert "for threshold in 60 65 70 80" in diagnostics
        assert 'run_quality_check "non_ortho_faces_gt_$threshold"' in diagnostics
        assert "skewness_faces_gt_4" in diagnostics
        assert "This checkMesh build does not support -writeFields" in diagnostics


def test_v1n_is_v1_with_snappy_overwrite_false_and_is_cluster_only(tmp_path: Path) -> None:
    v1 = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V1"])
    v1n = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V1N"])
    assert v1.snappy_overwrite and not v1n.snappy_overwrite
    assert {**v1.__dict__, "snappy_overwrite": False} == v1n.__dict__

    import pytest

    with pytest.raises(ValueError, match="cluster-only"):
        mesh_layer_sweep.run_sweep(
            {"surface": "unused", "root": None}, tmp_path / "out", variant_names=("V1N",)
        )


def test_cluster_mesh_job_passes_snappy_overwrite_only_when_false(tmp_path: Path) -> None:
    calls = []

    class FakeCluster:
        def submit_mesh_remote(self, *args, **kwargs):
            calls.append(kwargs)
            return None

    stl_path = _write_wing_stl(tmp_path / "wing_surface.stl")
    import pytest

    for overwrite, expected in ((True, {}), (False, {"snappy_overwrite": False})):
        config = MeshConfig(snappy_overwrite=overwrite)
        generator = MeshGenerator(
            str(tmp_path / f"c{overwrite}"), {"surface": str(stl_path), "root": None}, config
        )
        with pytest.warns(DeprecationWarning), pytest.raises(RuntimeError, match="Could not submit"):
            generator.generate_mesh_with_target_cells(
                {}, target_cells=1_000_000, cluster_runner=FakeCluster(), remote_base_dir="/r"
            )
        assert calls[-1] == expected


def test_raw_over_cap_variant_is_skipped_during_preflight(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        mesh_layer_sweep,
        "estimate_mesh_cells",
        lambda _geometry, config: {"final": config.max_final_cells + 1},
    )
    prepared = mesh_layer_sweep._preflight_variants(
        {"surface": "unused", "root": None}, tmp_path
    )
    variant, config, estimate, selected, reason = prepared["V1"]
    assert variant.name == "V1"
    assert estimate["final"] == config.max_final_cells + 1
    assert selected is None
    assert "requested surface=(5,7)" in reason
    assert "target 4,000,000" in reason


def test_csv_writer_fills_missing_fields_with_na(tmp_path: Path) -> None:
    path = tmp_path / "summary.csv"
    mesh_layer_sweep.write_summary_csv(path, [{"variant": "V1", "status": "SKIPPED"}])

    with path.open(newline="", encoding="utf-8") as source:
        row = next(csv.DictReader(source))

    assert row["variant"] == "V1"
    assert row["status"] == "SKIPPED"
    assert row["remote_case_dir"] == "NA"
    assert row["actual_cells"] == "NA"
    assert row["first_cell_height_reason"] == "NA"
    assert row["first_layer_p90_um"] == "NA"
    assert row["fraction_faces_le_3x_target"] == "NA"
    assert row["faces_by_layer_count_histogram"] == "NA"
    assert row["inferred_cell_centre_y_plus_ge_0_75_requested"] == "NA"


def test_summary_csv_records_remote_case_dir_only_when_available(tmp_path: Path) -> None:
    path = tmp_path / "summary.csv"
    mesh_layer_sweep.write_summary_csv(
        path,
        [
            {"variant": "V0", "status": "COMPLETE", "remote_case_dir": "/remote/sweep/V0"},
            {"variant": "V1", "status": "CLUSTER_FAILED"},
        ],
    )

    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))

    assert rows[0]["remote_case_dir"] == "/remote/sweep/V0"
    assert rows[1]["remote_case_dir"] == "NA"


def test_log_layer_histogram_parser_returns_histogram_and_section() -> None:
    histogram, section = mesh_layer_sweep._parse_log_layer_histogram(
        "Layer count histogram (faces-by-layer-count histogram)\n"
        "0: 12 faces\n"
        "8 layers: 3 faces\n"
        "100 faces with 20 layers\n"
        "\n"
    )

    assert histogram == {"0": 12, "8": 3, "20": 100}
    assert section == "Layer count histogram (faces-by-layer-count histogram)"


def test_absent_log_layer_histogram_is_not_inferred_from_layer_table() -> None:
    histogram, section = mesh_layer_sweep._parse_log_layer_histogram(
        "Layer mesh statistics\nwing_surface 100 18 0.01 90"
    )

    assert histogram is None
    assert section is None


def test_inferred_first_layer_thickness_and_cell_centre_y_plus() -> None:
    total = 0.01
    ratio = 1.2
    layers = 5

    first_um, y_plus = mesh_layer_sweep._infer_first_layer_and_y_plus(
        total, ratio, layers
    )

    first = total * (ratio - 1.0) / (ratio**layers - 1.0)
    assert math.isclose(first_um, first * 1e6)
    assert math.isclose(y_plus, 1.0 * (first / 2.0) / 1.5e-5)
