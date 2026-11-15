import math

from modules.openfoam_runner.case_generator import MeshGenerator
from scripts import mesh_layer_sweep


def test_v13_background_layout_preserves_400_mm_core_and_limits_growth() -> None:
    layout = mesh_layer_sweep._v13_block_mesh_layout()

    expected_core_bounds = ((-2.4, 12.4), (0.0, 8.4), (-1.4, 1.4))
    assert layout["core_bounds"] == expected_core_bounds
    assert layout["axis_divisions"] == (72, 33, 37)
    assert layout["background_cell_count"] == 87_912

    for axis, segments in enumerate(layout["segments"]):
        for start, end, cell_count, grading in segments:
            if (start, end) == expected_core_bounds[axis]:
                assert math.isclose(
                    (end - start) / cell_count,
                    mesh_layer_sweep.V13_CORE_CELL_SIZE_M,
                )
            if cell_count > 1:
                adjacent_growth = grading ** (1 / (cell_count - 1))
                adjacent_growth = max(adjacent_growth, 1 / adjacent_growth)
                assert adjacent_growth <= mesh_layer_sweep.V13_MAX_CELL_GROWTH + 1e-12
                first_cell = (end - start) / sum(
                    grading ** (index / (cell_count - 1))
                    for index in range(cell_count)
                )
                last_cell = first_cell * grading
                if end == expected_core_bounds[axis][0]:
                    assert math.isclose(
                        last_cell, mesh_layer_sweep.V13_CORE_CELL_SIZE_M, rel_tol=1e-9
                    )
                elif start == expected_core_bounds[axis][1]:
                    assert math.isclose(
                        first_cell, mesh_layer_sweep.V13_CORE_CELL_SIZE_M, rel_tol=1e-9
                    )


def test_v13_dictionary_has_multiblock_topology_and_v10_patches() -> None:
    block_mesh = mesh_layer_sweep._v13_block_mesh_dict()

    assert block_mesh.count("    hex (") == 18
    assert "(-15 0 -20)" in block_mesh
    assert "(60 20 20)" in block_mesh
    assert "type patch;" in block_mesh
    assert "type symmetry;" in block_mesh
    assert all(
        f"    {patch}\n" in block_mesh
        for patch in ("inlet", "outlet", "symmetry", "farfield")
    )


def test_preflight_prints_expected_v13_background_cells(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(
        mesh_layer_sweep, "estimate_mesh_cells", lambda _geometry, _config: {"final": 1}
    )

    mesh_layer_sweep._preflight_variants(
        {"surface": "unused", "root": None}, tmp_path
    )

    assert "V13 expected blockMesh background cells: 87,912" in capsys.readouterr().out


def test_v13_and_v14_reuse_v10_settings_without_changing_v7() -> None:
    v7_config = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V7"])
    v10_config = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V10"])
    v13_config = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V13"])
    v14_config = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V14"])

    assert v13_config.__dict__ == v10_config.__dict__
    assert v14_config.__dict__ == v10_config.__dict__
    assert mesh_layer_sweep.VARIANTS["V7"].block_mesh_layout is None
    assert mesh_layer_sweep.VARIANTS["V7"].near_shell_distance_m is None
    assert v7_config.feature_angle == 130.0
    assert v7_config.n_grow == 1


def test_v14_changes_only_level_7_shell_distance() -> None:
    context = {"dist_near": "0.0657", "dist_mid": "0.1972"}

    changed = mesh_layer_sweep._variant_snappy_context(
        context, mesh_layer_sweep.VARIANTS["V14"]
    )

    assert changed == {"dist_near": "0.0300", "dist_mid": "0.1972"}


def test_sweep_generator_applies_variant_dictionary_hooks(monkeypatch, tmp_path) -> None:
    config = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V13"])
    v13_generator = mesh_layer_sweep._SweepMeshGenerator(
        str(tmp_path / "V13"),
        {"surface": "unused", "root": None},
        config,
        mesh_layer_sweep.VARIANTS["V13"],
    )
    v13_generator._create_directory_structure()
    v13_generator._write_block_mesh_dict(config)
    generated_block_mesh = (
        tmp_path / "V13" / "system" / "blockMeshDict"
    ).read_text(encoding="utf-8")
    assert generated_block_mesh.count("    hex (") == 18

    monkeypatch.setattr(
        MeshGenerator,
        "_snappy_template_context",
        lambda *_args, **_kwargs: {"dist_near": "0.0657", "dist_mid": "0.1972"},
    )
    config = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V14"])
    v14_generator = mesh_layer_sweep._SweepMeshGenerator(
        str(tmp_path / "V14"),
        {"surface": "unused", "root": None},
        config,
        mesh_layer_sweep.VARIANTS["V14"],
    )
    assert v14_generator._snappy_template_context(config, True, False) == {
        "dist_near": "0.0300",
        "dist_mid": "0.1972",
    }
