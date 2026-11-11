import logging
import random
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import trimesh

from modules.openfoam_runner import case_generator
from modules.openfoam_runner.case_generator import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    MeshConfig,
    MeshGenerator,
    background_divisions,
)


def write_box_stl(path: Path, extents=(0.4, 1.0, 0.04), center=(0.2, 0.5, 0.0)) -> Path:
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(center)
    mesh.export(path)
    return path


def make_mesh_generator(tmp_path: Path, mesh_config: MeshConfig | None = None) -> MeshGenerator:
    stl_path = write_box_stl(tmp_path / "wing.stl")
    return MeshGenerator(
        str(tmp_path / "case"),
        str(stl_path),
        mesh_config=mesh_config or MeshConfig(),
    )


def test_default_background_is_cubic():
    assert background_divisions(0.4) == (188, 50, 100)
    cfg = MeshConfig()
    cells = tuple(
        (DOMAIN_MAX[i] - DOMAIN_MIN[i]) / count
        for i, count in enumerate((cfg.background_x, cfg.background_y, cfg.background_z))
    )
    assert max(cells) / min(cells) <= 1.01


def test_legacy_names_are_not_mesh_config_attributes():
    cfg = MeshConfig()
    assert not hasattr(cfg, "ref_min")
    assert not hasattr(cfg, "ref_max")
    assert not hasattr(cfg, "ref_feature")
    assert MeshConfig.from_legacy(ref_max=7).surface_level_max == 7


def test_surface_level_override_propagates_to_both_snappy_refinements(tmp_path):
    mesher = make_mesh_generator(tmp_path)
    mesher.generate({"surface_level_max": 7})

    content = (tmp_path / "case" / "system" / "snappyHexMeshDict").read_text(
        encoding="utf-8"
    )
    assert "level (4 7);" in content
    assert re.search(r"levels \(\([0-9.]+ 7\) \([0-9.]+ 4\)\);", content)


def test_default_layer_stack_tracks_local_wall_cell(tmp_path):
    mesher = make_mesh_generator(tmp_path)
    mesher.generate({})
    cfg = mesher.mesh_config
    content = (tmp_path / "case" / "system" / "snappyHexMeshDict").read_text(
        encoding="utf-8"
    )

    ratio = cfg.final_layer_thickness / cfg.local_wall_cell_size()
    assert 0.9 <= ratio <= 1.1
    assert cfg.layer_expansion_bounds[0] <= cfg.expansion_ratio <= cfg.layer_expansion_bounds[1]
    assert f"expansionRatio      {cfg.expansion_ratio};" in content
    assert f"nSurfaceLayers  {cfg.n_surface_layers};" in content
    assert f"finalLayerThickness {cfg.final_layer_thickness};" in content


def test_manual_layer_stack_is_respected_and_warns_when_mismatched(tmp_path, caplog):
    mesher = make_mesh_generator(tmp_path)
    with caplog.at_level(logging.WARNING):
        mesher.generate({"n_surface_layers": 20, "expansion_ratio": 1.2})

    assert mesher.mesh_config.n_surface_layers == 20
    assert mesher.mesh_config.expansion_ratio == 1.2
    assert "Manual layer stack" in caplog.text
    assert "outside [0.5, 1.5]" in caplog.text


def test_min_thickness_is_rederived_after_first_layer_override(tmp_path):
    mesher = make_mesh_generator(tmp_path)
    mesher.generate({"first_layer_thickness": 3e-6})

    cfg = mesher.mesh_config
    assert cfg.min_thickness == pytest.approx(3e-7)
    assert cfg.min_thickness <= cfg.first_layer_thickness


def test_location_in_mesh_is_inside_domain_and_off_cell_boundaries(tmp_path):
    stl_path = write_box_stl(tmp_path / "wing.stl")
    base_dir = tmp_path / "case"
    tri_surface = base_dir / "constant" / "triSurface"
    tri_surface.mkdir(parents=True)
    (tri_surface / "wing_surface.stl").write_bytes(stl_path.read_bytes())
    rng = random.Random(271828)
    mesher = MeshGenerator(str(base_dir), str(stl_path))

    for _ in range(20):
        cell_size = rng.uniform(0.25, 0.8)
        cfg = MeshConfig(background_cell_size=cell_size)
        point = tuple(
            float(value)
            for value in mesher._compute_location_in_mesh(cfg).strip("()").split()
        )
        bounds = trimesh.load_mesh(tri_surface / "wing_surface.stl", process=False).bounds

        assert all(DOMAIN_MIN[i] < point[i] < DOMAIN_MAX[i] for i in range(3))
        assert all(
            0.15 <= ((point[i] - DOMAIN_MIN[i]) / cell_size) % 1.0 <= 0.85
            for i in range(3)
        )
        assert any(point[i] < bounds[0][i] or point[i] > bounds[1][i] for i in range(3))


@pytest.mark.parametrize("include_root", [True, False])
def test_castellated_only_writer_with_or_without_root(tmp_path, include_root):
    stl_path = write_box_stl(tmp_path / "wing.stl")
    root_path = write_box_stl(
        tmp_path / "root.stl",
        extents=(0.1, 0.1, 0.02),
        center=(0.05, 0.05, 0.0),
    ) if include_root else None
    base_dir = tmp_path / "case"
    config = MeshConfig()
    mesher = MeshGenerator(
        str(base_dir),
        {"surface": str(stl_path), "root": str(root_path) if root_path else None},
        mesh_config=config,
    )
    mesher._create_directory_structure()
    mesher._copy_geometry()
    mesher._write_castellated_only_snappy(
        ref_min=config.surface_level_min,
        ref_max=config.surface_level_max,
    )

    content = (base_dir / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
    assert "snap            false;" in content
    assert "addLayers       false;" in content
    assert ("wing_root.stl" in content) is include_root


def test_target_cell_compatibility_api_runs_mesher_once_and_warns_deprecated(
    tmp_path, monkeypatch
):
    config = MeshConfig(inflation_history_path=str(tmp_path / "mesh_counts.json"))
    mesher = make_mesh_generator(tmp_path, config)
    calls = []

    def fake_run(command, cwd, capture_output, text):
        calls.append(command)
        case_dir = Path(cwd)
        (case_dir / "log.snappyHexMesh").write_text(
            "Castellated mesh : cells:800\nLayer mesh : cells:1000\n",
            encoding="utf-8",
        )
        (case_dir / "log.checkMesh").write_text("Mesh OK.\n", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(case_generator.subprocess, "run", fake_run)
    with pytest.warns(DeprecationWarning):
        result = mesher.generate_mesh_with_target_cells({}, target_cells=1000)

    assert len(calls) == 1
    assert result["final_cell_count"] == 1000
    assert result["success"] is True
    assert result["iterations"] == 1
    assert result["mesh_jobs"] == 1
    assert result["probe_jobs"] == 0


def test_level_estimator_runs_serial_castellated_probe_only(tmp_path, monkeypatch):
    mesher = make_mesh_generator(tmp_path)
    calls = []

    def fake_run(command, cwd, capture_output, text):
        calls.append(command)
        case_dir = Path(cwd)
        script = (case_dir / "ProbeMesh").read_text(encoding="utf-8")
        assert "blockMesh | tee log.blockMesh" in script
        assert "surfaceFeatures | tee log.surfaceFeatures" in script
        assert "snappyHexMesh -overwrite | tee log.snappyHexMesh" in script
        assert "export OMP_NUM_THREADS=8" in script
        assert "decomposePar" not in script
        assert "reconstructPar" not in script
        assert "checkMesh" not in script
        (case_dir / "log.snappyHexMesh").write_text(
            "Castellated mesh : cells:1234\n", encoding="utf-8"
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(case_generator.subprocess, "run", fake_run)
    assert mesher.estimate_cell_counts([(4, 6)]) == {(4, 6): 1234}
    assert len(calls) == 1
