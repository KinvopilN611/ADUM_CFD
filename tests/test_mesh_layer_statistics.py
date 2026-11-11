from __future__ import annotations

import json
from pathlib import Path

from modules.openfoam_runner.case_generator import MeshConfig, MeshGenerator
from modules.openfoam_runner import runner as runner_module
from modules.openfoam_runner.runner import OpenFOAMRunner, parse_layer_statistics
from modules.xflr5_integration.parametric_wing import NACA4Airfoil


SNAPPY_LOG = """\
Extruding 950 out of 1000 faces (95.0%). Removed extrusion at 0 faces.
Extruding 960 out of 1000 faces (96.0%). Removed extrusion at 0 faces.

Layer mesh statistics
    nSurfaceLayers    : actual number of layers
    thickness         : overall layer thickness
    thicknessFraction : overall layer thickness (fraction of desired thickness)

patch        faces    layers   overall thickness
                               [m]       [%]
-----        -----    ------   ---       ---
wing_surface 1000     18.0     0.0012    90.0
wing_root     100      12.0     0.0008    80.0
Layer mesh : cells:12345 faces:67890 points:45678
"""

CHECKMESH_LOG = """\
Mesh non-orthogonality Max: 68 average: 12
Max skewness = 3.5 OK.
cells: 12345
Mesh OK.
"""


def _write_sample_case(tmp_path: Path, snappy: str = SNAPPY_LOG, checkmesh: str = CHECKMESH_LOG) -> Path:
    log_path = tmp_path / "log.snappyHexMesh"
    log_path.write_text(snappy, encoding="utf-8")
    (tmp_path / "log.checkMesh").write_text(checkmesh, encoding="utf-8")
    return log_path


def test_parse_layer_report_from_embedded_log(tmp_path: Path) -> None:
    report = parse_layer_statistics(str(_write_sample_case(tmp_path)), MeshConfig())

    assert report.valid
    assert report.patches["wing_surface"].faces == 1000
    assert report.patches["wing_surface"].average_layers == 18.0
    assert report.patches["wing_surface"].coverage_fraction == 0.96
    assert report.patches["wing_surface"].overall_thickness_m == 0.0012
    assert report.patches["wing_root"].average_layers == 12.0
    assert report.n_cells == 12345
    assert report.max_non_ortho == 68.0
    assert report.max_skewness == 3.5
    assert report.check_mesh_passed
    persisted = json.loads((tmp_path / "layer_report.json").read_text(encoding="utf-8"))
    assert persisted["valid"] is True


def test_layer_report_rejects_low_coverage_and_checkmesh_failure(tmp_path: Path) -> None:
    snappy = SNAPPY_LOG.replace("960 out of 1000 faces (96.0%)", "940 out of 1000 faces (94.0%)")
    failed_checkmesh = "Mesh non-orthogonality Max: 71 average: 20\nMax skewness = 4.5\nFailed 2 mesh checks.\n"
    report = parse_layer_statistics(str(_write_sample_case(tmp_path, snappy, failed_checkmesh)), MeshConfig())

    assert not report.valid
    assert any("coverage" in reason for reason in report.reasons)
    assert any("checkMesh" in reason for reason in report.reasons)
    assert report.max_non_ortho == 71.0
    assert report.max_skewness == 4.5


def test_tip_thickness_guard_reduces_growth_without_changing_first_layer() -> None:
    config = MeshConfig(
        n_surface_layers=20,
        expansion_ratio=1.29,
        first_layer_thickness=0.001,
        max_total_layer_thickness=0.01,
    )
    first_layer = config.first_layer_thickness

    total = MeshGenerator._limit_layer_stack(config)

    assert config.first_layer_thickness == first_layer
    assert config.expansion_ratio <= 1.2
    assert config.n_surface_layers < 20
    assert total <= config.max_total_layer_thickness


def test_mesh_config_renders_surface_root_snap_and_layer_controls(tmp_path: Path) -> None:
    root_stl = tmp_path / "root.stl"
    root_stl.write_text("", encoding="utf-8")
    config = MeshConfig()
    generator = MeshGenerator(
        str(tmp_path), {"surface": None, "root": str(root_stl)}, mesh_config=config
    )
    generator._create_directory_structure()
    generator._write_mesh_configs()
    rendered = (tmp_path / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")

    assert "level (6 8);" in rendered
    assert "level 8;" in rendered
    assert "level (5 7);" in rendered
    assert "nSmoothPatch        5;" in rendered
    assert "nSolveIter          50;" in rendered
    assert "explicitFeatureSnap true;" in rendered
    assert "implicitFeatureSnap false;" in rendered
    assert "relativeSizes       false;" in rendered
    assert "nBufferCellsNoExtrude 0;" in rendered
    assert "nRelaxIter          50;" in rendered
    assert "nSmoothSurfaceNormals 10;" in rendered


def test_block_grading_renders_from_mesh_config(tmp_path: Path) -> None:
    generator = MeshGenerator(
        str(tmp_path), {"surface": None, "root": None},
        mesh_config=MeshConfig(block_grading=(1.0, 4.0, 2.0)),
    )
    generator._create_directory_structure()
    generator._write_mesh_configs()

    rendered = (tmp_path / "system" / "blockMeshDict").read_text(encoding="utf-8")

    assert "simpleGrading (1 4 2)" in rendered


def test_inflation_factor_uses_median_of_recent_valid_runs(tmp_path: Path) -> None:
    config = MeshConfig(inflation_history_path=str(tmp_path / "counts.json"), inflation_history_window=3)
    MeshGenerator._record_cell_counts(config, 100, 290)
    MeshGenerator._record_cell_counts(config, 100, 300)
    MeshGenerator._record_cell_counts(config, 0, 500)

    assert MeshGenerator._estimate_layer_inflation_factor(config) == 2.95


def test_retry_ladder_relaxes_numerics_without_mutating_base_config(tmp_path: Path, monkeypatch) -> None:
    base_config = MeshConfig(inflation_history_path=str(tmp_path / "counts.json"))
    attempts: list[MeshConfig] = []

    class FakeMeshGenerator:
        def __init__(self, base_dir, stl_info, mesh_config):
            self.mesh_config = mesh_config
            attempts.append(mesh_config)

        def generate(self, settings, n_cores):
            return None

    reports = iter([
        {"valid": False, "reason": "low coverage", "report": {}},
        {"valid": False, "reason": "low coverage", "report": {}},
        {"valid": True, "reason": "", "report": {}},
    ])
    monkeypatch.setattr(runner_module, "MeshGenerator", FakeMeshGenerator)
    monkeypatch.setattr(runner_module, "parse_mesh_quality", lambda *_args: next(reports))
    runner = OpenFOAMRunner.__new__(OpenFOAMRunner)
    runner.mesh_config = base_config
    runner.stl_path = "unused.stl"
    runner.n_cores = 2
    runner.execution_mode = "local"
    runner.last_castellated_cell_count = 0
    runner.last_mesh_quality = {}
    runner._execute_bash_script = lambda *_args: True

    result = runner._validate_mesh_with_retries(str(tmp_path), {})

    assert result["valid"]
    assert result["retries_used"] == 2
    assert (attempts[0].n_relax_iter, attempts[0].n_layer_iter) == (60, 80)
    # Layer count and expansion ratio define the y+ physics:
    # retries must relax numerical controls only, never cut them.
    for attempt in attempts:
        assert attempt.n_surface_layers == 20
        assert attempt.expansion_ratio == 1.2
    assert attempts[1].n_relax_iter == 70 and attempts[1].n_layer_iter == 110
    assert base_config.n_surface_layers == 20
    assert base_config.n_relax_iter == 50 and base_config.n_layer_iter == 50


def test_block_mesh_domain_scales_with_stl_bbox(tmp_path: Path) -> None:
    from modules.openfoam_runner.stl_geometry import Triangle, write_ascii_stl

    # Flat plate wing: chord 0.4 m in x, span 1.0 m in y, z in [0, 0]
    plate: list[Triangle] = [
        {"norm": (0.0, 0.0, 1.0),
         "v1": (0.0, 0.0, 0.0), "v2": (0.4, 0.0, 0.0), "v3": (0.4, 1.0, 0.0)},
        {"norm": (0.0, 0.0, 1.0),
         "v1": (0.0, 0.0, 0.0), "v2": (0.4, 1.0, 0.0), "v3": (0.0, 1.0, 0.0)},
    ]
    surface_stl = tmp_path / "wing_surface.stl"
    write_ascii_stl(str(surface_stl), "wing_surface", plate)

    generator = MeshGenerator(
        str(tmp_path), {"surface": str(surface_stl), "root": None},
        mesh_config=MeshConfig(),
    )
    generator._create_directory_structure()
    generator._copy_geometry()
    generator._write_mesh_configs()

    rendered = (tmp_path / "system" / "blockMeshDict").read_text(encoding="utf-8")

    # chord=0.4 -> x extent 20 chords centred on cx=0.2: [-3.8, 4.2]
    # y extent 10 spans from the symmetry plane: [0, 10]
    # z extent 10 chords centred on cz=0: [-2, 2]
    assert "-3.800000" in rendered
    assert "4.200000" in rendered
    assert "10.000000" in rendered
    assert "-2.000000" in rendered
    assert "2.000000" in rendered
    assert "simpleGrading (1 1 1)" in rendered
    # The old hardcoded 75x20x40 m box must be gone.
    assert "-15" not in rendered
    assert "60 20" not in rendered


def test_near_wall_min_divisions_bounds_refined_cell() -> None:
    from modules.openfoam_runner.case_generator import MeshGenerator

    # domain (x, y, z) sizes, surface level 8, first layer 13.6 um,
    # max near-wall ratio 100 -> refined cell <= 100 first layers.
    floor = MeshGenerator._near_wall_min_divisions(
        (8.0, 10.0, 4.0), 8, 1.36e-5, 100.0
    )
    # x: ceil(8 / (256 * 100 * 1.36e-5)) = ceil(8 / 0.348) = 23
    # y: ceil(10 / 0.348) = 29
    # z: ceil(4 / 0.348) = 12
    assert floor == (23, 29, 12)
    # The refined cell at the surface must respect the ratio.
    for size, div in zip((8.0, 10.0, 4.0), floor):
        refined = (size / div) / (2 ** 8)
        assert refined <= 100 * 1.36e-5 + 1e-12

    # Degenerate inputs fall back to no floor.
    assert MeshGenerator._near_wall_min_divisions((1.0, 1.0, 1.0), 8, 0.0, 100.0) == (0, 0, 0)
    assert MeshGenerator._near_wall_min_divisions((1.0, 1.0, 1.0), 8, 1e-5, 0.0) == (0, 0, 0)


def test_block_mesh_domain_falls_back_when_stl_missing(tmp_path: Path) -> None:
    generator = MeshGenerator(
        str(tmp_path), {"surface": None, "root": None},
        mesh_config=MeshConfig(),
    )
    generator._create_directory_structure()
    generator._write_mesh_configs()

    rendered = (tmp_path / "system" / "blockMeshDict").read_text(encoding="utf-8")

    # Fallback box: x=[-1, 4], y_max=3, z=[-0.5, 0.5]
    assert "-1.000000" in rendered
    assert "4.000000" in rendered
    assert "3.000000" in rendered
    assert "-0.500000" in rendered
    assert "0.500000" in rendered


def test_naca_trailing_edge_coefficient_controls_open_or_closed_te() -> None:
    open_x, open_y = NACA4Airfoil(0.02, 0.4, 0.12, -0.1015).compute_coords(151)
    closed_x, closed_y = NACA4Airfoil(0.02, 0.4, 0.12, -0.1036).compute_coords(151)

    assert abs(open_y[0] - open_y[-1]) > 0.001
    assert abs(closed_y[0] - closed_y[-1]) < 1e-9
    assert open_x.shape == closed_x.shape
