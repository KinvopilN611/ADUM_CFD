import math

from modules.openfoam_runner.case_generator import (
    MeshConfig,
    MeshGenerator,
    compute_boundary_layers,
    compute_first_layer_thickness,
    solve_boundary_layer_stack,
)


def test_compute_first_layer_thickness_small_uav_range():
    y1 = compute_first_layer_thickness(
        y_plus_target=1.0,
        freestream_velocity=25.0,
        mean_chord=0.2,
        kinematic_viscosity=1.5e-5,
        density=1.225,
    )

    assert isinstance(y1, dict)
    assert 1e-6 <= y1["y1_m"] <= 1e-5
    assert y1["Re"] > 1e5
    assert y1["Re"] < 5e5
    assert y1["Cf"] > 0
    assert y1["u_tau"] > 0


def test_compute_first_layer_thickness_uses_density_from_dynamic_viscosity():
    y1 = compute_first_layer_thickness(
        y_plus_target=1.0,
        freestream_velocity=20.0,
        mean_chord=0.18,
        kinematic_viscosity=1.5e-5,
        dynamic_viscosity=1.8e-5,
    )

    assert math.isfinite(y1["y1_m"])
    assert y1["y1_m"] > 0
    assert abs(y1["density"] - 1.2) < 0.05


def test_compute_boundary_layers_matches_mesh_dict_shape():
    bl = compute_boundary_layers(
        y_plus_target=1.0,
        Re=2.5e5,
        chord=0.18,
        freestream_velocity=20.0,
        kinematic_viscosity=1.5e-5,
        n_layers=5,
        expansion_ratio=1.2,
    )

    assert bl["add_layers"] is True
    assert bl["n_surface_layers"] == 5
    assert bl["final_layer_thickness"] > 0
    assert bl["total_boundary_layer_thickness"] >= bl["first_layer_thickness"]
    assert "warning" in bl


def test_solve_boundary_layer_stack_for_1e5_first_layer_and_1e2_local_cell_size():
    solved = solve_boundary_layer_stack(
        first_layer_thickness=1e-5,
        target_final_thickness=1e-2,
        min_n_layers=20,
        expansion_ratio_bounds=(1.05, 1.3),
    )

    assert solved["n_layers"] >= 20
    assert 1.05 < solved["expansion_ratio"] < 1.3
    assert abs(
        solved["first_layer_thickness"]
        * (solved["expansion_ratio"] ** (solved["n_layers"] - 1))
        - solved["final_layer_thickness"]
    ) < 1e-12 * max(1.0, solved["final_layer_thickness"])
    assert abs(
        solved["first_layer_thickness"] * (solved["expansion_ratio"] ** (solved["n_layers"] - 1))
        - 1e-2
    ) / 1e-2 < 0.1


def test_snappy_template_accepts_explicit_min_thickness(tmp_path):
    import trimesh

    cfg = MeshConfig(min_thickness=2.7e-6, final_layer_thickness=2.0e-4)
    stl = tmp_path / "wing.stl"
    trimesh.creation.box(extents=(0.4, 1.0, 0.04)).export(stl)
    generator = MeshGenerator(str(tmp_path / "case"), str(stl), cfg)
    generator.generate({})
    rendered = (tmp_path / "case" / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")

    assert "minThickness" in rendered
    assert "finalLayerThickness" in rendered


def test_mesh_settings_aliases_are_normalized_and_supported():
    normalized = MeshGenerator._normalize_mesh_settings({
        "nx": 96,
        "ny": 40,
        "nz": 48,
        "ref_min": 3,
        "ref_max": 5,
        "ref_feature": 4,
    })

    assert normalized["background_x"] == 96
    assert normalized["background_y"] == 40
    assert normalized["background_z"] == 48
    assert MeshConfig(**normalized).background_x == 96
