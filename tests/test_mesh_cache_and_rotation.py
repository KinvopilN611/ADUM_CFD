import json
import math
import os
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from modules.openfoam_runner.case_generator import (
    CaseGenerator,
    MeshConfig,
    MeshGenerator,
)
from modules.openfoam_runner.cluster_runner import ClusterConfig, ClusterRunner
from modules.openfoam_runner.runner import (
    OpenFOAMRunner,
    _read_mesh_stamp,
    _write_mesh_stamp,
    compute_mesh_cache_key,
)

VALID_STL = """solid wing_surface
  facet normal 0 0 1
    outer loop
      vertex 0 0.1 0
      vertex 1 0.1 0
      vertex 0 0.2 0
    endloop
  endfacet
endsolid wing_surface
"""


def _setup_base_mesh(base_dir: Path, stl_file: Path):
    base_dir.mkdir(parents=True, exist_ok=True)
    poly = base_dir / "constant" / "polyMesh"
    poly.mkdir(parents=True, exist_ok=True)
    (poly / "boundary").write_text("wing_surface\n", encoding="utf-8")
    (poly / "points").write_text("points\n", encoding="utf-8")
    tri = base_dir / "constant" / "triSurface"
    tri.mkdir(parents=True, exist_ok=True)
    (tri / "wing_surface.stl").write_text(VALID_STL, encoding="utf-8")
    (base_dir / "log.snappyHexMesh").write_text(
        "patch faces layers overall thickness\n"
        "wing_surface 50000 15.0 0.001 50.0\n"
        "Extruding 48000 out of 50000 faces (96.0%)\n",
        encoding="utf-8",
    )
    (base_dir / "log.checkMesh").write_text("Mesh OK.\n", encoding="utf-8")


# ── 1. Test flow rotation angles (0, 5, 10 deg) ─────────────────────────────

@pytest.mark.parametrize("aoa", [0.0, 5.0, 10.0])
def test_flow_rotation_angles(tmp_path, aoa):
    """Verify that CaseGenerator rotates flow vector and forceCoeffs directives,
    while geometry stays unrotated in base_mesh.
    """
    base_dir = tmp_path / "base_mesh"
    stl_file = tmp_path / "wing.stl"
    stl_file.write_text(VALID_STL, encoding="utf-8")
    _setup_base_mesh(base_dir, stl_file)

    case_dir = tmp_path / f"case_aoa_{aoa}"
    velocity_mag = 20.0

    gen = CaseGenerator(str(base_dir), str(case_dir))
    gen.generate_case(
        aoa=aoa,
        velocity_mag=velocity_mag,
        ref_area=0.3,
        ref_length=0.4,
    )

    # 1. Check 0/U
    u_path = case_dir / "0" / "U"
    assert u_path.exists()
    u_content = u_path.read_text(encoding="utf-8")
    rad = math.radians(aoa)
    vx = velocity_mag * math.cos(rad)
    vy = 0.0
    vz = velocity_mag * math.sin(rad)

    import re
    match = re.search(r"internalField\s+uniform\s*\(([^)]+)\);", u_content)
    assert match is not None
    u_vals = [float(x) for x in match.group(1).split()]
    assert math.isclose(u_vals[0], vx, rel_tol=1e-5)
    assert math.isclose(u_vals[1], vy, abs_tol=1e-6)
    assert math.isclose(u_vals[2], vz, rel_tol=1e-5, abs_tol=1e-6)

    # 2. Check system/controlDict
    cd_path = case_dir / "system" / "controlDict"
    assert cd_path.exists()
    cd_content = cd_path.read_text(encoding="utf-8")

    expected_pitch = "pitchAxis       (0 1 0);"
    assert expected_pitch in cd_content

    drag_x = math.cos(rad)
    drag_z = math.sin(rad)
    lift_x = -math.sin(rad)
    lift_z = math.cos(rad)

    expected_drag = f"dragDir         ({drag_x:.6f} 0.0 {drag_z:.6f});"
    expected_lift = f"liftDir         ({lift_x:.6f} 0.0 {lift_z:.6f});"

    assert expected_drag in cd_content
    assert expected_lift in cd_content


# ── 2. Test mesh cache key computation ───────────────────────────────────────

def test_mesh_cache_key_properties(tmp_path):
    stl_file = tmp_path / "wing.stl"
    stl_file.write_text(VALID_STL, encoding="utf-8")
    cfg = MeshConfig(background_x=100, background_y=80, background_z=50)

    key1 = compute_mesh_cache_key(str(stl_file), cfg, adaptive_target_cells=5_000_000)
    key2 = compute_mesh_cache_key(str(stl_file), cfg, adaptive_target_cells=5_000_000)
    assert key1 == key2

    # Different target cells -> different key
    key3 = compute_mesh_cache_key(str(stl_file), cfg, adaptive_target_cells=3_000_000)
    assert key1 != key3

    # Different mesh config -> different key
    cfg2 = MeshConfig(background_x=120, background_y=80, background_z=50)
    key4 = compute_mesh_cache_key(str(stl_file), cfg2, adaptive_target_cells=5_000_000)
    assert key1 != key4

    # Modified STL -> different key
    stl_file2 = tmp_path / "wing2.stl"
    stl_file2.write_text(VALID_STL + "\n# modification", encoding="utf-8")
    key5 = compute_mesh_cache_key(str(stl_file2), cfg, adaptive_target_cells=5_000_000)
    assert key1 != key5


# ── 3. Test mesh cache skip on second call (local) ──────────────────────────

def test_mesh_cache_skip_on_second_call_local(tmp_path):
    base_dir = tmp_path / "base_mesh"
    stl_file = tmp_path / "wing.stl"
    stl_file.write_text(VALID_STL, encoding="utf-8")
    _setup_base_mesh(base_dir, stl_file)

    runner = OpenFOAMRunner(
        str(tmp_path), str(stl_file), execution_mode="local",
        mesh_config=MeshConfig()
    )
    runner.check_environment = MagicMock(return_value=True)

    validate_call_count = 0
    def fake_validate(base_d, settings, remote=None):
        nonlocal validate_call_count
        validate_call_count += 1
        return {
            "valid": True, "mesh_valid": True,
            "mesh_quality_flag": "ok", "n_cells": 5000000,
            "avg_layers_wing": 15.0, "coverage_wing": 0.96,
            "retries_used": 0, "reason": "", "warnings": [],
        }

    runner._validate_mesh_with_retries = fake_validate
    runner._run_solve_cases_local = MagicMock(return_value={0.0: {"cl": 0.5, "cd": 0.02, "mesh_quality_flag": "ok"}})

    # First call: cache MISS, validates and writes stamp
    res1 = runner.run_sweep([0.0])
    assert validate_call_count == 1
    stamp = _read_mesh_stamp(str(base_dir), compute_mesh_cache_key(str(stl_file), runner.mesh_config, None))
    assert stamp is not None
    assert stamp["valid"] is True

    # Second call: cache HIT, skips meshing and validation!
    res2 = runner.run_sweep([0.0])
    assert validate_call_count == 1  # Not called again!
    assert res2[0.0]["mesh_quality_flag"] == "ok"


# ── 4. Test mesh cache skip on second call (cluster) ────────────────────────

def test_mesh_cache_skip_on_second_call_cluster(tmp_path):
    base_dir = tmp_path / "base_mesh"
    stl_file = tmp_path / "wing.stl"
    stl_file.write_text(VALID_STL, encoding="utf-8")
    _setup_base_mesh(base_dir, stl_file)

    runner = OpenFOAMRunner(
        str(tmp_path), str(stl_file), execution_mode="cluster",
        cluster_config=ClusterConfig(), mesh_config=MeshConfig()
    )
    runner.check_environment = MagicMock(return_value=True)

    mock_cr = MagicMock()
    runner._cluster_runner = mock_cr

    validate_call_count = 0
    def fake_validate(base_d, settings, remote=None):
        nonlocal validate_call_count
        validate_call_count += 1
        return {
            "valid": True, "mesh_valid": True,
            "mesh_quality_flag": "ok", "n_cells": 5000000,
            "avg_layers_wing": 15.0, "coverage_wing": 0.96,
            "retries_used": 0, "reason": "", "warnings": [],
        }

    runner._validate_mesh_with_retries = fake_validate
    runner._run_solve_cases_cluster = MagicMock(return_value={0.0: {"cl": 0.5, "cd": 0.02, "mesh_quality_flag": "ok"}})

    # First call: cache MISS, validates and writes stamp
    res1 = runner.run_sweep([0.0])
    assert validate_call_count == 1

    # Second call: cache HIT, skips meshing and validation
    res2 = runner.run_sweep([0.0])
    assert validate_call_count == 1
    assert res2[0.0]["mesh_quality_flag"] == "ok"


# ── 5. Test cluster integration: mesh once, solve per AoA ───────────────────

def test_cluster_sweep_mesh_once_solve_per_aoa(tmp_path):
    base_dir = tmp_path / "base_mesh"
    stl_file = tmp_path / "wing.stl"
    stl_file.write_text(VALID_STL, encoding="utf-8")
    _setup_base_mesh(base_dir, stl_file)

    runner = OpenFOAMRunner(
        str(tmp_path), str(stl_file), execution_mode="cluster",
        cluster_config=ClusterConfig(), mesh_config=MeshConfig()
    )
    runner.check_environment = MagicMock(return_value=True)

    mock_cr = MagicMock()
    mock_cr.upload_case.return_value = True
    mock_cr.submit_job.return_value = "12345"
    mock_cr.wait_for_job.return_value = True

    # Remote command output for force coefficients
    mock_proc = MagicMock()
    mock_proc.returncode = 0
    mock_proc.stdout = json.dumps({"cl": 0.654, "cd": 0.0321})
    mock_cr.run_remote.return_value = mock_proc

    runner._cluster_runner = mock_cr
    runner._validate_mesh_with_retries = MagicMock(return_value={
        "valid": True, "mesh_valid": True,
        "mesh_quality_flag": "ok", "n_cells": 5000000,
        "avg_layers_wing": 15.0, "coverage_wing": 0.96,
        "retries_used": 0, "reason": "", "warnings": [],
    })

    angles = [0.0, 5.0, 10.0]
    results = runner.run_sweep(angles)

    assert len(results) == 3
    for a in angles:
        assert a in results
        assert results[a]["cl"] == 0.654
        assert results[a]["cd"] == 0.0321
        assert results[a]["mesh_quality_flag"] == "ok"

    # Solve slurm was generated and submitted 3 times (once per angle)
    assert mock_cr.submit_job.call_count == 3


# ── 6. Test locationInMesh is dynamically inside domain and upstream ─────────

def test_location_in_mesh_strictly_inside_domain_and_upstream(tmp_path):
    base_dir = tmp_path / "base_mesh"
    base_dir.mkdir(parents=True)
    (base_dir / "constant" / "triSurface").mkdir(parents=True)
    stl_file = base_dir / "constant" / "triSurface" / "wing_surface.stl"
    stl_file.write_text(VALID_STL, encoding="utf-8")

    mesher = MeshGenerator(str(base_dir), str(stl_file), mesh_config=MeshConfig())
    domain = mesher._compute_block_domain(str(stl_file))
    loc_str = mesher._compute_location_in_mesh(mesher.mesh_config)

    # Parse "(x y z)"
    coords = [float(v) for v in loc_str.strip("()").split()]
    assert len(coords) == 3
    x, y, z = coords

    # Point must be strictly inside the blockMesh bounding box
    assert domain["x_min"] < x < domain["x_max"]
    assert 0.0 < y < domain["y_max"]
    assert domain["z_min"] < z < domain["z_max"]

    # Point must be strictly upstream of the wing leading edge
    # In VALID_STL, min vertex x is 0.0
    assert x < 0.0
