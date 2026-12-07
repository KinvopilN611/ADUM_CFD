from __future__ import annotations

from pathlib import Path

import pytest

from modules.openfoam_runner.case_generator import (
    MeshConfig,
    MeshGenerator,
    compute_mesh_config_hash,
)
from modules.openfoam_runner.runner import parse_layer_statistics

CLEAN_LOG = """\
Extruding 960 out of 1000 faces (96.0%). Removed extrusion at 0 faces.

patch        faces    layers   overall thickness
                               [m]       [%]
-----        -----    ------   ---       ---
wing_surface 1000     18.0     0.0012    90.0
Layer mesh : cells:12345 faces:67890 points:45678
"""
CHECKMESH_LOG = "Mesh non-orthogonality Max: 68 average: 12\nMax skewness = 3.5 OK.\ncells: 12345\nMesh OK.\n"


def _render(tmp_path: Path, mesh_settings: dict | None = None) -> str:
    import trimesh

    stl = tmp_path / "wing.stl"
    trimesh.creation.box(extents=(0.4, 1.0, 0.05)).export(stl)
    generator = MeshGenerator(str(tmp_path), {"surface": str(stl), "root": None}, mesh_config=MeshConfig())
    generator._create_directory_structure()
    (tmp_path / "constant" / "triSurface" / "wing_surface.stl").write_bytes(stl.read_bytes())
    if mesh_settings:
        for key, value in mesh_settings.items():
            setattr(generator.mesh_config, key, value)
    generator._write_mesh_configs()
    return (tmp_path / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")


def test_default_render_main_and_relaxed(tmp_path: Path) -> None:
    rendered = _render(tmp_path)
    assert "minDeterminant      1e-06;" in rendered
    assert "minDeterminant 1e-30;" in rendered
    assert rendered.count("minDeterminant") == 2


def test_mesh_settings_value_rendered(tmp_path: Path) -> None:
    assert "minDeterminant      0.0001;" in _render(tmp_path, {"min_determinant": 1e-4})


def test_hash_depends_on_min_determinant() -> None:
    assert compute_mesh_config_hash(MeshConfig(min_determinant=1e-6)) != compute_mesh_config_hash(
        MeshConfig(min_determinant=1e-4)
    )


@pytest.mark.parametrize("value", [0.01, 0])
def test_invalid_min_determinant_raises(value: float) -> None:
    with pytest.raises(ValueError):
        MeshConfig(min_determinant=value)


def _reasons(tmp_path: Path, tail: str) -> list[str]:
    log_path = tmp_path / "log.snappyHexMesh"
    log_path.write_text(CLEAN_LOG + tail, encoding="utf-8")
    (tmp_path / "log.checkMesh").write_text(CHECKMESH_LOG, encoding="utf-8")
    return parse_layer_statistics(str(log_path), MeshConfig()).reasons


def test_illegal_faces_rejected(tmp_path: Path) -> None:
    reasons = _reasons(tmp_path, "Finished meshing with 11 illegal faces (concave, zero area or negative cell pyramid volume)\n")
    assert "snappyHexMesh finished with 11 illegal faces" in reasons


def test_clean_finish_has_no_finish_reason(tmp_path: Path) -> None:
    reasons = _reasons(tmp_path, "Finished meshing without any errors\n")
    assert not [r for r in reasons if "illegal faces" in r or "clean finish" in r]
