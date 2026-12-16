from pathlib import Path

import pytest

from modules.openfoam_runner.parse_mesh_summary import (
    MeshPostValidationError,
    parse_mesh_summary,
    parse_check_mesh_cell_count,
    validate_post_mesh,
)


def _write_case(tmp_path: Path, boundary: str, snappy: str, check: str, block: str) -> Path:
    poly_mesh = tmp_path / "constant" / "polyMesh"
    poly_mesh.mkdir(parents=True)
    (poly_mesh / "boundary").write_text(boundary, encoding="utf-8")
    (tmp_path / "log.snappyHexMesh").write_text(snappy, encoding="utf-8")
    (tmp_path / "log.checkMesh").write_text(check, encoding="utf-8")
    (tmp_path / "log.blockMesh").write_text(block, encoding="utf-8")
    return tmp_path


def _check_mesh_excerpt(cells: int, hexahedra: int | None = None) -> str:
    if hexahedra is None:
        hexahedra = cells
    return f"""
Mesh stats
    points:         3000000
    faces:          4500000
    internal faces: 4200000
    cells:          {cells}
    faces per cell: 6

Checking geometry...

Cell types
    hexahedra:     {hexahedra}
    prisms:         0
    wedges:         0
    pyramids:       0
    tet wedges:     0
    tetrahedra:     0
    polyhedra:      0

Mesh OK.
"""


def test_valid_box_mesh_is_rejected_without_wing_surface(tmp_path):
    case_dir = _write_case(
        tmp_path,
        """
inlet
{
    nFaces 100;
    startFace 0;
}
outlet
{
    nFaces 100;
    startFace 100;
}
""",
        "Layer mesh : cells:1000\n",
        _check_mesh_excerpt(100),
        "Number of cells: 100\n",
    )

    with pytest.raises(MeshPostValidationError) as exc:
        validate_post_mesh(case_dir)

    assert "no wing_surface patch" in str(exc.value)
    assert "wing_surface nFaces=missing" in str(exc.value)


def test_valid_wing_mesh_passes(tmp_path):
    case_dir = _write_case(
        tmp_path,
        """
wing_surface
{
    nFaces 240;
    startFace 100;
}
""",
        "Castellated mesh : cells:800\nLayer mesh : cells:1000\n",
        _check_mesh_excerpt(1000, hexahedra=800),
        "Number of cells: 800\n",
    )

    result = validate_post_mesh(case_dir)

    assert result["wing_surface_n_faces"] == 240
    assert result["check_mesh_cells"] == 1000
    assert result["layer_mesh_cells"] == 1000
    assert result["block_mesh_cells"] == 800


def test_check_cells_below_layer_cells_is_rejected(tmp_path):
    case_dir = _write_case(
        tmp_path,
        "wing_surface\n{\n    nFaces 240;\n    startFace 100;\n}\n",
        "Layer mesh : cells:1349061\n",
        _check_mesh_excerpt(940000, hexahedra=900000),
        "Number of cells: 940000\n",
    )

    with pytest.raises(MeshPostValidationError) as exc:
        validate_post_mesh(case_dir)

    message = str(exc.value)
    assert "checkMesh cell count=940000" in message
    assert "Layer mesh : cells=1349061" in message


def test_check_cells_equal_block_cells_is_rejected(tmp_path):
    case_dir = _write_case(
        tmp_path,
        "wing_surface\n{\n    nFaces 240;\n    startFace 100;\n}\n",
        "Layer mesh : cells:800\n",
        _check_mesh_excerpt(800),
        "Number of cells: 800\n",
    )

    with pytest.raises(MeshPostValidationError) as exc:
        validate_post_mesh(case_dir)

    message = str(exc.value)
    assert "checkMesh cell count=800" in message
    assert "blockMesh cell count=800" in message


def test_both_check_below_layer_and_equal_block_rules_apply(tmp_path):
    case_dir = _write_case(
        tmp_path,
        "wing_surface\n{\n    nFaces 240;\n    startFace 100;\n}\n",
        "Layer mesh : cells:1000\n",
        _check_mesh_excerpt(800),
        "Number of cells: 800\n",
    )

    with pytest.raises(MeshPostValidationError) as exc:
        validate_post_mesh(case_dir)

    message = str(exc.value)
    assert "checkMesh cell count=800" in message
    assert "Layer mesh : cells=1000" in message


def test_parse_mesh_stats_cells_not_hexahedra_count():
    check_mesh = _check_mesh_excerpt(1507114, hexahedra=1471049)

    assert parse_check_mesh_cell_count(check_mesh) == 1507114


def test_parse_mesh_stats_requires_exactly_one_matching_line():
    check_mesh = (
        "Mesh stats\n"
        "    points: 100\n"
        "    faces: 200\n"
        "    internal faces: 150\n"
        "    cells: 1000\n"
        "    hexahedra: 900\n"
    )

    assert parse_check_mesh_cell_count(check_mesh) == 1000


def test_parse_mesh_stats_rejects_multiple_matching_lines():
    check_mesh = (
        "Mesh stats\n"
        "    points: 100\n"
        "    cells: 1000\n"
        "Mesh stats\n"
        "    points: 200\n"
        "    cells: 1001\n"
    )

    with pytest.raises(MeshPostValidationError) as exc:
        parse_check_mesh_cell_count(check_mesh)

    message = str(exc.value)
    assert "matching lines:" in message
    assert "cells: 1000" in message
    assert "cells: 1001" in message


def test_parse_mesh_stats_none_matching_line():
    with pytest.raises(MeshPostValidationError) as exc:
        parse_check_mesh_cell_count(
            "Mesh stats\n"
            "    points: 100\n"
            "    faces: 200\n"
            "    internal faces: 150\n"
            "    hexahedra: 900\n"
        )

    assert "matching lines: <none>" in str(exc.value)


def test_mesh_summary_uses_mesh_stats_cells_value(tmp_path):
    (tmp_path / "log.snappyHexMesh").write_text(
        "Layer mesh : cells:1507114\n",
        encoding="utf-8",
    )
    (tmp_path / "log.checkMesh").write_text(
        _check_mesh_excerpt(1507114, hexahedra=1471049),
        encoding="utf-8",
    )

    summary = parse_mesh_summary(tmp_path)

    assert summary["n_cells"] == 1507114
