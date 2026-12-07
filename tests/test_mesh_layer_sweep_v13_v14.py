import math
import re

import trimesh

from modules.openfoam_runner.case_generator import MeshGenerator
from scripts import mesh_layer_sweep


def test_v13_background_layout_preserves_400_mm_core_and_limits_growth() -> None:
    layout = mesh_layer_sweep._v13_block_mesh_layout()

    expected_core_bounds = (
        (-2.38031914893617, 12.38031914893617),
        (0.0, 8.4),
        (-1.4, 1.4),
    )
    assert layout["core_bounds"] == expected_core_bounds
    assert layout["axis_divisions"] == (72, 33, 37)
    assert layout["background_cell_count"] == 87_912
    assert layout["segments"][0][1] == (
        expected_core_bounds[0][0],
        expected_core_bounds[0][1],
        37,
        1.0,
    )
    assert math.isclose(
        (expected_core_bounds[0][1] - expected_core_bounds[0][0]) / 37,
        mesh_layer_sweep.V13_MIDDLE_X_CELL_SIZE_M,
        rel_tol=1e-12,
    )

    for axis, segments in enumerate(layout["segments"]):
        for start, end, cell_count, grading in segments:
            if (start, end) == expected_core_bounds[axis]:
                core_cell_size = (
                    mesh_layer_sweep.V13_MIDDLE_X_CELL_SIZE_M
                    if axis == 0
                    else mesh_layer_sweep.V13_CORE_CELL_SIZE_M
                )
                assert math.isclose(
                    (end - start) / cell_count,
                    core_cell_size,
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
                    cell_size_target = (
                        mesh_layer_sweep.V13_MIDDLE_X_CELL_SIZE_M
                        if axis == 0
                        else mesh_layer_sweep.V13_CORE_CELL_SIZE_M
                    )
                    assert math.isclose(
                        last_cell, cell_size_target, rel_tol=1e-9
                    )
                elif start == expected_core_bounds[axis][1]:
                    cell_size_target = (
                        mesh_layer_sweep.V13_MIDDLE_X_CELL_SIZE_M
                        if axis == 0
                        else mesh_layer_sweep.V13_CORE_CELL_SIZE_M
                    )
                    assert math.isclose(
                        first_cell, cell_size_target, rel_tol=1e-9
                    )


def test_v13_dictionary_has_multiblock_topology_and_v10_patches() -> None:
    block_mesh = mesh_layer_sweep._v13_block_mesh_dict()

    assert block_mesh.count("    hex (") == 18
    assert "(-15 0 -20)" in block_mesh
    assert "(60 20 20)" in block_mesh
    assert "-2.38031914893617" in block_mesh
    assert "12.3803191489362" in block_mesh
    assert "type patch;" in block_mesh
    assert "type symmetry;" in block_mesh
    assert all(
        f"    {patch}\n" in block_mesh
        for patch in ("inlet", "outlet", "symmetry", "farfield")
    )


def _balanced(text: str, opening: str, closing: str) -> bool:
    depth = 0
    for char in text:
        if char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _extract_parenthesized(text: str, marker: str) -> str:
    marker_index = text.find(marker)
    assert marker_index >= 0
    open_index = text.find("(", marker_index + len(marker))
    assert open_index >= 0
    depth = 0
    for index in range(open_index, len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                return text[open_index + 1:index]
    raise AssertionError("Unclosed parenthesized section")


def test_v13_block_mesh_dictionary_is_syntactically_complete() -> None:
    block_mesh = mesh_layer_sweep._v13_block_mesh_dict()

    assert _balanced(block_mesh, "(", ")")
    assert _balanced(block_mesh, "{", "}")

    blocks_match = re.search(
        r"\nblocks\s*\((.*?)\n\);",
        block_mesh,
        flags=re.DOTALL,
    )
    assert blocks_match is not None
    blocks_text = blocks_match.group(1)
    assert ";" not in blocks_text

    block_entries = re.findall(
        r"hex\s*\(([^)]*)\)\s*\(([^)]*)\)\s*simpleGrading\s*\(([^)]*)\)",
        blocks_text,
    )
    assert len(block_entries) == 18
    for vertices, divisions, grading in block_entries:
        assert len(vertices.split()) == 8
        assert len(divisions.split()) == 3
        assert len(grading.split()) == 3

    layout = mesh_layer_sweep._v13_block_mesh_layout()
    nx, ny, nz = layout["axis_divisions"]
    total_cells = sum(segment[2] for segment in layout["segments"][0])
    total_cells *= sum(segment[2] for segment in layout["segments"][1])
    total_cells *= sum(segment[2] for segment in layout["segments"][2])
    assert total_cells == nx * ny * nz
    print(f"V13 blockMesh total cells: {total_cells:,}")

    boundary_text = _extract_parenthesized(block_mesh, "\nboundary")
    face_strings = re.findall(
        r"\(\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*\)",
        boundary_text,
    )
    assert len(face_strings) == 42

    def canonical_face(vertex_ids: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        return tuple(sorted(vertex_ids))

    counted_faces: dict[tuple[int, int, int, int], int] = {}
    for face_string in face_strings:
        face = canonical_face(tuple(map(int, face_string)))
        counted_faces[face] = counted_faces.get(face, 0) + 1
    assert set(counted_faces.values()) == {1}

    expected_faces = set()
    for i in range(3):
        for j in range(2):
            for k in range(3):
                block_vertices = tuple(
                    int(value)
                    for value in re.findall(
                        r"\d+",
                        block_entries[
                            i * 2 * 3 + j * 3 + k
                        ][0],
                    )
                )
                if i == 0:
                    expected_faces.add(canonical_face(tuple(block_vertices[index] for index in (0, 4, 7, 3))))
                if i == 2:
                    expected_faces.add(canonical_face(tuple(block_vertices[index] for index in (1, 2, 6, 5))))
                if j == 0:
                    expected_faces.add(canonical_face(tuple(block_vertices[index] for index in (0, 1, 5, 4))))
                if j == 1:
                    expected_faces.add(canonical_face(tuple(block_vertices[index] for index in (3, 7, 6, 2))))
                if k == 0:
                    expected_faces.add(canonical_face(tuple(block_vertices[index] for index in (0, 1, 2, 3))))
                if k == 2:
                    expected_faces.add(canonical_face(tuple(block_vertices[index] for index in (4, 5, 6, 7))))

    assert set(counted_faces) == expected_faces


def test_preflight_prints_expected_v13_background_cells(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(
        mesh_layer_sweep, "estimate_mesh_cells", lambda _geometry, _config: {"final": 1}
    )

    mesh_layer_sweep._preflight_variants(
        {"surface": "unused", "root": None}, tmp_path
    )

    assert "V13 expected blockMesh background cells: 87,912" in capsys.readouterr().out


def test_v15_only_preflight_in_empty_output_dir(monkeypatch, tmp_path, capsys) -> None:
    geometry_dir = tmp_path / "geometry"
    geometry_dir.mkdir()
    surface = geometry_dir / "wing_surface.stl"
    trimesh.creation.box(extents=(1.0, 0.5, 0.1)).export(surface)

    monkeypatch.setattr(
        mesh_layer_sweep,
        "estimate_mesh_cells",
        lambda _geometry, _config: {"final": 1},
    )

    output_dir = tmp_path / "empty-output"
    prepared = mesh_layer_sweep._preflight_variants(
        {"surface": str(surface), "root": None},
        output_dir,
        variant_names=("V15",),
    )

    assert tuple(prepared) == ("V15",)
    assert "V15 expected blockMesh background cells: 87,912" in capsys.readouterr().out


def test_v15_dictionary_diff_failure_is_non_fatal(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(
        mesh_layer_sweep,
        "estimate_mesh_cells",
        lambda _geometry, _config: {"final": 1},
    )
    monkeypatch.setattr(
        mesh_layer_sweep,
        "_render_variant_block_mesh_dict",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ValueError("reference render unavailable")
        ),
    )

    prepared = mesh_layer_sweep._preflight_variants(
        {"surface": "unused", "root": None},
        tmp_path,
        variant_names=("V15",),
    )

    assert tuple(prepared) == ("V15",)
    assert "WARNING: V15 dictionary diff report failed" in capsys.readouterr().out


def test_v13_and_v14_reuse_v10_settings_without_changing_v7() -> None:
    v7_config = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V7"])
    v10_config = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V10"])
    v13_config = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V13"])
    v14_config = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V14"])
    v15_config = mesh_layer_sweep.build_variant_config(mesh_layer_sweep.VARIANTS["V15"])

    assert v13_config.__dict__ == v10_config.__dict__
    assert v14_config.__dict__ == v10_config.__dict__
    assert v15_config.__dict__ == v10_config.__dict__
    assert mesh_layer_sweep.VARIANTS["V7"].block_mesh_layout is None
    assert mesh_layer_sweep.VARIANTS["V7"].near_shell_distance_m is None
    assert v7_config.feature_angle == 130.0
    assert v7_config.n_grow == 1


def test_local_sweep_guard_defaults_snappy_overwrite_to_true() -> None:
    v10_config = mesh_layer_sweep.build_variant_config(
        mesh_layer_sweep.VARIANTS["V10"]
    )
    v1n_config = mesh_layer_sweep.build_variant_config(
        mesh_layer_sweep.VARIANTS["V1N"]
    )

    assert getattr(v10_config, "snappy_overwrite", True) is True
    assert getattr(v1n_config, "snappy_overwrite", True) is False


def test_v15_combines_v13_block_layout_with_v14_shell_distance() -> None:
    v13 = mesh_layer_sweep.VARIANTS["V13"]
    v14 = mesh_layer_sweep.VARIANTS["V14"]
    v15 = mesh_layer_sweep.VARIANTS["V15"]

    assert v15.block_mesh_layout == v13.block_mesh_layout == "graded_multiblock"
    assert v15.near_shell_distance_m == v14.near_shell_distance_m == 0.030

    v13_block = mesh_layer_sweep._render_variant_block_mesh_dict(v13)
    v15_block = mesh_layer_sweep._render_variant_block_mesh_dict(v15)
    assert v13_block == v15_block

    context = {"dist_near": "0.0657", "dist_mid": "0.1972"}
    assert mesh_layer_sweep._variant_snappy_context(context.copy(), v15) == {
        "dist_near": "0.0300",
        "dist_mid": "0.1972",
    }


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
