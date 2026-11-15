from pathlib import Path

import pytest

from modules.openfoam_runner.stl_geometry import Triangle, write_ascii_stl
from scripts.section_thickness import (
    _effective_stack_mm,
    print_report,
    section_thickness,
)


def _write_flat_wing(path: Path) -> Path:
    triangles: list[Triangle] = []
    for z in (-0.002, 0.002):
        triangles.extend(
            (
                {
                    "norm": (0.0, 0.0, 1.0),
                    "v1": (0.0, 0.0, z),
                    "v2": (1.0, 0.0, z),
                    "v3": (1.0, 1.0, z),
                },
                {
                    "norm": (0.0, 0.0, 1.0),
                    "v1": (0.0, 0.0, z),
                    "v2": (1.0, 1.0, z),
                    "v3": (0.0, 1.0, z),
                },
            )
        )
    write_ascii_stl(str(path), "wing_surface", triangles)
    return path


def test_section_thickness_reads_surface_intersections_in_stl_units() -> None:
    triangles = [
        {
            "norm": (0.0, 0.0, 1.0),
            "v1": (0.0, 0.0, z),
            "v2": (1.0, 0.0, z),
            "v3": (1.0, 1.0, z),
        }
        for z in (-0.002, 0.002)
    ]

    assert section_thickness(triangles, 0.5, 0.5) == pytest.approx(0.004)


def test_manual_variant_stack_is_reported_as_expected(tmp_path: Path) -> None:
    stl_path = _write_flat_wing(tmp_path / "wing_surface.stl")

    assert _effective_stack_mm("V7", stl_path) == pytest.approx(1.742, rel=0.01)
    assert _effective_stack_mm("V9", stl_path) == pytest.approx(
        _effective_stack_mm("V7", stl_path)
    )


def test_report_flags_stacks_that_exceed_quarter_section_thickness(
    tmp_path: Path, capsys
) -> None:
    stl_path = _write_flat_wing(tmp_path / "wing_surface.stl")
    original_stl = stl_path.read_bytes()

    print_report(stl_path)

    output = capsys.readouterr().out
    assert "0.1 | 0.1 | 4.0000 | 1.0000 | 2.0000 | V7 | 1.742" in output
    assert "| V7 | 1.742" in output and "| YES" in output
    assert "| V4 |" in output
    assert stl_path.read_bytes() == original_stl
