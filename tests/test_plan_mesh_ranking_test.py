from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "plan_mesh_ranking_test.py"


def test_plan_mesh_ranking_test_is_print_only() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--aoa-deg", "4.0"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    output = result.stdout
    assert "Baseline design:" in output
    assert "Thinnest-section design:" in output
    assert "Requested AoA: 4.0 deg" in output
    assert "Campaign LF: 4.0 deg, 20.0 m/s, objective L/D=Cl/Cd" in output
    assert "Campaign HF: 4.0 deg, 20.0 m/s, objective L/D=Cl/Cd" in output
    assert output.count("--variants V10") == 2
    assert output.count("--variants V14") == 2
    assert output.count("AoA 4.0") == 4
    assert "AoA 0.0" not in output
    assert "AoA 5.0" not in output
    assert output.count("Expected outputs: Cl, Cd, L/D = Cl/Cd") == 4
    assert output.count("--aoa-deg 4.0") == 4
    assert output.count(
        "--design-vector 0.9 0.5 -3 2 0.1056 0.02 0.3 0.088 0.01"
    ) == 2
    assert "No mesh, geometry, upload, SLURM, or solve action" in output


def test_plan_mesh_ranking_test_requires_aoa_argument() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "--aoa-deg" in result.stderr


def test_solve_mesh_case_accepts_aoa_and_passes_it_to_case_generator(tmp_path) -> None:
    mesh_case_dir = tmp_path / "downloaded_mesh"
    poly_mesh = mesh_case_dir / "constant" / "polyMesh"
    poly_mesh.mkdir(parents=True)
    (poly_mesh / "boundary").write_text(
        '(\n  wing_surface { type wall; }\n)',
        encoding="utf-8",
    )
    case_dir = tmp_path / "case_aoa_4"

    sys.path.insert(0, str(ROOT))
    import scripts.solve_mesh_case as solve_module

    def mock_generate_case(*args, **kwargs):
        (case_dir / "system").mkdir(parents=True, exist_ok=True)
        return None

    with patch.object(
        solve_module.CaseGenerator,
        "generate_case",
        side_effect=mock_generate_case,
    ) as mock_generate:
        solve_module.generate_solver_case(mesh_case_dir, case_dir, aoa_deg=4.0)

    mock_generate.assert_called_once()
    assert mock_generate.call_args.kwargs["aoa"] == 4.0


def test_solve_mesh_case_dry_run_prints_aoa(tmp_path, capsys) -> None:
    import scripts.solve_mesh_case as solve_module

    solve_module.AOA_DEG = 4.0
    solve_module._print_dry_run(
        tmp_path / "downloaded_mesh",
        tmp_path / "case_aoa_4",
        solve_module.ClusterConfig(n_cores=16),
        aoa_deg=4.0,
    )

    output = capsys.readouterr().out
    assert "AoA=4 deg" in output


def test_generate_case_rotates_velocity_and_force_dirs(tmp_path) -> None:
    import math
    import re

    from modules.openfoam_runner.case_generator import CaseGenerator

    base_dir = tmp_path / "base_mesh"
    poly_mesh = base_dir / "constant" / "polyMesh"
    poly_mesh.mkdir(parents=True)
    (poly_mesh / "boundary").write_text(
        "wing_surface\n",
        encoding="utf-8",
    )
    tri_surface = base_dir / "constant" / "triSurface"
    tri_surface.mkdir(parents=True)
    (tri_surface / "wing_surface.stl").write_text(
        "solid wing_surface\n"
        "facet normal 0 0 1\n"
        "outer loop\n"
        "vertex 0 0.1 0\n"
        "vertex 1 0.1 0\n"
        "vertex 0 0.2 0\n"
        "endloop\n"
        "endfacet\n"
        "endsolid wing_surface\n",
        encoding="utf-8",
    )

    for aoa in (0.0, 4.0):
        case_dir = tmp_path / f"case_aoa_{aoa:.1f}"
        generator = CaseGenerator(str(base_dir), str(case_dir))
        generator.generate_case(
            aoa=aoa,
            velocity_mag=20.0,
            ref_area=0.3,
            ref_length=0.4,
        )

        u_text = (case_dir / "0" / "U").read_text(encoding="utf-8")
        match = re.search(r"internalField\s+uniform\s*\(([^)]+)\);", u_text)
        assert match is not None
        velocity = tuple(float(value) for value in match.group(1).split())
        radians = math.radians(aoa)
        assert velocity == pytest.approx(
            (20.0 * math.cos(radians), 0.0, 20.0 * math.sin(radians)),
            abs=1e-6,
        )

        control_text = (
            case_dir / "system" / "controlDict"
        ).read_text(encoding="utf-8")
        drag_match = re.search(r"dragDir\s+\(([^)]+)\);", control_text)
        lift_match = re.search(r"liftDir\s+\(([^)]+)\);", control_text)
        assert drag_match is not None
        assert lift_match is not None
        drag = tuple(float(value) for value in drag_match.group(1).split())
        lift = tuple(float(value) for value in lift_match.group(1).split())
        assert drag == pytest.approx(
            (math.cos(radians), 0.0, math.sin(radians)),
            abs=1e-6,
        )
        assert lift == pytest.approx(
            (-math.sin(radians), 0.0, math.cos(radians)),
            abs=1e-6,
        )
        assert "pitchAxis       (0 1 0);" in control_text


def test_solve_mesh_case_main_does_not_mutate_module_aoa(tmp_path, capsys) -> None:
    import scripts.solve_mesh_case as solve_module

    base_dir = tmp_path / "downloaded_mesh"
    poly_mesh = base_dir / "constant" / "polyMesh"
    poly_mesh.mkdir(parents=True)
    (poly_mesh / "boundary").write_text("wing_surface\n", encoding="utf-8")

    original_module_aoa = solve_module.AOA_DEG
    return_code = solve_module.main(
        [
            str(base_dir),
            "--case-dir",
            str(tmp_path / "case_4"),
            "--aoa-deg",
            "4.0",
            "--dry-run",
        ]
    )

    assert return_code == 0
    assert solve_module.AOA_DEG == original_module_aoa
    assert "AoA=4 deg" in capsys.readouterr().out
