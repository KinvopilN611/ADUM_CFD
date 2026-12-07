from pathlib import Path

import numpy as np
import pytest

from modules.openfoam_runner.cluster_runner import ClusterConfig
from scripts import solve_mesh_case
from scripts.solve_mesh_case import (
    add_timing_and_yplus_postprocess,
    analyze_wing_surface_yplus,
    _default_case_dir,
    generate_solver_case,
    main,
    parse_final_residuals,
    parse_force_coeff_history,
    parse_wing_surface_yplus,
    print_force_coefficient_summary,
    run_case,
    run_yplus_only,
)


def test_generate_solver_case_from_poly_mesh_only(tmp_path):
    mesh_case = tmp_path / "downloaded_mesh"
    poly_mesh = mesh_case / "constant" / "polyMesh"
    poly_mesh.mkdir(parents=True)
    (poly_mesh / "boundary").write_text(
        "1\n(\n    wing_surface\n    {\n        type wall;\n    }\n)\n",
        encoding="utf-8",
    )
    (poly_mesh / "points").write_text("mesh points", encoding="utf-8")

    case_dir = generate_solver_case(mesh_case, tmp_path / "solver_case")

    assert (case_dir / "constant" / "polyMesh" / "points").read_text() == "mesh points"
    velocity = (case_dir / "0" / "U").read_text(encoding="utf-8")
    assert "internalField   uniform (20.0 0.0 0.0);" in velocity
    control_dict = (case_dir / "system" / "controlDict").read_text(encoding="utf-8")
    assert "endTime         1000;" in control_dict
    assert "magUInf         20.0;" in control_dict
    assert "Aref            0.3;" in control_dict
    assert "numberOfSubdomains 16;" in (
        case_dir / "system" / "decomposeParDict"
    ).read_text(encoding="utf-8")
    assert "kOmegaSST" in (
        case_dir / "constant" / "momentumTransport"
    ).read_text(encoding="utf-8")
    assert (case_dir / "system" / "fvSchemes").is_file()
    assert (case_dir / "system" / "fvSolution").is_file()


def _write_scalar_list(path: Path, class_name: str, values: str, count: int) -> None:
    path.write_text(
        "FoamFile\n{\n format ascii;\n class %s;\n}\n%d\n(\n%s\n)\n"
        % (class_name, count, values),
        encoding="ascii",
    )


def _write_yplus_mesh(case_dir: Path) -> Path:
    mesh_dir = case_dir / "constant" / "polyMesh"
    mesh_dir.mkdir(parents=True)
    points = []
    faces = []
    for x0, width in ((0, 1), (1, 2), (3, 3), (6, 4)):
        base = len(points)
        points.extend(((x0, 0, 0), (x0 + width, 0, 0), (x0, 1, 0)))
        faces.append(f"3({base} {base + 1} {base + 2})")
    _write_scalar_list(
        mesh_dir / "points",
        "vectorField",
        "\n".join(f"({x} {y} {z})" for x, y, z in points),
        len(points),
    )
    _write_scalar_list(mesh_dir / "faces", "faceList", "\n".join(faces), len(faces))
    _write_scalar_list(mesh_dir / "owner", "labelList", "0\n0\n0\n0", 4)
    _write_scalar_list(mesh_dir / "neighbour", "labelList", "", 0)
    _write_scalar_list(
        mesh_dir / "boundary",
        "polyBoundaryMesh",
        "wing_surface\n{\n    type wall;\n    nFaces 4;\n    startFace 0;\n}",
        1,
    )
    return mesh_dir


def _write_yplus_field(path: Path, values: tuple[float, ...] = (1, 2, 6, 31)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "FoamFile\n{\n    format ascii;\n    class volScalarField;\n}\n"
        "dimensions [0 0 0 0 0 0 0];\n"
        "internalField uniform 0;\n"
        "boundaryField\n{\n"
        "    wing_surface\n    {\n"
        "        type fixedValue;\n"
        "        value nonuniform List<scalar>\n"
        f"        {len(values)}\n        (\n"
        + "\n".join(f"            {value}" for value in values)
        + "\n        );\n    }\n}\n",
        encoding="ascii",
    )
    return path


@pytest.mark.parametrize(
    ("container_path", "expected_command"),
    [
        (None, "foamPostProcess -solver incompressibleFluid -func yPlus -latestTime"),
        ("/opt/openfoam.sif", "singularity exec /opt/openfoam.sif"),
    ],
)
def test_add_timing_and_yplus_postprocess_to_generated_slurm(
    tmp_path, container_path, expected_command
):
    slurm = tmp_path / "solve.slurm"
    slurm.write_text(
        "#!/bin/bash\n"
        "set -e\n"
        "mpirun -np 16 foamRun -parallel 2>&1 | tee log.foamRun\n"
        "reconstructPar -latestTime\n",
        encoding="utf-8",
    )
    (tmp_path / "system").mkdir()
    (tmp_path / "system" / "controlDict").write_text(
        "application foamRun;\nsolver incompressibleFluid;\n", encoding="utf-8"
    )

    add_timing_and_yplus_postprocess(
        slurm,
        ClusterConfig(
            container_path=container_path,
            of_source_cmd="source foam-env",
        ),
    )

    content = slurm.read_text(encoding="utf-8")
    assert "solve_start=$(date +%s.%N)" in content
    assert "solve_wall_time_seconds.txt" in content
    assert expected_command in content
    assert "foamListTimes -latestTime > yplus_latest_time.txt" in content
    assert content.index("reconstructPar") < content.index("foamPostProcess")


def test_yplus_postprocess_uses_solver_module_from_control_dict(tmp_path):
    slurm = tmp_path / "solve.slurm"
    slurm.write_text(
        "mpirun -np 16 foamRun -parallel 2>&1 | tee log.solve\n",
        encoding="utf-8",
    )
    (tmp_path / "system").mkdir()
    (tmp_path / "system" / "controlDict").write_text(
        "application foamRun;\nsolver incompressibleVoF;\n", encoding="utf-8"
    )

    add_timing_and_yplus_postprocess(
        slurm, ClusterConfig(container_path=None)
    )

    assert (
        "foamPostProcess -solver incompressibleVoF -func yPlus -latestTime"
        in slurm.read_text(encoding="utf-8")
    )


def test_yplus_only_script_reuses_container_environment_without_solving(tmp_path):
    solve_script = tmp_path / "solve.slurm"
    solve_script.write_text(
        "#!/bin/bash\n"
        "#SBATCH --job-name=solve\n"
        "#SBATCH --output=log_solve.out\n"
        "#SBATCH --error=log_solve.err\n"
        "#SBATCH --ntasks-per-node=16\n"
        "module purge\n"
        "module load singularity/3.7.1\n"
        'OF_CMD="source /opt/openfoam11/etc/bashrc"\n'
        "mpirun -n 16 singularity exec /opt/openfoam.sif "
        'bash -lc "$OF_CMD && foamRun -parallel | tee log.solve"\n',
        encoding="utf-8",
    )

    script = solve_mesh_case._build_yplus_only_slurm(solve_script, "incompressibleFluid")

    assert 'OF_CMD="source /opt/openfoam11/etc/bashrc"' in script
    assert "foamPostProcess -solver incompressibleFluid -func yPlus -latestTime" in script
    assert "singularity exec /opt/openfoam.sif" in script
    assert "#SBATCH --ntasks-per-node=1" in script
    assert "foamRun" not in script
    assert "decomposePar" not in script


@pytest.mark.parametrize(
    ("log_text", "expected"),
    [
        (
            "Patch wing_surface y+ : min = 0.25, max = 120.5, average = 7.75",
            (0.25, 120.5, 7.75),
        ),
        (
            "Patch 4 (wing_surface)\nmin = 1.2e-2 max = 8.4e+1 mean = 2.3",
            (0.012, 84.0, 2.3),
        ),
    ],
)
def test_parse_wing_surface_yplus(log_text, expected):
    assert parse_wing_surface_yplus(log_text) == expected


def test_parse_wing_surface_yplus_requires_patch_statistics():
    with pytest.raises(ValueError, match="wing_surface"):
        parse_wing_surface_yplus("No patch statistics were written.")


def test_analyze_wing_surface_yplus_uses_area_weighting_and_shared_chord_bins(
    tmp_path,
):
    case_dir = tmp_path / "case"
    _write_yplus_mesh(case_dir)
    field = _write_yplus_field(case_dir / "1000" / "yPlus")

    result = analyze_wing_surface_yplus(case_dir, field)

    overall = result["overall"]
    assert overall["count"] == 4
    assert overall["median"] == pytest.approx(4.0)
    assert overall["p90"] == pytest.approx(23.5)
    assert overall["p99"] == pytest.approx(30.25)
    assert overall["area_fraction_below"] == {
        1.5: pytest.approx(0.1),
        5.0: pytest.approx(0.3),
        30.0: pytest.approx(0.6),
    }
    assert len(result["chordwise"]) == 10
    assert [item["count"] for item in result["chordwise"]] == [
        1, 1, 0, 0, 0, 1, 0, 0, 0, 1
    ]
    assert result["chordwise"][9]["area_fraction_below"][30.0] == 0.0


def test_parse_final_residuals_keeps_last_value_per_field():
    residuals = parse_final_residuals(
        "Solving for Ux, Initial residual = 0.1, Final residual = 0.01, No Iterations 2\n"
        "Solving for p, Initial residual = 0.2, Final residual = 0.02, No Iterations 3\n"
        "Solving for Ux, Initial residual = 0.03, Final residual = 0.003, No Iterations 1\n"
    )

    assert residuals == {"Ux": 0.003, "p": 0.02}


def test_parse_force_coeff_history_summarizes_last_100_rows(tmp_path):
    path = tmp_path / "coefficient.dat"
    lines = ["# Time Cm Cd Cl"]
    lines.extend(
        f"{iteration} 0 {0.1 + iteration * 0.001} {-1 + iteration * 0.01}"
        for iteration in range(105)
    )
    path.write_text("\n".join(lines), encoding="utf-8")

    result = parse_force_coeff_history(path)

    assert result["Cd"]["last"] == pytest.approx(0.204)
    assert result["Cd"]["mean_last"] == pytest.approx(
        np.mean([0.1 + iteration * 0.001 for iteration in range(5, 105)])
    )
    assert result["Cd"]["window_count"] == 100
    assert result["Cd"]["relative_change"] == pytest.approx((0.204 - 0.105) / 0.105)
    assert result["Cl"]["last"] == pytest.approx(0.04)
    assert result["Cl"]["relative_change"] == pytest.approx((0.04 - (-0.95)) / 0.95)


def test_synthetic_force_history_reports_final_and_last_window_statistics(
    tmp_path, capsys
):
    path = tmp_path / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat"
    path.parent.mkdir(parents=True)
    path.write_text(
        "# Time Cm Cd Cl\n"
        "0 0 0.1 -0.5\n"
        "1 0 0.2 0.0\n"
        "2 0 0.3 0.5\n",
        encoding="utf-8",
    )

    print_force_coefficient_summary(parse_force_coeff_history(path))

    output = capsys.readouterr().out
    assert "Cd final | 0.3" in output
    assert "Cd mean (last 3) | 0.2" in output
    assert "Cd min (last 3) | 0.1" in output
    assert "Cd max (last 3) | 0.3" in output
    assert "Cd std (last 3) | 0.081649658" in output
    assert "Cl std (last 3) | 0.40824829" in output


def test_dry_run_does_not_create_solver_case_or_connect(tmp_path, capsys):
    mesh_case = tmp_path / "downloaded_mesh"
    poly_mesh = mesh_case / "constant" / "polyMesh"
    poly_mesh.mkdir(parents=True)
    (poly_mesh / "boundary").write_text("wing_surface\n", encoding="utf-8")
    case_dir = tmp_path / "solver_case"

    assert main(
        [
            str(mesh_case),
            "--case-dir",
            str(case_dir),
            "--node",
            "hpc-core-test",
            "--dry-run",
        ]
    ) == 0

    output = capsys.readouterr().out
    assert "DRY RUN" in output
    assert "foamPostProcess -solver incompressibleFluid -func yPlus -latestTime" in output
    assert "U=20 m/s" in output
    assert "SLURM node: hpc-core-test" in output
    assert not case_dir.exists()


def test_default_case_dir_avoids_existing_output(tmp_path):
    mesh_case = tmp_path / "V4"
    mesh_case.mkdir()
    existing_case = tmp_path / "V4_solve"
    existing_case.mkdir()

    next_case = _default_case_dir(mesh_case)

    assert next_case != existing_case
    assert next_case.name.startswith("V4_solve_")
    assert not next_case.exists()


def test_existing_explicit_case_dir_is_rejected_before_submission(
    tmp_path, monkeypatch
):
    mesh_case = tmp_path / "downloaded_mesh"
    poly_mesh = mesh_case / "constant" / "polyMesh"
    poly_mesh.mkdir(parents=True)
    (poly_mesh / "boundary").write_text("wing_surface\n", encoding="utf-8")
    case_dir = tmp_path / "existing_solver_case"
    case_dir.mkdir()
    monkeypatch.setattr(
        solve_mesh_case,
        "run_case",
        lambda *args: pytest.fail("Must not start a cluster run for an existing path."),
    )

    with pytest.raises(SystemExit) as error:
        main([str(mesh_case), "--case-dir", str(case_dir)])

    assert error.value.code == 2


@pytest.mark.parametrize("yplus_results", [True, False])
def test_run_case_uploads_mesh_waits_and_downloads_diagnostics(
    tmp_path, capsys, monkeypatch, yplus_results
):
    mesh_case = tmp_path / "downloaded_mesh"
    _write_yplus_mesh(mesh_case)
    case_dir = tmp_path / "solver_case"
    calls = {}

    class FakeClusterRunner:
        DEFAULT_UPLOAD_EXCLUDES = (
            "constant/polyMesh",
            "processor*",
            "postProcessing",
            "log.*",
            "log_*",
            "*.log",
            "__pycache__",
            ".git",
        )

        def __init__(self, config):
            self.cfg = config

        def check_connectivity(self):
            return True

        def generate_solve_slurm(self, local_case_dir, n_cores, aoa):
            Path(local_case_dir, "solve.slurm").write_text(
                "#!/bin/bash\n"
                "mpirun -np 16 foamRun -parallel 2>&1 | tee log.foamRun\n",
                encoding="utf-8",
            )

        def upload_case(self, local_dir, remote_dir, exclude_patterns):
            calls["upload"] = (remote_dir, exclude_patterns)
            return (Path(local_dir) / "constant" / "polyMesh" / "points").is_file()

        def submit_job(self, remote_dir, script_name):
            calls["submit"] = (remote_dir, script_name)
            return "123"

        def wait_for_job(self, job_id, phase_name):
            calls["wait"] = (job_id, phase_name)
            return True

        def download_dir(self, remote_path, local_path):
            calls.setdefault("downloads", []).append((remote_path, local_path))
            target = Path(local_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            if remote_path.endswith("log.yPlus"):
                if not yplus_results:
                    return False
                target.write_text(
                    "Patch : wing_surface\n"
                    "  y+ : min = 0.1 max = 10.0 average = 2.5\n",
                    encoding="utf-8",
                )
            elif remote_path.endswith("solve_wall_time_seconds.txt"):
                target.write_text("12.5\n", encoding="utf-8")
            elif remote_path.endswith("yplus_latest_time.txt"):
                if not yplus_results:
                    return False
                target.write_text("1000\n", encoding="utf-8")
            elif remote_path.endswith("/1000/yPlus"):
                if not yplus_results:
                    return False
                _write_yplus_field(target)
            elif remote_path.endswith("log.solve"):
                target.write_text(
                    "Solving for Ux, Initial residual = 0.1, Final residual = 0.001, No Iterations 2\n"
                    "Solving for p, Initial residual = 0.2, Final residual = 0.002, No Iterations 3\n",
                    encoding="utf-8",
                )
            elif remote_path.endswith("postProcessing"):
                force_coeffs = target / "forceCoeffs" / "0" / "coefficient.dat"
                force_coeffs.parent.mkdir(parents=True)
                force_coeffs.write_text(
                    "# Time Cm Cd Cl\n"
                    + "\n".join(f"{index} 0 0.02 -0.1" for index in range(100)),
                    encoding="utf-8",
                )
                forces = target / "forces" / "0" / "force.dat"
                forces.parent.mkdir(parents=True)
                forces.write_text("synthetic force vector\n", encoding="utf-8")
            elif remote_path.endswith("coefficient.dat"):
                target.write_text(
                    "# Time Cm Cd Cl\n"
                    + "\n".join(
                        f"{index} 0 0.02 -0.1"
                        for index in range(100)
                    ),
                    encoding="utf-8",
                )
            else:
                return False
            return True

    monkeypatch.setattr(solve_mesh_case, "ClusterRunner", FakeClusterRunner)
    run_case(mesh_case, case_dir, ClusterConfig(n_cores=16, container_path=None))

    _, exclusions = calls["upload"]
    assert "constant/polyMesh" not in exclusions
    assert calls["submit"][1] == "solve.slurm"
    assert calls["wait"] == ("123", "mesh-case solve")
    assert any(remote.endswith("/1000/yPlus") for remote, _ in calls["downloads"]) is yplus_results
    assert any(remote.endswith("/postProcessing") for remote, _ in calls["downloads"])
    assert (case_dir / "postProcessing" / "forces" / "0" / "force.dat").is_file()
    output = capsys.readouterr().out
    assert "Solver summary" in output
    assert "Cells | 1" in output
    assert "Solve time (s) | 12.500" in output
    assert "Final residual Ux | 0.001" in output
    assert "Cd mean (last 100)" in output
    assert "Cd std (last 100)" in output
    if yplus_results:
        assert "y+ median |" in output
        assert "wing_surface yPlus distribution" in output
    else:
        assert "Could not download latest yPlus time marker" in output


def test_run_yplus_only_uses_remote_case_without_solving(
    tmp_path, capsys, monkeypatch
):
    remote_case = "/cluster/existing_case"
    case_dir = tmp_path / "existing_case_output"
    calls = {}

    class FakeClusterRunner:
        def __init__(self, config):
            self.cfg = config

        def check_connectivity(self):
            return True

        def download_dir(self, remote_path, local_path):
            calls.setdefault("downloads", []).append(remote_path)
            target = Path(local_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            if remote_path.endswith("system/controlDict"):
                target.write_text("solver incompressibleFluid;\n", encoding="utf-8")
            elif remote_path.endswith("solve.slurm"):
                target.write_text(
                    "#!/bin/bash\n"
                    "#SBATCH --job-name=solve\n"
                    "#SBATCH --output=log_solve.out\n"
                    "#SBATCH --error=log_solve.err\n"
                    "#SBATCH --ntasks-per-node=16\n"
                    "module purge\n"
                    "module load singularity/3.7.1\n"
                    'OF_CMD="source /opt/openfoam11/etc/bashrc"\n'
                    "mpirun -n 16 singularity exec /opt/openfoam.sif "
                    'bash -lc "$OF_CMD && foamRun -parallel | tee log.solve"\n',
                    encoding="utf-8",
                )
            elif remote_path.endswith("log.solve"):
                target.write_text("solver log\n", encoding="utf-8")
            elif remote_path.endswith("/postProcessing"):
                coefficient = target / "forceCoeffs" / "0" / "coefficient.dat"
                coefficient.parent.mkdir(parents=True)
                coefficient.write_text(
                    "# Time Cm Cd Cl\n0 0 0.1 0.2\n1 0 0.3 0.4\n",
                    encoding="utf-8",
                )
                force = target / "forces" / "0" / "force.dat"
                force.parent.mkdir(parents=True)
                force.write_text("synthetic forces\n", encoding="utf-8")
            elif remote_path.endswith("yplus_latest_time.txt"):
                target.write_text("1000\n", encoding="utf-8")
            elif remote_path.endswith("/1000/yPlus"):
                target.write_text("synthetic yPlus field\n", encoding="utf-8")
            elif remote_path.endswith("log.yPlus"):
                target.write_text("yPlus output\n", encoding="utf-8")
            else:
                return False
            return True

        def upload_case(self, local_dir, remote_dir, exclude_patterns):
            calls["uploaded_script"] = (
                Path(local_dir) / "yplus_only.slurm"
            ).read_text(encoding="utf-8")
            return True

        def submit_job(self, remote_dir, script_name):
            calls["submit"] = (remote_dir, script_name)
            return "456"

        def wait_for_job(self, job_id, phase_name):
            calls["wait"] = (job_id, phase_name)
            return True

    monkeypatch.setattr(solve_mesh_case, "ClusterRunner", FakeClusterRunner)
    run_yplus_only(remote_case, case_dir, ClusterConfig(container_path="/opt/openfoam.sif"))

    assert calls["submit"] == (remote_case, "yplus_only.slurm")
    assert calls["wait"] == ("456", "yPlus post-processing")
    assert "foamRun" not in calls["uploaded_script"]
    assert "foamPostProcess -solver incompressibleFluid -func yPlus -latestTime" in (
        calls["uploaded_script"]
    )
    assert (case_dir / "log.solve").is_file()
    assert (case_dir / "postProcessing" / "forces" / "0" / "force.dat").is_file()
    assert (case_dir / "1000" / "yPlus").is_file()
    assert "Cd final | 0.3" in capsys.readouterr().out
