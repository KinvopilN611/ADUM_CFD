import json
import math
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from modules.openfoam_runner.case_generator import (
    CaseGenerator,
    MeshConfig,
    MeshCapError,
    MeshGenerator,
    choose_mesh_config,
    estimate_mesh_cells,
    load_estimate_correction_factor,
)
from modules.openfoam_runner.cluster_runner import ClusterConfig, ClusterRunner
from modules.openfoam_runner.parse_mesh_summary import parse_mesh_summary
from modules.openfoam_runner.runner import (
    OpenFOAMRunner,
    compute_mesh_cache_key,
    parse_mesh_quality,
)


def write_wing_stl(path: Path, faces: int = 4, chord: float = 0.3817) -> Path:
    facet = (
        "  facet normal 0 0 1\n"
        "    outer loop\n"
        "      vertex 0 0.1 0\n"
        f"      vertex {chord} 0.1 0\n"
        "      vertex 0 0.2 0.01\n"
        "    endloop\n"
        "  endfacet\n"
    )
    path.write_text("solid wing_surface\n" + facet * faces + "endsolid wing_surface\n", encoding="utf-8")
    return path


def reference_config() -> MeshConfig:
    return MeshConfig(
        background_x=88,
        background_y=76,
        background_z=44,
        surface_level_min=4,
        surface_level_max=6,
        feature_level=6,
        first_layer_thickness=1.36e-5,
        n_surface_layers=20,
        expansion_ratio=1.2,
    )


def write_valid_mesh_logs(case_dir: Path, final_cells: int = 2_000_000, avg_layers: float = 16.0) -> None:
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "log.snappyHexMesh").write_text(
        "patch faces layers overall thickness\n"
        " [m] [%]\n"
        "------------------------------------\n"
        f"wing_surface 1000 {avg_layers} 0.001 50.0\n"
        "Castellated mesh : cells:1600000\n"
        f"Layer mesh : cells:{final_cells}\n"
        "Extruding 980 out of 1000 faces (98.0%)\n",
        encoding="utf-8",
    )
    (case_dir / "log.checkMesh").write_text(
        f"nCells: {final_cells}\n"
        "Mesh non-orthogonality Max: 45.0\n"
        "Max skewness = 1.2\n"
        "Mesh OK.\n",
        encoding="utf-8",
    )


def fake_cluster(runner: OpenFOAMRunner, tmp_path: Path, final_cells: int = 2_000_000):
    cluster = ClusterRunner(ClusterConfig(remote_base_dir="/remote/adum"))
    jobs, events = [], []
    uploads = []
    angle_scripts = []
    mesh_cases = []

    def upload_case(local_dir, remote_dir, exclude_patterns=None):
        local = Path(local_dir)
        uploads.append((local, remote_dir))
        if "/mesh_" in remote_dir:
            mesh_cases.append(local)
        else:
            assert not (local / "constant" / "polyMesh").exists()
            angle_scripts.append((local / "solve.slurm").read_text(encoding="utf-8"))
        return True

    def submit_job(remote_dir, slurm_script, dependency=None):
        jobs.append({"remote_dir": remote_dir, "script": slurm_script, "dependency": dependency})
        events.append(("submit", slurm_script))
        return str(len(jobs))

    def download_dir(remote_path, local_path):
        path = Path(local_path)
        if remote_path.endswith("/mesh_summary.json"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({
                "n_cells": final_cells,
                "castellated_cells": 1_600_000,
                "check_mesh_passed": True,
                "failed_checks": [],
                "max_non_ortho": 45.0,
                "max_skewness": 1.2,
                "patches": {
                    "wing_surface": {
                        "faces": 1000,
                        "average_layers": 16.0,
                        "overall_thickness_m": 0.001,
                        "overall_thickness_percent": 50.0,
                        "coverage_fraction": 0.98,
                    }
                },
                "final_extrusion_percent": 98.0,
            }), encoding="utf-8")
        elif remote_path.endswith("/log.snappyHexMesh"):
            write_valid_mesh_logs(path.parent, final_cells)
        elif remote_path.endswith("/log.checkMesh"):
            write_valid_mesh_logs(path.parent, final_cells)
        elif remote_path.endswith("/postProcessing"):
            return False
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")
        return True

    cluster.upload_case = upload_case
    cluster.submit_job = submit_job
    def wait_for_job(job_id, phase_name="job"):
        if phase_name.startswith("solve_"):
            events.append(("solve_wait", job_id))
        return True

    cluster.wait_for_job = wait_for_job
    cluster.download_dir = download_dir
    cluster.run_remote = lambda command, timeout=60: SimpleNamespace(
        returncode=0, stdout="", stderr=""
    )
    runner._cluster_runner = cluster
    runner.check_environment = lambda: True
    return jobs, uploads, angle_scripts, mesh_cases, events


def test_estimator_is_deterministic_for_recorded_real_mesh(tmp_path):
    real_stl = Path(
        "results/of_runs/bo_opt_1792701130/bo_iter_701305/wing_surface.stl"
    )
    if not real_stl.is_file():
        pytest.skip("recorded real STL not available")
    cfg = reference_config()
    cfg.background_x, cfg.background_y, cfg.background_z = 89, 128, 41
    cfg.surface_level_min, cfg.surface_level_max = 4, 5
    cfg.feature_level = 5
    cfg.refinement_box_level, cfg.wake_level = 1, 2
    first_estimate = estimate_mesh_cells(str(real_stl), cfg)["castellated"]
    second_estimate = estimate_mesh_cells(str(real_stl), cfg)["castellated"]
    assert first_estimate > 0
    assert first_estimate == second_estimate


def test_single_minor_check_mesh_failure_is_degraded_not_fatal():
    from modules.openfoam_runner.parse_mesh_summary import is_minor_check_mesh_failure

    failed = ["checkMesh failed 1 checks"]
    assert is_minor_check_mesh_failure(False, failed, 77.0, 4.17)
    assert not is_minor_check_mesh_failure(False, failed, 85.0, 4.17)
    assert not is_minor_check_mesh_failure(False, failed, 77.0, 9.0)
    assert not is_minor_check_mesh_failure(False, ["checkMesh failed 2 checks"], 70.0, 4.0)
    assert not is_minor_check_mesh_failure(True, [], 60.0, 2.0)


def test_chooser_raises_before_submission_when_levers_are_exhausted(tmp_path):
    stl = write_wing_stl(tmp_path / "wing.stl")
    cfg = reference_config()
    cfg.max_final_cells = 1_000

    with pytest.raises(MeshCapError, match="No MeshConfig fits"):
        choose_mesh_config(stl, cfg)


def test_correction_factor_is_applied_to_the_estimate(tmp_path):
    stl = write_wing_stl(tmp_path / "wing.stl")
    cfg = reference_config()
    raw = estimate_mesh_cells(stl, cfg)["final"]
    # raw alone fits 0.95 x cap, raw x 1.17 does not
    cfg.max_final_cells = int(raw * 1.05 / 0.95)
    cfg.estimate_correction_factor = 1.0
    unchanged = choose_mesh_config(stl, cfg)
    assert estimate_mesh_cells(stl, unchanged)["final"] == raw
    cfg.estimate_correction_factor = 1.17
    reduced = choose_mesh_config(stl, cfg)
    assert estimate_mesh_cells(stl, reduced)["final"] < raw


def test_chooser_reduces_until_corrected_estimate_fits_95_percent(tmp_path):
    stl = write_wing_stl(tmp_path / "wing.stl")
    cfg = reference_config()
    cfg.max_final_cells = 6_000_000
    cfg.estimate_correction_factor = 1.17

    selected = choose_mesh_config(stl, cfg)
    estimate = estimate_mesh_cells(stl, selected)
    assert estimate["final"] * 1.17 <= 0.95 * cfg.max_final_cells


def test_deterministic_estimator_selects_under_cap(tmp_path):
    stl = write_wing_stl(tmp_path / "wing.stl")
    cfg = reference_config()

    selected = choose_mesh_config(stl, cfg)
    estimate = estimate_mesh_cells(stl, selected)
    assert (
        selected.background_x,
        selected.background_y,
        selected.background_z,
    ) == (cfg.background_x, cfg.background_y, cfg.background_z)
    assert estimate["final"] * selected.estimate_correction_factor <= 0.95 * selected.max_final_cells
    assert selected.max_global_cells == max(
        math.ceil(estimate["castellated"] * selected.estimate_correction_factor * 1.25),
        math.ceil(1.25 * selected.max_final_cells),
    )
    assert selected.max_local_cells == selected.max_global_cells


def test_snappy_limits_and_region_levels_match_the_selected_estimate(tmp_path):
    stl = write_wing_stl(tmp_path / "wing.stl")
    selected = choose_mesh_config(stl, reference_config())
    estimate = estimate_mesh_cells(stl, selected)
    case_dir = tmp_path / "mesh"
    MeshGenerator(str(case_dir), str(stl), mesh_config=selected).generate({})
    snappy = (case_dir / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
    guard = selected.max_global_cells
    assert f"maxGlobalCells      {guard};" in snappy
    assert f"maxLocalCells       {guard};" in snappy
    assert f"levels ((1E15 {selected.refinement_box_level}));" in snappy
    assert f"levels ((1E15 {selected.wake_level}));" in snappy


def test_legacy_target_mesh_api_submits_one_mesh_without_probes(tmp_path):
    stl = write_wing_stl(tmp_path / "wing.stl")
    mesh_dir = tmp_path / "gci_mesh"
    submissions = []

    def submit_mesh_remote(local_dir, remote_dir, n_cores):
        submissions.append((local_dir, remote_dir, n_cores))
        return "mesh-job-1"

    def finish_mesh_remote(local_dir, remote_dir, job_id, download_poly_mesh):
        assert job_id == "mesh-job-1"
        write_valid_mesh_logs(Path(local_dir), final_cells=1_900_000)
        return True

    cluster = SimpleNamespace(
        submit_mesh_remote=submit_mesh_remote,
        finish_mesh_remote=finish_mesh_remote,
    )
    config = reference_config()
    config.inflation_history_path = str(tmp_path / "mesh_counts.json")
    mesher = MeshGenerator(str(mesh_dir), str(stl), mesh_config=config)
    result = mesher.generate_mesh_with_target_cells(
        {},
        target_cells=2_000_000,
        cluster_runner=cluster,
        remote_base_dir="/remote/gci/grid_fine",
    )

    assert len(submissions) == 1
    assert result["mesh_jobs"] == 1
    assert result["probe_jobs"] == 0
    assert result["final_cell_count"] == 1_900_000


def test_sweep_submits_one_mesh_and_all_solves_before_waiting_and_reuses_cache(tmp_path):
    stl = write_wing_stl(tmp_path / "wing.stl")
    runner = OpenFOAMRunner(
        str(tmp_path / "run"),
        str(stl),
        execution_mode="cluster",
        cluster_config=ClusterConfig(remote_base_dir="/remote/adum"),
        mesh_config=reference_config(),
    )
    jobs, uploads, angle_scripts, mesh_cases, events = fake_cluster(runner, tmp_path)

    with patch.object(
        MeshGenerator,
        "generate_mesh_with_target_cells",
        side_effect=AssertionError("adaptive probe path must not be called"),
    ):
        runner.run_sweep([0, 2, 4, 6, 8], use_adaptive_cell_count=True)
        assert len([job for job in jobs if job["script"] == "mesh.slurm"]) == 1
        assert len([job for job in jobs if job["script"] == "solve.slurm"]) == 5
        assert [job["dependency"] for job in jobs if job["script"] == "solve.slurm"] == ["1"] * 5
        first_solve_wait = next(i for i, event in enumerate(events) if event[0] == "solve_wait")
        assert sum(event == ("submit", "solve.slurm") for event in events[:first_solve_wait]) == 5

        assert len(angle_scripts) == 5
        assert all(
            f"cp -r {job['remote_dir'].rsplit('/', 1)[0]}/mesh_" in script
            for script, job in zip(angle_scripts, jobs[1:])
        )
        assert all(not (path / "constant" / "polyMesh").exists() for path, _ in uploads[1:])
        assert "parse_mesh_summary.py" in (mesh_cases[0] / "mesh.slurm").read_text(encoding="utf-8")

        cached = runner.ensure_mesh(stl, runner.mesh_config)
        assert cached["cache_hit"] is True
        assert cached["mesh_jobs"] == 0
        assert len([job for job in jobs if job["script"] == "mesh.slurm"]) == 1


def test_mesh_key_tracks_stl_and_mesh_config_not_aoa_or_velocity(tmp_path):
    stl = write_wing_stl(tmp_path / "wing.stl")
    cfg = reference_config()
    key = compute_mesh_cache_key(stl, cfg)

    runner_a = OpenFOAMRunner(str(tmp_path / "a"), str(stl), velocity_mag=30, mesh_config=cfg)
    runner_b = OpenFOAMRunner(str(tmp_path / "b"), str(stl), velocity_mag=90, mesh_config=cfg)
    assert runner_a.velocity_mag != runner_b.velocity_mag
    assert compute_mesh_cache_key(runner_a.stl_path, runner_a.mesh_config) == key
    assert compute_mesh_cache_key(runner_b.stl_path, runner_b.mesh_config) == key

    changed_layers = replace(cfg, n_surface_layers=19)
    assert compute_mesh_cache_key(stl, changed_layers) != key
    changed_stl = write_wing_stl(tmp_path / "other.stl", faces=37)
    assert compute_mesh_cache_key(changed_stl, cfg) != key


def _runner_with_cap(tmp_path, final_cells, **overrides):
    stl = write_wing_stl(tmp_path / "wing.stl")
    cfg = reference_config()
    for key, value in overrides.items():
        setattr(cfg, key, value)
    runner = OpenFOAMRunner(
        str(tmp_path / "run"),
        str(stl),
        execution_mode="cluster",
        cluster_config=ClusterConfig(remote_base_dir="/remote/adum"),
        mesh_config=cfg,
    )
    jobs, *_ = fake_cluster(runner, tmp_path, final_cells=final_cells)
    return runner, stl, cfg, jobs


def test_over_hard_cap_stops_sweep_without_solve_or_second_mesh_job(tmp_path):
    runner, _, cfg, jobs = _runner_with_cap(
        tmp_path, int(1.4 * 6_000_000), allow_remesh_on_cap_exceeded=False
    )

    with pytest.raises(MeshCapError, match=r"Mesh cap exceeded: final mesh has 8,400,000"):
        runner.run_sweep([0, 4, 8])
    assert len([job for job in jobs if job["script"] == "mesh.slurm"]) == 1
    assert not [job for job in jobs if job["script"] == "solve.slurm"]


def test_between_soft_and_hard_cap_is_oversize_and_solves(tmp_path, caplog):
    runner, stl, cfg, jobs = _runner_with_cap(tmp_path, int(1.1 * 6_000_000))

    results = runner.run_sweep([0, 4])
    assert len([job for job in jobs if job["script"] == "mesh.slurm"]) == 1
    assert len([job for job in jobs if job["script"] == "solve.slurm"]) == 2
    assert any("oversize" in r.getMessage() for r in caplog.records)
    assert runner.ensure_mesh(stl, cfg)["quality"]["mesh_quality_flag"] == "oversize"


def test_above_hard_cap_remeshes_once_with_measured_ratio_then_raises(tmp_path):
    runner, stl, cfg, jobs = _runner_with_cap(tmp_path, int(1.4 * 6_000_000))

    with pytest.raises(MeshCapError):
        runner.run_sweep([0, 4])
    assert len([job for job in jobs if job["script"] == "mesh.slurm"]) == 2
    assert not [job for job in jobs if job["script"] == "solve.slurm"]


def test_correction_factor_history_persists_and_is_reused(tmp_path):
    runner, stl, cfg, jobs = _runner_with_cap(tmp_path, 3_000_000)
    runner.run_sweep([0])
    history = json.loads((tmp_path / "mesh_estimate_history.json").read_text(encoding="utf-8"))
    assert len(history) == 1
    ratio = history[0]["final_ratio"]
    assert ratio == pytest.approx(3_000_000 / history[0]["final_estimate"])
    assert "castellated_ratio" in history[0] and "layers_ratio" in history[0]

    probe = reference_config()
    probe.estimate_history_path = str(tmp_path / "mesh_estimate_history.json")
    assert load_estimate_correction_factor(probe) == pytest.approx(ratio)
    probe.estimate_history_path = str(tmp_path / "missing.json")
    assert load_estimate_correction_factor(probe) == pytest.approx(1.17)


def test_cap_error_marks_design_point_failed_without_aborting_campaign():
    import multi_fidelity_campaign as campaign

    evaluator = campaign.MultiFidelityEvaluator.__new__(campaign.MultiFidelityEvaluator)
    evaluator.of_runs_dir = Path("unused")
    evaluator.mesh_config = MeshConfig()

    class FailingRunner:
        def __init__(self, *args, **kwargs):
            pass

        def run_sweep(self, *args, **kwargs):
            raise campaign.MeshCapError("Mesh cap exceeded")

    with patch.object(campaign, "wing_to_stl", return_value={"surface": "x"}), \
            patch("openfoam_runner.runner.OpenFOAMRunner", FailingRunner), \
            patch.object(Path, "mkdir"):
        evaluator.n_cores, evaluator.execution_mode, evaluator.cluster_config = 1, "local", None
        evaluator.target_area, evaluator.mesh_settings, evaluator.solver_settings = 0.3, {}, {}
        assert evaluator.run_adaptive_polar_cfd(object(), 0.3, 15.0) is None


def test_layer_shortfall_is_degraded_but_coverage_remains_a_gate(tmp_path):
    case_dir = tmp_path / "mesh"
    write_valid_mesh_logs(case_dir, avg_layers=10.0)
    # average layers alone no longer degrade the mesh
    quality = parse_mesh_quality(str(case_dir), reference_config())
    assert quality["valid"] is True
    assert quality["mesh_quality_flag"] == "ok"

    (case_dir / "log.snappyHexMesh").write_text(
        (case_dir / "log.snappyHexMesh").read_text(encoding="utf-8")
        .replace("(98.0%)", "(90.0%)"),
        encoding="utf-8",
    )
    partial = parse_mesh_quality(str(case_dir), reference_config())
    assert partial["valid"] is True
    assert partial["mesh_quality_flag"] == "degraded"

    (case_dir / "log.snappyHexMesh").write_text(
        (case_dir / "log.snappyHexMesh").read_text(encoding="utf-8")
        .replace("(90.0%)", "(70.0%)"),
        encoding="utf-8",
    )
    coverage_failed = parse_mesh_quality(str(case_dir), reference_config())
    assert coverage_failed["valid"] is False


def test_mesh_summary_script_writes_reliable_json(tmp_path):
    write_valid_mesh_logs(tmp_path, final_cells=1_234_567, avg_layers=16.0)
    summary = parse_mesh_summary(tmp_path)
    assert summary["n_cells"] == 1_234_567
    assert summary["castellated_cells"] == 1_600_000
    assert summary["check_mesh_passed"] is True
    assert summary["patches"]["wing_surface"]["coverage_fraction"] == 0.98

    script = Path(__file__).parents[1] / "modules" / "openfoam_runner" / "parse_mesh_summary.py"
    subprocess.run([sys.executable, str(script), str(tmp_path)], check=True)
    written = json.loads((tmp_path / "mesh_summary.json").read_text(encoding="utf-8"))
    assert written["n_cells"] == 1_234_567
    assert written["check_mesh_passed"] is True


def test_submit_job_uses_afterok_dependency():
    cluster = ClusterRunner(ClusterConfig())
    submitted = []
    cluster.run_remote = lambda command, timeout=30: (
        submitted.append(command)
        or SimpleNamespace(returncode=0, stdout="Submitted batch job 42", stderr="")
    )
    assert cluster.submit_job("/remote/case", "solve.slurm", dependency="17") == "42"
    assert "--dependency=afterok:17" in submitted[0]


@pytest.mark.parametrize("aoa", [0.0, 8.0])
def test_aoa_vectors_and_farfield_conditions(aoa, tmp_path):
    master = tmp_path / "master"
    master.mkdir()
    (master / "mesh_summary.json").write_text("{}", encoding="utf-8")
    case_dir = tmp_path / f"case_{aoa}"
    CaseGenerator(str(master), str(case_dir)).generate_case(
        aoa=aoa,
        velocity_mag=50.0,
        ref_area=0.5,
        ref_length=0.3817,
    )

    radians = math.radians(aoa)
    expected_u = (50 * math.cos(radians), 0.0, 50 * math.sin(radians))
    u_text = (case_dir / "0" / "U").read_text(encoding="utf-8")
    internal = re.search(r"internalField\s+uniform\s+\(([^)]+)\)", u_text)
    actual_u = tuple(float(value) for value in internal.group(1).split())
    assert actual_u == pytest.approx(expected_u)
    assert math.sqrt(sum(value * value for value in actual_u)) == pytest.approx(50.0)
    assert "type            freestream;" in u_text
    assert "type            freestreamPressure;" in (case_dir / "0" / "p").read_text(encoding="utf-8")

    control = (case_dir / "system" / "controlDict").read_text(encoding="utf-8")
    drag = re.search(r"dragDir\s+\(([^)]+)\)", control)
    lift = re.search(r"liftDir\s+\(([^)]+)\)", control)
    actual_drag = tuple(float(value) for value in drag.group(1).split())
    actual_lift = tuple(float(value) for value in lift.group(1).split())
    assert actual_drag == pytest.approx((math.cos(radians), 0.0, math.sin(radians)), abs=1e-6)
    assert actual_lift == pytest.approx((-math.sin(radians), 0.0, math.cos(radians)), abs=1e-6)
    assert "pitchAxis       (0 1 0);" in control


OPENFOAM11_LAYER_LOG = """Writing fields with layer information:
    nSurfaceLayers    : actual number of layers
    thickness         : overall layer thickness
    thicknessFraction : overall layer thickness (fraction of desired thickness)


patch        faces    layers   overall thickness
                               [m]       [%]
-----        -----    ------   ---       ---
wing_surface 80878    1.58     0.000398  40.6    

Layer mesh : cells:3140322  faces:9601194  points:3325423
Cells per refinement level:
    0	1107589
Writing mesh to time constant
Extruding 54587 out of 80878 faces (67.493%). Removed extrusion at 18943 faces.
Extruding 53467 out of 80878 faces (66.1082%). Removed extrusion at 0 faces.
Finished meshing without any errors
"""


def write_layer_field(case_root: Path, values, binary: bool, n_faces: int | None = None) -> Path:
    import struct

    time_dir = case_root / "1"
    time_dir.mkdir(parents=True, exist_ok=True)
    fmt = "binary" if binary else "ascii"
    head = (
        "FoamFile\n{\n    version 2.0;\n    format " + fmt + ";\n    arch \"LSB;label=32;scalar=64\";\n"
        "    class volScalarField;\n    object nSurfaceLayers;\n}\n"
        "dimensions [0 0 0 0 0 0 0];\ninternalField uniform 0;\nboundaryField\n{\n"
        "    other\n    {\n        type calculated;\n        value uniform 0;\n    }\n"
        "    wing_surface\n    {\n        type calculated;\n"
    )
    if len(set(values)) == 1 and not binary:
        body = f"        value uniform {values[0]};\n".encode()
    elif binary:
        body = (f"        value nonuniform List<scalar> {len(values)}(").encode() \
            + struct.pack("<%dd" % len(values), *values) + b");\n"
    else:
        body = (f"        value nonuniform List<scalar> {len(values)}\n(\n"
                + "\n".join(str(v) for v in values) + "\n)\n;\n").encode()
    path = time_dir / "nSurfaceLayers"
    path.write_bytes(head.encode() + body + b"    }\n}\n")
    return path


def test_parse_mesh_summary_handles_real_openfoam11_layer_log(tmp_path):
    (tmp_path / "log.snappyHexMesh").write_text(OPENFOAM11_LAYER_LOG, encoding="utf-8")
    script = Path(__file__).parents[1] / "modules" / "openfoam_runner" / "parse_mesh_summary.py"
    subprocess.run([sys.executable, str(script), str(tmp_path)], check=True)
    summary = json.loads((tmp_path / "mesh_summary.json").read_text(encoding="utf-8"))
    wing = summary["patches"]["wing_surface"]
    assert wing["faces"] == 80878 and wing["average_layers"] == 1.58
    assert wing["coverage_fraction"] == pytest.approx(0.661082)
    assert summary["n_cells"] == 3140322
    assert summary["layer_table_raw"] == ["wing_surface 80878    1.58     0.000398  40.6"]
    assert summary["last_extrusion_line"].startswith("Extruding 53467 out of 80878 faces (66.1082%)")
    assert "faces_with_layers_histogram" not in summary  # no field written -> raw table is the fallback


def test_cell_count_parsers_ignore_unrelated_checkmesh_cell_metrics(tmp_path):
    (tmp_path / "log.snappyHexMesh").write_text(
        "Castellated mesh : cells:3000000\n"
        "Layer mesh : cells:3660000\n",
        encoding="utf-8",
    )
    (tmp_path / "log.checkMesh").write_text(
        "nCells: 3660000\n"
        "maximum cells = 58756\n"
        "Mesh non-orthogonality Max: 45.0\n"
        "Max skewness = 1.2\n"
        "Mesh OK.\n",
        encoding="utf-8",
    )

    assert parse_mesh_quality(str(tmp_path), reference_config())["n_cells"] == 3_660_000
    assert parse_mesh_summary(tmp_path)["n_cells"] == 3_660_000


@pytest.mark.parametrize("binary", [False, True])
def test_layer_histogram_from_field(tmp_path, binary):
    values = [20.0] * 7 + [3.0] * 2 + [0.0]
    write_layer_field(tmp_path, values, binary)
    (tmp_path / "log.snappyHexMesh").write_text(OPENFOAM11_LAYER_LOG, encoding="utf-8")
    summary = parse_mesh_summary(tmp_path)
    assert summary["faces_with_layers_histogram"] == {"0": 1, "3": 2, "20": 7}


def test_layer_histogram_uniform_field_uses_boundary_face_count(tmp_path):
    write_layer_field(tmp_path, [20.0] * 5, binary=False)
    poly = tmp_path / "constant" / "polyMesh"
    poly.mkdir(parents=True)
    (poly / "boundary").write_text(
        "1\n(\n    wing_surface\n    {\n        type wall;\n        nFaces 5;\n"
        "        startFace 10;\n    }\n)\n", encoding="utf-8")
    summary = parse_mesh_summary(tmp_path)
    assert summary["faces_with_layers_histogram"] == {"20": 5}


def _gate_case(tmp_path, histogram, coverage_percent="96.0"):
    case_dir = tmp_path / "gate"
    write_valid_mesh_logs(case_dir, avg_layers=14.0)  # avg 14/20 = 0.7 < old 0.75 threshold
    log = case_dir / "log.snappyHexMesh"
    log.write_text(log.read_text(encoding="utf-8").replace("(98.0%)", f"({coverage_percent}%)"), encoding="utf-8")
    (case_dir / "mesh_summary.json").write_text(
        json.dumps({"faces_with_layers_histogram": histogram}), encoding="utf-8")
    return parse_mesh_quality(str(case_dir), reference_config())


def test_layer_gate_uses_coverage_and_face_fraction_not_average(tmp_path):
    ok = _gate_case(tmp_path, {"5": 80, "20": 920})
    assert ok["valid"] is True and ok["mesh_quality_flag"] == "ok"
    assert ok["face_fraction_min_layers"] == pytest.approx(0.92)
    low = _gate_case(tmp_path, {"5": 200, "20": 800})
    assert low["valid"] is True and low["mesh_quality_flag"] == "degraded"
    assert low["face_fraction_min_layers"] == pytest.approx(0.8)


class _Capture:
    """Log capture usable with the pytest-free shim."""

    def __init__(self, name, level):
        import logging

        self.records, self.logger, self.level = [], logging.getLogger(name), level
        self.handler = logging.Handler(level)
        self.handler.emit = self.records.append

    def __enter__(self):
        self.old = self.logger.level
        self.logger.setLevel(self.level)
        self.logger.addHandler(self.handler)
        return self

    def __exit__(self, *exc):
        self.logger.removeHandler(self.handler)
        self.logger.setLevel(self.old)


def test_layer_gate_logs_value_vs_threshold(tmp_path):
    import logging

    with _Capture("modules.openfoam_runner", logging.INFO) as cap:
        _gate_case(tmp_path, {"5": 200, "20": 800})
    assert any("Layer gate wing_surface" in r.getMessage() and "[FAIL]" in r.getMessage() for r in cap.records)


def test_new_layer_fields_have_defaults_and_old_configs_load():
    cfg = MeshConfig()
    assert (cfg.n_layer_iter, cfg.n_relax_iter, cfg.n_smooth_surface_normals, cfg.n_smooth_thickness) == (150, 100, 20, 20)
    assert cfg.max_thick_to_medial_ratio == 0.5
    assert (cfg.n_solve_iter, cfg.n_feature_snap_iter, cfg.implicit_feature_snap) == (100, 15, True)
    assert (cfg.layer_profile, cfg.expansion_ratio_cap) == ("fixed_first_layer", 1.3)
    assert (cfg.min_layers_required, cfg.min_face_fraction_with_min_layers, cfg.write_layer_fields) == (10, 0.9, True)
    from dataclasses import asdict
    old = {k: v for k, v in asdict(cfg).items() if k not in (
        "layer_profile", "expansion_ratio_cap", "min_layers_required",
        "min_face_fraction_with_min_layers", "write_layer_fields")}
    assert MeshConfig(**old).layer_profile == "fixed_first_layer"
    with pytest.raises(ValueError):
        MeshConfig(layer_profile="bogus")


@pytest.mark.parametrize("flag", [True, False])
def test_write_flags_follow_write_layer_fields(tmp_path, flag):
    stl = write_wing_stl(tmp_path / "wing.stl")
    generator = MeshGenerator(str(tmp_path / "case"), str(stl), MeshConfig(write_layer_fields=flag))
    generator.generate({})
    text = (tmp_path / "case" / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
    block = text[text.index("writeFlags"):text.index("mergeTolerance")]
    assert "scalarLevels" in block
    assert ("layerFields" in block and "layerSets" in block) == flag


def test_capped_total_profile_only_with_layer_count_reduction(tmp_path):
    stl = write_wing_stl(tmp_path / "wing.stl")
    base = dict(first_layer_thickness=1.36e-5, n_surface_layers=20, expansion_ratio=1.12)
    total = lambda c: c.first_layer_thickness * (c.expansion_ratio ** c.n_surface_layers - 1) / (c.expansion_ratio - 1)
    inactive = MeshGenerator(
        str(tmp_path / "a"),
        str(stl),
        MeshConfig(layer_profile="capped_total", auto_layer_stack=False, **base),
    )
    inactive.generate({})
    assert inactive.mesh_config.n_surface_layers == 20
    active = MeshGenerator(
        str(tmp_path / "b"), str(stl),
        MeshConfig(
            layer_profile="capped_total",
            allow_layer_count_reduction=True,
            auto_layer_stack=False,
            **base,
        ),
    )
    active.generate({})
    cfg = active.mesh_config
    assert cfg.n_surface_layers < 20 and cfg.expansion_ratio <= cfg.expansion_ratio_cap
    assert cfg.n_surface_layers >= cfg.min_layers_required
    assert total(cfg) == pytest.approx(total(MeshConfig(**base)), rel=0.1)
    assert cfg.first_layer_thickness == 1.36e-5


def test_layer_report_bins_and_te_warning(tmp_path):
    import logging
    from modules.openfoam_runner import layer_report as lr

    poly = tmp_path / "constant" / "polyMesh"
    poly.mkdir(parents=True)
    # 20 quad faces in a strip along x at y=0..1 (two span rows of 10), plus one dummy internal face
    points, faces = [], [[0, 0, 0, 0]]
    for j in range(3):
        for i in range(11):
            points.append((i / 10, j / 2, 0.0))
    for j in range(2):
        for i in range(10):
            faces.append([j * 11 + i, j * 11 + i + 1, (j + 1) * 11 + i + 1, (j + 1) * 11 + i])
    (poly / "points").write_text(
        "FoamFile\n{\n    format ascii;\n    class vectorField;\n}\n\n%d\n(\n" % len(points)
        + "\n".join("(%g %g %g)" % p for p in points) + "\n)\n", encoding="utf-8")
    (poly / "faces").write_text(
        "FoamFile\n{\n    format ascii;\n    class faceList;\n}\n\n%d\n(\n" % len(faces)
        + "\n".join("4(%d %d %d %d)" % tuple(f) for f in faces) + "\n)\n", encoding="utf-8")
    (poly / "boundary").write_text(
        "1\n(\n    wing_surface\n    {\n        type wall;\n        nFaces 20;\n        startFace 1;\n    }\n)\n",
        encoding="utf-8")
    values = [20.0] * 20
    values[9] = 0.0   # TE face, root row
    values[19] = 0.0  # TE face, tip row
    write_layer_field(tmp_path, values, binary=False)

    with _Capture("modules.openfoam_runner", logging.WARNING) as cap:
        result = lr.layer_report(tmp_path, 20, span_bins=2)
    assert result["faces_short"] == 2
    assert result["missing"]["TE"] == 40 and result["missing"]["root"] == 20 and result["missing"]["tip"] == 20
    assert any("trailing-edge" in r.getMessage() for r in cap.records)
    assert "span\\x/c" in lr.format_report(result, 20)
