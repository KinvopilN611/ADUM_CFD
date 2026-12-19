from __future__ import annotations

import json
import builtins
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from dataclasses import FrozenInstanceError

from modules.openfoam_runner.compute_profiles import (
    CLUSTER_PROFILE,
    LOCAL_PROFILE,
    LOCAL_DEBUG_PROFILE,
    compute_wall_layer,
    evaluate_ld_convergence,
    get_compute_profile,
    validate_compute_profile,
)
from modules.openfoam_runner.case_generator import CaseGenerator, MeshConfig
from modules.openfoam_runner.runner import (
    OpenFOAMRunner,
    _run_ld_monitor_loop,
    _start_console_summary_printer,
    _read_wing_yplus_stats,
    compute_mesh_cache_key,
)


def test_profile_selection_and_frozen_values():
    assert get_compute_profile("cluster") is CLUSTER_PROFILE
    assert get_compute_profile("local") is LOCAL_PROFILE
    assert get_compute_profile("local_debug") is LOCAL_DEBUG_PROFILE

    assert CLUSTER_PROFILE.target_cells == 1_500_000
    assert CLUSTER_PROFILE.hard_max_cells == 1_875_000
    assert LOCAL_PROFILE.target_cells == 2_000_000
    assert LOCAL_PROFILE.hard_max_cells == 2_500_000
    assert LOCAL_PROFILE.n_cores == 5
    assert LOCAL_PROFILE.n_surface_layers == 5
    assert LOCAL_PROFILE.expansion_ratio == 1.2
    assert LOCAL_PROFILE.y_plus_target == 50.0
    assert LOCAL_PROFILE.wall_function_k == "kqRWallFunction"
    assert LOCAL_PROFILE.wall_function_omega == "omegaWallFunction"
    assert LOCAL_PROFILE.wall_function_nut == "nutkWallFunction"
    assert LOCAL_PROFILE.convergence_mean_shift_limit == 1e-3
    assert LOCAL_PROFILE.convergence_range_cap == 1e-2
    assert LOCAL_PROFILE.convergence_hold_rows == 25
    assert LOCAL_PROFILE.data_version == "ld-at-4deg-v2-local-wf"

    assert LOCAL_DEBUG_PROFILE.target_cells == 500_000
    assert LOCAL_DEBUG_PROFILE.hard_max_cells == 625_000
    assert LOCAL_DEBUG_PROFILE.debug is True
    assert LOCAL_DEBUG_PROFILE.data_version == "ld-at-4deg-v1-local-debug-500k-wf"

    with pytest.raises(ValueError, match="Unknown COMPUTE_PROFILE"):
        get_compute_profile("not-a-profile")


def test_cluster_profile_overrides_saved_cell_limits_before_mesh_selection(tmp_path: Path):
    stl = tmp_path / "wing.stl"
    stl.write_text("solid wing\nendsolid wing\n", encoding="utf-8")
    cfg = MeshConfig(max_final_cells=6_000_000, hard_max_final_cells=7_500_000)
    runner = object.__new__(OpenFOAMRunner)
    runner.base_work_dir = str(tmp_path / "run")
    runner.execution_mode = "cluster"
    runner.compute_profile = CLUSTER_PROFILE
    runner._mesh_config_memo = {}
    mesh_result = {
        "mesh_jobs": 1,
        "quality": {"n_cells": 1_400_000},
        "estimate": {"surface": 0, "wake": 0, "background": 0, "layers": 0},
    }

    with patch(
        "modules.openfoam_runner.runner.choose_mesh_config",
        side_effect=lambda geometry, config: config,
    ) as choose, patch.object(runner, "_ensure_mesh_once", return_value=mesh_result) as mesh_once:
        runner.ensure_mesh(stl, cfg)

    selected = choose.call_args.args[1]
    assert selected.max_final_cells == 1_500_000
    assert selected.hard_max_final_cells == 1_875_000
    assert mesh_once.call_args.args[1] is selected
    assert selected.n_surface_layers == cfg.n_surface_layers
    assert selected.expansion_ratio == cfg.expansion_ratio
    assert cfg.max_final_cells == 6_000_000
    assert cfg.hard_max_final_cells == 7_500_000


def test_loader_refuses_mixed_profile_and_data_version():
    from multi_fidelity_campaign import validate_evaluation_version

    validate_evaluation_version(
        {
            "profile": "local",
            "data_version": LOCAL_PROFILE.data_version,
            "objective_aoa_deg": 4.0,
        },
        expected_data_version=LOCAL_PROFILE.data_version,
        expected_profile="local",
    )
    with pytest.raises(ValueError, match="profile"):
        validate_evaluation_version(
            {
                "profile": "cluster",
                "data_version": LOCAL_PROFILE.data_version,
                "objective_aoa_deg": 4.0,
            },
            expected_data_version=LOCAL_PROFILE.data_version,
            expected_profile="local",
        )


def test_profiles_are_frozen():
    with pytest.raises(FrozenInstanceError):
        LOCAL_PROFILE.target_cells = 123


def test_old_local_data_version_checkpoint_is_refused(tmp_path: Path):
    from multi_fidelity_campaign import MultiFidelityCampaign

    checkpoint = tmp_path / "old_local_checkpoint.json"
    checkpoint.write_text(
        json.dumps(
            {
                "data_version": "ld-at-4deg-v1-local-2M-wf",
                "profile": "local",
                "objective_aoa_deg": 4.0,
            }
        ),
        encoding="utf-8",
    )

    campaign = object.__new__(MultiFidelityCampaign)
    campaign.data_version = LOCAL_PROFILE.data_version
    campaign.profile_name = "local"
    campaign.objective_aoa_deg = 4.0

    with pytest.raises(ValueError, match="data_version"):
        campaign.load_checkpoint(checkpoint)


def test_yplus_dat_reads_latest_wing_surface_row(tmp_path: Path):
    dat_file = tmp_path / "postProcessing" / "yPlus" / "461" / "yPlus.dat"
    dat_file.parent.mkdir(parents=True)
    dat_file.write_text(
        "# Time patch min max average\n"
        "0 wing_surface 2.27 91.9 11.8\n"
        "1 wing_surface 2.20 120.0 20.0\n"
        "461 wing_surface 2.01 190.0 46.05\n",
        encoding="utf-8",
    )

    assert _read_wing_yplus_stats(tmp_path) == (46.05, 190.0, 2.01)


def test_yplus_dat_filters_multiple_patches(tmp_path: Path):
    dat_file = tmp_path / "postProcessing" / "yPlus" / "461" / "yPlus.dat"
    dat_file.parent.mkdir(parents=True)
    dat_file.write_text(
        "# Time patch min max average\n"
        "460 wing 1.0 50.0 20.0\n"
        "461 wing_surface 2.01 190.0 46.05\n"
        "461 wing_root 3.0 80.0 30.0\n",
        encoding="utf-8",
    )

    assert _read_wing_yplus_stats(tmp_path) == (46.05, 190.0, 2.01)


def test_yplus_falls_back_to_last_complete_solver_log_line(tmp_path: Path):
    (tmp_path / "log.solve").write_text(
        "wing_surface y+ min=2.27 max=91.9 average=11.8\n"
        "wing_surface y+ min=2.01 max=190.0 average=46.05\n",
        encoding="utf-8",
    )

    assert _read_wing_yplus_stats(tmp_path) == (46.05, 190.0, 2.01)


def test_yplus_nothing_available_returns_none_values(tmp_path: Path):
    assert _read_wing_yplus_stats(tmp_path) == (None, None, None)


def test_explicit_compute_profile_overrides_environment():
    resolved = get_compute_profile(
        explicit_profile="local",
        environ={"COMPUTE_PROFILE": "cluster"},
    )
    assert resolved is LOCAL_PROFILE


def test_local_execution_rejects_cluster_profile():
    with pytest.raises(ValueError, match="Local execution cannot use"):
        validate_compute_profile("local", CLUSTER_PROFILE)


def test_cluster_execution_rejects_local_profile():
    with pytest.raises(ValueError, match="Cluster execution cannot use"):
        validate_compute_profile("cluster", LOCAL_PROFILE)


def test_cluster_execution_with_cluster_profile_is_unchanged():
    resolved = validate_compute_profile("cluster", CLUSTER_PROFILE)
    assert resolved is CLUSTER_PROFILE


def test_wall_layer_hand_computed_example():
    report = compute_wall_layer(
        freestream_velocity=20.0,
        mean_chord=0.4,
        kinematic_viscosity=1.5e-05,
        y_plus_target=50.0,
        n_surface_layers=5,
        expansion_ratio=1.2,
    )

    # Re=533333.3333, Cf≈0.003954, u_tau≈0.889, y≈0.000844 m,
    # first wall-cell thickness=2*y≈0.001688 m, 5-cell stack≈0.01256 m.
    assert report.re == pytest.approx(533333.3333333334)
    assert report.cf == pytest.approx(0.003954, rel=2e-3)
    assert report.u_tau == pytest.approx(0.889, rel=2e-3)
    assert report.y == pytest.approx(0.000844, rel=2e-3)
    assert report.total_first_cell_thickness == pytest.approx(0.001688, rel=2e-3)
    assert report.total_layer_thickness == pytest.approx(0.01256, rel=2e-3)
    assert report.total_layer_thickness > 0.00625


def test_ld_convergence_converged_constant_series():
    result = evaluate_ld_convergence([10.0] * 300, LOCAL_PROFILE)
    assert result["iterations"] == 300
    assert result["spread"] == pytest.approx(0.0)
    assert result["ld_mean"] == pytest.approx(10.0)
    assert result["converged"] is True


def test_ld_convergence_minimum_iterations():
    result = evaluate_ld_convergence([10.0] * 299, LOCAL_PROFILE)
    assert result["converged"] is False


def test_ld_convergence_cap_hit_keeps_point_but_is_not_converged():
    values = [10.0 + (index % 7) * 0.02 for index in range(1500)]
    result = evaluate_ld_convergence(
        values,
        LOCAL_PROFILE,
        hard_cap_hit=True,
    )
    assert result["iterations"] == 1500
    assert result["ld_mean"] is not None
    assert result["converged"] is False


def test_local_objective_is_mean_of_last_100_rows():
    values = [10.0 + index * 0.001 for index in range(400)]
    result = evaluate_ld_convergence(values, LOCAL_PROFILE)
    assert result["ld_mean"] == pytest.approx(sum(values[-100:]) / 100)
    assert result["ld_last"] == pytest.approx(values[-1])


def test_local_record_metadata_in_convergence_snapshot():
    result = evaluate_ld_convergence([10.0] * 400, LOCAL_PROFILE)
    assert result["convergence_mean_shift_limit"] == 1e-3
    assert result["convergence_range_cap"] == 1e-2
    assert result["convergence_hold_rows"] == 25
    assert result["convergence_window"] == 100
    assert result["ld_last"] == pytest.approx(10.0)
    assert "shift" in result
    assert "range" in result


def test_ld_convergence_mean_shift_0_4_percent_oscillation():
    values = [
        10.0 + (0.02 if index % 2 == 0 else -0.02)
        for index in range(400)
    ]
    result = evaluate_ld_convergence(values, LOCAL_PROFILE)
    assert result["iterations"] == 400
    assert result["shift"] == pytest.approx(0.0, abs=1e-12)
    assert result["range"] == pytest.approx(0.004, rel=1e-6)
    assert result["hold_count"] == 25
    assert result["converged"] is True


def test_ld_convergence_mean_shift_drift_does_not_converge():
    values = [10.0 + index * 0.0003 for index in range(400)]
    result = evaluate_ld_convergence(values, LOCAL_PROFILE)
    assert result["shift"] is not None
    assert result["shift"] > LOCAL_PROFILE.convergence_mean_shift_limit
    assert result["hold_count"] == 0
    assert result["converged"] is False


def test_ld_convergence_mean_shift_hold_resets_after_failing_row():
    crossing = [10.0] * 100 + [20.0] * 200
    crossing_result = evaluate_ld_convergence(crossing, LOCAL_PROFILE)
    assert crossing_result["converged"] is False
    assert crossing_result["hold_count"] == 1

    failing = crossing + [30.0]
    failing_result = evaluate_ld_convergence(failing, LOCAL_PROFILE)
    assert failing_result["converged"] is False
    assert failing_result["hold_count"] == 0


def test_ld_convergence_cluster_keeps_old_range_criterion():
    constant_result = evaluate_ld_convergence(
        [10.0] * 300,
        CLUSTER_PROFILE,
    )
    assert constant_result["spread"] == pytest.approx(0.0)
    assert constant_result["shift"] is None
    assert constant_result["hold_count"] == 0
    assert constant_result["converged"] is True

    oscillating_result = evaluate_ld_convergence(
        [
            10.0 + (0.02 if index % 2 == 0 else -0.02)
            for index in range(300)
        ],
        CLUSTER_PROFILE,
    )
    assert oscillating_result["spread"] == pytest.approx(0.004)
    assert oscillating_result["converged"] is False


class _RunningFakeProcess:
    def poll(self):
        return None


def _write_synthetic_coefficients(case_dir: Path, iterations: int, ld_values=None) -> None:
    coefficient_dir = case_dir / "postProcessing" / "forceCoeffs" / "0"
    coefficient_dir.mkdir(parents=True)
    coefficient_path = coefficient_dir / "coefficient.dat"
    if ld_values is None:
        ld_values = [10.0] * iterations
    rows = [
        "# Time Cm Cd Cl",
    ]
    for index, ld in enumerate(ld_values):
        cd = 1.0
        cl = ld * cd
        rows.append(f"{index} 0 {cd} {cl}")
    coefficient_path.write_text("\n".join(rows), encoding="utf-8")


def test_monitor_waits_until_300_before_rewrite(tmp_path: Path):
    case_dir = tmp_path / "case"
    (case_dir / "system").mkdir(parents=True)
    (case_dir / "system" / "controlDict").write_text(
        "stopAt          endTime;\nendTime         1500;\n"
        "runTimeModifiable true;\n",
        encoding="utf-8",
    )
    _write_synthetic_coefficients(case_dir, 299)

    stop_event = threading.Event()
    result_holder = {}

    def monitor() -> None:
        result_holder["status"] = _run_ld_monitor_loop(
            case_dir,
            LOCAL_PROFILE,
            _RunningFakeProcess(),
            stop_event,
            poll_interval=0.001,
        )

    thread = threading.Thread(target=monitor)
    thread.start()
    time.sleep(0.02)
    stop_event.set()
    thread.join(timeout=1.0)

    rewritten = (case_dir / "system" / "controlDict").read_text(encoding="utf-8")
    assert "stopAt          endTime;" in rewritten
    assert "stopAt          writeNow;" not in rewritten
    assert result_holder["status"]["iterations"] == 299

    monitor_log = (case_dir / "monitor.log").read_text(encoding="utf-8")
    assert "iteration=299" in monitor_log
    assert "decision=continue" in monitor_log


def test_monitor_rewrites_write_now_at_400(tmp_path: Path):
    case_dir = tmp_path / "case"
    (case_dir / "system").mkdir(parents=True)
    (case_dir / "system" / "controlDict").write_text(
        "stopAt          endTime;\nendTime         1500;\n"
        "runTimeModifiable true;\n",
        encoding="utf-8",
    )
    _write_synthetic_coefficients(case_dir, 400)

    status = _run_ld_monitor_loop(
        case_dir,
        LOCAL_PROFILE,
        _RunningFakeProcess(),
        threading.Event(),
        poll_interval=0.001,
    )

    assert status["iterations"] == 400
    assert status["converged"] is True
    assert status["stop_reason"] == "converged"
    assert "stopAt          writeNow;" in (
        case_dir / "system" / "controlDict"
    ).read_text(encoding="utf-8")


def test_monitor_retries_oserror_reading_coefficients_then_recovers(tmp_path: Path):
    case_dir = tmp_path / "case"
    (case_dir / "system").mkdir(parents=True)
    (case_dir / "system" / "controlDict").write_text(
        "stopAt          endTime;\nendTime         1500;\n"
        "runTimeModifiable true;\n",
        encoding="utf-8",
    )
    _write_synthetic_coefficients(case_dir, 400)

    from modules.openfoam_runner import runner as runner_module

    real_ld_history = runner_module._ld_history
    calls = {"count": 0}

    def flaky_ld_history(case_path):
        calls["count"] += 1
        if calls["count"] == 1:
            raise OSError("temporary coefficient read failure")
        return real_ld_history(case_path)

    with patch.object(runner_module, "_ld_history", side_effect=flaky_ld_history):
        status = runner_module._run_ld_monitor_loop(
            case_dir,
            LOCAL_PROFILE,
            _RunningFakeProcess(),
            threading.Event(),
            poll_interval=0.001,
        )

    assert calls["count"] >= 2
    assert status["stop_reason"] == "converged"
    monitor_log = (case_dir / "monitor.log").read_text(encoding="utf-8")
    assert "decision=retry-failure" in monitor_log
    assert "consecutive_failures=1/5" in monitor_log


def test_monitor_five_consecutive_oserrors_stop_with_error(tmp_path: Path):
    case_dir = tmp_path / "case"
    (case_dir / "system").mkdir(parents=True)
    (case_dir / "system" / "controlDict").write_text(
        "stopAt          endTime;\nendTime         1500;\n"
        "runTimeModifiable true;\n",
        encoding="utf-8",
    )

    from modules.openfoam_runner import runner as runner_module

    with patch.object(
        runner_module,
        "_ld_history",
        side_effect=OSError("persistent coefficient read failure"),
    ):
        status = runner_module._run_ld_monitor_loop(
            case_dir,
            LOCAL_PROFILE,
            _RunningFakeProcess(),
            threading.Event(),
            poll_interval=0.001,
        )

    assert status["stop_reason"] == "error"
    assert "persistent coefficient read failure" in status["monitor_error"]
    monitor_log = (case_dir / "monitor.log").read_text(encoding="utf-8")
    assert "consecutive_failures=5/5" in monitor_log
    assert "decision=error error=" in monitor_log


def test_monitor_loop_exception_is_logged_and_does_not_escape_thread(tmp_path: Path):
    case_dir = tmp_path / "case"
    (case_dir / "system").mkdir(parents=True)

    from modules.openfoam_runner import runner as runner_module

    result_holder = {}

    def monitor() -> None:
        with patch.object(
            runner_module,
            "_ld_history",
            side_effect=RuntimeError("monitor loop boom"),
        ):
            result_holder["status"] = runner_module._run_ld_monitor_loop(
                case_dir,
                LOCAL_PROFILE,
                _RunningFakeProcess(),
                threading.Event(),
                poll_interval=0.001,
            )

    thread = threading.Thread(target=monitor)
    thread.start()
    thread.join(timeout=1.0)

    assert not thread.is_alive()
    assert result_holder["status"]["stop_reason"] == "error"
    assert "monitor loop boom" in result_holder["status"]["monitor_error"]
    monitor_log = (case_dir / "monitor.log").read_text(encoding="utf-8")
    assert "decision=error error=" in monitor_log


def test_monitor_never_converges_hits_cap(tmp_path: Path):
    case_dir = tmp_path / "case"
    (case_dir / "system").mkdir(parents=True)
    (case_dir / "system" / "controlDict").write_text(
        "stopAt          endTime;\nendTime         1500;\n"
        "runTimeModifiable true;\n",
        encoding="utf-8",
    )
    ld_values = [10.0 + ((index % 50) - 25) * 0.002 for index in range(1500)]
    _write_synthetic_coefficients(case_dir, 1500, ld_values)

    status = _run_ld_monitor_loop(
        case_dir,
        LOCAL_PROFILE,
        _RunningFakeProcess(),
        threading.Event(),
        poll_interval=0.001,
    )

    assert status["iterations"] == 1500
    assert status["converged"] is False
    assert status["stop_reason"] == "cap"
    assert "stopAt          endTime;" in (
        case_dir / "system" / "controlDict"
    ).read_text(encoding="utf-8")


def test_blocked_console_output_does_not_stall_monitor(tmp_path: Path):
    case_dir = tmp_path / "case"
    (case_dir / "system").mkdir(parents=True)
    (case_dir / "system" / "controlDict").write_text(
        "stopAt          endTime;\nendTime         1500;\n"
        "runTimeModifiable true;\n",
        encoding="utf-8",
    )
    _write_synthetic_coefficients(case_dir, 400)

    summaries, printer = _start_console_summary_printer()
    print_started = threading.Event()
    print_release = threading.Event()

    original_print = builtins.print

    def blocked_print(*args, **kwargs):
        print_started.set()
        print_release.wait(timeout=1.0)

    builtins.print = blocked_print
    try:
        summaries.put("monitor summary iteration=400 spread=0 ld_mean=10 decision=stop-converged")
        print_started.wait(timeout=0.5)

        status = _run_ld_monitor_loop(
            case_dir,
            LOCAL_PROFILE,
            _RunningFakeProcess(),
            threading.Event(),
            summary_queue=summaries,
            poll_interval=0.001,
        )
    finally:
        print_release.set()
        summaries.put(None)
        printer.join(timeout=1.0)
        builtins.print = original_print

    assert status["converged"] is True
    assert status["stop_reason"] == "converged"


def test_cluster_profile_cache_key_is_unchanged(tmp_path: Path):
    stl = tmp_path / "wing.stl"
    stl.write_text("solid test\nendsolid test\n", encoding="utf-8")
    cfg = MeshConfig(background_x=88, background_y=76, background_z=44)

    cluster_key = compute_mesh_cache_key(stl, cfg)
    cluster_key_with_profile = compute_mesh_cache_key(
        stl,
        cfg,
        profile_token=CLUSTER_PROFILE.mesh_cache_token,
    )
    assert cluster_key == cluster_key_with_profile

    local_key = compute_mesh_cache_key(
        stl,
        cfg,
        profile_token=LOCAL_PROFILE.mesh_cache_token,
    )
    assert local_key != cluster_key


def test_cluster_control_dict_output_matches_current_precedence(tmp_path: Path):
    case_dir = tmp_path / "cluster-case"
    with patch.object(CaseGenerator, "_clone_mesh", lambda self: None):
        ui_generator = CaseGenerator(str(tmp_path), str(tmp_path / "ui"))
        ui_generator.generate_case(
            solver_settings={"end_time": 500},
            compute_profile=CLUSTER_PROFILE,
        )
    ui_control = (tmp_path / "ui" / "system" / "controlDict").read_text(
        encoding="utf-8"
    )
    assert "endTime         500;" in ui_control

    with patch.object(CaseGenerator, "_clone_mesh", lambda self: None):
        direct_generator = CaseGenerator(str(tmp_path), str(tmp_path / "direct"))
        direct_generator.generate_case(compute_profile=CLUSTER_PROFILE)
    direct_control = (tmp_path / "direct" / "system" / "controlDict").read_text(
        encoding="utf-8"
    )
    assert "endTime         1000;" in direct_control

    with patch.object(CaseGenerator, "_clone_mesh", lambda self: None):
        plain_generator = CaseGenerator(str(tmp_path), str(tmp_path / "plain"))
        plain_generator.generate_case()
    plain_control = (tmp_path / "plain" / "system" / "controlDict").read_text(
        encoding="utf-8"
    )
    assert plain_control == direct_control


def test_local_control_dict_uses_1500_and_yplus(tmp_path: Path):
    case_dir = tmp_path / "local-case"
    with patch.object(CaseGenerator, "_clone_mesh", lambda self: None):
        generator = CaseGenerator(str(tmp_path), str(case_dir))
        generator.generate_case(
            solver_settings={"end_time": 500},
            compute_profile=LOCAL_PROFILE,
        )

    control = (case_dir / "system" / "controlDict").read_text(encoding="utf-8")
    k = (case_dir / "0" / "k").read_text(encoding="utf-8")
    omega = (case_dir / "0" / "omega").read_text(encoding="utf-8")
    nut = (case_dir / "0" / "nut").read_text(encoding="utf-8")

    assert "endTime         1500;" in control
    assert "type            yPlus;" in control
    assert "kqRWallFunction" in k
    assert "omegaWallFunction" in omega
    assert "nutkWallFunction" in nut


def test_control_dict_stop_at_is_rewritten_to_write_now(tmp_path: Path):
    from modules.openfoam_runner.runner import _rewrite_control_dict_stop_at

    control = tmp_path / "system" / "controlDict"
    control.parent.mkdir()
    control.write_text(
        "application foamRun;\n"
        "stopAt          endTime;\n"
        "endTime         1500;\n"
        "runTimeModifiable true;\n",
        encoding="utf-8",
    )

    assert _rewrite_control_dict_stop_at(tmp_path) is True
    rewritten = control.read_text(encoding="utf-8")
    assert "stopAt          writeNow;" in rewritten
    assert "endTime         1500;" in rewritten


def test_checkpoint_profile_mismatch_is_refused(tmp_path: Path):
    from modules.CFD_machine_learning import WingOptimizer
    from multi_fidelity_campaign import MultiFidelityCampaign

    bounds = [(0.0, 1.0)] * 9
    names = [f"p{i}" for i in range(9)]
    campaign = MultiFidelityCampaign(
        WingOptimizer(bounds, names),
        object(),
        param_bounds=bounds,
        param_names=names,
        campaign_id="profile-mismatch",
    )
    campaign.profile_name = "local"
    campaign.data_version = LOCAL_PROFILE.data_version

    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(
        json.dumps(
            {
                "campaign_id": "profile-mismatch",
                "pipeline_version": "v2-ld-at-4deg",
                "data_version": LOCAL_PROFILE.data_version,
                "profile": "cluster",
                "objective_aoa_deg": 4.0,
                "lf_X": [],
                "lf_Y_clmax": [],
                "lf_Y_ld": [],
                "hf_X": [],
                "hf_Y_clmax": [],
                "hf_Y_ld": [],
                "gp_params": {},
                "n_lf_completed": 0,
                "n_hf_completed": 0,
                "iteration_log": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="profile"):
        campaign.load_checkpoint(checkpoint)
