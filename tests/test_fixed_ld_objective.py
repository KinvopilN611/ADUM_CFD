import os
import sys

import pytest
import json
import numpy as np
from unittest.mock import patch

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(root_dir)
sys.path.append(os.path.join(root_dir, "modules"))

from lf_evaluator import LowFidelityEvaluator, ld_from_forces
from multi_fidelity_campaign import validate_evaluation_version


def test_synthetic_forces_at_four_degrees_produce_ld():
    polar = {
        "alpha": [0.0, 2.0, 4.0, 6.0],
        "cl": [0.20, 0.50, 0.80, 1.00],
        "cd": [0.020, 0.030, 0.040, 0.055],
    }

    cl, cd = LowFidelityEvaluator._sample_polar_at_alpha(polar, 4.0)

    assert cl == pytest.approx(0.80)
    assert cd == pytest.approx(0.040)
    assert ld_from_forces(cl, cd) == pytest.approx(20.0)


def test_synthetic_invalid_forces_do_not_produce_ld():
    assert ld_from_forces(0.8, 0.0) is None
    assert ld_from_forces(float("nan"), 0.04) is None
    assert ld_from_forces(0.8, float("inf")) is None


def test_evaluation_version_check_rejects_old_objective():
    validate_evaluation_version(
        {
            "data_version": "ld-at-4deg-v1",
            "objective_aoa_deg": 4.0,
        }
    )

    with pytest.raises(ValueError, match="data_version"):
        validate_evaluation_version(
            {
                "data_version": "stall-clmax-v1",
                "objective_aoa_deg": 4.0,
            }
        )


def test_twist_reaches_openvsp_export_json(tmp_path):
    from multi_fidelity_campaign import build_wing_from_vector, wing_to_stl

    vector = (0.9, 0.5, -3.0, 2.0, 0.12, 0.02, 0.3, 0.10, 0.01)
    wing = build_wing_from_vector(vector, target_area=0.3)

    def fake_run(args, **kwargs):
        params_path = args[3]
        with open(params_path, "r", encoding="utf-8") as params_file:
            fake_run.params = json.load(params_file)
        return type(
            "Result",
            (),
            {
                "returncode": 1,
                "stdout": "",
                "stderr": "test exporter stopped",
            },
        )()

    with patch("subprocess.run", side_effect=fake_run):
        wing_to_stl(wing, tmp_path / "wing.stl", target_area=0.3)

    assert fake_run.params["twist_root"] == pytest.approx(0.0)
    assert fake_run.params["twist_tip"] == pytest.approx(-3.0)
    assert fake_run.params["geometry_version"] == "fix-twist-v1"


def test_wing_to_stl_creates_missing_output_directory(tmp_path):
    from multi_fidelity_campaign import build_wing_from_vector, wing_to_stl

    vector = (0.9, 0.5, -3.0, 2.0, 0.12, 0.02, 0.3, 0.10, 0.01)
    wing = build_wing_from_vector(vector, target_area=0.3)
    stl_path = tmp_path / "missing" / "geometry" / "wing.stl"

    def fake_run(args, **kwargs):
        assert stl_path.parent.is_dir()
        return type(
            "Result",
            (),
            {
                "returncode": 1,
                "stdout": "",
                "stderr": "test exporter stopped",
            },
        )()

    with patch("subprocess.run", side_effect=fake_run):
        result = wing_to_stl(wing, stl_path, target_area=0.3)

    assert result is False
    assert stl_path.parent.is_dir()


def test_nonfinite_and_nonconverged_results_are_not_observations():
    import numpy as np
    from modules.CFD_machine_learning import WingOptimizer, FIDELITY_HIGH

    bounds = [(0.0, 1.0)] * 9
    names = [f"p{i}" for i in range(9)]
    optimizer = WingOptimizer(bounds, names)
    x = np.zeros((1, 9))

    optimizer.add_observations(
        x,
        {
            "CLmax": np.array([float("nan")]),
            "L_D_max": np.array([20.0]),
            "converged": np.array([True]),
        },
        fidelity=FIDELITY_HIGH,
    )
    assert not optimizer._observations
    assert optimizer.X_observed is None
    assert optimizer.y_observed["CLmax"].size == 0
    assert optimizer.y_observed["L_D_max"].size == 0

    optimizer.add_observations(
        x,
        {
            "CLmax": np.array([0.8]),
            "L_D_max": np.array([20.0]),
            "converged": np.array([False]),
        },
        fidelity=FIDELITY_HIGH,
    )
    assert not optimizer._observations
    assert optimizer.X_observed is None

    optimizer.add_observations(
        x,
        {
            "Cl_at_objective_AoA": np.array([0.8]),
            "L_D_max": np.array([20.0]),
            "converged": np.array([True]),
        },
        fidelity=FIDELITY_HIGH,
    )
    assert len(optimizer._observations) == 1
    assert optimizer._observations[0].converged is True
    assert optimizer._observations[0].y["CLmax"] == pytest.approx(0.8)


@pytest.mark.parametrize(
    "converged, ld, secondary",
    [
        (False, 20.0, 0.1),
        (True, float("nan"), 0.1),
        (True, 20.0, float("nan")),
    ],
    ids=["nonconverged", "nan_ld", "nan_secondary"],
)
def test_rejected_hf_row_does_not_change_training_data(converged, ld, secondary):
    import numpy as np
    from modules.CFD_machine_learning import WingOptimizer, FIDELITY_HIGH

    bounds = [(0.0, 1.0)] * 9
    names = [f"p{i}" for i in range(9)]
    optimizer = WingOptimizer(bounds, names)
    x_valid = np.full((1, 9), 0.25)
    valid = {
        "Cl_at_objective_AoA": np.array([0.8]),
        "CLmax": np.array([0.8]),
        "L_D_max": np.array([20.0]),
        "alpha_stall": np.array([4.0]),
        "CL0": np.array([0.8]),
        "Cm_cruise": np.array([-0.05]),
        "converged": np.array([True]),
    }
    optimizer.add_observations(
        x_valid,
        valid,
        fidelity=FIDELITY_HIGH,
        fit=False,
    )

    x_observed_before = (
        None if optimizer.X_observed is None else optimizer.X_observed.copy()
    )
    y_observed_before = {
        metric: values.copy()
        for metric, values in optimizer.y_observed.items()
    }
    surrogate_sizes_before = {
        metric: (
            0 if surrogate.X_high is None else len(surrogate.X_high),
            0 if surrogate.y_high is None else len(surrogate.y_high),
        )
        for metric, surrogate in optimizer.surrogates.items()
    }
    observations_before = len(optimizer._observations)

    rejected = dict(valid)
    rejected["L_D_max"] = np.array([ld])
    rejected["Cm_cruise"] = np.array([secondary])
    rejected["converged"] = np.array([converged])
    optimizer.add_observations(
        np.full((1, 9), 0.75),
        rejected,
        fidelity=FIDELITY_HIGH,
        fit=False,
    )

    if x_observed_before is None:
        assert optimizer.X_observed is None
    else:
        np.testing.assert_array_equal(optimizer.X_observed, x_observed_before)
    for metric, values in y_observed_before.items():
        np.testing.assert_array_equal(optimizer.y_observed[metric], values)
    assert len(optimizer._observations) == observations_before
    for metric, surrogate in optimizer.surrogates.items():
        size_x = 0 if surrogate.X_high is None else len(surrogate.X_high)
        size_y = 0 if surrogate.y_high is None else len(surrogate.y_high)
        assert (size_x, size_y) == surrogate_sizes_before[metric]


def test_failed_candidate_is_persisted_and_excluded():
    import numpy as np
    from modules.CFD_machine_learning import WingOptimizer
    from multi_fidelity_campaign import MultiFidelityCampaign

    bounds = [(0.0, 1.0)] * 9
    names = [f"p{i}" for i in range(9)]
    optimizer = WingOptimizer(bounds, names)
    campaign = MultiFidelityCampaign(
        optimizer,
        object(),
        param_bounds=bounds,
        param_names=names,
    )
    failed = np.full(9, 0.5)
    campaign.record_failed_hf_x(failed)

    assert campaign.is_failed_candidate(failed)
    assert campaign.is_failed_candidate(failed + 0.005)
    assert not campaign.is_failed_candidate(failed + 0.2)


def test_failed_candidate_save_load_and_acquisition_fallback(tmp_path):
    import numpy as np
    from modules.CFD_machine_learning import WingOptimizer
    from multi_fidelity_campaign import MultiFidelityCampaign

    bounds = [(0.0, 1.0)] * 9
    names = [f"p{i}" for i in range(9)]
    optimizer = WingOptimizer(bounds, names)
    campaign = MultiFidelityCampaign(
        optimizer,
        object(),
        param_bounds=bounds,
        param_names=names,
        campaign_id="failed-x-test",
    )
    failed = np.full(9, 0.5)
    campaign.record_failed_hf_x(failed)

    checkpoint_path = tmp_path / "failed_x_checkpoint.json"
    saved = campaign.save_checkpoint(path=str(checkpoint_path))
    assert saved == str(checkpoint_path)

    loaded_optimizer = WingOptimizer(bounds, names)
    loaded_campaign = MultiFidelityCampaign(
        loaded_optimizer,
        object(),
        param_bounds=bounds,
        param_names=names,
        campaign_id="failed-x-loaded",
    )
    assert loaded_campaign.load_checkpoint(checkpoint_path)
    assert len(loaded_campaign.failed_X) == 1
    np.testing.assert_array_equal(loaded_campaign.failed_X[0], failed)
    assert loaded_campaign.failed_X[0] is not loaded_campaign.optimizer.X_observed
    assert loaded_optimizer.X_observed is None
    for metric, surrogate in loaded_optimizer.surrogates.items():
        assert surrogate.X_high is None
        assert surrogate.y_high is None

    observations_before = len(loaded_optimizer._observations)
    loaded_optimizer.add_observations(
        loaded_campaign.failed_X[0].reshape(1, -1),
        {
            "CLmax": np.array([0.8]),
            "L_D_max": np.array([20.0]),
            "converged": np.array([False]),
        },
        fidelity=1,
        fit=False,
    )
    assert len(loaded_optimizer._observations) == observations_before
    assert loaded_optimizer.X_observed is None
    for metric, surrogate in loaded_optimizer.surrogates.items():
        assert surrogate.X_high is None
        assert surrogate.y_high is None


def test_failed_candidate_acquisition_never_returns_excluded_point():
    import numpy as np
    from modules.CFD_machine_learning import WingOptimizer

    bounds = [(0.0, 1.0)] * 9
    optimizer = WingOptimizer(bounds, [f"p{i}" for i in range(9)])

    failed = np.full(9, 0.5)
    call_count = 0

    def exclude_failed(x):
        nonlocal call_count
        call_count += 1
        return not np.linalg.norm(
            np.asarray(x, dtype=float) - failed
        ) < 0.02

    candidate = optimizer.suggest_next_sample(
        method="EI",
        xi=0.01,
        constraint_callback=exclude_failed,
    )
    assert exclude_failed(candidate)


def test_acquisition_exhausted_fallback_raises_bounded_error():
    import numpy as np
    from modules.CFD_machine_learning import WingOptimizer

    bounds = [(0.0, 1.0)] * 9
    optimizer = WingOptimizer(bounds, [f"p{i}" for i in range(9)])

    def reject_every_candidate(_x):
        return False

    try:
        optimizer.suggest_next_sample(
            method="EI",
            xi=0.01,
            constraint_callback=reject_every_candidate,
        )
    except RuntimeError as exc:
        message = str(exc)
        assert "4096" in message
        assert "No valid acquisition candidate found" in message
    else:
        pytest.fail("Expected exhausted acquisition fallback to raise")


def test_failed_candidate_load_logs_wrong_size_and_skips_it(tmp_path, caplog):
    import json
    from modules.CFD_machine_learning import WingOptimizer
    from multi_fidelity_campaign import (
        MultiFidelityCampaign,
        DATA_VERSION,
        OBJECTIVE_AOA_DEG,
    )

    bounds = [(0.0, 1.0)] * 9
    names = [f"p{i}" for i in range(9)]
    data = {
        "campaign_id": "wrong-failed-x-size",
        "created_at": "2026-01-01T00:00:00",
        "pipeline_version": "v2-ld-at-4deg",
        "data_version": DATA_VERSION,
        "objective_aoa_deg": OBJECTIVE_AOA_DEG,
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
        "failed_X": [[0.5] * 8, [0.5] * 9],
    }
    checkpoint_path = tmp_path / "wrong_failed_x_size.json"
    checkpoint_path.write_text(json.dumps(data), encoding="utf-8")

    campaign = MultiFidelityCampaign(
        WingOptimizer(bounds, names),
        object(),
        param_bounds=bounds,
        param_names=names,
    )

    assert campaign.load_checkpoint(checkpoint_path)
    assert len(campaign.failed_X) == 1
    assert "wrong size on checkpoint load" in caplog.text
    assert "got 8 dimensions, expected 9" in caplog.text


def test_failed_candidate_radius_is_gp_scaled_and_clamped():
    import numpy as np
    from modules.CFD_machine_learning import WingOptimizer
    from multi_fidelity_campaign import (
        MultiFidelityCampaign,
        FAILED_X_RADIUS_MAX_NORMALIZED,
        FAILED_X_RADIUS_MIN_NORMALIZED,
    )

    bounds = [(0.0, 1.0)] * 9
    names = [f"p{i}" for i in range(9)]
    optimizer = WingOptimizer(bounds, names)
    campaign = MultiFidelityCampaign(
        optimizer,
        object(),
        param_bounds=bounds,
        param_names=names,
    )

    x_low = np.vstack([
        np.linspace(0.1, 0.9, 9),
        np.linspace(0.9, 0.1, 9),
        np.linspace(0.2, 0.8, 9),
        np.linspace(0.8, 0.2, 9),
        np.linspace(0.3, 0.7, 9),
    ])
    y_low = {
        metric: np.linspace(1.0, 5.0, len(x_low))
        for metric in optimizer.metrics
    }
    optimizer.add_observations(
        x_low,
        y_low,
        fidelity=0,
        fit=True,
    )

    radius = campaign.get_failed_x_radius_normalized()
    assert FAILED_X_RADIUS_MIN_NORMALIZED <= radius <= FAILED_X_RADIUS_MAX_NORMALIZED


def test_old_checkpoint_without_failed_or_metric_arrays_loads_with_fallback(tmp_path):
    import json
    import numpy as np
    from modules.CFD_machine_learning import WingOptimizer
    from multi_fidelity_campaign import (
        MultiFidelityCampaign,
        DATA_VERSION,
        OBJECTIVE_AOA_DEG,
    )

    bounds = [(0.0, 1.0)] * 9
    names = [f"p{i}" for i in range(9)]
    old_data = {
        "campaign_id": "old-checkpoint",
        "created_at": "2026-01-01T00:00:00",
        "pipeline_version": "v2-ld-at-4deg",
        "data_version": DATA_VERSION,
        "objective_aoa_deg": OBJECTIVE_AOA_DEG,
        "lf_X": [],
        "lf_Y_clmax": [],
        "lf_Y_ld": [],
        "hf_X": [[0.25] * 9],
        "hf_Y_clmax": [0.8],
        "hf_Y_ld": [20.0],
        "gp_params": {name: {} for name in names},
        "n_lf_completed": 0,
        "n_hf_completed": 1,
        "best_hf_clmax": 0.8,
        "best_hf_ld": 20.0,
        "best_hf_design_vector": [0.25] * 9,
        "best_hf_iter_label": "hf-old",
        "xi_current": 0.01,
        "iteration_log": [],
    }
    checkpoint_path = tmp_path / "old_checkpoint.json"
    checkpoint_path.write_text(json.dumps(old_data), encoding="utf-8")

    optimizer = WingOptimizer(bounds, names)
    campaign = MultiFidelityCampaign(
        optimizer,
        object(),
        param_bounds=bounds,
        param_names=names,
    )

    assert campaign.load_checkpoint(checkpoint_path)
    assert campaign.failed_X == []
    assert len(optimizer._observations) == 1
    assert optimizer.X_observed is not None
    np.testing.assert_array_equal(optimizer.X_observed[0], np.full(9, 0.25))


def test_old_checkpoint_with_wrong_data_version_is_rejected(tmp_path):
    import json
    from modules.CFD_machine_learning import WingOptimizer
    from multi_fidelity_campaign import MultiFidelityCampaign

    bounds = [(0.0, 1.0)] * 9
    names = [f"p{i}" for i in range(9)]
    old_data = {
        "campaign_id": "old-version",
        "created_at": "2026-01-01T00:00:00",
        "pipeline_version": "v2-ld-at-4deg",
        "data_version": "stall-clmax-v1",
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
    checkpoint_path = tmp_path / "wrong_version_checkpoint.json"
    checkpoint_path.write_text(json.dumps(old_data), encoding="utf-8")

    campaign = MultiFidelityCampaign(
        WingOptimizer(bounds, names),
        object(),
        param_bounds=bounds,
        param_names=names,
    )

    with pytest.raises(ValueError, match="data_version"):
        campaign.load_checkpoint(checkpoint_path)


@pytest.mark.parametrize("twist_tip", [-3.0, 0.0, 3.0])
def test_twist_tip_minus_root_matches_campaign_value(tmp_path, twist_tip):
    try:
        import trimesh
    except ImportError:
        pytest.skip("trimesh is unavailable")

    from multi_fidelity_campaign import build_wing_from_vector, wing_to_stl

    vector = (0.9, 0.5, twist_tip, 2.0, 0.12, 0.02, 0.3, 0.10, 0.01)
    wing = build_wing_from_vector(vector, target_area=0.3)
    stl_path = tmp_path / f"twist_{twist_tip:+.1f}.stl"
    result = wing_to_stl(wing, stl_path, target_area=0.3)
    if not result:
        pytest.fail("OpenVSP STL export failed")

    vertices = trimesh.load_mesh(result["surface"], process=False).vertices
    y_min = float(np.min(vertices[:, 1]))
    y_max = float(np.max(vertices[:, 1]))
    tolerance = max(1e-5, (y_max - y_min) * 0.002)

    incidences = {}
    for name, y_target in (("root", y_min), ("tip", y_max)):
        section = vertices[np.abs(vertices[:, 1] - y_target) <= tolerance]
        leading_edge = section[np.argmin(section[:, 0])]
        trailing_edge = section[np.argmax(section[:, 0])]
        incidences[name] = -float(
            np.degrees(
                np.arctan2(
                    trailing_edge[2] - leading_edge[2],
                    trailing_edge[0] - leading_edge[0],
                )
            )
        )

    residual = incidences["tip"] - incidences["root"] - twist_tip
    assert abs(residual) <= 0.15


@pytest.mark.parametrize("twist_tip", [-3.0, -6.0])
def test_baseline_and_twisted_stl_export_and_measure_tip_incidence(tmp_path, twist_tip):
    try:
        import trimesh
    except ImportError:
        pytest.skip("trimesh is unavailable")

    from multi_fidelity_campaign import build_wing_from_vector, wing_to_stl

    vector = (0.9, 0.5, twist_tip, 2.0, 0.12, 0.02, 0.3, 0.10, 0.01)
    wing = build_wing_from_vector(vector, target_area=0.3)
    stl_path = tmp_path / f"twist_{abs(twist_tip):.1f}.stl"
    result = wing_to_stl(wing, stl_path, target_area=0.3)
    if not result:
        pytest.fail("OpenVSP STL export failed")

    surface = trimesh.load_mesh(
        result["surface"],
        process=False,
    )
    vertices = surface.vertices
    y_values = vertices[:, 1]
    tip_y = float(np.max(y_values))
    tolerance = max(1e-5, (float(np.max(y_values) - np.min(y_values))) * 0.002)
    tip_section = vertices[np.abs(y_values - tip_y) <= tolerance]

    leading_edge = tip_section[np.argmin(tip_section[:, 0])]
    trailing_edge = tip_section[np.argmax(tip_section[:, 0])]
    dx = trailing_edge[0] - leading_edge[0]
    dz = trailing_edge[2] - leading_edge[2]
    measured_tip_incidence = -float(np.degrees(np.arctan2(dz, dx)))

    assert leading_edge is not None
    assert abs(leading_edge[1] - tip_y) <= tolerance
    assert measured_tip_incidence * twist_tip > 0.0
    assert abs(measured_tip_incidence - twist_tip) <= 0.15
