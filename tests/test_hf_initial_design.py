import os
import sys

import numpy as np
import pytest
from scipy.spatial.distance import pdist

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root_dir)
sys.path.insert(0, os.path.join(root_dir, "modules"))

from CFD_machine_learning import FIDELITY_HIGH, WingOptimizer
from multi_fidelity_campaign import (
    make_hf_initial_design,
    run_hf_initial_phase,
)


def test_hf_initial_design_shape_and_bounds():
    bounds = [(0.0, 1.0), (-2.0, 2.0), (0.4, 0.4)]

    design = make_hf_initial_design(bounds, n_points=8, seed=2024)

    assert design.shape == (8, 3)
    for index, (low, high) in enumerate(bounds):
        assert np.all(design[:, index] >= low)
        assert np.all(design[:, index] <= high)


def test_hf_initial_design_zero_width_dimensions_are_fixed():
    bounds = [(0.0, 1.0), (0.25, 0.25), (-3.0, -1.0), (0.5, 0.5)]

    design = make_hf_initial_design(bounds, n_points=6, seed=7)

    np.testing.assert_array_equal(design[:, 1], np.full(6, 0.25))
    np.testing.assert_array_equal(design[:, 3], np.full(6, 0.5))


def test_hf_initial_design_is_deterministic_for_fixed_seed():
    bounds = [(0.0, 1.0), (-1.0, 1.0), (0.3, 0.7)]

    first = make_hf_initial_design(bounds, n_points=8, seed=42)
    second = make_hf_initial_design(bounds, n_points=8, seed=42)

    np.testing.assert_array_equal(first, second)


def test_hf_initial_design_differs_for_different_seeds():
    bounds = [(0.0, 1.0), (-1.0, 1.0), (0.3, 0.7)]

    first = make_hf_initial_design(bounds, n_points=8, seed=42)
    second = make_hf_initial_design(bounds, n_points=8, seed=43)

    assert not np.allclose(first, second)


def test_hf_initial_design_has_positive_min_normalized_pairwise_distance():
    bounds = [(0.0, 1.0), (-2.0, 2.0), (0.3, 0.7), (0.5, 0.5)]

    design = make_hf_initial_design(bounds, n_points=8, seed=2024)
    lows = np.asarray([low for low, _ in bounds], dtype=float)
    widths = np.asarray([high - low for low, high in bounds], dtype=float)
    free = widths > 0
    normalized = (design[:, free] - lows[free]) / widths[free]

    min_distance = float(np.min(pdist(normalized)))
    assert min_distance > 0.0


class _StubEvaluator:
    target_area = 0.3
    data_version = "test"
    profile_name = "local"
    objective_aoa_deg = 4.0
    last_failure_reason = None


class _StubCampaign:
    def __init__(self, evaluator, optimizer):
        self.evaluator = evaluator
        self.optimizer = optimizer
        self.param_bounds = optimizer.param_bounds
        self.failed_X = []
        self.failed_reasons = {}
        self.campaign_data = []
        self.n_hf_completed = 0
        self.save_count = 0

    def record_failed_hf_x(self, x, reason="HF evaluation failed"):
        candidate = np.asarray(x, dtype=float).reshape(-1)
        if not any(np.max(np.abs(candidate - failed)) <= 1e-9 for failed in self.failed_X):
            self.failed_X.append(candidate.copy())
            self.failed_reasons[tuple(candidate.tolist())] = reason

    def save_checkpoint(self, path=None):
        self.save_count += 1
        return "stub-checkpoint"


def _make_campaign_stub(n_params=3):
    bounds = [(0.0, 1.0)] * n_params
    optimizer = WingOptimizer(bounds, [f"P{i + 1}" for i in range(n_params)])
    evaluator = _StubEvaluator()
    campaign = _StubCampaign(evaluator, optimizer)
    return bounds, campaign


def _success_result():
    return {
        "CLmax": 0.8,
        "L_D_max": 20.0,
        "CD": 0.04,
        "converged": True,
    }


def test_hf_initial_phase_reaches_eight_with_failures(monkeypatch):
    bounds, campaign = _make_campaign_stub()
    calls = []
    failure_calls = {2, 5, 8}

    def fake_evaluate_with_tweaks(evaluator, candidate, param_bounds, fidelity, **kwargs):
        call_number = len(calls) + 1
        calls.append(candidate.copy())
        if call_number in failure_calls:
            evaluator.last_failure_reason = "mesh gate failed"
            return candidate.copy(), None
        return candidate.copy(), _success_result()

    monkeypatch.setattr(
        "multi_fidelity_campaign.evaluate_with_tweaks",
        fake_evaluate_with_tweaks,
    )

    ready = run_hf_initial_phase(
        campaign,
        bounds,
        n_hf_init=8,
        hf_init_seed=2024,
        target_area=0.3,
    )

    assert ready
    hf_obs = [
        obs for obs in campaign.optimizer._observations
        if obs.fidelity == FIDELITY_HIGH
    ]
    assert len(hf_obs) == 8
    assert len(campaign.failed_X) == 3
    assert len(calls) == 11


def test_hf_initial_phase_replaces_failed_point(monkeypatch):
    bounds, campaign = _make_campaign_stub()
    calls = []

    def fake_evaluate_with_tweaks(evaluator, candidate, param_bounds, fidelity, **kwargs):
        calls.append(candidate.copy())
        if len(calls) == 1:
            evaluator.last_failure_reason = "mesh generation failed"
            return candidate.copy(), None
        return candidate.copy(), _success_result()

    monkeypatch.setattr(
        "multi_fidelity_campaign.evaluate_with_tweaks",
        fake_evaluate_with_tweaks,
    )

    ready = run_hf_initial_phase(
        campaign,
        bounds,
        n_hf_init=8,
        hf_init_seed=2024,
        target_area=0.3,
    )

    assert ready
    assert len(calls) == 9
    hf_obs = [
        obs for obs in campaign.optimizer._observations
        if obs.fidelity == FIDELITY_HIGH
    ]
    assert len(hf_obs) == 8
    assert len(campaign.failed_X) == 1
    assert not any(np.allclose(call, calls[0]) for call in calls[1:])
    assert not any(
        np.allclose(obs.X, campaign.failed_X[0])
        for obs in hf_obs
    )


def test_hf_initial_phase_resume_skips_evaluated_points(monkeypatch):
    bounds, campaign = _make_campaign_stub()
    original_design = make_hf_initial_design(bounds, n_points=16, seed=2024)
    first = original_design[0]
    campaign.optimizer.add_observations(
        first.reshape(1, -1),
        {
            "CLmax": np.array([0.8]),
            "L_D_max": np.array([20.0]),
        },
        fidelity=FIDELITY_HIGH,
        fit=False,
    )
    campaign.n_hf_completed = 1
    campaign.campaign_data.append(
        {
            "stage": "high_fidelity_initial",
            "success": True,
            "original_X": first.tolist(),
            "evaluated_X": first.tolist(),
        }
    )
    calls = []

    def fake_evaluate_with_tweaks(evaluator, candidate, param_bounds, fidelity, **kwargs):
        calls.append(candidate.copy())
        return candidate.copy(), _success_result()

    monkeypatch.setattr(
        "multi_fidelity_campaign.evaluate_with_tweaks",
        fake_evaluate_with_tweaks,
    )

    ready = run_hf_initial_phase(
        campaign,
        bounds,
        n_hf_init=8,
        hf_init_seed=2024,
        target_area=0.3,
    )

    assert ready
    assert all(not np.allclose(call, first) for call in calls)
    assert len(calls) == 7


def test_hf_initial_phase_cap_stops_without_bo(monkeypatch):
    bounds, campaign = _make_campaign_stub()
    calls = []

    def fake_evaluate_with_tweaks(evaluator, candidate, param_bounds, fidelity, **kwargs):
        calls.append(candidate.copy())
        evaluator.last_failure_reason = "non-convergence"
        return candidate.copy(), None

    monkeypatch.setattr(
        "multi_fidelity_campaign.evaluate_with_tweaks",
        fake_evaluate_with_tweaks,
    )

    ready = run_hf_initial_phase(
        campaign,
        bounds,
        n_hf_init=8,
        hf_init_seed=2024,
        target_area=0.3,
    )

    assert not ready
    assert len(calls) == 16
    assert len(campaign.failed_X) == 16


def test_hf_initial_phase_stores_evaluated_tweaked_x(monkeypatch):
    bounds, campaign = _make_campaign_stub()
    evaluated_vectors = []

    def fake_evaluate_with_tweaks(evaluator, candidate, param_bounds, fidelity, **kwargs):
        evaluated = candidate.copy()
        evaluated[0] += 0.01
        evaluated_vectors.append(evaluated.copy())
        return evaluated, _success_result()

    monkeypatch.setattr(
        "multi_fidelity_campaign.evaluate_with_tweaks",
        fake_evaluate_with_tweaks,
    )

    ready = run_hf_initial_phase(
        campaign,
        bounds,
        n_hf_init=8,
        hf_init_seed=2024,
        target_area=0.3,
    )

    assert ready
    hf_obs = [
        obs for obs in campaign.optimizer._observations
        if obs.fidelity == FIDELITY_HIGH
    ]
    assert len(hf_obs) == 8
    for observed, evaluated in zip(hf_obs, evaluated_vectors):
        np.testing.assert_array_equal(observed.X, evaluated)
