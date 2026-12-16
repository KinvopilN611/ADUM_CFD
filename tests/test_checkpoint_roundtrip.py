import json
import os
import sys

import numpy as np


root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(root_dir)
sys.path.append(os.path.join(root_dir, "modules"))

from CFD_machine_learning import FIDELITY_HIGH, FIDELITY_LOW, WingOptimizer
from multi_fidelity_campaign import DATA_VERSION, MultiFidelityCampaign


class MockCheckpointEvaluator:
    target_area = 0.3
    data_version = DATA_VERSION
    profile_name = "cluster"
    profile_mean_chord = 0.4
    profile_reynolds = 533333.3333333334
    objective_aoa_deg = 4.0

    def evaluate(self, x, fidelity):
        return {
            "CLmax": float(np.sum(x)),
            "L_D_max": float(np.mean(x)),
        }


def test_checkpoint_save_load_round_trip(tmp_path):
    bounds = [(0.0, 1.0)] * 9
    names = [f"p{i}" for i in range(9)]

    optimizer = WingOptimizer(bounds, names)
    evaluator = MockCheckpointEvaluator()
    campaign = MultiFidelityCampaign(
        optimizer,
        evaluator,
        n_hf_total=10,
        param_bounds=bounds,
        param_names=names,
        campaign_id="checkpoint-roundtrip",
    )

    lf_x = [
        np.full(9, 0.1),
        np.full(9, 0.2),
    ]
    for index, x in enumerate(lf_x):
        optimizer.add_observations(
            x.reshape(1, -1),
            {
                "CLmax": np.array([0.6 + index * 0.1]),
                "L_D_max": np.array([10.0 + index]),
            },
            fidelity=FIDELITY_LOW,
            fit=False,
        )

    hf_x = np.full(9, 0.25)
    optimizer.add_observations(
        hf_x.reshape(1, -1),
        {
            "CLmax": np.array([0.8]),
            "L_D_max": np.array([20.0]),
        },
        fidelity=FIDELITY_HIGH,
        fit=False,
    )
    campaign.n_hf_completed = 1

    failed = np.full(9, 0.5)
    campaign.record_failed_hf_x(failed, reason="mesh quality rejected")

    checkpoint_path = tmp_path / "checkpoint.json"
    saved = campaign.save_checkpoint(path=str(checkpoint_path))
    assert saved == str(checkpoint_path)

    loaded_optimizer = WingOptimizer(bounds, names)
    loaded_evaluator = MockCheckpointEvaluator()
    loaded_campaign = MultiFidelityCampaign(
        loaded_optimizer,
        loaded_evaluator,
        n_hf_total=10,
        param_bounds=bounds,
        param_names=names,
        campaign_id="checkpoint-loaded",
    )

    assert loaded_campaign.load_checkpoint(checkpoint_path)

    lf_observations = [
        observation
        for observation in loaded_optimizer._observations
        if observation.fidelity == FIDELITY_LOW
    ]
    hf_observations = [
        observation
        for observation in loaded_optimizer._observations
        if observation.fidelity == FIDELITY_HIGH
    ]
    assert len(lf_observations) == 2
    assert len(hf_observations) == 1
    np.testing.assert_array_equal(hf_observations[0].X, hf_x)
    assert hf_observations[0].y["CLmax"] == 0.8
    assert hf_observations[0].y["L_D_max"] == 20.0

    assert len(loaded_campaign.failed_X) == 1
    np.testing.assert_array_equal(loaded_campaign.failed_X[0], failed)
    assert loaded_campaign.failed_reasons == {tuple(failed.tolist()): "mesh quality rejected"}
    assert loaded_campaign.data_version == DATA_VERSION
    assert loaded_campaign.profile_name == "cluster"
    assert loaded_campaign.profile_mean_chord == 0.4
    assert loaded_campaign.profile_reynolds == 533333.3333333334


def test_checkpoint_loading_defaults_missing_or_none_optional_fields(tmp_path):
    bounds = [(0.0, 1.0)] * 9
    names = [f"p{i}" for i in range(9)]
    evaluator = MockCheckpointEvaluator()
    campaign = MultiFidelityCampaign(
        WingOptimizer(bounds, names),
        evaluator,
        n_hf_total=10,
        param_bounds=bounds,
        param_names=names,
    )

    checkpoint_path = tmp_path / "missing_failed_reasons.json"
    checkpoint_path.write_text(
        json.dumps(
            {
                "campaign_id": "missing-reasons",
                "created_at": "2026-01-01T00:00:00",
                "pipeline_version": campaign.pipeline_version,
                "data_version": DATA_VERSION,
                "profile": "cluster",
                "objective_aoa_deg": 4.0,
                "lf_X": [[0.1] * 9, [0.2] * 9],
                "lf_Y_clmax": [0.6, 0.7],
                "lf_Y_ld": [10.0, 11.0],
                "hf_X": [[0.25] * 9],
                "hf_Y_clmax": [0.8],
                "hf_Y_ld": [20.0],
                "gp_params": {},
                "n_lf_completed": 2,
                "n_hf_completed": 1,
                "iteration_log": [],
                "failed_X": None,
                "lf_metric_values": None,
                "hf_metric_values": None,
            }
        ),
        encoding="utf-8",
    )

    assert campaign.load_checkpoint(checkpoint_path)
    assert campaign.failed_X == []
    assert campaign.failed_reasons == {}
