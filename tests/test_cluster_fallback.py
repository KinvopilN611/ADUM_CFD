from pathlib import Path

import numpy as np

from multi_fidelity_campaign import MultiFidelityEvaluator, get_conservative_bounds


def test_cluster_hf_failure_falls_back_to_local(monkeypatch):
    bounds = get_conservative_bounds(n_params=9)
    x = np.array([(lo + hi) / 2.0 for lo, hi in bounds], dtype=float)

    evaluator = MultiFidelityEvaluator.__new__(MultiFidelityEvaluator)
    evaluator.target_area = 0.3
    evaluator.of_runs_dir = Path("results/of_runs")
    evaluator.n_cores = 4
    evaluator.mesh_settings = {}
    evaluator.solver_settings = {"end_time": 500}
    evaluator.mesh_config = None
    evaluator.execution_mode = "cluster"
    evaluator.cluster_config = {"hostname": "example", "username": "user", "remote_base_dir": "/tmp"}

    calls = []

    def fake_cluster_run(wing, actual_area, xfoil_stall_aoa):
        calls.append("cluster")
        return None

    def fake_local_run(wing, actual_area, xfoil_stall_aoa):
        calls.append("local")
        return [
            (0.0, 0.9, 0.02, 0.0),
            (5.0, 1.4, 0.03, 0.0),
            (10.0, 1.6, 0.04, 0.0),
            (12.0, 1.5, 0.05, 0.0),
        ]

    monkeypatch.setattr(evaluator, "run_adaptive_polar_cfd", fake_cluster_run)
    monkeypatch.setattr(evaluator, "_run_adaptive_polar_cfd_local", fake_local_run)

    result = evaluator.evaluate(x, 2)

    assert result is not None
    assert result["CLmax"] == 1.5
    assert calls == ["cluster", "local"]
