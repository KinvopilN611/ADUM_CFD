import numpy as np

from modules.CFD_machine_learning import CoKrigingSurrogate
from modules.surrogate_guard import select_surrogate


def build_model(low, high):
    x_low = np.linspace(0.0, 1.0, 31).reshape(-1, 1)
    x_high = np.linspace(0.05, 0.95, len(high)).reshape(-1, 1)
    model = CoKrigingSurrogate("L_D_max")
    model.RHO_GRID_N = 6
    model.gp_low.n_restarts_optimizer = 0
    model.gp_delta.n_restarts_optimizer = 0
    model.add_low_fidelity(x_low, low(x_low[:, 0]))
    model.add_high_fidelity(x_high, np.asarray(high))
    model.fit()
    return model


def test_guard_uses_hf_only_at_gate():
    x = np.linspace(0.05, 0.95, 5)
    model = build_model(lambda z: np.sin(2 * np.pi * z), np.sin(2 * np.pi * x))
    _, decision = select_surrogate(model)
    assert decision.surrogate_used == "hf_only"
    assert decision.reason == "loo_training_below_cokriging_gate"
    assert decision.cokriging_loo_rmse is None


def test_guard_falls_back_when_lf_is_uninformative():
    x = np.linspace(0.05, 0.95, 8)
    model = build_model(lambda z: np.ones_like(z), np.sin(2 * np.pi * x))
    _, decision = select_surrogate(model)
    assert decision.surrogate_used == "hf_only"
    assert decision.cokriging_loo_rmse >= 0.95 * decision.hf_only_loo_rmse


def test_guard_keeps_strongly_correlated_lf():
    x = np.linspace(0.05, 0.95, 8)
    high = np.sin(2 * np.pi * x) + 0.02 * np.cos(8 * np.pi * x)
    model = build_model(lambda z: 0.6 * np.sin(2 * np.pi * z), high)
    _, decision = select_surrogate(model)
    assert decision.surrogate_used == "cokriging"
    assert decision.cokriging_loo_rmse < 0.95 * decision.hf_only_loo_rmse
