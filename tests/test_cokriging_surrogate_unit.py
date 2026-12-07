"""
test_cokriging_surrogate_unit.py
=================================
Unit tests for the updated CoKrigingSurrogate class.
Verifies: x_scaler fitting on full dataset, noise regularization,
joint rho optimization, prediction quality, and state serialization.
"""
import sys
import os
import numpy as np

# Add project root and modules to path
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(root_dir)
sys.path.append(os.path.join(root_dir, 'modules'))

from CFD_machine_learning import CoKrigingSurrogate

def _make_synthetic_data(n_low=20, n_high=5, seed=42):
    np.random.seed(seed)
    X_low = np.linspace(0, 5, n_low).reshape(-1, 1)
    y_low = np.sin(X_low).ravel()
    X_high = np.linspace(0.5, 4.5, n_high).reshape(-1, 1)
    y_high = 2.5 * np.sin(X_high).ravel() + 0.1 * np.cos(2 * X_high).ravel()
    return X_low, y_low, X_high, y_high


def test_rho_grid_density_and_synthetic_dataset_separation():
    """The coarse rho grid should no longer be the final estimator for rho."""
    assert CoKrigingSurrogate.RHO_GRID_N >= 200, (
        f"Expected a dense enough rho grid seed (>=200), got {CoKrigingSurrogate.RHO_GRID_N}"
    )

    np.random.seed(0)
    X_low = np.linspace(0, 5, 30).reshape(-1, 1)
    y_low = np.sin(X_low).ravel()
    X_high = np.linspace(0.5, 4.5, 8).reshape(-1, 1)
    y_high_a = 0.9 * np.sin(X_high).ravel() + 0.05 * np.cos(2 * X_high).ravel()
    y_high_b = 1.8 * np.sin(X_high).ravel() + 0.05 * np.cos(2 * X_high).ravel()

    s_a = CoKrigingSurrogate("dataset_A")
    s_b = CoKrigingSurrogate("dataset_B")
    s_a.add_low_fidelity(X_low, y_low)
    s_b.add_low_fidelity(X_low, y_low)
    s_a.add_high_fidelity(X_high, y_high_a)
    s_b.add_high_fidelity(X_high, y_high_b)

    s_a.fit()
    s_b.fit()

    assert np.isfinite(s_a.rho) and np.isfinite(s_b.rho), "rho must remain finite for real HF fits"
    assert not np.isclose(s_a.rho, s_b.rho, rtol=1e-3, atol=1e-6), (
        f"rho should distinguish different HF datasets: {s_a.rho} vs {s_b.rho}"
    )


def test_min_hf_cokriging_threshold():
    """Verify co-kriging is bypassed below MIN_HF_FOR_COKRIGING and active at/above it."""
    print("\n--- Testing MIN_HF_FOR_COKRIGING threshold ---")
    X_low, y_low, _, _ = _make_synthetic_data(n_low=20, n_high=5)
    X_test = np.array([[1.0], [2.5], [4.0]])

    for n_high in range(0, 5):
        _, _, X_high, y_high = _make_synthetic_data(n_low=20, n_high=max(n_high, 1))
        if n_high == 0:
            X_high, y_high = None, None

        surrogate = CoKrigingSurrogate(metric_name="threshold_test")
        surrogate.add_low_fidelity(X_low, y_low)
        if n_high > 0:
            surrogate.add_high_fidelity(X_high[:n_high], y_high[:n_high])
        surrogate.fit()

        assert not surrogate.cokriging_active, (
            f"FAIL: n_high={n_high} should have cokriging_active=False, got True"
        )
        assert surrogate.rho == 1.0, f"FAIL: n_high={n_high} should have rho=1.0"
        assert surrogate.gp_delta is None, f"FAIL: n_high={n_high} should have gp_delta=None"

        mu, std = surrogate.predict(X_test, return_std=True)
        mu_low_only, std_low_only = surrogate.gp_low.predict(
            surrogate.x_scaler.transform(X_test), return_std=True
        )
        mu_low_only = surrogate.y_scaler_low.inverse_transform(
            mu_low_only.reshape(-1, 1)
        ).ravel()
        std_low_only = std_low_only * surrogate.y_scaler_low.scale_[0]

        assert np.allclose(mu, mu_low_only, atol=1e-6), (
            f"FAIL: n_high={n_high} predict mu should equal mu_low"
        )

        if n_high > 0:
            expected_inflation = 1.0 + (CoKrigingSurrogate.MIN_HF_FOR_COKRIGING - n_high) / CoKrigingSurrogate.MIN_HF_FOR_COKRIGING
        else:
            expected_inflation = 1.5
        assert np.allclose(std, std_low_only * expected_inflation, atol=1e-6), (
            f"FAIL: n_high={n_high} std inflation mismatch "
            f"(expected factor {expected_inflation:.4f})"
        )
        print(f"[OK] n_high={n_high}: cokriging inactive, mu_low + inflated sigma verified.")

    # n_high >= MIN_HF_FOR_COKRIGING: full co-kriging
    for n_high in [5, 8]:
        _, _, X_high, y_high = _make_synthetic_data(n_low=20, n_high=n_high)
        surrogate = CoKrigingSurrogate(metric_name="threshold_test")
        surrogate.add_low_fidelity(X_low, y_low)
        surrogate.add_high_fidelity(X_high, y_high)
        surrogate.fit()

        assert surrogate.cokriging_active, (
            f"FAIL: n_high={n_high} should have cokriging_active=True"
        )
        assert surrogate.gp_delta is not None, f"FAIL: n_high={n_high} gp_delta should exist"

        diag = surrogate.get_diagnostics()
        assert diag["n_high"] == n_high
        assert diag["cokriging_active"] is True
        assert diag["residual_variance"] is not None
        print(f"[OK] n_high={n_high}: cokriging active, rho={surrogate.rho:.4f}, "
              f"residual_var={diag['residual_variance']:.6f}")

    print("[OK] MIN_HF_FOR_COKRIGING threshold tests passed.")


def run_unit_test():
    print("--- Running CoKrigingSurrogate Unit Test ---")

    # 1. Initialize surrogate
    surrogate = CoKrigingSurrogate(metric_name="test_metric")
    print("[OK] CoKrigingSurrogate initialized.")

    # 2. Generate synthetic data
    # True relationship: f_high(x) = 2.5 * f_low(x) + delta(x)
    # f_low(x) = sin(x), delta(x) = 0.1 * cos(2x)
    np.random.seed(42)
    X_low = np.linspace(0, 5, 20).reshape(-1, 1)
    y_low = np.sin(X_low).ravel()

    X_high = np.linspace(0.5, 4.5, 5).reshape(-1, 1)
    # True rho is 2.5
    y_high = 2.5 * np.sin(X_high).ravel() + 0.1 * np.cos(2 * X_high).ravel()

    # 3. Add observations
    surrogate.add_low_fidelity(X_low, y_low)
    surrogate.add_high_fidelity(X_high, y_high)
    print("[OK] Added low-fidelity and high-fidelity observations.")

    # 4. Fit surrogate
    print("Fitting surrogate (this may take a few seconds)...")
    surrogate.fit()
    print("[OK] Surrogate fit completed.")
    print(f"     Optimized rho: {surrogate.rho:.4f} (true rho = 2.5)")

    # Verify that rho is not the hardcoded 1.0 (should be somewhere close to 2.5)
    assert surrogate.rho != 1.0, "FAIL: rho was not optimized (still at default 1.0)"
    assert 0.5 <= surrogate.rho <= 10.0, f"FAIL: rho {surrogate.rho:.4f} is out of bounds [0.1, 10.0]"
    print("[OK] Verified optimized rho is within valid bounds and not the default 1.0.")

    # 5. x_scaler must have been fit on all data (not just low-fi)
    # The scaler should have seen n_low + n_high = 25 samples
    all_X = np.vstack([X_low, X_high])
    expected_mean = np.mean(all_X, axis=0)
    actual_mean = surrogate.x_scaler.mean_
    assert np.allclose(actual_mean, expected_mean, atol=1e-6), \
        f"FAIL: x_scaler was not fit on the full dataset. Expected mean={expected_mean}, got {actual_mean}"
    print("[OK] Verified x_scaler was fit on the union of LF + HF inputs.")

    # 6. Predict
    X_test = np.linspace(0.1, 4.9, 10).reshape(-1, 1)
    mu, std = surrogate.predict(X_test, return_std=True)
    print("[OK] Predictions generated.")
    print(f"     Prediction mean sample (first 3): {[round(v,4) for v in mu[:3].tolist()]}")
    print(f"     Prediction std sample  (first 3): {[round(v,4) for v in std[:3].tolist()]}")

    assert len(mu) == 10, f"FAIL: Expected 10 predictions, got {len(mu)}"
    assert len(std) == 10, f"FAIL: Expected 10 std values, got {len(std)}"
    assert np.all(std >= 0.0), "FAIL: Prediction uncertainty contains negative standard deviations."
    # With noise regularization (WhiteKernel + alpha=1e-6 on delta GP), std should be > 0
    assert np.all(std > 1e-9), "FAIL: Delta GP std is zero -- noise regularization may not be working."
    print("[OK] Verified predictions have correct dimensions and positive uncertainties (noise regularized).")

    # 7. State Serialization (get_state & set_state)
    state = surrogate.get_state()
    assert "rho" in state, "FAIL: State dict missing 'rho' key"
    assert "cokriging_active" in state, "FAIL: State dict missing 'cokriging_active' key"
    assert abs(state["rho"] - surrogate.rho) < 1e-10, "FAIL: Serialized rho doesn't match surrogate rho"
    assert state["cokriging_active"] == surrogate.cokriging_active
    print("[OK] State serialized. rho in checkpoint:", state["rho"])

    # 7b. get_diagnostics
    diag = surrogate.get_diagnostics()
    assert diag["n_high"] == 5
    assert diag["cokriging_active"] is True
    assert diag["residual_variance"] is not None
    print("[OK] get_diagnostics returns expected keys and values.")

    # 8. Restore into new surrogate and verify consistent predictions
    new_surrogate = CoKrigingSurrogate(metric_name="test_metric")
    new_surrogate.add_low_fidelity(X_low, y_low)
    new_surrogate.add_high_fidelity(X_high, y_high)
    new_surrogate.fit()
    new_surrogate.set_state(state)

    # Re-fit after restoring state (as the campaign does on checkpoint resume)
    new_surrogate.fit()
    mu_new, std_new = new_surrogate.predict(X_test, return_std=True)

    # After a re-fit the predictions should be consistent (within small tolerance)
    assert np.allclose(mu, mu_new, atol=1e-3), \
        f"FAIL: Restored surrogate predictions deviate from original by more than tolerance."
    print("[OK] Restored surrogate produces predictions consistent with original.")

    test_min_hf_cokriging_threshold()

    print("\n--- ALL TESTS PASSED SUCCESSFULLY! ---")


if __name__ == "__main__":
    try:
        run_unit_test()
    except AssertionError as ae:
        print(f"\nTEST FAILED: {ae}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    except Exception as e:
        print(f"\nUNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
