import os
import sys
import numpy as np
from pathlib import Path

# Add project root to sys.path
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(root_dir)
sys.path.append(os.path.join(root_dir, 'modules'))

from multi_fidelity_campaign import MultiFidelityCampaign, FIDELITY_LOW, FIDELITY_HIGH
from CFD_machine_learning import WingOptimizer

class MockEvaluator:
    def __init__(self, target_area=0.3):
        self.target_area = target_area
    def evaluate(self, X, fidelity):
        # Deterministic dummy result
        return {
            "CLmax": float(np.sum(X) * (1.0 if fidelity == FIDELITY_LOW else 1.2)),
            "L_D_max": float(np.mean(X) * 20.0),
            "alpha_stall": 12.0,
            "CL0": 0.1,
            "Cm_cruise": -0.05
        }

def test_checkpoint_consistency():
    seed = int(os.environ.get("CHECKPOINT_TEST_SEED", "42"))
    np.random.seed(seed)
    n_params = 9
    param_bounds = [(0.0, 1.0)] * n_params
    param_names = [f"p{i}" for i in range(n_params)]
    
    # 1. Setup original campaign
    opt1 = WingOptimizer(param_bounds, param_names)
    eval1 = MockEvaluator()
    campaign1 = MultiFidelityCampaign(opt1, eval1, n_hf_total=10, 
                                     param_bounds=param_bounds, 
                                     param_names=param_names,
                                     campaign_id="test_resume_unit")
    
    # Add some initial data
    for _ in range(3):
        x = np.random.rand(n_params)
        res = eval1.evaluate(x, FIDELITY_LOW)
        opt1.add_observations(x.reshape(1, -1), {k: np.array([v]) for k, v in res.items()}, fidelity=FIDELITY_LOW)
    
    # Add one valid high-fidelity observation directly; this checkpoint fixture
    # intentionally exercises resume state without invoking OpenFOAM or geometry generation.
    hf_x = np.full(n_params, 0.25)
    res_h = eval1.evaluate(hf_x, FIDELITY_HIGH)
    opt1.add_observations(
        hf_x.reshape(1, -1),
        {k: np.array([v]) for k, v in res_h.items()},
        fidelity=FIDELITY_HIGH,
    )
    campaign1.n_hf_completed = 1
    
    # Get the state before save
    xi_before = campaign1.get_current_xi()
    next_x_orig = opt1.suggest_next_sample(method="EI", xi=xi_before)
    
    # 2. Save Checkpoint
    campaign1.record_failed_hf_x(np.full(n_params, 0.5))
    checkpoint_path = campaign1.save_checkpoint()
    assert checkpoint_path is not None
    assert os.path.exists(checkpoint_path)
    
    # 3. Create fresh campaign and load
    opt2 = WingOptimizer(param_bounds, param_names)
    eval2 = MockEvaluator()
    campaign2 = MultiFidelityCampaign(opt2, eval2, n_hf_total=10,
                                     param_bounds=param_bounds,
                                     param_names=param_names)
    
    campaign2.load_checkpoint(checkpoint_path)
    assert len(campaign2.failed_X) == 1
    
    # 4. Verifications
    assert campaign2.campaign_id == campaign1.campaign_id
    assert campaign2.n_hf_completed == campaign1.n_hf_completed
    assert len(opt2._observations) == len(opt1._observations)
    
    xi_after = campaign2.get_current_xi()
    assert abs(xi_after - xi_before) < 1e-7
    
    # CRITICAL: Acquisition consistency
    # (Using same seed for suggest_next_sample if it was internal, but we use differential_evolution with fixed seed=0)
    next_x_resumed = opt2.suggest_next_sample(method="EI", xi=xi_after)
    
    np.testing.assert_allclose(next_x_resumed, next_x_orig, rtol=1e-5, atol=0)
    print("\n[SUCCESS] Resumed campaign produced identical next sample suggestion.")

if __name__ == "__main__":
    try:
        test_checkpoint_consistency()
        print("Test passed!")
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
