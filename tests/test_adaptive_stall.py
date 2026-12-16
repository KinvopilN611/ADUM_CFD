
import numpy as np
import sys
import os
import unittest
from unittest.mock import MagicMock, patch

# Add project root to sys.path
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(root_dir)

from multi_fidelity_campaign import MultiFidelityEvaluator, FIDELITY_HIGH
from lf_evaluator import LowFidelityEvaluator, XFoilConfig

class TestAdaptiveStall(unittest.TestCase):
    
    @patch('openfoam_runner.runner.OpenFOAMRunner')
    @patch('multi_fidelity_campaign.wing_to_stl')
    def test_fixed_aoa_loop(self, mock_stl, MockOF):
        """Verify the HF solve uses 4 deg and returns converged forces."""
        mock_stl.return_value = {"stl": "wing.stl"}
        mock_of = MockOF.return_value
        mock_of.run_sweep.return_value = {
            4.0: {"cl": 0.8, "cd": 0.04, "cm": -0.05, "converged": True}
        }
        evaluator = MultiFidelityEvaluator(
            target_area=0.3,
            execution_mode="local",
            compute_profile="local",
        )
        
        # Design vector
        X = np.array([0.8, 0.6, -3.0, 5.0, 0.12, 0.02, 0.4, 0.12, 0.02])
        
        results = evaluator.evaluate(X, FIDELITY_HIGH)
        
        self.assertIsNotNone(results)
        mock_of.run_sweep.assert_called_once()
        aoa_list = mock_of.run_sweep.call_args.kwargs["aoa_list"]
        self.assertEqual(aoa_list, [4.0])
        self.assertAlmostEqual(results["L_D_max"], 20.0)
        self.assertEqual(results["data_version"], "ld-at-4deg-v2-local-wf")
        print("Fixed-AoA objective test passed!")

    @patch('lf_evaluator.XFoilRunner')
    def test_low_fidelity_uses_configured_freestream_velocity(self, mock_xfoil_runner):
        wing = MagicMock()
        wing.airfoil_root = MagicMock(m=0.0, p=0.0, t=0.12)
        wing.airfoil_tip = MagicMock(m=0.0, p=0.0, t=0.12)

        root = MagicMock(converged=True, stall_detected=True, aoa_stall=12.0, cl_max=1.3)
        tip = MagicMock(converged=True, stall_detected=True, aoa_stall=11.0, cl_max=1.25)
        mock_xfoil_runner.return_value.run_naca_polar.side_effect = [root, tip]

        avl_runner = MagicMock()
        avl_runner.analyze.return_value = {
            'polar': {'alpha': [0.0, 5.0], 'cl': [0.2, 0.8], 'cd': [0.02, 0.04]},
            'CLmax': 0.8,
            'L_D_max': 20.0,
        }

        evaluator = LowFidelityEvaluator(avl_runner, XFoilConfig(binary_path='xfoil.exe', timeout_sec=1))
        evaluator.evaluate(wing, v_inf=21.5)

        self.assertEqual(avl_runner.analyze.call_args.kwargs['v_inf'], 21.5)

if __name__ == "__main__":
    unittest.main()
