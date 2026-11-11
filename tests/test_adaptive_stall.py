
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
    
    @patch('multi_fidelity_campaign.OpenFOAMRunner')
    @patch('multi_fidelity_campaign.AVLRunner')
    @patch('multi_fidelity_campaign.wing_to_stl')
    def test_adaptive_loop_extension(self, mock_stl, MockAVL, MockOF):
        """
        Verify that if the first 3 points are monotonic, 
        the evaluator extends the search up to 5 points.
        """
        
        # Mock AVL to return a stall at 14.0
        mock_avl = MockAVL.return_value
        mock_avl.analyze.return_value = {
            'polar': {
                'alpha': [0, 2, 4, 6, 8, 10, 12, 14, 16, 18],
                'cl': [0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.4, 1.35, 1.25]
            },
            'CLmax': 1.4,
            'L_D_max': 15.0
        }
        
        # Mock OpenFOAM Runner
        mock_of = MockOF.return_value
        
        # Helper: Stall exactly at the target 14.5
        def mock_run_sweep_stall_at_14_5(aoa_list, **kwargs):
            results = {}
            for a in aoa_list:
                if a <= 13.0:
                    results[a] = {'cl': 1.3, 'cd': 0.02, 'cm': 0.0}
                elif a <= 14.5:
                    results[a] = {'cl': 1.2, 'cd': 0.02, 'cm': 0.0} # Stall at 14.5
                else:
                    results[a] = {'cl': 1.0, 'cd': 0.1, 'cm': 0.0}
            return results
        
        mock_of.run_sweep.side_effect = mock_run_sweep_stall_at_14_5
        
        evaluator = MultiFidelityEvaluator(target_area=0.3)
        evaluator.alpha_correction = -0.5 # 14.0 - (-0.5) = 14.5
        
        # Design vector
        X = np.array([0.8, 0.6, -3.0, 5.0, 0.12, 0.02, 0.4, 0.12, 0.02])
        
        results = evaluator.evaluate(X, FIDELITY_HIGH)
        
        # 1. Verify Bracket Start (14.5 - 1.5 = 13.0)
        first_batch = mock_of.run_sweep.call_args_list[0][1]['aoa_list']
        self.assertEqual(first_batch[0], 13.0) 
        self.assertEqual(first_batch[1], 14.5)
        
        # 2. Verify Stall Detection
        self.assertEqual(results['alpha_stall'], 14.5)
        print("Adaptive stall loop test passed!")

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
