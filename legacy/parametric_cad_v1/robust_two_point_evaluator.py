"""
Robust CFD Evaluation with Two-Point CLmax Estimation

Combines:
1. Geometry validation (reject invalid wings)
2. Two-point method (accurate CLmax from 2 alphas instead of 1)
"""

import numpy as np
from geometry_validation import GeometryValidator
from two_point_method import TwoPointCLmaxEstimator


class RobustTwoPointEvaluator:
    """
    CFD evaluator with validation + two-point CLmax estimation
    """
    
    def __init__(self, cfd_function_single_alpha, param_bounds, 
                 max_retries=10, use_two_point=True):
        """
        Args:
            cfd_function_single_alpha: CFD function that runs at ONE alpha
                                      Signature: (wing, alpha, flow_conditions) -> {CL, CD, Cm}
            param_bounds: Parameter bounds
            max_retries: Retries for invalid geometries
            use_two_point: If True, use two-point method; if False, single alpha
        """
        self.cfd_single_alpha = cfd_function_single_alpha
        self.param_bounds = param_bounds
        self.max_retries = max_retries
        self.use_two_point = use_two_point
        
        self.validator = GeometryValidator()
        
        if use_two_point:
            self.clmax_estimator = TwoPointCLmaxEstimator(
                alpha_low=0.0,
                alpha_high=5.0
            )
        
        # Statistics
        self.total_evaluations = 0
        self.rejected_geometries = 0
        self.rejection_reasons = {}
    
    def evaluate_with_validation(self, params, wing_class, flow_conditions=None):
        """
        Evaluate parameters with validation and two-point method
        
        Args:
            params: Parameter vector
            wing_class: ParametricWing class
            flow_conditions: Base flow conditions (velocity, rho, nu)
        
        Returns:
            dict: Results (CLmax, L_D_max, etc.)
            np.array: Validated parameters
        """
        if flow_conditions is None:
            flow_conditions = {
                'velocity': 50.0,
                'rho': 1.225,
                'nu': 1.5e-5
            }
        
        self.total_evaluations += 1
        
        # Try to create valid geometry
        for attempt in range(self.max_retries):
            wing = wing_class()
            
            try:
                # Repair parameters
                params_repaired = self.validator.repair_parameter_vector(
                    params, self.param_bounds
                )
                
                # Create wing
                wing.from_parameter_vector(params_repaired)
                
                # Force airfoil constraints
                wing.airfoil_root = self.validator.enforce_airfoil_constraints(
                    wing.airfoil_root
                )
                wing.airfoil_tip = self.validator.enforce_airfoil_constraints(
                    wing.airfoil_tip
                )
                
                # Validate geometry
                is_valid = self._validate_complete_geometry(wing)
                
                if is_valid:
                    if attempt > 0:
                        print(f"    ✓ Valid geometry after {attempt + 1} attempts")
                    
                    # Run CFD with chosen method
                    params_final = wing.to_parameter_vector()
                    
                    if self.use_two_point:
                        result = self.clmax_estimator.estimate_clmax(
                            wing, self.cfd_single_alpha, flow_conditions
                        )
                    else:
                        # Single alpha evaluation
                        alpha_cruise = 5.0
                        cfd_result = self.cfd_single_alpha(
                            wing, alpha_cruise, flow_conditions
                        )
                        result = self._process_single_alpha_result(
                            cfd_result, wing, alpha_cruise
                        )
                    
                    return result, params_final
                
                else:
                    # Invalid - perturb and retry
                    if attempt == 0:
                        print(f"    ⚠ Invalid geometry, retrying...")
                    params = self._perturb_parameters(params_repaired, attempt)
            
            except Exception as e:
                print(f"    ⚠ Exception: {e}")
                params = self._perturb_parameters(params, attempt)
                continue
        
        # Failed to create valid geometry
        print(f"    ✗ Failed after {self.max_retries} attempts")
        penalty_result = self._get_penalty_result()
        safe_params = self._get_safe_default_parameters()
        
        return penalty_result, safe_params
    
    def _validate_complete_geometry(self, wing):
        """
        Validate all aspects of wing geometry
        
        SIMPLIFIED: Focus on what really matters - CST signs and planform
        
        Returns:
            bool: True if valid
        """
        # Check 1: CST coefficient signs (MOST IMPORTANT)
        is_valid_cst, msg_cst = self.validator.check_cst_signs(wing)
        if not is_valid_cst:
            self.rejected_geometries += 1
            self._record_rejection(f"CST: {msg_cst}")
            return False
        
        # Check 2: Planform
        is_valid_planform, msg = self.validator.validate_wing_planform(wing)
        if not is_valid_planform:
            self.rejected_geometries += 1
            self._record_rejection(f"Planform: {msg}")
            return False
        
        # Check 3: Airfoil coordinates (basic sanity only)
        try:
            x_root, y_root = wing.airfoil_root.compute_coords()
            is_valid_root, msg = self.validator.validate_airfoil(x_root, y_root)
            if not is_valid_root:
                self.rejected_geometries += 1
                self._record_rejection(f"Root geometry: {msg}")
                return False
            
            x_tip, y_tip = wing.airfoil_tip.compute_coords()
            is_valid_tip, msg = self.validator.validate_airfoil(x_tip, y_tip)
            if not is_valid_tip:
                self.rejected_geometries += 1
                self._record_rejection(f"Tip geometry: {msg}")
                return False
        except Exception as e:
            self.rejected_geometries += 1
            self._record_rejection(f"Coord generation failed: {str(e)}")
            return False
        
        return True
    
    def _record_rejection(self, reason):
        """Record rejection reason for statistics"""
        if reason not in self.rejection_reasons:
            self.rejection_reasons[reason] = 0
        self.rejection_reasons[reason] += 1
    
    def _process_single_alpha_result(self, cfd_result, wing, alpha):
        """
        Process single-alpha CFD result into full performance metrics
        
        Args:
            cfd_result: Raw CFD output {CL, CD, Cm}
            wing: ParametricWing
            alpha: Angle of attack used
        
        Returns:
            dict: Full performance metrics
        """
        CL = cfd_result['CL']
        CD = cfd_result['CD']
        Cm = cfd_result.get('Cm', -0.05)
        
        # Estimate CL_alpha from single point (rough)
        CL_alpha = CL / np.radians(alpha) if alpha > 1.0 else 0.1
        CL0 = CL - CL_alpha * np.radians(alpha)
        
        # Rough CLmax estimate
        alpha_stall = 14.0 - 0.1 * wing.sweep_LE
        CLmax = CL0 + CL_alpha * np.radians(alpha_stall)
        CLmax = np.clip(CLmax, 0.8, 2.0)
        
        # L/D
        LD = CL / CD if CD > 0.001 else 0.0
        
        return {
            'CLmax': float(CLmax),
            'L_D_max': float(LD),
            'alpha_stall': float(alpha_stall),
            'CL0': float(CL0),
            'Cm_cruise': float(Cm),
            'CL_cruise': float(CL),
            'CD_cruise': float(CD),
            'failed': False
        }
    
    def _perturb_parameters(self, params, attempt):
        """Intelligently perturb parameters to escape invalid region"""
        params_new = params.copy()
        
        noise_scale = 0.05 * (1 + attempt * 0.5)
        
        for i, (lower, upper) in enumerate(self.param_bounds):
            range_i = upper - lower
            noise = np.random.normal(0, noise_scale * range_i)
            params_new[i] = np.clip(params[i] + noise, lower, upper)
        
        # Force CST signs aggressively
        # Upper (7-12, 19-24)
        for i in list(range(7, 13)) + list(range(19, 25)):
            params_new[i] = max(abs(params_new[i]), 0.1)
        
        # Lower (13-18, 25-30)
        for i in list(range(13, 19)) + list(range(25, 31)):
            params_new[i] = min(-abs(params_new[i]), -0.1)
        
        return params_new
    
    def _get_penalty_result(self):
        """Return penalty values for failed geometry"""
        return {
            'CLmax': 0.8,
            'L_D_max': 8.0,
            'alpha_stall': 10.0,
            'CL0': 0.1,
            'Cm_cruise': -0.05,
            'failed': True
        }
    
    def _get_safe_default_parameters(self):
        """Return safe default parameters"""
        safe_params = [
            10.0,   # span
            2.0,    # root_chord
            1.0,    # tip_chord
            20.0,   # sweep
            5.0,    # dihedral
            2.0,    # twist_root
            -2.0,   # twist_tip
        ]
        
        # Safe CST values
        safe_params.extend([0.20, 0.25, 0.25, 0.20, 0.15, 0.10])
        safe_params.extend([-0.12, -0.15, -0.18, -0.15, -0.12, -0.08])
        safe_params.extend([0.18, 0.22, 0.22, 0.18, 0.13, 0.08])
        safe_params.extend([-0.10, -0.13, -0.15, -0.13, -0.10, -0.06])
        
        return np.array(safe_params)
    
    def print_statistics(self):
        """Print evaluation statistics"""
        print("\n" + "="*70)
        print("CFD EVALUATION STATISTICS")
        print("="*70)
        print(f"Method:                {'Two-point' if self.use_two_point else 'Single-point'}")
        print(f"Total evaluations:     {self.total_evaluations}")
        print(f"Rejected geometries:   {self.rejected_geometries}")
        
        if self.total_evaluations > 0:
            success_rate = (1 - self.rejected_geometries/self.total_evaluations)*100
            print(f"Success rate:          {success_rate:.1f}%")
        
        if self.use_two_point:
            cfd_runs_per_eval = 2
        else:
            cfd_runs_per_eval = 1
        
        print(f"CFD runs per design:   {cfd_runs_per_eval}")
        print(f"Total CFD runs:        {self.total_evaluations * cfd_runs_per_eval}")
        
        if self.rejection_reasons:
            print("\nRejection reasons:")
            for reason, count in sorted(self.rejection_reasons.items(), 
                                       key=lambda x: x[1], reverse=True):
                print(f"  • {reason}: {count} times")


# Convenience function for creating mock CFD with two-point support
def create_mock_cfd_two_point():
    """
    Create a mock CFD function compatible with two-point method
    
    Returns:
        callable: mock_cfd(wing, alpha, flow_conditions) -> {CL, CD, Cm}
    """
    def mock_cfd(wing, alpha, flow_conditions):
        """
        Mock CFD with realistic lift-drag physics
        """
        # 2D lift curve slope
        CL_alpha_2d = 2 * np.pi / 57.3
        
        # 3D effects
        AR = wing.aspect_ratio
        e = 0.85
        CL_alpha_3d = CL_alpha_2d / (1 + CL_alpha_2d / (np.pi * e * AR))
        
        # Sweep effect
        sweep_rad = np.radians(wing.sweep_LE)
        CL_alpha_3d *= np.cos(sweep_rad)**2
        
        # Camber from airfoil
        avg_upper = np.mean(wing.airfoil_root.w_upper)
        avg_lower = np.mean(wing.airfoil_root.w_lower)
        camber = (avg_upper + avg_lower) / 2
        CL0 = 1.5 * np.clip(camber, -0.1, 0.1)
        
        # CL at alpha
        alpha_rad = np.radians(alpha)
        CL = CL0 + CL_alpha_3d * alpha_rad
        
        # Drag
        thickness = np.clip(avg_upper - avg_lower, 0.08, 0.20)
        CD0 = 0.012 + 0.05 * (thickness - 0.12)**2  # Profile drag
        k = 1 / (np.pi * e * AR)  # Induced drag factor
        CD = CD0 + k * CL**2
        
        # Pitching moment
        Cm = -0.05 - 0.3 * camber
        
        return {
            'CL': float(CL),
            'CD': float(CD),
            'Cm': float(Cm),
            'failed': False
        }
    
    return mock_cfd


# Example usage
if __name__ == "__main__":
    from parametric_CAD_baseline import ParametricWing
    from geometry_validation import constrained_parameter_bounds
    
    print("="*70)
    print("Testing Two-Point Method with Geometry Validation")
    print("="*70)
    
    # Create mock CFD
    mock_cfd = create_mock_cfd_two_point()
    
    # Create evaluator
    param_bounds = constrained_parameter_bounds()
    
    evaluator = RobustTwoPointEvaluator(
        cfd_function_single_alpha=mock_cfd,
        param_bounds=param_bounds,
        use_two_point=True
    )
    
    # Test on example design
    test_params = np.array([
        10.0,   # span
        2.0,    # root
        1.0,    # tip
        25.0,   # sweep
        5.0,    # dihedral
        2.0,    # twist_root
        -2.0,   # twist_tip
        0.20, 0.25, 0.25, 0.20, 0.15, 0.10,   # root upper
        -0.12, -0.15, -0.18, -0.15, -0.12, -0.08,  # root lower
        0.18, 0.22, 0.22, 0.18, 0.13, 0.08,   # tip upper
        -0.10, -0.13, -0.15, -0.13, -0.10, -0.06   # tip lower
    ])
    
    result, params_valid = evaluator.evaluate_with_validation(
        test_params, ParametricWing
    )
    
    print("\n" + "="*70)
    print("Results:")
    print("="*70)
    for key, value in result.items():
        if isinstance(value, (int, float)):
            print(f"  {key:15s}: {value:.4f}")
    
    evaluator.print_statistics()
