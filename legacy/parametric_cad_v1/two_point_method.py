"""
Two-Point Method for CLmax Estimation

Runs CFD at two angles of attack to characterize the lift curve,
then extrapolates to estimate CLmax without running expensive alpha sweeps.
"""

import numpy as np


class TwoPointCLmaxEstimator:
    """
    Estimates CLmax from two CFD evaluations at different alphas
    """
    
    def __init__(self, alpha_low=0.0, alpha_high=5.0):
        """
        Args:
            alpha_low: Low angle of attack (degrees) - near zero lift
            alpha_high: High angle of attack (degrees) - cruise condition
        """
        self.alpha_low = alpha_low
        self.alpha_high = alpha_high
    
    def estimate_clmax(self, wing, cfd_function, flow_conditions):
        """
        Run two CFD simulations and estimate CLmax
        
        Args:
            wing: ParametricWing object
            cfd_function: Function that runs CFD at given alpha
                         Should accept (wing, alpha, flow_conditions)
                         Should return {'CL': float, 'CD': float, 'Cm': float}
            flow_conditions: Base conditions (velocity, rho, nu)
        
        Returns:
            dict: Complete aerodynamic characterization
        """
        print(f"  Two-point CLmax estimation (α={self.alpha_low}° and {self.alpha_high}°)")
        
        # Evaluate at low alpha
        result_low = cfd_function(wing, self.alpha_low, flow_conditions)
        CL_low = result_low['CL']
        CD_low = result_low['CD']
        Cm_low = result_low.get('Cm', -0.05)
        
        print(f"    α={self.alpha_low:4.1f}°: CL={CL_low:7.4f}, CD={CD_low:7.5f}")
        
        # Evaluate at high alpha  
        result_high = cfd_function(wing, self.alpha_high, flow_conditions)
        CL_high = result_high['CL']
        CD_high = result_high['CD']
        Cm_high = result_high.get('Cm', -0.05)
        
        print(f"    α={self.alpha_high:4.1f}°: CL={CL_high:7.4f}, CD={CD_high:7.5f}")
        
        # Calculate lift curve characteristics
        dCL_dalpha = (CL_high - CL_low) / (self.alpha_high - self.alpha_low)
        CL0 = CL_low - dCL_dalpha * self.alpha_low
        
        # Estimate stall angle based on wing geometry
        alpha_stall = self._estimate_stall_angle(wing, dCL_dalpha)
        
        # Estimate CLmax
        CLmax = self._estimate_clmax_from_curve(
            CL0, dCL_dalpha, alpha_stall, wing
        )
        
        # Find best L/D
        LD_low = CL_low / CD_low if CD_low > 0.001 else 0.0
        LD_high = CL_high / CD_high if CD_high > 0.001 else 0.0
        L_D_max = max(LD_low, LD_high)
        
        # If we have good data, estimate L/D at optimal CL
        if LD_low > 5 and LD_high > 5:
            L_D_max = self._estimate_best_LD(CL_low, CD_low, CL_high, CD_high)
        
        print(f"    Lift curve slope: {dCL_dalpha:.4f} /deg")
        print(f"    CL0:              {CL0:.4f}")
        print(f"    α_stall (est):    {alpha_stall:.1f}°")
        print(f"    CLmax (est):      {CLmax:.4f}")
        print(f"    L/D_max (est):    {L_D_max:.2f}")
        
        return {
            'CLmax': float(CLmax),
            'L_D_max': float(L_D_max),
            'alpha_stall': float(alpha_stall),
            'CL0': float(CL0),
            'Cm_cruise': float(Cm_high),
            'CL_alpha': float(dCL_dalpha),
            'CL_cruise': float(CL_high),
            'CD_cruise': float(CD_high),
            'alpha_cruise': float(self.alpha_high),
            'failed': False
        }
    
    def _estimate_stall_angle(self, wing, dCL_dalpha):
        """
        Estimate stall angle from wing geometry
        
        Based on empirical correlations:
        - Base stall angle ~14° for typical wings
        - Sweep reduces stall angle (~0.1° per degree sweep)
        - Higher AR slightly increases stall angle
        - Thicker airfoils tend to stall earlier
        
        Args:
            wing: ParametricWing object
            dCL_dalpha: Lift curve slope (per degree)
        
        Returns:
            float: Estimated stall angle (degrees)
        """
        # Base stall angle
        alpha_stall_base = 14.0
        
        # Sweep effect (forward sweep reduces stall angle)
        sweep_rad = np.radians(wing.sweep_LE)
        sweep_effect = -0.10 * wing.sweep_LE  # ~-0.1° per degree of sweep
        
        # Aspect ratio effect (higher AR → slightly later stall)
        ar_effect = 0.15 * (wing.aspect_ratio - 8.0)
        ar_effect = np.clip(ar_effect, -2.0, 2.0)
        
        # Taper effect (extreme taper can cause tip stall)
        taper = wing.taper_ratio
        if taper < 0.3:
            taper_effect = -1.0  # Very tapered wings stall earlier
        elif taper > 0.8:
            taper_effect = -0.5  # Nearly rectangular also problematic
        else:
            taper_effect = 0.0
        
        # Lift curve slope effect (lower slope often means earlier stall)
        # Typical CL_alpha is ~0.1 per degree for 3D wings
        if dCL_dalpha < 0.08:
            slope_effect = -1.0  # Low slope indicates issues
        else:
            slope_effect = 0.0
        
        alpha_stall = (alpha_stall_base + sweep_effect + ar_effect + 
                      taper_effect + slope_effect)
        
        # Physical bounds
        alpha_stall = np.clip(alpha_stall, 8.0, 18.0)
        
        return alpha_stall
    
    def _estimate_clmax_from_curve(self, CL0, dCL_dalpha, alpha_stall, wing):
        """
        Estimate CLmax from linear lift curve with non-linear corrections
        
        Args:
            CL0: Zero-lift coefficient
            dCL_dalpha: Lift curve slope (per degree)
            alpha_stall: Estimated stall angle
            wing: ParametricWing object
        
        Returns:
            float: Estimated CLmax
        """
        # Linear extrapolation
        CLmax_linear = CL0 + dCL_dalpha * alpha_stall
        
        # Non-linear correction factor
        # Real wings don't follow linear CL-alpha all the way to stall
        # Typically reach 90-95% of linear prediction
        
        # Factor depends on wing characteristics:
        ar = wing.aspect_ratio
        sweep = wing.sweep_LE
        
        # Lower AR wings tend to have smoother stall
        if ar < 6:
            nonlinear_factor = 0.90
        elif ar < 10:
            nonlinear_factor = 0.93
        else:
            nonlinear_factor = 0.95
        
        # Swept wings have more gradual stall
        if sweep > 25:
            nonlinear_factor += 0.02
        
        CLmax = nonlinear_factor * CLmax_linear
        
        # Physical bounds (clean wing, no flaps)
        CLmax = np.clip(CLmax, 0.7, 2.0)
        
        return CLmax
    
    def _estimate_best_LD(self, CL1, CD1, CL2, CD2):
        """
        Estimate maximum L/D from two data points using parabolic drag polar
        
        Assumes: CD = CD0 + k*CL^2
        
        Args:
            CL1, CD1: First data point
            CL2, CD2: Second data point
        
        Returns:
            float: Estimated L/D_max
        """
        # Fit parabolic drag polar from two points
        # CD = CD0 + k*CL^2
        
        # Solve for CD0 and k
        A = np.array([
            [1, CL1**2],
            [1, CL2**2]
        ])
        b = np.array([CD1, CD2])
        
        try:
            coeffs = np.linalg.solve(A, b)
            CD0 = coeffs[0]
            k = coeffs[1]
            
            # Optimal CL for maximum L/D
            CL_opt = np.sqrt(CD0 / k) if k > 0 else CL2
            CL_opt = np.clip(CL_opt, 0.3, 1.5)
            
            # L/D at optimal CL
            CD_opt = CD0 + k * CL_opt**2
            LD_max = CL_opt / CD_opt if CD_opt > 0.001 else 0.0
            
            # Sanity check
            if LD_max < 5 or LD_max > 50:
                # Fit failed, use measured max
                LD_max = max(CL1/CD1, CL2/CD2)
        
        except np.linalg.LinAlgError:
            # Singular matrix, points are too similar
            LD_max = max(CL1/CD1, CL2/CD2)
        
        return LD_max


def create_two_point_cfd_wrapper(openfoam_evaluator):
    """
    Create a CFD function compatible with TwoPointCLmaxEstimator
    
    Args:
        openfoam_evaluator: OpenFOAMCFDEvaluator instance
    
    Returns:
        callable: CFD function that accepts (wing, alpha, flow_conditions)
    """
    def cfd_at_alpha(wing, alpha, flow_conditions):
        """
        Run CFD at specific alpha
        
        Args:
            wing: ParametricWing
            alpha: Angle of attack (degrees)
            flow_conditions: Dict with velocity, rho, nu
        
        Returns:
            dict: CL, CD, Cm
        """
        conditions = flow_conditions.copy()
        conditions['alpha'] = alpha
        
        # Use the single-alpha evaluation method
        result = openfoam_evaluator._evaluate_single_alpha(wing, conditions)
        
        return result
    
    return cfd_at_alpha


# Example usage in your optimization
if __name__ == "__main__":
    from parametric_CAD_baseline import ParametricWing
    
    # Create wing
    wing = ParametricWing()
    wing.span = 10.0
    wing.root_chord = 2.0
    wing.tip_chord = 1.0
    
    # Mock CFD function for testing
    def mock_cfd(wing, alpha, flow_conditions):
        """Mock CFD that returns realistic CL-alpha"""
        # Linear region
        CL_alpha_2d = 2 * np.pi / 57.3  # 2D lift curve slope
        AR = wing.aspect_ratio
        e = 0.85  # Oswald efficiency
        
        # 3D lift curve slope
        CL_alpha_3d = CL_alpha_2d / (1 + CL_alpha_2d / (np.pi * e * AR))
        
        # Account for sweep
        sweep_rad = np.radians(wing.sweep_LE)
        CL_alpha_3d *= np.cos(sweep_rad)
        
        # CL at alpha
        CL0 = 0.15  # Some camber
        alpha_rad = np.radians(alpha)
        CL = CL0 + CL_alpha_3d * alpha_rad
        
        # Drag
        CD0 = 0.015
        k = 1 / (np.pi * e * AR)
        CD = CD0 + k * CL**2
        
        return {
            'CL': float(CL),
            'CD': float(CD),
            'Cm': -0.05
        }
    
    # Run two-point estimation
    estimator = TwoPointCLmaxEstimator(alpha_low=0.0, alpha_high=5.0)
    
    flow_conditions = {
        'velocity': 50.0,
        'rho': 1.225,
        'nu': 1.5e-5
    }
    
    results = estimator.estimate_clmax(wing, mock_cfd, flow_conditions)
    
    print("\n" + "="*50)
    print("Results:")
    for key, value in results.items():
        if isinstance(value, float):
            print(f"  {key:15s}: {value:.4f}")
