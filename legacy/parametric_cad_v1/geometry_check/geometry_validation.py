"""
Geometry Validation and Constraint Module

Prevents invalid wing geometries (inverted airfoils, negative areas, etc.)
"""

import numpy as np
import warnings


class GeometryValidator:
    """
    Validates and fixes wing geometry parameters
    """
    
    @staticmethod
    def validate_airfoil(x_coords, y_coords):
        """
        Check if airfoil is physically valid
        
        Returns:
            bool: True if valid, False if invalid
            str: Error message if invalid
        """
        # Check 1: Airfoil should be closed (TE -> LE -> TE)
        if len(x_coords) < 10:
            return False, "Too few points"
        
        # Check 2: Leading edge should be at minimum x
        le_idx = np.argmin(x_coords)
        if le_idx < 2 or le_idx > len(x_coords) - 3:
            return False, "Leading edge not in middle of point sequence"
        
        # Check 3: Upper surface should be above lower surface
        # Split at LE
        upper_y = y_coords[:le_idx+1]
        lower_y = y_coords[le_idx:]
        
        # At mid-chord, upper should be above lower
        mid_idx = len(upper_y) // 2
        if len(upper_y) > 0 and len(lower_y) > 0:
            if np.mean(upper_y) < np.mean(lower_y):
                return False, "Airfoil is inverted (upper surface below lower)"
        
        # Check 4: No self-intersections (basic check)
        if np.any(np.diff(x_coords[:le_idx]) > 0):  # Upper surface should decrease in x
            return False, "Upper surface goes forward (self-intersection likely)"
        
        if np.any(np.diff(x_coords[le_idx:]) < 0):  # Lower surface should increase in x
            return False, "Lower surface goes backward (self-intersection likely)"
        
        # Check 5: Reasonable thickness (not too thin or too thick)
        max_thickness = np.max(upper_y) - np.min(lower_y)
        if max_thickness < 0.01:
            return False, f"Airfoil too thin: {max_thickness:.4f}"
        if max_thickness > 0.40:
            return False, f"Airfoil too thick: {max_thickness:.4f}"
        
        return True, "Valid"
    
    @staticmethod
    def validate_wing_planform(wing):
        """
        Check if wing planform is physically valid
        
        Args:
            wing: ParametricWing object
        
        Returns:
            bool: True if valid
            str: Error message if invalid
        """
        # Check 1: Positive dimensions
        if wing.span <= 0:
            return False, f"Negative/zero span: {wing.span}"
        if wing.root_chord <= 0:
            return False, f"Negative/zero root chord: {wing.root_chord}"
        if wing.tip_chord <= 0:
            return False, f"Negative/zero tip chord: {wing.tip_chord}"
        
        # Check 2: Taper ratio in reasonable range
        taper = wing.taper_ratio
        if taper < 0.2 or taper > 1.5:
            return False, f"Unrealistic taper ratio: {taper:.3f} (should be 0.2-1.5)"
        
        # Check 3: Aspect ratio in reasonable range
        AR = wing.aspect_ratio
        if AR < 3 or AR > 30:
            return False, f"Unrealistic aspect ratio: {AR:.2f} (should be 3-30)"
        
        # Check 4: Sweep angle reasonable
        if abs(wing.sweep_LE) > 70:
            return False, f"Excessive sweep angle: {wing.sweep_LE}° (should be -70 to 70)"
        
        # Check 5: Dihedral reasonable
        if abs(wing.dihedral) > 45:
            return False, f"Excessive dihedral: {wing.dihedral}° (should be -45 to 45)"
        
        # Check 6: Area is positive
        if wing.area <= 0:
            return False, f"Negative/zero area: {wing.area}"
        
        return True, "Valid"
    
    @staticmethod
    def enforce_airfoil_constraints(cst_airfoil):
        """
        Modify CST parameters to ensure valid airfoil
        
        Args:
            cst_airfoil: CSTAirfoil object
        
        Returns:
            CSTAirfoil: Modified (valid) airfoil
        """
        # Constraint 1: Upper surface coefficients should be positive
        # (creates camber upward)
        cst_airfoil.w_upper = np.clip(cst_airfoil.w_upper, 0.01, 0.5)
        
        # Constraint 2: Lower surface coefficients should be negative
        # (creates camber downward)
        cst_airfoil.w_lower = np.clip(cst_airfoil.w_lower, -0.5, -0.01)
        
        # Constraint 3: Leading edge sharpness parameter
        # N1 controls LE radius - keep in safe range
        cst_airfoil.N1 = np.clip(cst_airfoil.N1, 0.3, 0.7)
        
        # Constraint 4: Trailing edge sharpness
        # N2 controls TE - keep it sharp
        cst_airfoil.N2 = np.clip(cst_airfoil.N2, 0.8, 1.2)
        
        # Constraint 5: TE thickness should be very small
        cst_airfoil.dz_te = np.clip(cst_airfoil.dz_te, -0.01, 0.01)
        
        return cst_airfoil
    
    @staticmethod
    def repair_parameter_vector(params, param_bounds):
        """
        Fix parameter vector to be within valid ranges
        
        Args:
            params: Parameter vector
            param_bounds: List of (min, max) tuples
        
        Returns:
            np.array: Repaired parameters
        """
        params_fixed = np.array(params).copy()
        
        for i, (lower, upper) in enumerate(param_bounds):
            if params_fixed[i] < lower:
                params_fixed[i] = lower
            elif params_fixed[i] > upper:
                params_fixed[i] = upper
        
        # Additional constraint: Ensure upper CST coefficients are positive
        # Indices 7-12 are root upper surface
        # Indices 19-24 are tip upper surface
        for i in range(7, 13):
            if params_fixed[i] < 0:
                params_fixed[i] = abs(params_fixed[i])
        
        for i in range(19, 25):
            if params_fixed[i] < 0:
                params_fixed[i] = abs(params_fixed[i])
        
        # Ensure lower CST coefficients are negative
        # Indices 13-18 are root lower surface
        # Indices 25-30 are tip lower surface
        for i in range(13, 19):
            if params_fixed[i] > 0:
                params_fixed[i] = -abs(params_fixed[i])
        
        for i in range(25, 31):
            if params_fixed[i] > 0:
                params_fixed[i] = -abs(params_fixed[i])
        
        return params_fixed


def constrained_parameter_bounds():
    """
    Returns properly constrained parameter bounds that prevent invalid geometries
    
    Returns:
        list: Parameter bounds with physical constraints
    """
    param_bounds = [
        # Planform parameters
        (8.0, 12.0),      # span - reasonable for general aviation
        (1.6, 2.4),       # root_chord
        (0.8, 1.6),       # tip_chord (ensure taper > 0.3)
        (0.0, 40.0),      # sweep_LE (only forward sweep)
        (0.0, 15.0),      # dihedral (positive only for stability)
        (-2.0, 5.0),      # twist_root
        (-5.0, 2.0),      # twist_tip (washout typical)
    ]
    
    # CST parameters for root airfoil
    # Upper surface: POSITIVE values (creates lift)
    for _ in range(6): 
        param_bounds.append((0.05, 0.5))  # w_upper constrained positive
    
    # Lower surface: NEGATIVE values (creates undercamber)
    for _ in range(6): 
        param_bounds.append((-0.5, -0.05))  # w_lower constrained negative
    
    # CST parameters for tip airfoil  
    # Upper surface: POSITIVE
    for _ in range(6): 
        param_bounds.append((0.05, 0.5))
    
    # Lower surface: NEGATIVE
    for _ in range(6): 
        param_bounds.append((-0.5, -0.05))
    
    return param_bounds


class ConstrainedParametricWing:
    """
    Wrapper around ParametricWing with built-in validation
    """
    
    def __init__(self, base_wing_class):
        self.wing = base_wing_class()
        self.validator = GeometryValidator()
    
    def from_parameter_vector(self, params, auto_repair=True):
        """
        Set wing from parameters with validation
        
        Args:
            params: Parameter vector
            auto_repair: If True, automatically fix invalid parameters
        
        Raises:
            ValueError: If geometry is invalid and auto_repair=False
        """
        if auto_repair:
            # Get bounds and repair
            bounds = constrained_parameter_bounds()
            params = self.validator.repair_parameter_vector(params, bounds)
        
        # Set parameters
        self.wing.from_parameter_vector(params)
        
        # Enforce airfoil constraints
        self.wing.airfoil_root = self.validator.enforce_airfoil_constraints(
            self.wing.airfoil_root
        )
        self.wing.airfoil_tip = self.validator.enforce_airfoil_constraints(
            self.wing.airfoil_tip
        )
        
        # Validate planform
        is_valid, msg = self.validator.validate_wing_planform(self.wing)
        if not is_valid:
            if auto_repair:
                warnings.warn(f"Invalid planform detected: {msg}. Using safe defaults.")
                self._apply_safe_defaults()
            else:
                raise ValueError(f"Invalid wing geometry: {msg}")
        
        # Validate airfoils
        x_root, y_root = self.wing.airfoil_root.compute_coords()
        is_valid, msg = self.validator.validate_airfoil(x_root, y_root)
        if not is_valid:
            warnings.warn(f"Invalid root airfoil: {msg}")
        
        x_tip, y_tip = self.wing.airfoil_tip.compute_coords()
        is_valid, msg = self.validator.validate_airfoil(x_tip, y_tip)
        if not is_valid:
            warnings.warn(f"Invalid tip airfoil: {msg}")
        
        return self.wing
    
    def _apply_safe_defaults(self):
        """Apply safe default values for invalid geometry"""
        self.wing.span = np.clip(self.wing.span, 8.0, 12.0)
        self.wing.root_chord = np.clip(self.wing.root_chord, 1.6, 2.4)
        self.wing.tip_chord = np.clip(self.wing.tip_chord, 0.8, 1.6)
        self.wing.sweep_LE = np.clip(self.wing.sweep_LE, 0.0, 40.0)
        self.wing.dihedral = np.clip(self.wing.dihedral, 0.0, 15.0)


def visualize_airfoil_validity(cst_airfoil, filename="airfoil_check.png"):
    """
    Create diagnostic plot to check airfoil validity
    
    Args:
        cst_airfoil: CSTAirfoil object
        filename: Output plot filename
    """
    import matplotlib.pyplot as plt
    
    x, y = cst_airfoil.compute_coords()
    
    # Validate
    validator = GeometryValidator()
    is_valid, msg = validator.validate_airfoil(x, y)
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Full airfoil
    ax1.plot(x, y, 'b-', linewidth=2, label='Airfoil')
    ax1.plot(x[0], y[0], 'ro', markersize=10, label='Trailing Edge')
    le_idx = np.argmin(x)
    ax1.plot(x[le_idx], y[le_idx], 'go', markersize=10, label='Leading Edge')
    ax1.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax1.grid(True, alpha=0.3)
    ax1.axis('equal')
    ax1.set_xlabel('x/c')
    ax1.set_ylabel('y/c')
    ax1.set_title(f'Airfoil Shape - {msg}')
    ax1.legend()
    
    # Thickness distribution
    n = len(x) // 2
    x_upper = x[:n+1]
    y_upper = y[:n+1]
    x_lower = x[n:][::-1]
    y_lower = y[n:][::-1]
    
    thickness = []
    x_thick = []
    for i in range(min(len(x_upper), len(x_lower))):
        if i < len(x_upper) and i < len(x_lower):
            thickness.append(abs(y_upper[i] - y_lower[i]))
            x_thick.append(x_upper[i])
    
    ax2.plot(x_thick, thickness, 'b-', linewidth=2)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlabel('x/c')
    ax2.set_ylabel('Thickness')
    ax2.set_title('Thickness Distribution')
    
    # Add diagnostic info
    info_text = f"Valid: {is_valid}\n"
    info_text += f"Max thickness: {max(thickness):.3f}\n"
    info_text += f"CST upper: {cst_airfoil.w_upper}\n"
    info_text += f"CST lower: {cst_airfoil.w_lower}"
    
    ax2.text(0.5, 0.95, info_text, transform=ax2.transAxes, 
             verticalalignment='top', fontsize=8,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"Airfoil diagnostic plot saved to {filename}")
    
    return is_valid


# Example usage
if __name__ == "__main__":
    from your_main_script import CSTAirfoil
    
    # Test 1: Valid airfoil
    print("Test 1: Valid airfoil")
    airfoil = CSTAirfoil()
    airfoil.w_upper = np.array([0.2, 0.3, 0.3, 0.2, 0.1, 0.05])
    airfoil.w_lower = np.array([-0.1, -0.15, -0.2, -0.15, -0.1, -0.05])
    
    validator = GeometryValidator()
    x, y = airfoil.compute_coords()
    is_valid, msg = validator.validate_airfoil(x, y)
    print(f"  Result: {msg}")
    
    # Test 2: Inverted airfoil (should fail)
    print("\nTest 2: Inverted airfoil")
    airfoil_bad = CSTAirfoil()
    airfoil_bad.w_upper = np.array([-0.2, -0.3, -0.3, -0.2, -0.1, -0.05])  # Negative!
    airfoil_bad.w_lower = np.array([0.1, 0.15, 0.2, 0.15, 0.1, 0.05])      # Positive!
    
    x, y = airfoil_bad.compute_coords()
    is_valid, msg = validator.validate_airfoil(x, y)
    print(f"  Result: {msg}")
    
    # Test 3: Auto-repair
    print("\nTest 3: Auto-repair inverted airfoil")
    airfoil_fixed = validator.enforce_airfoil_constraints(airfoil_bad)
    x, y = airfoil_fixed.compute_coords()
    is_valid, msg = validator.validate_airfoil(x, y)
    print(f"  Result: {msg}")
    print(f"  Upper coefficients: {airfoil_fixed.w_upper}")
    print(f"  Lower coefficients: {airfoil_fixed.w_lower}")
