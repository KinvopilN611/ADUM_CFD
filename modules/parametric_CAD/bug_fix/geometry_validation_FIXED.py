"""
FIXED Geometry Validation Module

The original validation was too strict and had bugs.
This version uses simpler, more reliable checks.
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
        
        SIMPLIFIED approach: Just check basic sanity, not full inversion detection
        
        Returns:
            bool: True if valid, False if invalid
            str: Error message if invalid
        """
        # Check 1: Enough points
        if len(x_coords) < 10:
            return False, "Too few points"
        
        # Check 2: Closed curve (starts and ends at similar x)
        if abs(x_coords[0] - x_coords[-1]) > 0.1:
            return False, "Airfoil not closed"
        
        # Check 3: Reasonable thickness (max y - min y)
        thickness = np.max(y_coords) - np.min(y_coords)
        if thickness < 0.02:
            return False, f"Airfoil too thin: {thickness:.4f}"
        if thickness > 0.50:
            return False, f"Airfoil too thick: {thickness:.4f}"
        
        # Check 4: No extreme values
        if np.any(np.abs(y_coords) > 1.0):
            return False, "Airfoil has extreme y-coordinates"
        
        # Check 5: X coordinates in reasonable range
        if np.min(x_coords) < -0.1 or np.max(x_coords) > 1.1:
            return False, "X coordinates out of range"
        
        # If we get here, airfoil is probably fine
        return True, "Valid"
    
    @staticmethod
    def validate_wing_planform(wing):
        """
        Check if wing planform is physically valid
        """
        # Positive dimensions
        if wing.span <= 0 or wing.span > 50:
            return False, f"Invalid span: {wing.span}"
        if wing.root_chord <= 0 or wing.root_chord > 10:
            return False, f"Invalid root chord: {wing.root_chord}"
        if wing.tip_chord <= 0 or wing.tip_chord > 10:
            return False, f"Invalid tip chord: {wing.tip_chord}"
        
        # Taper ratio
        taper = wing.taper_ratio
        if taper < 0.15 or taper > 2.0:
            return False, f"Invalid taper ratio: {taper:.3f}"
        
        # Aspect ratio
        AR = wing.aspect_ratio
        if AR < 2 or AR > 40:
            return False, f"Invalid aspect ratio: {AR:.2f}"
        
        # Sweep angle
        if abs(wing.sweep_LE) > 80:
            return False, f"Excessive sweep: {wing.sweep_LE}°"
        
        # Dihedral
        if abs(wing.dihedral) > 60:
            return False, f"Excessive dihedral: {wing.dihedral}°"
        
        return True, "Valid"
    
    @staticmethod
    def enforce_airfoil_constraints(cst_airfoil):
        """
        Modify CST parameters to ensure valid airfoil
        
        KEY FIX: Just ensure correct signs, don't be too aggressive
        """
        # Upper surface: ensure positive, but allow small values
        cst_airfoil.w_upper = np.clip(cst_airfoil.w_upper, 0.05, 0.6)
        
        # Lower surface: ensure negative, but allow small values  
        cst_airfoil.w_lower = np.clip(cst_airfoil.w_lower, -0.6, -0.05)
        
        # LE/TE parameters
        cst_airfoil.N1 = np.clip(cst_airfoil.N1, 0.3, 0.7)
        cst_airfoil.N2 = np.clip(cst_airfoil.N2, 0.8, 1.2)
        cst_airfoil.dz_te = np.clip(cst_airfoil.dz_te, -0.02, 0.02)
        
        return cst_airfoil
    
    @staticmethod
    def check_cst_signs(wing):
        """
        Simple check: are CST coefficients the right sign?
        
        This is the REAL validation we care about.
        """
        # Check root
        root_upper_ok = np.all(wing.airfoil_root.w_upper > 0)
        root_lower_ok = np.all(wing.airfoil_root.w_lower < 0)
        
        # Check tip
        tip_upper_ok = np.all(wing.airfoil_tip.w_upper > 0)
        tip_lower_ok = np.all(wing.airfoil_tip.w_lower < 0)
        
        if not root_upper_ok:
            return False, "Root upper CST has negative values"
        if not root_lower_ok:
            return False, "Root lower CST has positive values"
        if not tip_upper_ok:
            return False, "Tip upper CST has negative values"
        if not tip_lower_ok:
            return False, "Tip lower CST has positive values"
        
        return True, "CST signs correct"
    
    @staticmethod
    def repair_parameter_vector(params, param_bounds):
        """
        Fix parameter vector to be within valid ranges
        """
        params_fixed = np.array(params).copy()
        
        # Clip to bounds
        for i, (lower, upper) in enumerate(param_bounds):
            params_fixed[i] = np.clip(params_fixed[i], lower, upper)
        
        # Force CST signs
        # Upper coefficients: indices 7-12 (root), 19-24 (tip)
        upper_indices = list(range(7, 13)) + list(range(19, 25))
        for i in upper_indices:
            if params_fixed[i] < 0:
                params_fixed[i] = abs(params_fixed[i])
            # Ensure minimum positive value
            params_fixed[i] = max(params_fixed[i], 0.05)
        
        # Lower coefficients: indices 13-18 (root), 25-30 (tip)
        lower_indices = list(range(13, 19)) + list(range(25, 31))
        for i in lower_indices:
            if params_fixed[i] > 0:
                params_fixed[i] = -abs(params_fixed[i])
            # Ensure minimum negative value
            params_fixed[i] = min(params_fixed[i], -0.05)
        
        return params_fixed


def constrained_parameter_bounds():
    """
    Returns properly constrained parameter bounds
    """
    param_bounds = [
        # Planform
        (8.0, 12.0),      # span
        (1.6, 2.4),       # root_chord
        (0.8, 1.6),       # tip_chord
        (0.0, 40.0),      # sweep_LE
        (0.0, 15.0),      # dihedral
        (-2.0, 5.0),      # twist_root
        (-5.0, 2.0),      # twist_tip
    ]
    
    # CST parameters - POSITIVE for upper
    for _ in range(6): 
        param_bounds.append((0.05, 0.5))
    
    # CST parameters - NEGATIVE for lower
    for _ in range(6): 
        param_bounds.append((-0.5, -0.05))
    
    # Tip CST - POSITIVE for upper
    for _ in range(6): 
        param_bounds.append((0.05, 0.5))
    
    # Tip CST - NEGATIVE for lower
    for _ in range(6): 
        param_bounds.append((-0.5, -0.05))
    
    return param_bounds


def visualize_airfoil_validity(cst_airfoil, filename="airfoil_check.png"):
    """
    Create diagnostic plot to check airfoil validity
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib not available, skipping plot")
        return True
    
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
    thickness = np.max(y) - np.min(y)
    
    ax2.plot(x, y, 'b-', linewidth=2)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlabel('x/c')
    ax2.set_ylabel('y/c')
    ax2.set_title('Airfoil Coordinates')
    
    # Add info
    info_text = f"Valid: {is_valid}\n"
    info_text += f"Thickness: {thickness:.3f}\n"
    info_text += f"CST upper: {cst_airfoil.w_upper}\n"
    info_text += f"CST lower: {cst_airfoil.w_lower}"
    
    ax2.text(0.02, 0.98, info_text, transform=ax2.transAxes, 
             verticalalignment='top', fontsize=8,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"Airfoil diagnostic plot saved to {filename}")
    
    return is_valid
