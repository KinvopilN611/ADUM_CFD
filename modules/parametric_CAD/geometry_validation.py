import numpy as np
import warnings

# ===========================================================================
# Practical Design Constraints (Manufacturability & Well-formedness)
# ===========================================================================
# Airfoil
MIN_TC_ROOT = 0.12        # 12% min root thickness-to-chord
MAX_TC_ROOT = 0.16        # 16% max root thickness-to-chord
MIN_TC_TIP = 0.09         # 9% min tip thickness-to-chord
MAX_TC_TIP = 0.13         # 13% max tip thickness-to-chord
MIN_T_ABS_ROOT = 0.020    # 20mm absolute root thickness (spar height/root fitting)
MIN_T_ABS_TIP = 0.008     # 8mm absolute tip thickness (spar height)
MIN_THICKNESS = 0.09       # General t/c min
MAX_THICKNESS = 0.18       # General t/c max
ABS_MIN_THICKNESS = 0.05   # Absolute 5% t/c floor
MAX_CAMBER = 0.06          # 6% maximum
MIN_LE_RADIUS = 0.005      # 0.5% chord proxy
MIN_TE_THICKNESS = 0.002   # ~0.4mm blunt TE if c=200mm

# Planform
MIN_ASPECT_RATIO = 7.5
MAX_ASPECT_RATIO = 13.0
MIN_TAPER_RATIO = 0.35
MAX_TAPER_RATIO = 0.60
MIN_TIP_CHORD_RATIO = 0.15 # Legacy
MIN_TIP_CHORD_ABS = 0.08    # meters (Absolute minimum for manufacturability)
MIN_CROOT_OVER_B = 0.08    # Ratio root chord to span
MAX_CROOT_OVER_B = 0.18    # Ratio root chord to full span (slender planform vs stubby)
MAX_SWEEP = 30.0           # degrees
MIN_DIHEDRAL = 2.0         # degrees
MAX_DIHEDRAL = 7.0         # degrees

# Twist / Washout (Relative to Root)
MIN_WASHOUT = 2.0          # degrees (Tip AoA lower than Root AoA)
MAX_WASHOUT = 5.0          # degrees
MAX_TWIST_TOTAL = 5.0      # ±5 deg total variation

# Global Project constants (Used for fixed-mapping)
TARGET_WING_AREA = 0.3     # m^2


class GeometryValidator:
    """
    Validates and fixes wing geometry parameters
    """
    
    @staticmethod
    def validate_airfoil(x_coords, y_coords):
        """
        Check if airfoil is physically valid and meets manufacturability guidelines.
        """
        if len(x_coords) < 10:
            return False, "Too few points"
        
        # Split into upper and lower (coordinates are TE -> LE -> TE)
        le_idx = np.argmin(x_coords)
        x_lower, y_lower = x_coords[:le_idx+1], y_coords[:le_idx+1]
        x_upper, y_upper = x_coords[le_idx:], y_coords[le_idx:]
        
        # Interpolate both surfaces to common x-grid for comparison
        x_grid = np.linspace(0, 1, 100)
        # Ensure x is increasing for np.interp
        y_up_interp = np.interp(x_grid, x_upper, y_upper)
        y_lo_interp = np.interp(x_grid, x_lower[::-1], y_lower[::-1])
        
        # 1. No self-intersections (Upper Y > Lower Y)
        if np.any(y_up_interp < y_lo_interp - 1e-5):
            return False, "Self-intersecting airfoil (Upper < Lower)"
        
        # 2. Thickness Checks
        thickness_dist = y_up_interp - y_lo_interp
        max_t_c = np.max(thickness_dist)
        if max_t_c < ABS_MIN_THICKNESS:
            return False, f"Too thin: {max_t_c:.3f} < {ABS_MIN_THICKNESS}"
        if max_t_c > MAX_THICKNESS * 2.0: # Allow some headroom, but 36% is too much
            return False, f"Too thick: {max_t_c:.3f}"
        if max_t_c < MIN_THICKNESS:
             warnings.warn(f"Airfoil thickness {max_t_c:.3f} is below target {MIN_THICKNESS}")

        # 3. Camber Check
        camber_dist = 0.5 * (y_up_interp + y_lo_interp)
        max_c_c = np.max(np.abs(camber_dist))
        if max_c_c > MAX_CAMBER:
            return False, f"Excessive camber: {max_c_c:.3f} > {MAX_CAMBER}"
        
        # 4. Leading Edge Radius Proxy (Check near LE)
        # For CST, a sharp LE often has y_upper ≈ y_lower near x=0
        # We check the slope near the LE
        if len(x_upper) > 5:
            le_slope = (y_upper[-2] - y_upper[-1]) / (x_upper[-2] - x_upper[-1])
            if le_slope < 0.1: # Very flat LE
                 warnings.warn("Potential sharp Leading Edge detected")

        return True, "Valid"
    
    @staticmethod
    def validate_wing_planform(wing):
        """
        Check if wing planform meets practical guidelines.
        """
        # 1. Aspect Ratio
        AR = wing.aspect_ratio
        if AR < MIN_ASPECT_RATIO or AR > MAX_ASPECT_RATIO:
            return False, f"AR {AR:.2f} out of range ({MIN_ASPECT_RATIO}-{MAX_ASPECT_RATIO})"
        
        # 2. Taper Ratio
        taper = wing.taper_ratio
        if taper < MIN_TAPER_RATIO or taper > MAX_TAPER_RATIO:
            return False, f"Taper {taper:.2f} out of range ({MIN_TAPER_RATIO}-{MAX_TAPER_RATIO})"
        
        # 3. Sweep
        if abs(wing.sweep_LE) > MAX_SWEEP:
            return False, f"Sweep {wing.sweep_LE:.1f}° exceeds {MAX_SWEEP}°"
        
        # 4. Dihedral
        if wing.dihedral < MIN_DIHEDRAL or wing.dihedral > MAX_DIHEDRAL:
            return False, f"Dihedral {wing.dihedral:.1f}° out of range ({MIN_DIHEDRAL}-{MAX_DIHEDRAL})"
        
        # 5. Washout (Geometric Twist)
        # Washout means tip AoA < root AoA
        washout = wing.twist_root - wing.twist_tip
        if washout < MIN_WASHOUT:
            return False, f"Insufficient washout: {washout:.1f}° (min {MIN_WASHOUT}°)"
        if washout > MAX_WASHOUT:
            return False, f"Excessive washout: {washout:.1f}° (max {MAX_WASHOUT}°)"
            
        # 6. Minimum Tip Chord (Relative to root)
        if wing.tip_chord < wing.root_chord * MIN_TIP_CHORD_RATIO:
            return False, f"Tip chord too small relative to root ({wing.tip_chord/wing.root_chord:.3f} < {MIN_TIP_CHORD_RATIO})"
            
        # 7. Absolute Minimum Tip Chord (Practical manufacturability)
        if wing.tip_chord < MIN_TIP_CHORD_ABS:
            return False, f"Tip chord {wing.tip_chord:.3f}m below absolute minimum {MIN_TIP_CHORD_ABS}m"

        # 8. Root Chord vs Span (Prevention of "stubbly" wings)
        croot_b = wing.root_chord / wing.span
        if croot_b < MIN_CROOT_OVER_B or croot_b > MAX_CROOT_OVER_B:
            return False, f"Root chord/Span ratio {croot_b:.3f} out of range ({MIN_CROOT_OVER_B}-{MAX_CROOT_OVER_B})"

        # 9. Airfoil Thickness-to-Chord (t/c)
        if wing.airfoil_root is None or wing.airfoil_tip is None:
            return False, "Missing airfoil sections"
            
        tc_root = wing.airfoil_root.max_thickness()
        tc_tip = wing.airfoil_tip.max_thickness()
        
        if tc_root < MIN_TC_ROOT or tc_root > MAX_TC_ROOT:
            return False, f"Root t/c {tc_root:.3f} out of range ({MIN_TC_ROOT}-{MAX_TC_ROOT})"
        if tc_tip < MIN_TC_TIP or tc_tip > MAX_TC_TIP:
            return False, f"Tip t/c {tc_tip:.3f} out of range ({MIN_TC_TIP}-{MAX_TC_TIP})"
            
        # 10. Spanwise t/c variation (Thicker root, thinner tip)
        if tc_tip > tc_root + 1e-4: # Small tolerance
            return False, f"Tip t/c ({tc_tip:.3f}) exceeds Root t/c ({tc_root:.3f})"
            
        # 11. Absolute Thickness (t_abs - spar height)
        t_abs_root = tc_root * wing.root_chord
        t_abs_tip = tc_tip * wing.tip_chord
        
        if t_abs_root < MIN_T_ABS_ROOT:
            return False, f"Root absolute thickness {t_abs_root*1000:.1f}mm below {MIN_T_ABS_ROOT*1000:.1f}mm"
        if t_abs_tip < MIN_T_ABS_TIP:
            return False, f"Tip absolute thickness {t_abs_tip*1000:.1f}mm below {MIN_T_ABS_TIP*1000:.1f}mm"
            
        return True, "Valid"
    
    @staticmethod
    def enforce_airfoil_constraints(cst_airfoil):
        """
        Modify CST parameters to ensure valid, manufacturable airfoil.
        """
        # Upper surface: ensure positive and minimum thickness
        # w_upper[0] influences LE radius, w_upper[n] influences TE
        cst_airfoil.w_upper = np.clip(cst_airfoil.w_upper, 0.05, 0.5)
        
        # Lower surface: ensure negative
        cst_airfoil.w_lower = np.clip(cst_airfoil.w_lower, -0.5, -0.05)
        
        # Enforce blunt Trailing Edge
        cst_airfoil.dz_te = np.clip(cst_airfoil.dz_te, MIN_TE_THICKNESS, 0.01)
        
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
        Fix parameter vector to be within valid ranges and enforce CST signs.
        Handles both 29-param and 31-param wing vectors.
        """
        params_fixed = np.array(params).copy()
        
        # 1. Clip to bounds
        for i, (lower, upper) in enumerate(param_bounds):
            if i < len(params_fixed):
                params_fixed[i] = np.clip(params_fixed[i], lower, upper)
        
        # 2. Identify CST indices based on vector length
        if len(params_fixed) == 29:
            # [semi_span, taper, sweep, dihedral, twist_tip, 24*CST]
            root_au_idx = range(5, 11)
            root_al_idx = range(11, 17)
            tip_au_idx  = range(17, 23)
            tip_al_idx  = range(23, 29)
        elif len(params_fixed) == 31:
            tip_au_idx  = range(19, 25)
            tip_al_idx  = range(25, 31)
        elif len(params_fixed) == 9:
            # [semi_span, taper, twist, sweep, root_tc, root_mc, root_mcp, tip_tc, tip_mc]
            pass # Special handling below
        else:
            # Fallback or error? Let's assume the last 24 are CST
            n = len(params_fixed)
            root_au_idx = range(n-24, n-18)
            root_al_idx = range(n-18, n-12)
            tip_au_idx  = range(n-12, n-6)
            tip_al_idx  = range(n-6, n)
            
        # 4. Enforce t/c ranges and tip <= root relationship
        # To avoid circular imports, we assume a simple 5-6 param CST structure here
        # or we could import locally.
        try:
            from xflr5_integration.parametric_wing import CSTAirfoil
            
            # Sample for root
            au_root, al_root = params_fixed[root_au_idx], params_fixed[root_al_idx]
            af_root = CSTAirfoil(au_root, al_root)
            tc_root = af_root.max_thickness()
            
            if tc_root < MIN_TC_ROOT:
                scale = MIN_TC_ROOT / tc_root
                for i in list(root_au_idx) + list(root_al_idx): params_fixed[i] *= scale
                tc_root = MIN_TC_ROOT
            elif tc_root > MAX_TC_ROOT:
                scale = MAX_TC_ROOT / tc_root
                for i in list(root_au_idx) + list(root_al_idx): params_fixed[i] *= scale
                tc_root = MAX_TC_ROOT
                
            # Sample for tip
            au_tip, al_tip = params_fixed[tip_au_idx], params_fixed[tip_al_idx]
            af_tip = CSTAirfoil(au_tip, al_tip)
            tc_tip = af_tip.max_thickness()
            
            if tc_tip < MIN_TC_TIP:
                scale = MIN_TC_TIP / tc_tip
                for i in list(tip_au_idx) + list(tip_al_idx): params_fixed[i] *= scale
                tc_tip = MIN_TC_TIP
            elif tc_tip > MAX_TC_TIP:
                scale = MAX_TC_TIP / tc_tip
                for i in list(tip_au_idx) + list(tip_al_idx): params_fixed[i] *= scale
                tc_tip = MAX_TC_TIP
                
            # Tip <= Root
            if tc_tip > tc_root:
                scale = tc_root / tc_tip
                for i in list(tip_au_idx) + list(tip_al_idx): params_fixed[i] *= scale

        except Exception as e:
            pass

        # 5. Length-specific repairs
        if len(params_fixed) == 29:
            # index 4 is twist_tip
            params_fixed[4] = min(params_fixed[4], -MIN_WASHOUT)
        elif len(params_fixed) == 9:
            # Enforce tip_tc <= root_tc
            # root_tc is index 4, tip_tc is index 7
            params_fixed[7] = min(params_fixed[7], params_fixed[4])
            # Enforce washout (index 2)
            params_fixed[2] = min(params_fixed[2], -MIN_WASHOUT)

        return params_fixed
        

    @staticmethod
    def constrained_parameter_bounds(n_params=31):
        """
        Returns practically constrained parameter bounds.
        """
        if n_params == 29:
            # Planform mapping for multi_fidelity_campaign.py:
            # X = [semi_span, taper, sweep, dihedral, twist_tip, 24*CST]
            # Semi-span constraints derived from Aspect Ratio limits:
            # AR = b^2 / S_target -> b_semi = sqrt(AR * S_target) / 2
            b_min = np.sqrt(MIN_ASPECT_RATIO * TARGET_WING_AREA) / 2.0 # 0.75 m
            b_max = np.sqrt(MAX_ASPECT_RATIO * TARGET_WING_AREA) / 2.0 # 0.9874 m
            
            param_bounds = [
                (b_min, b_max), 
                (MIN_TAPER_RATIO, MAX_TAPER_RATIO), 
                (0.0, MAX_SWEEP),       # sweep
                (MIN_DIHEDRAL, MAX_DIHEDRAL),
                (-MAX_WASHOUT, -MIN_WASHOUT), # Ensure washout relative to root=0
            ]
        elif n_params == 9:
            # User's Refined 9-param Vector:
            # 1. semi_span, 2. taper, 3. twist_tip, 4. sweep, 
            # 5. root_tc, 6. root_mc, 7. root_mcp, 8. tip_tc, 9. tip_mc
            b_min = np.sqrt(MIN_ASPECT_RATIO * TARGET_WING_AREA) / 2.0
            b_max = np.sqrt(MAX_ASPECT_RATIO * TARGET_WING_AREA) / 2.0
            
            param_bounds = [
                (b_min, b_max),                 # 1. semi_span [0.75, 0.99]
                (MIN_TAPER_RATIO, MAX_TAPER_RATIO), # 2. taper [0.35, 0.6]
                (-5.0, -2.0),                   # 3. twist_tip (washout)
                (0.0, 15.0),                    # 4. sweep_LE
                (0.10, 0.18),                   # 5. root_tc
                (0.00, 0.05),                   # 6. root_mc (max camber)
                (0.30, 0.60),                   # 7. root_mcp (camber position)
                (0.08, 0.14),                   # 8. tip_tc
                (0.00, 0.05),                   # 9. tip_mc
            ]
            return param_bounds
        else: # Default 31
            param_bounds = [
                # Planform
                (8.0, 12.0),            # span - slightly restricted
                (1.4, 2.2),             # root_chord - centered on the new ratios
                (0.4, 1.2),             # tip_chord - honoring absolute minimum
                (0.0, MAX_SWEEP),       # sweep_LE
                (MIN_DIHEDRAL, MAX_DIHEDRAL),
                (-2.0, 2.0),            # twist_root
                (-5.0, 0.0),            # twist_tip
            ]
        
        # CST parameters - Target 10-18% thickness
        for _ in range(6): param_bounds.append((0.05, 0.4))    # root_au
        for _ in range(6): param_bounds.append((-0.4, -0.05))  # root_al
        for _ in range(6): param_bounds.append((0.05, 0.4))    # tip_au
        for _ in range(6): param_bounds.append((-0.4, -0.05))  # tip_al
        
        return param_bounds

    @staticmethod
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
