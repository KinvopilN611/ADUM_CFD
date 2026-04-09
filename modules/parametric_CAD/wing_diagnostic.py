"""
Wing Geometry Diagnostic Tool

Use this to analyze what went wrong with your optimized wing
and create a fixed version.
"""

import numpy as np
import matplotlib.pyplot as plt
from geometry_validation import GeometryValidator, visualize_airfoil_validity

def diagnose_wing(wing):
    """
    Comprehensive diagnosis of wing geometry issues
    
    Args:
        wing: ParametricWing object
    
    Returns:
        dict: Diagnostic information
    """
    validator = GeometryValidator()
    
    print("="*70)
    print("WING GEOMETRY DIAGNOSTIC REPORT")
    print("="*70)
    
    # Check planform
    print("\n1. PLANFORM GEOMETRY")
    print("-" * 70)
    is_valid, msg = validator.validate_wing_planform(wing)
    print(f"   Status: {msg}")
    print(f"   Span:         {wing.span:.3f} m")
    print(f"   Root chord:   {wing.root_chord:.3f} m")
    print(f"   Tip chord:    {wing.tip_chord:.3f} m")
    print(f"   Taper ratio:  {wing.taper_ratio:.3f}")
    print(f"   Aspect ratio: {wing.aspect_ratio:.3f}")
    print(f"   Area:         {wing.area:.3f} m²")
    print(f"   Sweep (LE):   {wing.sweep_LE:.1f}°")
    print(f"   Dihedral:     {wing.dihedral:.1f}°")
    
    # Check root airfoil
    print("\n2. ROOT AIRFOIL")
    print("-" * 70)
    x_root, y_root = wing.airfoil_root.compute_coords()
    is_valid_root, msg_root = validator.validate_airfoil(x_root, y_root)
    print(f"   Status: {msg_root}")
    print(f"   CST upper: {wing.airfoil_root.w_upper}")
    print(f"   CST lower: {wing.airfoil_root.w_lower}")
    
    # Analyze upper/lower issue
    upper_mean = np.mean(wing.airfoil_root.w_upper)
    lower_mean = np.mean(wing.airfoil_root.w_lower)
    print(f"\n   CST Coefficient Analysis:")
    print(f"   Upper mean: {upper_mean:+.3f} (should be POSITIVE for normal airfoil)")
    print(f"   Lower mean: {lower_mean:+.3f} (should be NEGATIVE for normal airfoil)")
    
    if upper_mean < 0 and lower_mean > 0:
        print("   ⚠ PROBLEM DETECTED: Airfoil is INVERTED!")
        print("   Upper coefficients are negative, lower are positive")
        print("   This creates an upside-down airfoil")
    elif upper_mean < 0 or lower_mean > 0:
        print("   ⚠ PROBLEM DETECTED: Unusual coefficient signs")
    
    # Thickness analysis
    le_idx = np.argmin(x_root)
    upper_y = y_root[:le_idx+1]
    lower_y = y_root[le_idx:]
    
    if len(upper_y) > 0 and len(lower_y) > 0:
        thickness_dist = []
        for i in range(min(len(upper_y), len(lower_y))):
            thickness_dist.append(abs(upper_y[i] - lower_y[i]))
        
        max_thickness = max(thickness_dist) if thickness_dist else 0
        print(f"   Max thickness: {max_thickness:.3f} (typical: 0.10-0.15)")
        
        if max_thickness < 0.05:
            print("   ⚠ WARNING: Airfoil is very thin")
        elif max_thickness > 0.30:
            print("   ⚠ WARNING: Airfoil is very thick")
    
    # Check tip airfoil
    print("\n3. TIP AIRFOIL")
    print("-" * 70)
    x_tip, y_tip = wing.airfoil_tip.compute_coords()
    is_valid_tip, msg_tip = validator.validate_airfoil(x_tip, y_tip)
    print(f"   Status: {msg_tip}")
    print(f"   CST upper: {wing.airfoil_tip.w_upper}")
    print(f"   CST lower: {wing.airfoil_tip.w_lower}")
    
    upper_mean_tip = np.mean(wing.airfoil_tip.w_upper)
    lower_mean_tip = np.mean(wing.airfoil_tip.w_lower)
    print(f"\n   CST Coefficient Analysis:")
    print(f"   Upper mean: {upper_mean_tip:+.3f}")
    print(f"   Lower mean: {lower_mean_tip:+.3f}")
    
    if upper_mean_tip < 0 and lower_mean_tip > 0:
        print("   ⚠ PROBLEM DETECTED: Tip airfoil is INVERTED!")
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    issues = []
    if not is_valid:
        issues.append("Invalid planform geometry")
    if not is_valid_root:
        issues.append(f"Invalid root airfoil: {msg_root}")
    if not is_valid_tip:
        issues.append(f"Invalid tip airfoil: {msg_tip}")
    
    if issues:
        print("Issues found:")
        for issue in issues:
            print(f"  • {issue}")
        print("\nRECOMMENDED FIXES:")
        print("  1. Use constrained_parameter_bounds() to prevent invalid CST values")
        print("  2. Use create_valid_wing_from_params() to auto-repair parameters")
        print("  3. Call validator.enforce_airfoil_constraints() on airfoils")
    else:
        print("✓ No major issues detected")
    
    return {
        'planform_valid': is_valid,
        'root_valid': is_valid_root,
        'tip_valid': is_valid_tip,
        'issues': issues
    }


def fix_inverted_wing(wing):
    """
    Attempt to fix an inverted wing by flipping CST coefficients
    
    Args:
        wing: ParametricWing with inverted airfoils
    
    Returns:
        ParametricWing: Fixed wing
    """
    print("\nAttempting to fix inverted wing...")
    
    from parametric_CAD_baseline import ParametricWing
    fixed_wing = ParametricWing()
    
    # Copy planform
    fixed_wing.span = wing.span
    fixed_wing.root_chord = wing.root_chord
    fixed_wing.tip_chord = wing.tip_chord
    fixed_wing.sweep_LE = wing.sweep_LE
    fixed_wing.dihedral = wing.dihedral
    fixed_wing.twist_root = wing.twist_root
    fixed_wing.twist_tip = wing.twist_tip
    
    # Fix root airfoil
    fixed_wing.airfoil_root.w_upper = np.abs(wing.airfoil_root.w_upper)  # Force positive
    fixed_wing.airfoil_root.w_lower = -np.abs(wing.airfoil_root.w_lower)  # Force negative
    
    # Fix tip airfoil
    fixed_wing.airfoil_tip.w_upper = np.abs(wing.airfoil_tip.w_upper)
    fixed_wing.airfoil_tip.w_lower = -np.abs(wing.airfoil_tip.w_lower)
    
    # Apply constraints
    validator = GeometryValidator()
    fixed_wing.airfoil_root = validator.enforce_airfoil_constraints(fixed_wing.airfoil_root)
    fixed_wing.airfoil_tip = validator.enforce_airfoil_constraints(fixed_wing.airfoil_tip)
    
    print("✓ Wing fixed")
    
    return fixed_wing


def create_comparison_plot(original_wing, fixed_wing, filename="wing_comparison.png"):
    """
    Create side-by-side comparison of original and fixed wing
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Original root
    x, y = original_wing.airfoil_root.compute_coords()
    axes[0, 0].plot(x, y, 'r-', linewidth=2, label='Original')
    axes[0, 0].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axis('equal')
    axes[0, 0].set_title('Original Root Airfoil')
    axes[0, 0].legend()
    
    # Fixed root
    x, y = fixed_wing.airfoil_root.compute_coords()
    axes[0, 1].plot(x, y, 'g-', linewidth=2, label='Fixed')
    axes[0, 1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].axis('equal')
    axes[0, 1].set_title('Fixed Root Airfoil')
    axes[0, 1].legend()
    
    # Original tip
    x, y = original_wing.airfoil_tip.compute_coords()
    axes[1, 0].plot(x, y, 'r-', linewidth=2, label='Original')
    axes[1, 0].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].axis('equal')
    axes[1, 0].set_title('Original Tip Airfoil')
    axes[1, 0].legend()
    
    # Fixed tip
    x, y = fixed_wing.airfoil_tip.compute_coords()
    axes[1, 1].plot(x, y, 'g-', linewidth=2, label='Fixed')
    axes[1, 1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axis('equal')
    axes[1, 1].set_title('Fixed Tip Airfoil')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"Comparison plot saved to {filename}")


# Example usage
if __name__ == "__main__":
    from parametric_CAD_baseline import ParametricWing
    
    print("Wing Geometry Diagnostic Tool")
    print("\nLoad your optimized wing and run diagnosis:")
    print()
    print("  from wing_diagnostic import diagnose_wing, fix_inverted_wing")
    print("  from your_main_script import ParametricWing")
    print()
    print("  # Load your problematic wing")
    print("  wing = ParametricWing()")
    print("  wing.from_parameter_vector(optimized_params)")
    print()
    print("  # Diagnose")
    print("  diagnose_wing(wing)")
    print()
    print("  # Fix if inverted")
    print("  fixed_wing = fix_inverted_wing(wing)")
    print()
    print("  # Export fixed version")
    print("  wing_to_openvsp(fixed_wing, 'fixed_wing.step')")
