"""
FINAL Wing Optimization with Robust Geometry Validation

This version REJECTS invalid geometries during optimization.
Invalid designs are NEVER added to the training data.
"""

import numpy as np
import sys
import os

# Import your existing modules
# ... [Include all your OpenVSP setup code] ...

from geometry_validation import constrained_parameter_bounds, GeometryValidator
from robust_cfd_evaluation import run_validated_optimization, RobustCFDEvaluator
from wing_diagnostic import diagnose_wing
from CFD_machine_learning import WingOptimizer

# ... [Include your CSTAirfoil and ParametricWing classes] ...


def run_mock_cfd_validated(params):
    """
    Mock CFD - this would be replaced with OpenFOAM in production
    """
    # Import here to avoid circular dependencies
    from parametric_CAD_baseline import ParametricWing
    
    wing = ParametricWing()
    wing.from_parameter_vector(params)
    
    # Your existing mock CFD physics model
    ar = wing.aspect_ratio
    sweep = np.radians(wing.sweep_LE)
    taper = wing.taper_ratio
    
    avg_upper = np.mean(wing.airfoil_root.w_upper)
    avg_lower = np.mean(wing.airfoil_root.w_lower)
    
    thickness = np.clip(avg_upper - avg_lower, 0.05, 0.25)
    camber = np.clip(avg_upper + avg_lower, -0.1, 0.1)
    
    # CLmax model
    cl_base = 1.0
    cl_ar = 0.03 * np.clip(ar - 6.0, 0, 6.0)
    cl_sweep = -0.4 * np.sin(sweep)
    cl_camber = 2.0 * camber
    cl_thickness = -1.0 * (thickness - 0.12)**2
    cl_taper = -0.3 * (taper - 0.5)**2
    
    CLmax = np.clip(
        cl_base + cl_ar + cl_sweep + cl_camber + cl_thickness + cl_taper,
        0.8, 1.8
    )
    
    # L/D model
    ld_base = 10.0
    ld_ar = 2.0 * np.clip(ar - 6.0, 0, 6.0)
    ld_sweep = -10.0 * np.sin(sweep)
    ld_thickness = -30.0 * (thickness - 0.10)**2
    
    L_D_max = np.clip(
        ld_base + ld_ar + ld_sweep + ld_thickness,
        5.0, 25.0
    )
    
    alpha_stall = np.clip(12.0 - 0.15 * wing.sweep_LE + 3.0 * camber, 8.0, 18.0)
    CL0 = np.clip(0.1 + 1.5 * camber, -0.2, 0.4)
    Cm_cruise = np.clip(-0.05 - 0.3 * camber - 0.01 * wing.sweep_LE, -0.25, 0.0)
    
    noise_scale = 0.015
    
    return {
        'CLmax': CLmax + np.random.normal(0, noise_scale),
        'L_D_max': L_D_max + np.random.normal(0, noise_scale * 10),
        'alpha_stall': alpha_stall + np.random.normal(0, 0.3),
        'CL0': CL0 + np.random.normal(0, noise_scale * 0.5),
        'Cm_cruise': Cm_cruise + np.random.normal(0, noise_scale),
        'failed': False
    }


# ============================================================================
# MAIN OPTIMIZATION WITH ROBUST VALIDATION
# ============================================================================

if __name__ == "__main__":
    
    print("="*70)
    print("WING OPTIMIZATION WITH ROBUST GEOMETRY VALIDATION")
    print("Invalid geometries are REJECTED and regenerated")
    print("="*70)
    
    # Import your wing class
    from parametric_CAD_baseline import ParametricWing, wing_to_openvsp, write_geometry
    
    # Setup parameters
    param_names = ['span', 'root_chord', 'tip_chord', 'sweep', 'dihedral',
                   'twist_root', 'twist_tip']
    for i in range(6): param_names.append(f'root_w_upper_{i}')
    for i in range(6): param_names.append(f'root_w_lower_{i}')
    for i in range(6): param_names.append(f'tip_w_upper_{i}')
    for i in range(6): param_names.append(f'tip_w_lower_{i}')
    
    # Use constrained bounds
    param_bounds = constrained_parameter_bounds()
    
    print("\nParameter bounds (constrained):")
    print(f"  Span:       {param_bounds[0]}")
    print(f"  Root chord: {param_bounds[1]}")
    print(f"  Tip chord:  {param_bounds[2]}")
    print(f"  Upper CST:  {param_bounds[7]} (must be positive)")
    print(f"  Lower CST:  {param_bounds[13]} (must be negative)")
    
    # Choose CFD method
    USE_REAL_CFD = False
    
    if USE_REAL_CFD:
        from openfoam_integration import OpenFOAMCFDEvaluator, run_openfoam_cfd
        
        openfoam_eval = OpenFOAMCFDEvaluator(cleanup=True)
        
        def cfd_function(params):
            return run_openfoam_cfd(params, evaluator=openfoam_eval)
        
        n_init_samples = 8
        n_bo_iters = 12
    else:
        cfd_function = run_mock_cfd_validated
        n_init_samples = 12
        n_bo_iters = 15
    
    print(f"\nOptimization settings:")
    print(f"  CFD method:      {'OpenFOAM' if USE_REAL_CFD else 'Mock'}")
    print(f"  Initial samples: {n_init_samples}")
    print(f"  BO iterations:   {n_bo_iters}")
    
    # Run validated optimization
    print("\n" + "="*70)
    print("STARTING VALIDATED OPTIMIZATION")
    print("="*70)
    
    optimized_wing, final_result, evaluator = run_validated_optimization(
        cfd_function=cfd_function,
        wing_class=ParametricWing,
        param_bounds=param_bounds,
        param_names=param_names,
        n_init=n_init_samples,
        n_bo_iters=n_bo_iters
    )
    
    # Export final design
    print("\n" + "="*70)
    print("EXPORTING FINAL DESIGN")
    print("="*70)
    
    # Create diagnostic plots
    from geometry_validation import visualize_airfoil_validity
    
    print("\nCreating diagnostic plots...")
    visualize_airfoil_validity(optimized_wing.airfoil_root, "final_root_airfoil.png")
    visualize_airfoil_validity(optimized_wing.airfoil_tip, "final_tip_airfoil.png")
    
    # Export geometry
    final_surface = optimized_wing.generate_surface()
    write_geometry("optimized_wing_ROBUST.csv", final_surface)
    
    print("\nExporting to CAD formats...")
    wing_to_openvsp(optimized_wing, "optimized_wing_ROBUST.step")
    
    # Final summary
    print("\n" + "="*70)
    print("OPTIMIZATION COMPLETE - ALL GEOMETRIES VALIDATED")
    print("="*70)
    
    print(f"\nFinal Performance:")
    print(f"  CLmax:      {final_result['CLmax']:.4f}")
    print(f"  L/D max:    {final_result['L_D_max']:.2f}")
    print(f"  Alpha stall:{final_result['alpha_stall']:.1f}°")
    print(f"  CL0:        {final_result['CL0']:.3f}")
    print(f"  Cm:         {final_result['Cm_cruise']:.3f}")
    
    print(f"\nFinal Geometry:")
    print(f"  Span:          {optimized_wing.span:.2f} m")
    print(f"  Root chord:    {optimized_wing.root_chord:.2f} m")
    print(f"  Tip chord:     {optimized_wing.tip_chord:.2f} m")
    print(f"  Taper ratio:   {optimized_wing.taper_ratio:.3f}")
    print(f"  Aspect ratio:  {optimized_wing.aspect_ratio:.2f}")
    print(f"  Area:          {optimized_wing.area:.2f} m²")
    print(f"  Sweep (LE):    {optimized_wing.sweep_LE:.1f}°")
    print(f"  Dihedral:      {optimized_wing.dihedral:.1f}°")
    
    print(f"\nAirfoil CST Parameters:")
    print(f"  Root upper:    {optimized_wing.airfoil_root.w_upper}")
    print(f"  Root lower:    {optimized_wing.airfoil_root.w_lower}")
    print(f"  Tip upper:     {optimized_wing.airfoil_tip.w_upper}")
    print(f"  Tip lower:     {optimized_wing.airfoil_tip.w_lower}")
    
    # Verify all CST coefficients have correct signs
    print(f"\nCST Coefficient Sign Check:")
    all_upper_positive = all(optimized_wing.airfoil_root.w_upper > 0) and \
                        all(optimized_wing.airfoil_tip.w_upper > 0)
    all_lower_negative = all(optimized_wing.airfoil_root.w_lower < 0) and \
                        all(optimized_wing.airfoil_tip.w_lower < 0)
    
    print(f"  All upper CST > 0: {'✓ YES' if all_upper_positive else '✗ NO'}")
    print(f"  All lower CST < 0: {'✓ YES' if all_lower_negative else '✗ NO'}")
    
    if not all_upper_positive or not all_lower_negative:
        print("\n  ⚠ WARNING: CST signs are incorrect despite validation!")
        print("  This indicates a bug in the validation logic.")
    else:
        print("\n  ✓ All CST coefficients have correct signs")
    
    print("\nOutput files:")
    print("  - optimized_wing_ROBUST.step (CAD)")
    print("  - optimized_wing_ROBUST.stl (mesh)")
    print("  - optimized_wing_ROBUST.csv (point cloud)")
    print("  - final_root_airfoil.png (diagnostic)")
    print("  - final_tip_airfoil.png (diagnostic)")
    
    print("\n" + "="*70)
    print("VALIDATION STATISTICS")
    print("="*70)
    evaluator.print_statistics()
    
    # Final check
    print("\n" + "="*70)
    print("FINAL GEOMETRY VALIDATION CHECK")
    print("="*70)
    diagnose_wing(optimized_wing)
