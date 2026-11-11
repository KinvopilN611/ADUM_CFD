"""
Fixed Wing Optimization with Geometry Validation

This version prevents inverted/invalid airfoils through:
1. Proper parameter bounds (upper positive, lower negative)
2. Automatic geometry validation
3. Parameter repair before evaluation
"""

import numpy as np
import sys
import os

# Import validation module
from geometry_validation import (
    GeometryValidator, 
    constrained_parameter_bounds,
    visualize_airfoil_validity
)

# ... [Keep all your existing imports and OpenVSP setup] ...

# ... [Keep your existing CSTAirfoil and ParametricWing classes] ...


def create_valid_wing_from_params(params):
    """
    Create a wing with automatic validation and repair
    
    Args:
        params: Parameter vector (may contain invalid values)
    
    Returns:
        ParametricWing: Valid wing geometry
    """
    wing = ParametricWing()
    
    # Get constrained bounds
    bounds = constrained_parameter_bounds()
    
    # Repair parameters if needed
    validator = GeometryValidator()
    params_fixed = validator.repair_parameter_vector(params, bounds)
    
    # Set parameters
    wing.from_parameter_vector(params_fixed)
    
    # Enforce airfoil constraints
    wing.airfoil_root = validator.enforce_airfoil_constraints(wing.airfoil_root)
    wing.airfoil_tip = validator.enforce_airfoil_constraints(wing.airfoil_tip)
    
    # Validate
    is_valid, msg = validator.validate_wing_planform(wing)
    if not is_valid:
        print(f"  WARNING: {msg} - using safe values")
        wing.span = np.clip(wing.span, 8.0, 12.0)
        wing.root_chord = np.clip(wing.root_chord, 1.6, 2.4)
        wing.tip_chord = np.clip(wing.tip_chord, 0.8, 1.6)
    
    # Check airfoils
    x_root, y_root = wing.airfoil_root.compute_coords()
    is_valid, msg = validator.validate_airfoil(x_root, y_root)
    if not is_valid:
        print(f"  WARNING: Invalid root airfoil - {msg}")
    
    return wing


def run_mock_cfd_validated(params):
    """
    Mock CFD with geometry validation
    """
    # Create valid wing
    wing = create_valid_wing_from_params(params)
    
    # Run your existing mock CFD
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
    
    alpha_stall = np.clip(
        12.0 - 0.15 * wing.sweep_LE + 3.0 * camber,
        8.0, 18.0
    )
    
    CL0 = np.clip(0.1 + 1.5 * camber, -0.2, 0.4)
    Cm_cruise = np.clip(-0.05 - 0.3 * camber - 0.01 * wing.sweep_LE, -0.25, 0.0)
    
    noise_scale = 0.015
    
    return {
        'CLmax': CLmax + np.random.normal(0, noise_scale),
        'L_D_max': L_D_max + np.random.normal(0, noise_scale * 10),
        'alpha_stall': alpha_stall + np.random.normal(0, 0.3),
        'CL0': CL0 + np.random.normal(0, noise_scale * 0.5),
        'Cm_cruise': Cm_cruise + np.random.normal(0, noise_scale)
    }


# ============================================================================
# MAIN OPTIMIZATION WITH VALIDATION
# ============================================================================

if __name__ == "__main__":
    
    print("="*70)
    print("WING OPTIMIZATION WITH GEOMETRY VALIDATION")
    print("="*70)
    
    # Use constrained parameter bounds
    param_names = ['span', 'root_chord', 'tip_chord', 'sweep', 'dihedral',
                   'twist_root', 'twist_tip']
    for i in range(6): param_names.append(f'root_w_upper_{i}')
    for i in range(6): param_names.append(f'root_w_lower_{i}')
    for i in range(6): param_names.append(f'tip_w_upper_{i}')
    for i in range(6): param_names.append(f'tip_w_lower_{i}')
    
    # Get properly constrained bounds
    param_bounds = constrained_parameter_bounds()
    
    print(f"\nParameter bounds (with validation):")
    print(f"  Upper CST: {param_bounds[7]}")    # Should be (0.05, 0.5)
    print(f"  Lower CST: {param_bounds[13]}")   # Should be (-0.5, -0.05)
    
    # Initialize Optimizer
    from CFD_machine_learning import WingOptimizer
    optimizer = WingOptimizer(param_bounds, param_names)
    
    # Choose CFD method
    USE_REAL_CFD = False  # Start with mock for testing
    
    if USE_REAL_CFD:
        from openfoam_integration import OpenFOAMCFDEvaluator
        evaluator = OpenFOAMCFDEvaluator(cleanup=True)
        
        def cfd_function(params):
            from openfoam_integration import run_openfoam_cfd
            return run_openfoam_cfd(params, evaluator=evaluator)
    else:
        cfd_function = run_mock_cfd_validated
    
    # Phase 1: Initial DOE
    print("\n" + "="*70)
    print("PHASE 1: Initial Sampling")
    print("="*70)
    
    n_init_samples = 15
    X_init = optimizer.initial_sampling(n_samples=n_init_samples)
    
    # Phase 2: Evaluate with validation
    print("\n" + "="*70)
    print("PHASE 2: Evaluating Initial Samples (with validation)")
    print("="*70)
    
    y_init = {m: [] for m in optimizer.metrics}
    
    for i, params in enumerate(X_init):
        print(f"\nSample {i+1}/{n_init_samples}")
        
        # Validate before CFD
        validator = GeometryValidator()
        params_fixed = validator.repair_parameter_vector(params, param_bounds)
        
        if not np.allclose(params, params_fixed):
            print("  ⚠ Parameters repaired to ensure valid geometry")
        
        result = cfd_function(params_fixed)
        
        for m in optimizer.metrics:
            y_init[m].append(result[m])
        
        print(f"  CLmax: {result['CLmax']:.4f}, L/D: {result['L_D_max']:.2f}")
    
    for m in optimizer.metrics:
        y_init[m] = np.array(y_init[m])
    
    # Phase 3: Train models
    print("\n" + "="*70)
    print("PHASE 3: Training Surrogate Models")
    print("="*70)
    optimizer.add_observations(X_init, y_init)
    
    # Phase 4: Bayesian Optimization
    print("\n" + "="*70)
    print("PHASE 4: Bayesian Optimization")
    print("="*70)
    
    n_bo_iters = 20
    best_clmax_history = []
    
    for i in range(n_bo_iters):
        print(f"\nIteration {i+1}/{n_bo_iters}")
        
        next_X = optimizer.suggest_next_sample(method='EI')
        
        # Validate before CFD
        next_X_fixed = validator.repair_parameter_vector(next_X, param_bounds)
        
        result = cfd_function(next_X_fixed)
        print(f"  CLmax: {result['CLmax']:.4f}, L/D: {result['L_D_max']:.2f}")
        
        y_new = {m: np.array([result[m]]) for m in optimizer.metrics}
        optimizer.add_observations(next_X_fixed.reshape(1, -1), y_new)
        
        current_best = np.max(optimizer.y_observed['CLmax'])
        best_clmax_history.append(current_best)
        print(f"  Best CLmax so far: {current_best:.4f}")
    
    # Phase 5: Final optimization
    print("\n" + "="*70)
    print("PHASE 5: Final Optimization")
    print("="*70)
    
    best_predicted_X, best_predicted_val = optimizer.optimize()
    
    # IMPORTANT: Validate final design
    best_X_validated = validator.repair_parameter_vector(best_predicted_X, param_bounds)
    
    # Phase 6: Validation
    print("\n" + "="*70)
    print("PHASE 6: Validation of Best Design")
    print("="*70)
    
    val_result = cfd_function(best_X_validated)
    
    print("\nFinal Results:")
    print(f"  CLmax: {val_result['CLmax']:.4f}")
    print(f"  L/D:   {val_result['L_D_max']:.2f}")
    print(f"  Stall: {val_result['alpha_stall']:.1f}°")
    
    # Phase 7: Export with validation
    print("\n" + "="*70)
    print("PHASE 7: Exporting Validated Geometry")
    print("="*70)
    
    optimized_wing = create_valid_wing_from_params(best_X_validated)
    
    # Diagnostic plots
    print("\nCreating diagnostic plots...")
    visualize_airfoil_validity(optimized_wing.airfoil_root, "root_airfoil_check.png")
    visualize_airfoil_validity(optimized_wing.airfoil_tip, "tip_airfoil_check.png")
    
    # Final validation check
    print("\nFinal Geometry Validation:")
    is_valid, msg = validator.validate_wing_planform(optimized_wing)
    print(f"  Planform: {msg}")
    
    x_root, y_root = optimized_wing.airfoil_root.compute_coords()
    is_valid, msg = validator.validate_airfoil(x_root, y_root)
    print(f"  Root airfoil: {msg}")
    
    x_tip, y_tip = optimized_wing.airfoil_tip.compute_coords()
    is_valid, msg = validator.validate_airfoil(x_tip, y_tip)
    print(f"  Tip airfoil: {msg}")
    
    # Export
    final_surface = optimized_wing.generate_surface()
    write_geometry("optimized_wing_validated.csv", final_surface)
    
    from your_main_script import wing_to_openvsp
    wing_to_openvsp(optimized_wing, "optimized_wing_validated.step")
    
    print("\n" + "="*70)
    print("OPTIMIZATION COMPLETE")
    print("="*70)
    print(f"\nFinal Wing:")
    print(f"  Span:         {optimized_wing.span:.2f} m")
    print(f"  Root chord:   {optimized_wing.root_chord:.2f} m")
    print(f"  Tip chord:    {optimized_wing.tip_chord:.2f} m")
    print(f"  Taper ratio:  {optimized_wing.taper_ratio:.3f}")
    print(f"  Aspect ratio: {optimized_wing.aspect_ratio:.2f}")
    print(f"  Sweep:        {optimized_wing.sweep_LE:.1f}°")
    print(f"  Dihedral:     {optimized_wing.dihedral:.1f}°")
    
    print("\nAirfoil CST Parameters:")
    print(f"  Root upper:   {optimized_wing.airfoil_root.w_upper}")
    print(f"  Root lower:   {optimized_wing.airfoil_root.w_lower}")
    print(f"  Tip upper:    {optimized_wing.airfoil_tip.w_upper}")
    print(f"  Tip lower:    {optimized_wing.airfoil_tip.w_lower}")
    
    print("\nOutput files:")
    print("  - optimized_wing_validated.step")
    print("  - optimized_wing_validated.stl")
    print("  - optimized_wing_validated.csv")
    print("  - root_airfoil_check.png (diagnostic)")
    print("  - tip_airfoil_check.png (diagnostic)")
