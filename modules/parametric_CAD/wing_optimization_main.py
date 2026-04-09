"""
Modified Wing Optimization Script with OpenFOAM Integration

This version can switch between:
1. Mock CFD (fast, for testing)
2. Real OpenFOAM CFD (slow, for actual optimization)
"""

import numpy as np
import sys
import os



# Import base classes and functions
from parametric_CAD_baseline import (
    CSTAirfoil, ParametricWing, wing_to_openvsp, write_geometry, write_airfoil_file, run_mock_cfd
)

# Import the OpenFOAM integration
from openfoam_integration import OpenFOAMCFDEvaluator, run_openfoam_cfd

# Import geometry validation to prevent inverted airfoils
from geometry_validation import (
    GeometryValidator, 
    constrained_parameter_bounds,
    visualize_airfoil_validity
)
from wing_diagnostic import diagnose_wing, fix_inverted_wing

# ============================================================================
# CONFIGURATION: CHOOSE YOUR CFD METHOD
# ============================================================================

USE_REAL_CFD = True  # Set to True to use OpenFOAM instead of mock
USE_ALPHA_SWEEP = False  # Set to True for accurate CLmax (slower)

# ============================================================================

# Using run_mock_cfd imported from parametric_CAD_baseline


def get_cfd_function():
    """
    Factory function to select CFD evaluation method
    
    Returns:
        callable: CFD evaluation function
        OpenFOAMCFDEvaluator or None: Evaluator instance (if using OpenFOAM)
    """
    if USE_REAL_CFD:
        print("\n" + "="*70)
        print("USING REAL OPENFOAM CFD")
        print("="*70)
        
        # Create persistent evaluator to enable caching
        evaluator = OpenFOAMCFDEvaluator(
            base_case_dir="./optimization_cases",
            cleanup=False  # Set to False to keep cases for debugging
        )
        
        # Create wrapper that uses the evaluator
        def openfoam_wrapper(params):
            return run_openfoam_cfd(
                params, 
                evaluator=evaluator,
                use_alpha_sweep=USE_ALPHA_SWEEP
            )
        
        return openfoam_wrapper, evaluator
    else:
        print("\n" + "="*70)
        print("USING MOCK CFD (for testing)")
        print("="*70)
        return run_mock_cfd, None


# ============================================================================
# MAIN OPTIMIZATION WORKFLOW
# ============================================================================

if __name__ == "__main__":
    
    # Select CFD method
    cfd_function, cfd_evaluator = get_cfd_function()
    
    # ... [Keep your existing parameter setup] ...
    
    param_names = ['span', 'root_chord', 'tip_chord', 'sweep', 'dihedral',
                   'twist_root', 'twist_tip']
    for i in range(6): param_names.append(f'root_w_upper_{i}')
    for i in range(6): param_names.append(f'root_w_lower_{i}')
    for i in range(6): param_names.append(f'tip_w_upper_{i}')
    for i in range(6): param_names.append(f'tip_w_lower_{i}')
    
    # Use constrained parameter bounds to prevent inverted airfoils
    # Upper CST: (0.05, 0.5) - forces positive
    # Lower CST: (-0.5, -0.05) - forces negative
    param_bounds = constrained_parameter_bounds()
    
    # Create validator for parameter repair
    validator = GeometryValidator()
    
    # Initialize Optimizer
    from CFD_machine_learning import WingOptimizer
    optimizer = WingOptimizer(param_bounds, param_names)
    
    # ========================================================================
    # Phase 1: Initial DOE
    # ========================================================================
    print("\n" + "="*70)
    print("PHASE 1: Initial Design of Experiments (DOE)")
    print("="*70)
    
    if USE_REAL_CFD:
        n_init_samples = 10  # Fewer samples for real CFD
        print(f"Using {n_init_samples} initial samples (reduced for OpenFOAM)")
    else:
        n_init_samples = 20  # More samples for mock
        print(f"Using {n_init_samples} initial samples")
    
    X_init = optimizer.initial_sampling(n_samples=n_init_samples)
    
    # ========================================================================
    # Phase 2: Evaluate Initial Samples
    # ========================================================================
    print("\n" + "="*70)
    print("PHASE 2: Evaluating Initial Samples")
    print("="*70)
    
    y_init = {m: [] for m in optimizer.metrics}
    
    for i, params in enumerate(X_init):
        print(f"\nSample {i+1}/{n_init_samples}")
        
        # Repair parameters to ensure valid geometry
        params_fixed = validator.repair_parameter_vector(params, param_bounds)
        
        try:
            result = cfd_function(params_fixed)
            
            for m in optimizer.metrics:
                y_init[m].append(result[m])
            
            print(f"  CLmax: {result['CLmax']:.4f}, L/D: {result['L_D_max']:.2f}")
            
        except Exception as e:
            print(f"  ERROR: {e}")
            # Add penalty values on failure
            for m in optimizer.metrics:
                y_init[m].append(0.5 if m == 'CLmax' else 5.0)
    
    # Convert to numpy
    for m in optimizer.metrics:
        y_init[m] = np.array(y_init[m])
    
    # ========================================================================
    # Phase 3: Train Surrogate Models
    # ========================================================================
    print("\n" + "="*70)
    print("PHASE 3: Training Surrogate Models")
    print("="*70)
    
    optimizer.add_observations(X_init, y_init)
    
    # ========================================================================
    # Phase 4: Bayesian Optimization Loop
    # ========================================================================
    print("\n" + "="*70)
    print("PHASE 4: Iterative Bayesian Optimization")
    print("="*70)
    
    if USE_REAL_CFD:
        n_bo_iters = 10  # Fewer iterations for real CFD
        print(f"Running {n_bo_iters} BO iterations (reduced for OpenFOAM)")
    else:
        n_bo_iters = 25
        print(f"Running {n_bo_iters} BO iterations")
    
    best_clmax_history = []
    
    for i in range(n_bo_iters):
        print(f"\n{'='*70}")
        print(f"BO Iteration {i+1}/{n_bo_iters}")
        print(f"{'='*70}")
        
        # Suggest next design
        next_X = optimizer.suggest_next_sample(method='EI')
        
        # Repair parameters to ensure valid geometry
        next_X_fixed = validator.repair_parameter_vector(next_X, param_bounds)
        
        try:
            # Evaluate with CFD
            result = cfd_function(next_X_fixed)
            
            print(f"  CLmax: {result['CLmax']:.4f}, L/D: {result['L_D_max']:.2f}")
            
            # Add to training data
            y_new = {m: np.array([result[m]]) for m in optimizer.metrics}
            optimizer.add_observations(next_X_fixed.reshape(1, -1), y_new)
            
        except Exception as e:
            print(f"  ERROR in CFD: {e}")
            # Skip this iteration but continue
            continue
        
        # Track progress
        current_best = np.max(optimizer.y_observed['CLmax'])
        best_clmax_history.append(current_best)
        print(f"  Best CLmax so far: {current_best:.4f}")
    
    # ========================================================================
    # Phase 5: Final Optimization
    # ========================================================================
    print("\n" + "="*70)
    print("PHASE 5: Final Optimization of Surrogate Model")
    print("="*70)
    
    best_predicted_X, best_predicted_val = optimizer.optimize()
    
    # ========================================================================
    # Phase 6: Validation
    # ========================================================================
    print("\n" + "="*70)
    print("PHASE 6: Validation of Best Design")
    print("="*70)
    
    try:
        val_result = cfd_function(best_predicted_X)
        predicted_metrics = optimizer.predict(best_predicted_X, return_std=False)
        
        print("\nComparison: Predicted vs. Actual (Validation)")
        print(f"{'Metric':<12} | {'Predicted':<10} | {'Actual':<10} | {'Error (%)':<10}")
        print("-" * 55)
        for m in optimizer.metrics:
            pred = predicted_metrics[m]['mean'][0]
            actual = val_result[m]
            error = abs(pred - actual) / actual * 100 if actual != 0 else 0
            print(f"{m:<12} | {pred:10.4f} | {actual:10.4f} | {error:10.2f}%")
    
    except Exception as e:
        print(f"Validation failed: {e}")
    
    # ========================================================================
    # Phase 7: Analysis
    # ========================================================================
    print("\n" + "="*70)
    print("PHASE 7: Analysis and Visualization")
    print("="*70)
    
    optimizer.plot_convergence()
    optimizer.plot_prediction_quality('CLmax')
    optimizer.get_feature_importance('CLmax')
    
    # ========================================================================
    # Phase 8: Export Final Geometry
    # ========================================================================
    print("\n" + "="*70)
    print("PHASE 8: Exporting Optimized Geometry")
    print("="*70)
    
    # Validate and repair final design
    best_validated_X = validator.repair_parameter_vector(best_predicted_X, param_bounds)
    
    optimized_wing = ParametricWing()
    optimized_wing.from_parameter_vector(best_validated_X)
    
    # Enforce airfoil constraints
    optimized_wing.airfoil_root = validator.enforce_airfoil_constraints(optimized_wing.airfoil_root)
    optimized_wing.airfoil_tip = validator.enforce_airfoil_constraints(optimized_wing.airfoil_tip)
    
    # Run diagnostic check
    print("\nRunning geometry validation...")
    diag = diagnose_wing(optimized_wing)
    
    final_surface = optimized_wing.generate_surface()
    write_geometry("optimized_wing.csv", final_surface)
    
    # Export to OpenVSP
    wing_to_openvsp(optimized_wing, "optimized_wing.step")
    
    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "="*70)
    print("OPTIMIZATION COMPLETE")
    print("="*70)
    print(f"\nFinal Wing Parameters:")
    print(f"  Span:          {optimized_wing.span:.2f} m")
    print(f"  Root Chord:    {optimized_wing.root_chord:.2f} m")
    print(f"  Tip Chord:     {optimized_wing.tip_chord:.2f} m")
    print(f"  Aspect Ratio:  {optimized_wing.aspect_ratio:.2f}")
    print(f"  Area:          {optimized_wing.area:.2f} m²")
    print(f"  Sweep (LE):    {optimized_wing.sweep_LE:.2f}°")
    print(f"  Dihedral:      {optimized_wing.dihedral:.2f}°")
    
    if USE_REAL_CFD and cfd_evaluator is not None:
        print(f"\nCFD Statistics:")
        print(f"  Total evaluations: {len(cfd_evaluator.results_cache)}")
        print(f"  Cache hits saved time on duplicate geometries")
    
    print("\nOutput files:")
    print(f"  - optimized_wing.csv (surface mesh)")
    print(f"  - optimized_wing.step (CAD geometry)")
    print(f"  - optimized_wing.stl (STL mesh)")
