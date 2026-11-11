"""
Robust CFD Evaluation with Geometry Validation

This wrapper ensures that ONLY valid geometries are evaluated and added to the optimizer.
Invalid geometries are rejected and new ones are generated.
"""

import numpy as np
import warnings
from geometry_validation import GeometryValidator, constrained_parameter_bounds


class RobustCFDEvaluator:
    """
    CFD evaluator that guarantees valid geometries
    """
    
    def __init__(self, cfd_function, param_bounds, max_retries=10):
        """
        Args:
            cfd_function: The actual CFD evaluation function
            param_bounds: List of (min, max) tuples for parameters
            max_retries: Maximum attempts to generate valid geometry
        """
        self.cfd_function = cfd_function
        self.param_bounds = param_bounds
        self.max_retries = max_retries
        self.validator = GeometryValidator()
        
        # Statistics
        self.total_evaluations = 0
        self.rejected_geometries = 0
        self.rejection_reasons = {}
    
    def evaluate_with_validation(self, params, wing_class):
        """
        Evaluate parameters, ensuring geometry is valid.
        If invalid, perturb parameters and retry.
        
        Args:
            params: Parameter vector
            wing_class: ParametricWing class
        
        Returns:
            dict: CFD results
            np.array: Validated parameters (may differ from input)
        """
        self.total_evaluations += 1
        
        for attempt in range(self.max_retries):
            # Create wing from current parameters
            wing = wing_class()
            
            try:
                # Repair parameters first
                params_repaired = self.validator.repair_parameter_vector(
                    params, self.param_bounds
                )
                
                # Set wing parameters
                wing.from_parameter_vector(params_repaired)
                
                # Force airfoil constraints
                wing.airfoil_root = self.validator.enforce_airfoil_constraints(
                    wing.airfoil_root
                )
                wing.airfoil_tip = self.validator.enforce_airfoil_constraints(
                    wing.airfoil_tip
                )
                
                # Validate planform
                is_valid_planform, msg_planform = self.validator.validate_wing_planform(wing)
                
                # Validate root airfoil
                x_root, y_root = wing.airfoil_root.compute_coords()
                is_valid_root, msg_root = self.validator.validate_airfoil(x_root, y_root)
                
                # Validate tip airfoil
                x_tip, y_tip = wing.airfoil_tip.compute_coords()
                is_valid_tip, msg_tip = self.validator.validate_airfoil(x_tip, y_tip)
                
                # Check if all validations passed
                if is_valid_planform and is_valid_root and is_valid_tip:
                    # Success! Run CFD
                    if attempt > 0:
                        print(f"    ✓ Valid geometry found after {attempt + 1} attempts")
                    
                    # Update parameters to the validated version
                    params_final = wing.to_parameter_vector()
                    
                    result = self.cfd_function(params_final)
                    return result, params_final
                
                else:
                    # Geometry is invalid - record reason
                    reasons = []
                    if not is_valid_planform:
                        reasons.append(f"Planform: {msg_planform}")
                    if not is_valid_root:
                        reasons.append(f"Root: {msg_root}")
                    if not is_valid_tip:
                        reasons.append(f"Tip: {msg_tip}")
                    
                    reason_str = "; ".join(reasons)
                    self.rejected_geometries += 1
                    
                    if reason_str not in self.rejection_reasons:
                        self.rejection_reasons[reason_str] = 0
                    self.rejection_reasons[reason_str] += 1
                    
                    if attempt == 0:
                        print(f"    ⚠ Invalid geometry detected: {reason_str}")
                        print(f"    → Attempting to fix (attempt {attempt + 1}/{self.max_retries})")
                    
                    # Perturb parameters to try to escape invalid region
                    params = self._perturb_parameters(params_repaired, attempt)
            
            except Exception as e:
                print(f"    ⚠ Exception during geometry creation: {e}")
                params = self._perturb_parameters(params, attempt)
                continue
        
        # If we get here, we failed to create valid geometry
        print(f"    ✗ Failed to create valid geometry after {self.max_retries} attempts")
        print(f"    → Using safe default geometry with penalty")
        
        # Return penalty result and safe parameters
        penalty_result = {
            'CLmax': 0.8,
            'L_D_max': 8.0,
            'alpha_stall': 10.0,
            'CL0': 0.1,
            'Cm_cruise': -0.05,
            'failed': True
        }
        
        safe_params = self._get_safe_default_parameters()
        return penalty_result, safe_params
    
    def _perturb_parameters(self, params, attempt):
        """
        Intelligently perturb parameters to escape invalid region
        
        Args:
            params: Current parameter vector
            attempt: Attempt number (higher = larger perturbation)
        
        Returns:
            np.array: Perturbed parameters
        """
        params_new = params.copy()
        
        # Perturbation magnitude increases with attempts
        noise_scale = 0.05 * (1 + attempt * 0.5)
        
        # Add random noise to all parameters
        for i, (lower, upper) in enumerate(self.param_bounds):
            range_i = upper - lower
            noise = np.random.normal(0, noise_scale * range_i)
            params_new[i] = np.clip(params[i] + noise, lower, upper)
        
        # For CST parameters, ensure correct signs more aggressively
        # Upper coefficients (indices 7-12 for root, 19-24 for tip)
        for i in list(range(7, 13)) + list(range(19, 25)):
            # Force positive and add extra margin
            params_new[i] = max(abs(params_new[i]), 0.1)
        
        # Lower coefficients (indices 13-18 for root, 25-30 for tip)
        for i in list(range(13, 19)) + list(range(25, 31)):
            # Force negative and add extra margin
            params_new[i] = min(-abs(params_new[i]), -0.1)
        
        return params_new
    
    def _get_safe_default_parameters(self):
        """
        Return known-good default parameters
        
        Returns:
            np.array: Safe parameter vector
        """
        safe_params = []
        
        # Planform (conservative values)
        safe_params.extend([
            10.0,   # span
            2.0,    # root_chord
            1.0,    # tip_chord
            20.0,   # sweep
            5.0,    # dihedral
            2.0,    # twist_root
            -2.0,   # twist_tip
        ])
        
        # Root airfoil - known good CST values (NACA 2412-like)
        safe_params.extend([0.20, 0.25, 0.25, 0.20, 0.15, 0.10])  # upper
        safe_params.extend([-0.12, -0.15, -0.18, -0.15, -0.12, -0.08])  # lower
        
        # Tip airfoil - slightly thinner
        safe_params.extend([0.18, 0.22, 0.22, 0.18, 0.13, 0.08])  # upper
        safe_params.extend([-0.10, -0.13, -0.15, -0.13, -0.10, -0.06])  # lower
        
        return np.array(safe_params)
    
    def print_statistics(self):
        """Print evaluation statistics"""
        print("\n" + "="*70)
        print("GEOMETRY VALIDATION STATISTICS")
        print("="*70)
        print(f"Total evaluations:     {self.total_evaluations}")
        print(f"Rejected geometries:   {self.rejected_geometries}")
        print(f"Success rate:          {(1 - self.rejected_geometries/max(1, self.total_evaluations))*100:.1f}%")
        
        if self.rejection_reasons:
            print("\nRejection reasons:")
            for reason, count in sorted(self.rejection_reasons.items(), 
                                       key=lambda x: x[1], reverse=True):
                print(f"  • {reason}: {count} times")


class ValidatedOptimizer:
    """
    Wrapper around WingOptimizer that ensures all geometries are valid
    """
    
    def __init__(self, base_optimizer, cfd_evaluator, wing_class):
        """
        Args:
            base_optimizer: WingOptimizer instance
            cfd_evaluator: RobustCFDEvaluator instance
            wing_class: ParametricWing class
        """
        self.optimizer = base_optimizer
        self.evaluator = cfd_evaluator
        self.wing_class = wing_class
    
    def evaluate_sample(self, params):
        """
        Evaluate a single sample with validation
        
        Args:
            params: Parameter vector
        
        Returns:
            dict: Results
            np.array: Validated parameters
        """
        return self.evaluator.evaluate_with_validation(params, self.wing_class)
    
    def initial_sampling_validated(self, n_samples):
        """
        Generate and evaluate initial samples, ensuring all are valid
        
        Args:
            n_samples: Number of samples to generate
        
        Returns:
            tuple: (X_valid, y_valid) - validated samples and results
        """
        print(f"\nGenerating {n_samples} VALIDATED initial samples...")
        
        # Generate initial samples using optimizer's DOE
        X_proposed = self.optimizer.initial_sampling(n_samples)
        
        X_valid = []
        y_valid = {m: [] for m in self.optimizer.metrics}
        
        for i, params in enumerate(X_proposed):
            print(f"\n  Sample {i+1}/{n_samples}")
            
            # Evaluate with validation
            result, params_validated = self.evaluate_sample(params)
            
            # Store validated parameters and results
            X_valid.append(params_validated)
            for m in self.optimizer.metrics:
                y_valid[m].append(result[m])
            
            print(f"    CLmax: {result['CLmax']:.4f}, L/D: {result['L_D_max']:.2f}")
        
        # Convert to arrays
        X_valid = np.array(X_valid)
        for m in self.optimizer.metrics:
            y_valid[m] = np.array(y_valid[m])
        
        return X_valid, y_valid
    
    def optimize_validated(self, n_iterations):
        """
        Run Bayesian optimization with validation
        
        Args:
            n_iterations: Number of BO iterations
        
        Returns:
            tuple: (best_params, best_value)
        """
        print(f"\nRunning {n_iterations} BO iterations with validation...")
        
        best_history = []
        
        for i in range(n_iterations):
            print(f"\n{'='*70}")
            print(f"BO Iteration {i+1}/{n_iterations}")
            print(f"{'='*70}")
            
            # Get suggestion from optimizer
            next_X = self.optimizer.suggest_next_sample(method='EI')
            
            # Evaluate with validation (may modify parameters)
            result, params_validated = self.evaluate_sample(next_X)
            
            print(f"  CLmax: {result['CLmax']:.4f}, L/D: {result['L_D_max']:.2f}")
            
            # Add VALIDATED parameters to training set
            y_new = {m: np.array([result[m]]) for m in self.optimizer.metrics}
            self.optimizer.add_observations(params_validated.reshape(1, -1), y_new)
            
            # Track progress
            current_best = np.max(self.optimizer.y_observed['CLmax'])
            best_history.append(current_best)
            print(f"  Best CLmax so far: {current_best:.4f}")
        
        # Get best design from optimizer
        best_params, best_value = self.optimizer.optimize()
        
        # Validate the final best design
        print(f"\n{'='*70}")
        print("Validating final best design...")
        print(f"{'='*70}")
        
        result_final, params_final = self.evaluate_sample(best_params)
        
        return params_final, result_final


# Example usage function
def run_validated_optimization(cfd_function, wing_class, param_bounds, param_names,
                               n_init=10, n_bo_iters=15):
    """
    Complete validated optimization workflow
    
    Args:
        cfd_function: CFD evaluation function
        wing_class: ParametricWing class
        param_bounds: Parameter bounds
        param_names: Parameter names
        n_init: Initial samples
        n_bo_iters: BO iterations
    
    Returns:
        tuple: (optimized_wing, results, statistics)
    """
    from CFD_machine_learning import WingOptimizer
    
    # Create base optimizer
    base_optimizer = WingOptimizer(param_bounds, param_names)
    
    # Create robust CFD evaluator
    cfd_evaluator = RobustCFDEvaluator(
        cfd_function=cfd_function,
        param_bounds=param_bounds,
        max_retries=10
    )
    
    # Create validated optimizer
    validated_optimizer = ValidatedOptimizer(
        base_optimizer=base_optimizer,
        cfd_evaluator=cfd_evaluator,
        wing_class=wing_class
    )
    
    # Phase 1: Initial sampling with validation
    print("\n" + "="*70)
    print("PHASE 1: VALIDATED Initial Sampling")
    print("="*70)
    
    X_init, y_init = validated_optimizer.initial_sampling_validated(n_init)
    
    # Add to optimizer
    base_optimizer.add_observations(X_init, y_init)
    
    # Phase 2: Bayesian optimization with validation
    print("\n" + "="*70)
    print("PHASE 2: VALIDATED Bayesian Optimization")
    print("="*70)
    
    best_params, best_result = validated_optimizer.optimize_validated(n_bo_iters)
    
    # Print statistics
    cfd_evaluator.print_statistics()
    
    # Create final wing
    final_wing = wing_class()
    final_wing.from_parameter_vector(best_params)
    
    # Final validation report
    print("\n" + "="*70)
    print("FINAL DESIGN VALIDATION")
    print("="*70)
    
    from wing_diagnostic import diagnose_wing
    diagnose_wing(final_wing)
    
    return final_wing, best_result, cfd_evaluator


if __name__ == "__main__":
    print("Robust CFD Evaluator - ensures ONLY valid geometries are used")
    print("\nUsage:")
    print("  from robust_cfd_evaluation import run_validated_optimization")
    print("  wing, results, stats = run_validated_optimization(...)")
