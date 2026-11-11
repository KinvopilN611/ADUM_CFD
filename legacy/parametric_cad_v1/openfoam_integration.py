"""
OpenFOAM Integration Module
Connects ParametricWing optimization with OpenFOAM CFD simulations
"""

import numpy as np
import os
import sys
import shutil
import json
from pathlib import Path

# Import OpenFOAM runner modules
# Adjust these imports based on your actual file structure
try:
    from openfoam_runner import case_generator
    from openfoam_runner import runner
    from openfoam_runner import extractor
    OPENFOAM_AVAILABLE = True
except ImportError as e:
    print(f"Warning: OpenFOAM runner not found: {e}")
    print("Make sure openfoam_runner folder is in your Python path")
    OPENFOAM_AVAILABLE = False


class OpenFOAMCFDEvaluator:
    """
    Handles CFD evaluation of wing designs using OpenFOAM
    """
    def __init__(self, base_case_dir="./openfoam_cases", cleanup=True):
        """
        Args:
            base_case_dir: Directory where OpenFOAM cases will be created
            cleanup: Whether to delete case directories after extraction
        """
        self.base_case_dir = Path(base_case_dir)
        self.base_case_dir.mkdir(exist_ok=True)
        self.cleanup = cleanup
        self.case_counter = 0
        
        # Cache for avoiding re-running identical geometries
        self.results_cache = {}
        
    def _get_case_name(self, params):
        """Generate unique case name from parameters"""
        # Use hash for uniqueness
        param_hash = hash(params.tobytes())
        self.case_counter += 1
        return f"wing_case_{self.case_counter}_{abs(param_hash)}"
    
    def _check_cache(self, params):
        """Check if we've already evaluated these parameters"""
        param_key = params.tobytes()
        return self.results_cache.get(param_key, None)
    
    def _add_to_cache(self, params, results):
        """Cache results for these parameters"""
        param_key = params.tobytes()
        self.results_cache[param_key] = results
    
    def evaluate(self, wing, flow_conditions=None):
        """
        Run OpenFOAM CFD simulation for a wing design
        
        Args:
            wing: ParametricWing object
            flow_conditions: Dict with 'velocity', 'alpha', 'rho', 'nu'
        
        Returns:
            dict: Results containing CL, CD, CLmax, L_D_max, etc.
        """
        if not OPENFOAM_AVAILABLE:
            raise RuntimeError("OpenFOAM runner modules not available")
        
        # Default flow conditions
        if flow_conditions is None:
            flow_conditions = {
                'velocity': 50.0,      # m/s
                'alpha': 5.0,          # degrees
                'rho': 1.225,          # kg/m³
                'nu': 1.5e-5,          # m²/s (kinematic viscosity)
            }
        
        # Generate case name
        params = wing.to_parameter_vector()
        case_name = self._get_case_name(params)
        case_dir = self.base_case_dir / case_name
        
        # Check cache
        cached_result = self._check_cache(params)
        if cached_result is not None:
            print(f"  Using cached results for similar geometry")
            return cached_result
        
        try:
            # Step 1: Export geometry to STL
            print(f"  Generating geometry for case: {case_name}")
            stl_path = case_dir / "constant" / "triSurface" / "wing.stl"
            stl_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Use your existing OpenVSP export
            try:
                from parametric_CAD_baseline import wing_to_openvsp
            except ImportError:
                from .parametric_CAD_baseline import wing_to_openvsp
            except ImportError:
                from parametric_CAD.parametric_CAD_baseline import wing_to_openvsp
            temp_step = str(case_dir / "wing.step")
            wing_to_openvsp(wing, temp_step)
            
            # OpenVSP should have created wing.stl
            temp_stl = temp_step.replace('.step', '.stl')
            if os.path.exists(temp_stl):
                shutil.move(temp_stl, str(stl_path))
            else:
                raise FileNotFoundError(f"STL file not created: {temp_stl}")
            
            # Step 2: Generate OpenFOAM case
            print(f"  Setting up OpenFOAM case...")
            generator = case_generator.CaseGenerator(str(case_dir), str(stl_path))
            generator.generate_case(
                aoa=flow_conditions['alpha'], 
                velocity_mag=flow_conditions['velocity'],
                rho=flow_conditions['rho'],
                nu=flow_conditions['nu'],
                ref_area=wing.area,
                ref_length=wing.root_chord
            )
            
            # Step 3: Run OpenFOAM simulation
            print(f"  Running OpenFOAM simulation...")
            runner.run_simulation(
                case_dir=str(case_dir),
                solver='simpleFoam',  # or your preferred solver
                parallel=True,
                n_processors=4
            )
            
            # Step 4: Extract results
            print(f"  Extracting force coefficients...")
            results = extractor.extract_coefficients(
                case_dir=str(case_dir),
                latest_time=True
            )
            
            # Step 5: Process results into optimization metrics
            processed_results = self._process_results(results, wing, flow_conditions)
            
            # Cache results
            self._add_to_cache(params, processed_results)
            
            # Cleanup if requested
            if self.cleanup:
                print(f"  Cleaning up case directory...")
                shutil.rmtree(case_dir)
            
            return processed_results
            
        except Exception as e:
            print(f"  ERROR in CFD evaluation: {e}")
            import traceback
            traceback.print_exc()
            
            # Return penalized values on failure
            return {
                'CLmax': 0.5,
                'L_D_max': 5.0,
                'alpha_stall': 10.0,
                'CL0': 0.0,
                'Cm_cruise': 0.0,
                'failed': True
            }
    
    def _process_results(self, raw_results, wing, flow_conditions):
        """
        Convert raw OpenFOAM output to optimization metrics
        
        Args:
            raw_results: Dict from extractor with CL, CD arrays over time/iterations
            wing: ParametricWing object
            flow_conditions: Flow condition dict
        
        Returns:
            dict: Processed metrics for optimization
        """
        # Extract converged values (last iteration or time average)
        CL = raw_results.get('CL', [0.0])[-1]
        CD = raw_results.get('CD', [0.0])[-1]
        Cm = raw_results.get('Cm', [0.0])[-1] if 'Cm' in raw_results else 0.0
        
        # Calculate L/D
        L_D = CL / CD if CD > 0.001 else 0.0
        
        # Estimate CLmax (would need alpha sweep in production)
        # For single alpha run, we approximate
        alpha_rad = np.radians(flow_conditions['alpha'])
        CL_alpha = CL / alpha_rad if alpha_rad > 0.01 else 5.0  # Lift curve slope
        
        # Simple stall estimation (linear until ~15 degrees)
        alpha_stall_est = 15.0  # degrees, conservative estimate
        CLmax_est = CL_alpha * np.radians(alpha_stall_est)
        
        # CL at zero alpha (extrapolate from current point)
        CL0 = CL - CL_alpha * alpha_rad
        
        return {
            'CLmax': float(CLmax_est),
            'L_D_max': float(L_D),
            'alpha_stall': float(alpha_stall_est),
            'CL0': float(CL0),
            'Cm_cruise': float(Cm),
            'CL': float(CL),
            'CD': float(CD),
            'failed': False
        }
    
    def run_alpha_sweep(self, wing, alpha_range=None, flow_conditions=None):
        """
        Run multiple simulations at different angles of attack
        to accurately determine CLmax and stall characteristics
        
        Args:
            wing: ParametricWing object
            alpha_range: List or array of alpha values to test
            flow_conditions: Base flow conditions
        
        Returns:
            dict: Complete aerodynamic characterization
        """
        if alpha_range is None:
            alpha_range = np.arange(-5, 20, 2.5)  # -5° to 20° in 2.5° steps
        
        if flow_conditions is None:
            flow_conditions = {
                'velocity': 50.0,
                'rho': 1.225,
                'nu': 1.5e-5,
            }
        
        CL_values = []
        CD_values = []
        Cm_values = []
        
        print(f"  Running alpha sweep: {len(alpha_range)} angles")
        
        for alpha in alpha_range:
            conditions = flow_conditions.copy()
            conditions['alpha'] = alpha
            
            result = self.evaluate(wing, conditions)
            
            if not result.get('failed', False):
                CL_values.append(result['CL'])
                CD_values.append(result['CD'])
                Cm_values.append(result['Cm_cruise'])
            else:
                # If simulation failed, mark this alpha as invalid
                CL_values.append(np.nan)
                CD_values.append(np.nan)
                Cm_values.append(np.nan)
        
        CL_array = np.array(CL_values)
        CD_array = np.array(CD_values)
        
        # Find CLmax
        valid_mask = ~np.isnan(CL_array)
        if np.any(valid_mask):
            CLmax = np.max(CL_array[valid_mask])
            CLmax_idx = np.argmax(CL_array[valid_mask])
            alpha_stall = alpha_range[valid_mask][CLmax_idx]
            
            # Find best L/D
            L_D_array = CL_array / CD_array
            L_D_max = np.max(L_D_array[valid_mask])
            
            # Zero-lift alpha
            CL0_idx = np.argmin(np.abs(CL_array[valid_mask]))
            CL0 = CL_array[valid_mask][CL0_idx]
            
        else:
            # All simulations failed
            CLmax = 0.5
            alpha_stall = 10.0
            L_D_max = 5.0
            CL0 = 0.0
        
        return {
            'CLmax': float(CLmax),
            'alpha_stall': float(alpha_stall),
            'L_D_max': float(L_D_max),
            'CL0': float(CL0),
            'Cm_cruise': float(np.nanmean(Cm_values)),
            'CL_curve': CL_array,
            'CD_curve': CD_array,
            'alpha_range': alpha_range,
            'failed': False
        }


def run_openfoam_cfd(params, evaluator=None, use_alpha_sweep=False):
    """
    Wrapper function compatible with your optimization loop
    
    Args:
        params: Parameter vector for wing
        evaluator: OpenFOAMCFDEvaluator instance (created if None)
        use_alpha_sweep: If True, run full alpha sweep (slower but accurate)
    
    Returns:
        dict: Metrics for optimization
    """
    # Import your wing class
    from wing_optimization_main import ParametricWing  # Adjust import
    
    # Create evaluator if not provided
    if evaluator is None:
        evaluator = OpenFOAMCFDEvaluator(cleanup=True)
    
    # Create wing from parameters
    wing = ParametricWing()
    wing.from_parameter_vector(params)
    
    # Run CFD
    if use_alpha_sweep:
        results = evaluator.run_alpha_sweep(wing)
    else:
        results = evaluator.evaluate(wing)
    
    return results


# Example usage in your optimization script:
if __name__ == "__main__":
    # Test the integration
    from wing_optimization_main import ParametricWing
    
    # Create test wing
    wing = ParametricWing()
    wing.span = 10.0
    wing.root_chord = 2.0
    wing.tip_chord = 1.0
    
    # Create evaluator
    evaluator = OpenFOAMCFDEvaluator(cleanup=False)  # Keep files for inspection
    
    # Run single evaluation
    print("Testing single alpha evaluation...")
    results = evaluator.evaluate(wing)
    print(f"Results: {results}")
    
    # Run alpha sweep (more accurate but slower)
    print("\nTesting alpha sweep...")
    results_sweep = evaluator.run_alpha_sweep(wing)
    print(f"CLmax: {results_sweep['CLmax']:.4f}")
    print(f"L/D_max: {results_sweep['L_D_max']:.2f}")
