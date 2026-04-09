# OpenFOAM Integration Guide

## Overview

Your wing optimization code is now ready to work with OpenFOAM! This guide shows how to integrate your existing OpenFOAM runner files with the optimization framework.

## File Structure

```
your_project/
├── wing_optimization_main.py          # Modified main script (NEW)
├── openfoam_integration.py            # OpenFOAM interface (NEW)
├── CFD_machine_learning.py            # Your ML optimizer
├── openfoam_runner/
│   ├── __init__.py                    # Make it a package
│   ├── case_generator.py              # Your existing file
│   ├── runner.py                      # Your existing file
│   └── extractor.py                   # Your existing file
└── optimization_cases/                # Created automatically
    └── wing_case_*/                   # OpenFOAM cases
```

## Step 1: Make openfoam_runner a Python Package

Create `openfoam_runner/__init__.py`:

```python
"""
OpenFOAM Runner Package
"""

from . import case_generator
from . import runner
from . import extractor

__all__ = ['case_generator', 'runner', 'extractor']
```

## Step 2: Ensure Your OpenFOAM Files Have Required Functions

### case_generator.py should have:

```python
def generate_case(case_dir, stl_file, velocity, alpha, rho, nu, 
                  reference_area, reference_length):
    """
    Generate complete OpenFOAM case directory
    
    Args:
        case_dir: Path to case directory
        stl_file: Path to wing STL file
        velocity: Freestream velocity (m/s)
        alpha: Angle of attack (degrees)
        rho: Density (kg/m³)
        nu: Kinematic viscosity (m²/s)
        reference_area: Wing planform area (m²)
        reference_length: Reference chord length (m)
    """
    # Your implementation
    pass
```

### runner.py should have:

```python
def run_simulation(case_dir, solver='simpleFoam', parallel=True, n_processors=4):
    """
    Run OpenFOAM simulation
    
    Args:
        case_dir: Path to case directory
        solver: Solver name (simpleFoam, pimpleFoam, etc.)
        parallel: Whether to run in parallel
        n_processors: Number of processors for parallel run
    
    Returns:
        bool: True if successful
    """
    # Your implementation
    pass
```

### extractor.py should have:

```python
def extract_coefficients(case_dir, latest_time=True):
    """
    Extract force coefficients from simulation results
    
    Args:
        case_dir: Path to case directory
        latest_time: If True, use latest time; else use all times
    
    Returns:
        dict: {
            'CL': array of lift coefficients,
            'CD': array of drag coefficients,
            'Cm': array of moment coefficients (optional)
        }
    """
    # Your implementation
    # Typically reads from postProcessing/forceCoeffs/0/coefficient.dat
    pass
```

## Step 3: Update the Integration Code

If your `case_generator`, `runner`, or `extractor` functions have different names or signatures, update `openfoam_integration.py` accordingly.

### Example: If your extractor returns a different format

```python
# In openfoam_integration.py, modify _process_results():

def _process_results(self, raw_results, wing, flow_conditions):
    # Adjust based on YOUR extractor's output format
    
    # If your extractor returns: {'forces': {'lift': [...], 'drag': [...]}}
    if 'forces' in raw_results:
        CL = raw_results['forces']['lift'][-1]
        CD = raw_results['forces']['drag'][-1]
    
    # If your extractor returns: pd.DataFrame with columns ['Cl', 'Cd']
    elif isinstance(raw_results, pd.DataFrame):
        CL = raw_results['Cl'].iloc[-1]
        CD = raw_results['Cd'].iloc[-1]
    
    # etc...
```

## Step 4: Running the Optimization

### Quick Test (Mock CFD):

```python
python wing_optimization_main.py
```

This runs with `USE_REAL_CFD = False` (fast, for testing framework)

### Full Optimization (Real OpenFOAM):

Edit `wing_optimization_main.py`:

```python
USE_REAL_CFD = True      # Enable OpenFOAM
USE_ALPHA_SWEEP = False  # Single alpha per design (faster)
```

Then run:

```python
python wing_optimization_main.py
```

### High-Accuracy Mode (Alpha Sweep):

```python
USE_REAL_CFD = True
USE_ALPHA_SWEEP = True   # Run multiple alphas per design (slower but accurate)
```

## Step 5: Expected Workflow

When you run with `USE_REAL_CFD = True`:

1. **Initial DOE** (10 designs):
   - Each design takes ~5-30 minutes depending on mesh size
   - Total: ~1-5 hours

2. **Bayesian Optimization** (10 iterations):
   - Each iteration: 5-30 minutes
   - Total: ~1-5 hours

3. **Total time**: 2-10 hours for full optimization

## Step 6: Monitoring Progress

The script prints detailed status:

```
======================================================================
BO Iteration 5/10
======================================================================
  Generating geometry for case: wing_case_5_1234567
  Setting up OpenFOAM case...
  Running OpenFOAM simulation...
  Extracting force coefficients...
  CLmax: 1.2456, L/D: 18.34
  Best CLmax so far: 1.3201
```

OpenFOAM case directories are in `./optimization_cases/wing_case_*/`

## Step 7: Debugging

If something fails:

### Keep case files for inspection:

```python
evaluator = OpenFOAMCFDEvaluator(cleanup=False)  # Don't delete cases
```

### Check a specific case:

```bash
cd optimization_cases/wing_case_1_1234567/
ls -la
# Check:
# - constant/triSurface/wing.stl exists
# - system/ files are correct
# - log.simpleFoam for errors
```

### Run manually:

```bash
cd optimization_cases/wing_case_1_1234567/
blockMesh
snappyHexMesh -overwrite
simpleFoam
```

## Step 8: Customization

### Change flow conditions:

In `openfoam_integration.py`, modify default `flow_conditions`:

```python
flow_conditions = {
    'velocity': 100.0,     # Cruise speed
    'alpha': 5.0,          # Cruise alpha
    'rho': 0.4135,         # At 10,000m altitude
    'nu': 3.525e-5,        # At 10,000m altitude
}
```

### Change mesh resolution:

In your `case_generator.py`, adjust mesh parameters:

```python
# Finer mesh for better accuracy
refinement_level = 4  # Increase for finer mesh
boundary_layers = 5   # More layers near surface
```

### Parallel processing:

```python
runner.run_simulation(
    case_dir=str(case_dir),
    solver='simpleFoam',
    parallel=True,
    n_processors=8  # Use more cores
)
```

## Step 9: Advanced Features

### Enable result caching:

The integration automatically caches results to avoid re-running identical geometries. Cache is stored in memory during the run.

### Alpha sweep for accurate CLmax:

```python
USE_ALPHA_SWEEP = True
```

This runs simulations at: -5°, -2.5°, 0°, 2.5°, 5°, 7.5°, ... 17.5°, 20°

Finds actual CLmax from the curve.

### Export best design for further analysis:

After optimization completes:

```bash
# Files created:
optimized_wing.step  # Import into CAD
optimized_wing.stl   # Import into mesh generator
optimized_wing.csv   # Surface point cloud
```

## Common Issues and Solutions

### Issue 1: "OpenFOAM runner not found"

**Solution**: Add to Python path:

```python
import sys
sys.path.insert(0, '/path/to/your/openfoam_runner/parent/directory')
```

Or install as package:

```bash
cd your_project
pip install -e .
```

### Issue 2: STL file not created

**Solution**: Check OpenVSP is working:

```python
import openvsp as vsp
vsp.ClearVSPModel()
# Should not error
```

### Issue 3: OpenFOAM simulation fails

**Solution**: Check logs:

```bash
tail optimization_cases/wing_case_*/log.simpleFoam
```

Common fixes:
- Increase initial mesh size
- Check boundary conditions
- Verify STL geometry (open in ParaView)

### Issue 4: Results are unrealistic

**Solution**: 
- Verify extractor is reading correct files
- Check units (OpenFOAM uses SI)
- Validate with known airfoil

## Performance Tips

1. **Start small**: Test with 5 initial samples and 5 BO iterations
2. **Use coarse mesh**: Faster iterations, still useful for optimization
3. **Enable cleanup**: Save disk space by deleting old cases
4. **Monitor memory**: Each case can be 100MB-1GB
5. **Use parallel**: Speed up with multiple cores per simulation

## Example Complete Run

```python
# wing_optimization_main.py

USE_REAL_CFD = True
USE_ALPHA_SWEEP = False

# This will:
# 1. Generate 10 initial wing designs
# 2. Run OpenFOAM on each (~3 hours)
# 3. Train surrogate models
# 4. Run 10 BO iterations (~3 hours)
# 5. Export optimized wing geometry
# Total time: ~6 hours
```

## Next Steps

1. **Validate**: Run optimized design in high-fidelity CFD
2. **Refine**: Use finer mesh for final design
3. **Analyze**: Check pressure distributions, flow patterns
4. **Wind tunnel**: Correlate with experimental data
5. **Iterate**: Add more design variables or constraints

## Questions?

If you encounter issues:

1. Check that your `case_generator.py`, `runner.py`, and `extractor.py` have the expected function signatures
2. Verify OpenFOAM is installed and in PATH
3. Test with a single case manually before running optimization
4. Enable verbose logging in the runner
