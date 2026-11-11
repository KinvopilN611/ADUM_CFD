# OpenFOAM Integration Setup Checklist

## Pre-Integration Checklist

### ✓ 1. Verify Your OpenFOAM Runner Files

Go to your `openfoam_runner` folder and verify you have:

- [ ] `case_generator.py` - Creates OpenFOAM case directories
- [ ] `runner.py` - Runs OpenFOAM simulations  
- [ ] `extractor.py` - Extracts CL, CD from results

### ✓ 2. Required Function Signatures

Check that your files have these functions (names can be different, but functionality should match):

#### case_generator.py
```python
def generate_case(case_dir, stl_file, velocity, alpha, rho, nu, 
                  reference_area, reference_length):
    """Create complete OpenFOAM case"""
    pass
```

#### runner.py
```python
def run_simulation(case_dir, solver='simpleFoam', parallel=True, n_processors=4):
    """Run the simulation"""
    pass
```

#### extractor.py
```python
def extract_coefficients(case_dir, latest_time=True):
    """Extract CL, CD, Cm from results"""
    return {'CL': [...], 'CD': [...], 'Cm': [...]}
```

If your functions have **different names or parameters**, you'll need to modify `openfoam_integration.py` accordingly.

### ✓ 3. Make openfoam_runner a Python Package

Create `openfoam_runner/__init__.py`:

```python
from . import case_generator
from . import runner
from . import extractor

__all__ = ['case_generator', 'runner', 'extractor']
```

**File to use**: Copy `openfoam_runner__init__.py` → `openfoam_runner/__init__.py`

---

## Integration Steps

### Step 1: File Placement

Place these NEW files in your project directory:

```
your_project/
├── openfoam_integration.py         ← NEW
├── wing_optimization_main.py       ← NEW (modified version of your original)
├── test_integration.py             ← NEW
├── INTEGRATION_GUIDE.md            ← NEW
├── your_original_script.py         ← YOUR EXISTING FILE
├── CFD_machine_learning.py         ← YOUR EXISTING FILE
└── openfoam_runner/
    ├── __init__.py                 ← NEW (from openfoam_runner__init__.py)
    ├── case_generator.py           ← YOUR EXISTING FILE
    ├── runner.py                   ← YOUR EXISTING FILE
    └── extractor.py                ← YOUR EXISTING FILE
```

### Step 2: Update Import Statements

In `openfoam_integration.py` and `test_integration.py`, change:

```python
from your_main_script import ParametricWing, wing_to_openvsp
```

To match your actual filename:

```python
from [YOUR_ACTUAL_FILENAME] import ParametricWing, wing_to_openvsp
```

### Step 3: Adapt to Your OpenFOAM Functions

If your `case_generator`, `runner`, or `extractor` have different signatures, modify `openfoam_integration.py`:

#### Example: Different case_generator signature

If your function is:
```python
def setup_case(directory, geometry_file, **kwargs):
    pass
```

Then in `openfoam_integration.py`, change:
```python
# FROM:
case_generator.generate_case(
    case_dir=str(case_dir),
    stl_file=str(stl_path),
    velocity=flow_conditions['velocity'],
    ...
)

# TO:
case_generator.setup_case(
    directory=str(case_dir),
    geometry_file=str(stl_path),
    velocity=flow_conditions['velocity'],
    ...
)
```

#### Example: Different extractor output format

If your extractor returns a DataFrame:
```python
def extract_coefficients(case_dir):
    return pd.DataFrame({'Cl': [...], 'Cd': [...]})
```

Then modify `_process_results()`:
```python
def _process_results(self, raw_results, wing, flow_conditions):
    if isinstance(raw_results, pd.DataFrame):
        CL = raw_results['Cl'].iloc[-1]
        CD = raw_results['Cd'].iloc[-1]
    else:
        CL = raw_results.get('CL', [0.0])[-1]
        CD = raw_results.get('CD', [0.0])[-1]
    # ... rest of function
```

### Step 4: Run Tests

```bash
# Test 1: Verify imports and setup
python test_integration.py

# Test 2: Run with MOCK CFD (fast, tests framework)
python wing_optimization_main.py
# (Make sure USE_REAL_CFD = False)

# Test 3: Run ONE iteration with real OpenFOAM
# Edit wing_optimization_main.py:
#   USE_REAL_CFD = True
#   n_init_samples = 1
#   n_bo_iters = 0
python wing_optimization_main.py
```

### Step 5: Full Optimization

Once Test 3 succeeds, run full optimization:

```python
# In wing_optimization_main.py:
USE_REAL_CFD = True
USE_ALPHA_SWEEP = False  # Start with single alpha
n_init_samples = 10
n_bo_iters = 10
```

```bash
python wing_optimization_main.py
```

---

## Common Customizations

### 1. Change Flow Conditions

In `openfoam_integration.py`, modify:

```python
def evaluate(self, wing, flow_conditions=None):
    if flow_conditions is None:
        flow_conditions = {
            'velocity': 50.0,    # ← Change this
            'alpha': 5.0,        # ← Change this
            'rho': 1.225,        # ← Change this
            'nu': 1.5e-5,        # ← Change this
        }
```

### 2. Change Number of Optimization Samples

In `wing_optimization_main.py`:

```python
if USE_REAL_CFD:
    n_init_samples = 10   # ← Fewer for OpenFOAM (slow)
else:
    n_init_samples = 20   # ← More for mock (fast)

if USE_REAL_CFD:
    n_bo_iters = 10       # ← Fewer iterations
else:
    n_bo_iters = 25       # ← More iterations
```

### 3. Keep Case Files for Debugging

In `openfoam_integration.py`:

```python
evaluator = OpenFOAMCFDEvaluator(
    base_case_dir="./optimization_cases",
    cleanup=False  # ← Keep files for inspection
)
```

### 4. Parallel Processing

In `openfoam_integration.py`:

```python
runner.run_simulation(
    case_dir=str(case_dir),
    solver='simpleFoam',
    parallel=True,
    n_processors=8  # ← Use more cores
)
```

---

## Troubleshooting

### Problem: "Module 'openfoam_runner' not found"

**Solution**: Add to Python path:

```python
import sys
sys.path.insert(0, '/path/to/directory/containing/openfoam_runner')
```

### Problem: "Function 'generate_case' not found"

**Solution**: Your function has a different name. Update the import in `openfoam_integration.py`

### Problem: OpenFOAM simulation fails

**Solution**: 
1. Set `cleanup=False` to keep case files
2. Go to `optimization_cases/wing_case_*/`
3. Run manually:
   ```bash
   cd optimization_cases/wing_case_1_*/
   blockMesh
   snappyHexMesh -overwrite
   simpleFoam
   ```
4. Check logs for errors

### Problem: Results are all zeros or NaN

**Solution**: 
1. Check that your `extractor.py` is reading the correct files
2. Verify postProcessing directories exist
3. Check units (OpenFOAM uses SI units)

---

## Quick Reference

### File Purposes

| File | Purpose |
|------|---------|
| `openfoam_integration.py` | Bridge between optimization and OpenFOAM |
| `wing_optimization_main.py` | Main optimization script (can switch mock/real) |
| `test_integration.py` | Verify everything is connected |
| `openfoam_runner/__init__.py` | Make OpenFOAM files importable |

### Key Configuration Flags

| Flag | Location | Purpose |
|------|----------|---------|
| `USE_REAL_CFD` | `wing_optimization_main.py` | Toggle mock vs real OpenFOAM |
| `USE_ALPHA_SWEEP` | `wing_optimization_main.py` | Run multiple alphas per design |
| `cleanup` | `openfoam_integration.py` | Keep or delete case files |

### Typical Runtimes (single design)

| Configuration | Time |
|--------------|------|
| Mock CFD | < 1 second |
| Real CFD (single alpha) | 5-30 minutes |
| Real CFD (alpha sweep) | 1-4 hours |

---

## Success Criteria

You'll know everything is working when:

- [ ] `test_integration.py` passes all tests
- [ ] Mock CFD optimization completes successfully  
- [ ] Single OpenFOAM case runs without errors
- [ ] Full optimization produces reasonable CLmax values (0.8 - 1.8)
- [ ] Output files are created (STEP, STL, CSV)

---

## Next Steps After Integration

1. **Validate results**: Compare with known airfoil data
2. **Refine mesh**: Increase resolution for final designs
3. **Add constraints**: Structural, manufacturing, etc.
4. **Multi-objective**: Optimize CL and L/D simultaneously
5. **Wind tunnel**: Correlate with experimental data

---

## Need Help?

If you get stuck:

1. Check `INTEGRATION_GUIDE.md` for detailed examples
2. Run `test_integration.py` to diagnose issues
3. Enable verbose logging in your OpenFOAM runner
4. Test individual components separately before full integration
