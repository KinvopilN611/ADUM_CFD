# Inverted Wing Geometry - Problem & Solutions

## 🔴 The Problem: Why Your Wing is Inside-Out

Your optimizer found a wing with **inverted airfoils**. Here's what happened:

### Root Cause

CST (Class-Shape Transformation) airfoils use coefficients that control surface shape:
- **Upper surface coefficients** (`w_upper`): Should be **POSITIVE** to curve upward
- **Lower surface coefficients** (`w_lower`): Should be **NEGATIVE** to curve downward

**Your optimizer found:**
```python
w_upper = [-0.3, -0.2, -0.1, ...]  # ❌ NEGATIVE (wrong!)
w_lower = [+0.2, +0.3, +0.4, ...]  # ❌ POSITIVE (wrong!)
```

**This creates:**
```
      ___________  ← Lower surface (should be on bottom!)
     /           \
    /             \  ← Upper surface (should be on top!)
   /_______________\
   
   Result: Upside-down airfoil!
```

### Why Did the Optimizer Do This?

The optimizer doesn't "know" what a wing looks like. It only cares about maximizing CLmax.

**Without constraints**, the optimizer can:
1. Find parameter combinations that give high CLmax values
2. These might be physically nonsensical (inverted airfoils, negative areas, etc.)
3. The mock CFD or real CFD might still return "valid" numbers

## ✅ Solution 1: Constrained Parameter Bounds (RECOMMENDED)

**Use the new bounds from `geometry_validation.py`:**

```python
from geometry_validation import constrained_parameter_bounds

# OLD (allows negative upper, positive lower):
param_bounds = [
    # ... planform ...
    (-0.5, 0.5),  # w_upper - CAN BE NEGATIVE! ❌
    (-0.5, 0.5),  # w_lower - CAN BE POSITIVE! ❌
]

# NEW (enforces correct signs):
param_bounds = constrained_parameter_bounds()
# Returns:
#   Upper CST: (0.05, 0.5)   - MUST be positive ✓
#   Lower CST: (-0.5, -0.05) - MUST be negative ✓
```

**Why this works:**
- Optimizer can only suggest parameters within bounds
- Impossible to create inverted airfoils
- Still allows full design space for valid wings

## ✅ Solution 2: Automatic Parameter Repair

**Use validation before creating wing:**

```python
from geometry_validation import GeometryValidator

validator = GeometryValidator()

# Optimizer suggests parameters (might be invalid)
params = optimizer.suggest_next_sample()

# Repair them automatically
params_fixed = validator.repair_parameter_vector(params, param_bounds)

# Now create wing with fixed parameters
wing = ParametricWing()
wing.from_parameter_vector(params_fixed)
```

**What `repair_parameter_vector` does:**
```python
# 1. Clip to bounds
for i, (lower, upper) in enumerate(param_bounds):
    params[i] = np.clip(params[i], lower, upper)

# 2. Force correct signs
# Upper coefficients: indices 7-12 (root), 19-24 (tip)
for i in [7,8,9,10,11,12, 19,20,21,22,23,24]:
    params[i] = abs(params[i])  # Force positive

# Lower coefficients: indices 13-18 (root), 25-30 (tip)  
for i in [13,14,15,16,17,18, 25,26,27,28,29,30]:
    params[i] = -abs(params[i])  # Force negative
```

## ✅ Solution 3: Post-Validation

**Check geometry after creation:**

```python
from geometry_validation import GeometryValidator

wing = ParametricWing()
wing.from_parameter_vector(params)

# Check if valid
validator = GeometryValidator()
is_valid, msg = validator.validate_airfoil(x, y)

if not is_valid:
    print(f"Invalid geometry: {msg}")
    # Apply constraints
    wing.airfoil_root = validator.enforce_airfoil_constraints(wing.airfoil_root)
```

## 🔧 How to Fix Your Current Wing

### Option A: Diagnose and Auto-Fix

```python
from wing_diagnostic import diagnose_wing, fix_inverted_wing
from your_main_script import ParametricWing

# Load your problematic wing
wing = ParametricWing()
wing.from_parameter_vector(your_optimized_params)

# Diagnose (prints detailed report)
diagnose_wing(wing)

# Auto-fix inverted airfoils
fixed_wing = fix_inverted_wing(wing)

# Export
wing_to_openvsp(fixed_wing, "fixed_wing.step")
```

### Option B: Re-run Optimization with Constraints

```python
from wing_optimization_validated import *

# This version includes:
# 1. Constrained bounds
# 2. Automatic parameter repair
# 3. Geometry validation

# Just run it - will prevent invalid geometries
python wing_optimization_validated.py
```

## 📊 Diagnostic Visualization

**Check if your wing is inverted:**

```python
from geometry_validation import visualize_airfoil_validity

# Will create diagnostic plot showing:
# - Airfoil shape
# - Thickness distribution  
# - CST coefficients
# - Validation status

visualize_airfoil_validity(wing.airfoil_root, "root_check.png")
visualize_airfoil_validity(wing.airfoil_tip, "tip_check.png")
```

**Look for these warning signs:**

❌ **Inverted Airfoil:**
```
CST upper: [-0.3, -0.2, -0.1, ...]  ← All negative
CST lower: [+0.2, +0.3, +0.4, ...]  ← All positive
Error: "upper surface below lower"
```

✅ **Normal Airfoil:**
```
CST upper: [+0.2, +0.3, +0.3, ...]  ← All positive
CST lower: [-0.1, -0.15, -0.2, ...] ← All negative
Valid: "Valid"
```

## 🎯 Best Practice Workflow

### Step 1: Use Constrained Bounds from Start

```python
from geometry_validation import constrained_parameter_bounds

param_bounds = constrained_parameter_bounds()
optimizer = WingOptimizer(param_bounds, param_names)
```

### Step 2: Validate During Optimization

```python
for iteration in range(n_iterations):
    # Get suggestion
    params = optimizer.suggest_next_sample()
    
    # Repair before evaluation
    params = validator.repair_parameter_vector(params, param_bounds)
    
    # Evaluate
    result = cfd_function(params)
    
    # Add to optimizer
    optimizer.add_observations(params, result)
```

### Step 3: Validate Final Design

```python
# After optimization
best_params = optimizer.get_best_design()

# Repair and validate
best_params = validator.repair_parameter_vector(best_params, param_bounds)
wing = create_valid_wing_from_params(best_params)

# Check
diagnose_wing(wing)
```

## 🔍 Understanding CST Coefficients

**Physical meaning:**

```python
# Upper surface (creates lift)
w_upper = [0.2, 0.3, 0.3, 0.2, 0.1, 0.05]
         # ^                            ^
         # |                            |
         # LE curvature          TE curvature

# Values:
# 0.0 - 0.2: Flat/mild camber
# 0.2 - 0.4: Moderate camber (typical)
# 0.4 - 0.6: High camber (high-lift)

# Lower surface (creates undercamber)
w_lower = [-0.1, -0.15, -0.2, -0.15, -0.1, -0.05]
          # Negative values push surface downward
```

**Airfoil types:**

```python
# Symmetric airfoil (no camber)
w_upper = [0.15, 0.20, 0.20, 0.15, 0.10, 0.05]
w_lower = [-0.15, -0.20, -0.20, -0.15, -0.10, -0.05]

# Cambered airfoil (for lift)
w_upper = [0.25, 0.30, 0.30, 0.25, 0.15, 0.08]
w_lower = [-0.10, -0.15, -0.18, -0.15, -0.10, -0.05]

# High-lift airfoil
w_upper = [0.35, 0.40, 0.40, 0.30, 0.20, 0.10]
w_lower = [-0.12, -0.18, -0.22, -0.18, -0.12, -0.06]
```

## 📋 Quick Checklist

Before exporting your final wing:

- [ ] Used `constrained_parameter_bounds()`
- [ ] Validated parameters with `repair_parameter_vector()`
- [ ] Created wing with `create_valid_wing_from_params()`
- [ ] Ran `diagnose_wing()` - no errors
- [ ] Created diagnostic plots - airfoils look normal
- [ ] Checked planform values are reasonable
- [ ] Verified CST upper > 0, CST lower < 0

## 🚀 Files to Use

**For new optimization runs:**
```
wing_optimization_validated.py  ← Use this instead of your original
geometry_validation.py          ← Constraint and validation functions
```

**For fixing existing wings:**
```
wing_diagnostic.py              ← Diagnose and repair existing wings
geometry_validation.py          ← Validation functions
```

## ❓ FAQ

**Q: Will constraints limit my optimization?**
A: No - they only prevent physically impossible geometries. The valid design space is still huge.

**Q: My optimizer still finds weird designs?**
A: Increase constraint strictness:
```python
# Tighter bounds
param_bounds[7:13] = (0.10, 0.40)   # Upper: 0.10-0.40 instead of 0.05-0.50
param_bounds[13:19] = (-0.40, -0.10) # Lower: stricter range
```

**Q: Can I use these for other airfoil types (NACA, etc.)?**
A: The constraints are CST-specific. For NACA, you'd need different validation.

**Q: How do I know if my fixed wing is actually better?**
A: Run CFD on both:
```python
result_original = cfd_function(original_params)
result_fixed = cfd_function(fixed_params)
# Compare CLmax, L/D
```

## 📈 Expected Results

**After implementing constraints:**

```
Before:
  Iteration 1: CLmax = 1.25 ✓
  Iteration 5: CLmax = 1.58 ✓
  Iteration 10: CLmax = 2.34 ❌ (inverted airfoil!)
  Final: Invalid geometry

After:
  Iteration 1: CLmax = 1.23 ✓
  Iteration 5: CLmax = 1.48 ✓
  Iteration 10: CLmax = 1.65 ✓ (valid geometry)
  Final: Valid, realistic wing
```

The final CLmax might be slightly lower, but the geometry will be **physically realizable**.
