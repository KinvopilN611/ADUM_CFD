# Quick Fix Guide - Inverted Wing Problem

## 🚨 The Problem
Your optimized wing has **inverted airfoils** (upside-down, inside-out shape).

**Cause:** CST upper coefficients became negative, lower became positive.

## ⚡ Quick Fix for Existing Wing

```python
from wing_diagnostic import diagnose_wing, fix_inverted_wing
from your_main_script import ParametricWing, wing_to_openvsp

# Load your problematic wing
wing = ParametricWing()
wing.from_parameter_vector(your_optimized_params)

# Diagnose (see detailed report)
diagnose_wing(wing)

# Auto-fix
fixed_wing = fix_inverted_wing(wing)

# Export fixed version
wing_to_openvsp(fixed_wing, "wing_FIXED.step")
```

## 🛡️ Prevent Future Problems

**Use the validated optimization script:**

```python
# Instead of your original script, use:
python wing_optimization_validated.py
```

**Or update your existing script:**

```python
# 1. Import validation
from geometry_validation import constrained_parameter_bounds, GeometryValidator

# 2. Use constrained bounds
param_bounds = constrained_parameter_bounds()
# This ensures:
#   - Upper CST: (0.05, 0.5)   [positive only]
#   - Lower CST: (-0.5, -0.05) [negative only]

# 3. Create optimizer with new bounds
optimizer = WingOptimizer(param_bounds, param_names)

# 4. Validate before each CFD call
validator = GeometryValidator()

for iteration in range(n_iterations):
    params = optimizer.suggest_next_sample()
    
    # IMPORTANT: Repair parameters before CFD
    params_fixed = validator.repair_parameter_vector(params, param_bounds)
    
    result = cfd_function(params_fixed)
    optimizer.add_observations(params_fixed.reshape(1, -1), result)
```

## 🔍 Visual Check

```python
from geometry_validation import visualize_airfoil_validity

# Creates diagnostic plots
visualize_airfoil_validity(wing.airfoil_root, "root_check.png")
visualize_airfoil_validity(wing.airfoil_tip, "tip_check.png")
```

**Look for:**
- ✅ Upper surface above lower surface
- ✅ CST upper coefficients: all positive
- ✅ CST lower coefficients: all negative
- ❌ Inverted shape
- ❌ Mixed positive/negative coefficients

## 📊 What Normal vs Inverted Looks Like

**Normal airfoil CST:**
```python
w_upper = [+0.20, +0.30, +0.30, +0.20, +0.10, +0.05]  ✓ Positive
w_lower = [-0.10, -0.15, -0.20, -0.15, -0.10, -0.05]  ✓ Negative
```

**Inverted airfoil CST:**
```python
w_upper = [-0.20, -0.30, -0.30, -0.20, -0.10, -0.05]  ❌ Negative!
w_lower = [+0.10, +0.15, +0.20, +0.15, +0.10, +0.05]  ❌ Positive!
```

## 📁 Files You Need

| File | Purpose |
|------|---------|
| `geometry_validation.py` | Validation and constraint functions |
| `wing_optimization_validated.py` | Fixed optimization script |
| `wing_diagnostic.py` | Diagnose and repair existing wings |
| `FIXING_INVERTED_WINGS.md` | Detailed explanation |

## 🎯 Recommended Workflow

### For New Optimizations:
1. Use `wing_optimization_validated.py`
2. Check output plots after optimization
3. Run `diagnose_wing()` on final design

### For Fixing Existing Wing:
1. Run `wing_diagnostic.py` on your wing
2. Use `fix_inverted_wing()` to auto-repair
3. Verify with `visualize_airfoil_validity()`
4. Export fixed geometry

## ⚙️ Parameter Bounds Reference

```python
# Your OLD bounds (allows invalid geometries):
param_bounds = [
    (8.0, 12.0),      # span ✓
    (1.6, 2.4),       # root_chord ✓
    (0.8, 1.2),       # tip_chord ✓
    (15.0, 35.0),     # sweep ✓
    (0.0, 10.0),      # dihedral ✓
    (0.0, 5.0),       # twist_root ✓
    (-5.0, 0.0),      # twist_tip ✓
    (-0.5, 0.5),      # ❌ CST can be negative!
    (-0.5, 0.5),      # ❌ CST can be positive!
    # ... etc
]

# NEW constrained bounds (prevents invalid geometries):
param_bounds = [
    (8.0, 12.0),      # span ✓
    (1.6, 2.4),       # root_chord ✓
    (0.8, 1.6),       # tip_chord (better range) ✓
    (0.0, 40.0),      # sweep (only forward) ✓
    (0.0, 15.0),      # dihedral ✓
    (-2.0, 5.0),      # twist_root ✓
    (-5.0, 2.0),      # twist_tip ✓
    # Upper CST (6 coefficients) - MUST BE POSITIVE
    (0.05, 0.5),      # ✓ Forces positive
    (0.05, 0.5),      # ✓ Forces positive
    # ... 4 more upper coefficients
    # Lower CST (6 coefficients) - MUST BE NEGATIVE
    (-0.5, -0.05),    # ✓ Forces negative
    (-0.5, -0.05),    # ✓ Forces negative
    # ... 4 more lower coefficients
]
```

## 🔧 Manual Repair (if auto-fix doesn't work)

```python
# Force correct signs manually
wing.airfoil_root.w_upper = np.abs(wing.airfoil_root.w_upper)
wing.airfoil_root.w_lower = -np.abs(wing.airfoil_root.w_lower)

wing.airfoil_tip.w_upper = np.abs(wing.airfoil_tip.w_upper)
wing.airfoil_tip.w_lower = -np.abs(wing.airfoil_tip.w_lower)

# Clip to safe range
wing.airfoil_root.w_upper = np.clip(wing.airfoil_root.w_upper, 0.05, 0.5)
wing.airfoil_root.w_lower = np.clip(wing.airfoil_root.w_lower, -0.5, -0.05)

wing.airfoil_tip.w_upper = np.clip(wing.airfoil_tip.w_upper, 0.05, 0.5)
wing.airfoil_tip.w_lower = np.clip(wing.airfoil_tip.w_lower, -0.5, -0.05)
```

## ✅ Success Criteria

Your wing is fixed when:
- [ ] `diagnose_wing()` reports "No major issues detected"
- [ ] Diagnostic plots show normal airfoil shape
- [ ] All `w_upper` coefficients are positive (> 0)
- [ ] All `w_lower` coefficients are negative (< 0)
- [ ] Upper surface is visibly above lower surface
- [ ] Geometry looks like a normal wing in CAD

## 📞 Still Having Issues?

Common problems:

**"Auto-fix doesn't help"**
→ Try manual repair (see above)

**"Wing still looks weird"**
→ Check planform parameters (span, chord, sweep)
→ Use `diagnose_wing()` for detailed report

**"Optimization keeps finding invalid designs"**
→ Make sure you're using `constrained_parameter_bounds()`
→ Add parameter repair in optimization loop

**"CST coefficients make no sense"**
→ Read the CST explanation in FIXING_INVERTED_WINGS.md
→ Use example values from normal airfoils
