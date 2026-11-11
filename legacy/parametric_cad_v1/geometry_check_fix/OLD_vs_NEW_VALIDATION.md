# OLD vs NEW: Geometry Validation Approaches

## ❌ OLD APPROACH (What You Had)

### Problem Flow:
```
1. Optimizer suggests parameters
2. Create wing (might be invalid)
3. Run CFD anyway
4. Add results to training data
5. Repeat...
6. At the END, check if final wing is valid
7. If invalid → too late! Already optimized on bad data
```

### Why It Failed:
```python
# Optimization loop (OLD)
for iteration in range(n_iterations):
    params = optimizer.suggest_next_sample()
    
    wing = ParametricWing()
    wing.from_parameter_vector(params)  # Might create inverted airfoil!
    
    result = cfd_function(params)        # CFD runs on invalid geometry
    
    optimizer.add_observations(params, result)  # Bad data added to model!

# AFTER optimization completes:
diagnose_wing(optimized_wing)  # ⚠ "Airfoil is inverted!"
# But it's too late - the optimizer learned from invalid geometries
```

### What Happened:
- Optimizer found that "inverted airfoils" gave high CLmax in your mock CFD
- These invalid geometries got added to training data
- Surrogate model learned: "inverted = good performance"
- Final design was based on this corrupted learning

---

## ✅ NEW APPROACH (Robust Validation)

### Fixed Flow:
```
1. Optimizer suggests parameters
2. Validate parameters → repair if needed
3. Create wing
4. Validate wing geometry
5. If INVALID → perturb parameters and retry (up to 10 times)
6. If still invalid → use penalty value, DON'T add to training
7. If VALID → run CFD and add to training data
8. Repeat...
9. Final wing is GUARANTEED valid
```

### How It Works:
```python
# Optimization loop (NEW)
for iteration in range(n_iterations):
    params = optimizer.suggest_next_sample()
    
    # TRY to create valid wing (with retries)
    for attempt in range(10):
        # Repair parameters
        params_fixed = validator.repair_parameter_vector(params, bounds)
        
        # Create wing
        wing = ParametricWing()
        wing.from_parameter_vector(params_fixed)
        
        # Force constraints
        wing.airfoil_root = validator.enforce_airfoil_constraints(wing.airfoil_root)
        wing.airfoil_tip = validator.enforce_airfoil_constraints(wing.airfoil_tip)
        
        # CHECK if valid
        is_valid_planform = validator.validate_wing_planform(wing)
        is_valid_root = validator.validate_airfoil(wing.airfoil_root.compute_coords())
        is_valid_tip = validator.validate_airfoil(wing.airfoil_tip.compute_coords())
        
        if ALL valid:
            # SUCCESS! Run CFD
            result = cfd_function(params_fixed)
            optimizer.add_observations(params_fixed, result)  # Only valid data!
            break
        else:
            # INVALID - perturb and try again
            print(f"Invalid geometry, retrying (attempt {attempt+1}/10)")
            params = perturb_parameters(params_fixed)
    
    else:
        # Failed 10 times - skip this iteration
        print("Skipping - could not create valid geometry")

# Final wing is GUARANTEED valid
```

---

## 🔍 Key Differences

| Aspect | OLD | NEW |
|--------|-----|-----|
| **Validation timing** | After optimization | During every iteration |
| **Invalid geometries** | Added to training data | REJECTED, never used |
| **Recovery** | None (too late) | Automatic retry with perturbation |
| **Training data quality** | Mixed valid/invalid | 100% valid geometries |
| **Final result** | May be invalid | Guaranteed valid |

---

## 📊 What You'll See Now

### During Optimization:

**If geometry is valid (most cases):**
```
BO Iteration 5/15
  Sample 1/1
  ✓ Valid geometry found after 1 attempts
  CLmax: 1.3245, L/D: 19.23
  Best CLmax so far: 1.4102
```

**If geometry is initially invalid:**
```
BO Iteration 8/15
  Sample 1/1
  ⚠ Invalid geometry detected: Root: Airfoil is inverted
  → Attempting to fix (attempt 1/10)
  ⚠ Invalid geometry detected: Tip: Airfoil too thick
  → Attempting to fix (attempt 2/10)
  ✓ Valid geometry found after 3 attempts
  CLmax: 1.2891, L/D: 18.67
  Best CLmax so far: 1.4102
```

**If totally broken (rare):**
```
BO Iteration 12/15
  Sample 1/1
  ⚠ Invalid geometry detected: Root: Airfoil is inverted
  → Attempting to fix (attempt 1/10)
  ... [multiple attempts] ...
  ✗ Failed to create valid geometry after 10 attempts
  → Using safe default geometry with penalty
  CLmax: 0.8000 (penalty), L/D: 8.00 (penalty)
```

### At the End:
```
GEOMETRY VALIDATION STATISTICS
======================================================================
Total evaluations:     27
Rejected geometries:   3
Success rate:          88.9%

Rejection reasons:
  • Root: Airfoil is inverted: 2 times
  • Tip: Airfoil too thick: 1 times

FINAL GEOMETRY VALIDATION CHECK
======================================================================
1. PLANFORM GEOMETRY
   Status: Valid ✓
   
2. ROOT AIRFOIL
   Status: Valid ✓
   CST upper: [0.22, 0.28, 0.27, 0.23, 0.15, 0.09]  ← All positive ✓
   CST lower: [-0.13, -0.16, -0.19, -0.16, -0.12, -0.08]  ← All negative ✓
   
3. TIP AIRFOIL  
   Status: Valid ✓
   
SUMMARY
======================================================================
✓ No major issues detected
```

---

## 🎯 Implementation

### Step 1: Use the Robust Evaluator

**OLD:**
```python
result = cfd_function(params)
optimizer.add_observations(params, result)
```

**NEW:**
```python
from robust_cfd_evaluation import RobustCFDEvaluator

evaluator = RobustCFDEvaluator(
    cfd_function=cfd_function,
    param_bounds=param_bounds,
    max_retries=10
)

result, params_valid = evaluator.evaluate_with_validation(params, ParametricWing)
optimizer.add_observations(params_valid, result)  # Only valid data!
```

### Step 2: Or Use the Complete Wrapper

**Simplest approach:**
```python
from robust_cfd_evaluation import run_validated_optimization

wing, results, stats = run_validated_optimization(
    cfd_function=your_cfd_function,
    wing_class=ParametricWing,
    param_bounds=constrained_parameter_bounds(),
    param_names=param_names,
    n_init=10,
    n_bo_iters=15
)

# wing is GUARANTEED to be valid
```

---

## 🔧 The Retry Logic

When an invalid geometry is detected, the code:

1. **Perturbs** the parameters (add random noise)
2. **Forces** CST signs:
   - Upper coefficients: take absolute value, ensure > 0.1
   - Lower coefficients: take negative absolute value, ensure < -0.1
3. **Tries again** (up to 10 times)

```python
def _perturb_parameters(params, attempt):
    params_new = params.copy()
    
    # Add noise (bigger with each attempt)
    noise_scale = 0.05 * (1 + attempt * 0.5)
    for i in range(len(params)):
        noise = random.normal(0, noise_scale * param_range[i])
        params_new[i] += noise
    
    # FORCE correct CST signs
    # Upper (indices 7-12, 19-24)
    params_new[7:13] = abs(params_new[7:13])  # Force positive
    params_new[19:25] = abs(params_new[19:25])
    
    # Ensure minimum magnitude
    params_new[7:13] = np.maximum(params_new[7:13], 0.1)
    
    # Lower (indices 13-18, 25-30)  
    params_new[13:19] = -abs(params_new[13:19])  # Force negative
    params_new[25:31] = -abs(params_new[25:31])
    
    # Ensure minimum magnitude
    params_new[13:19] = np.minimum(params_new[13:19], -0.1)
    
    return params_new
```

---

## 📈 Expected Improvement

### Before (OLD):
```
Iteration 1:  CLmax = 1.20 (valid)
Iteration 5:  CLmax = 1.45 (valid)
Iteration 8:  CLmax = 1.78 (invalid - inverted!)
Iteration 10: CLmax = 2.03 (invalid - inside-out!)
Final:        CLmax = 2.15 (INVALID geometry)
              → Unusable design
```

### After (NEW):
```
Iteration 1:  CLmax = 1.18 (valid ✓)
Iteration 5:  CLmax = 1.42 (valid ✓)
Iteration 8:  CLmax = 1.58 (valid after 2 retries ✓)
Iteration 10: CLmax = 1.63 (valid ✓)
Final:        CLmax = 1.67 (VALID geometry ✓)
              → Usable, realistic design
```

**Trade-off:** Slightly lower CLmax, but **actually buildable**.

---

## ⚡ Quick Start

### Use the FINAL script:

```bash
python wing_optimization_FINAL.py
```

This script:
- ✓ Uses constrained bounds
- ✓ Validates every geometry
- ✓ Retries invalid geometries
- ✓ Only trains on valid data
- ✓ Guarantees valid final design
- ✓ Provides detailed statistics

### Expected runtime:
- Mock CFD: ~2 minutes
- Real OpenFOAM: ~4-8 hours

### Expected output:
- Valid wing geometry (checked!)
- Diagnostic plots showing normal airfoils
- Statistics on rejection rate
- CAD files ready to use

---

## 🎓 Lessons Learned

1. **Validation must happen DURING optimization, not after**
2. **Invalid data corrupts the surrogate model**
3. **Constraints prevent problems, validation catches them**
4. **Retry logic can escape invalid regions of design space**
5. **Slightly lower performance + valid geometry > high performance + nonsense**
