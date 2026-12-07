# Baseline-Anchored Search Space — Quick Start Guide

## What's New?

The multi-fidelity BO wing optimizer now supports **baseline-anchored search spaces**. This means you can provide your current/tested wing design, and the optimizer will search within ±N% of that baseline, keeping exploration focused on practical designs.

## Quick Start (3 Steps)

### Step 1: Customize Your Baseline (Optional)

Edit `app/config/baseline.yaml`:

```yaml
bound_fraction: 0.12  # Search within ±12% of baseline (default)

baseline_params:
  semi_span: 0.9              # Your current wing semi-span
  taper_ratio: 0.5            # Your current taper ratio
  twist_tip: -3.0             # Your current wing twist
  sweep_LE: 2.0               # etc...
  root_tc: 0.12
  root_max_camber: 0.02
  root_camber_pos: 0.3
  tip_tc: 0.10
  tip_max_camber: 0.01
```

**Notes:**
- All 9 parameters must be specified
- Values are used as the center of the search region
- Physical constraints are automatically enforced (no invalid designs)

### Step 2: Run Optimization

```bash
# Basic usage (uses default config)
python multi_fidelity_campaign.py --n-low 15 --n-iter 5

# Override bound fraction at runtime
python multi_fidelity_campaign.py --n-low 15 --n-iter 5 --bound-fraction 0.20

# Full example with all flags
python multi_fidelity_campaign.py \
  --n-low 15 \
  --n-iter 5 \
  --target-area 0.3 \
  --bound-fraction 0.15 \
  --mode local
```

### Step 3: Check the Output

At startup, you'll see a formatted table like this:

```
==============================================================================
BASELINE-ANCHORED SEARCH SPACE
==============================================================================
Bound Fraction: 12.00%
------------------------------------------------------------------------------
Parameter           Baseline        Lower        Upper         ±%
------------------------------------------------------------------------------
semi_span                0.900000   0.792000   1.008000      12.0%
taper_ratio              0.500000   0.440000   0.560000      12.0%
twist_tip               -3.000000  -3.360000  -2.640000      12.0%
sweep_LE                 2.000000   1.760000   2.240000      12.0%
root_tc                  0.120000   0.105600   0.134400      12.0%
root_max_camber          0.020000   0.017600   0.022400      12.0%
root_camber_pos          0.300000   0.264000   0.336000      12.0%
tip_tc                   0.100000   0.088000   0.112000      12.0%
tip_max_camber           0.010000   0.008800   0.011200      12.0%
==============================================================================
```

This confirms:
- ✓ Baseline loaded correctly
- ✓ Search bounds computed
- ✓ Baseline will be injected as first low-fi point

## Key Features

### 1. **Automatic Config File Creation**
- If `app/config/baseline.yaml` doesn't exist, it's auto-created with sensible defaults
- Edit it to match your wing design

### 2. **Physical Constraint Enforcement**
- Bounds are automatically clamped to valid ranges:
  - taper_ratio: [0.2, 0.95]
  - thickness/chord: [0.04, 0.25]
  - camber_position: [0.2, 0.6]
  - etc.
- You can edit these in the `physical_constraints` section of baseline.yaml

### 3. **Runtime Override**
- Use `--bound-fraction` flag to temporarily change the search radius without editing config
- Useful for quick experiments: `--bound-fraction 0.25` for wider search

### 4. **Checkpoint Resume**
- Baseline point is saved in checkpoints (no re-evaluation on resume)
- You can change baseline.yaml between runs; new bounds apply to subsequent BO iterations

### 5. **JSON Support**
- Alternative to YAML: create `app/config/baseline.json` with same structure
- Useful if you prefer JSON format

## Configuration Examples

### Conservative Search (5% from baseline)
```yaml
bound_fraction: 0.05  # Only ±5% around baseline
```

### Aggressive Search (20% from baseline)
```yaml
bound_fraction: 0.20  # Allow ±20% deviation
```

### Different Baseline
```yaml
baseline_params:
  semi_span: 1.2       # Larger baseline wing
  taper_ratio: 0.4     # Lower taper
  twist_tip: -4.0      # More washout
  sweep_LE: 5.0        # More sweep
  # ... etc
```

## How It Works

1. **Load**: Baseline config loaded from `app/config/baseline.yaml`
2. **Compute**: Search bounds calculated as `baseline ± (bound_fraction × baseline)`
3. **Clamp**: Bounds adjusted if they violate physical constraints
4. **Inject**: Baseline evaluated as first low-fidelity sample (known-good anchor)
5. **Optimize**: BO proceeds with baseline-anchored search space
6. **Tag**: Baseline marked as `is_baseline=True` to prevent re-evaluation on resume

## Advanced: Custom Physical Constraints

Edit the `physical_constraints` section in baseline.yaml:

```yaml
physical_constraints:
  semi_span: [0.5, 2.5]           # Min-max wing span
  root_tc: [0.04, 0.25]           # Min-max thickness/chord at root
  root_camber_pos: [0.2, 0.6]     # Camber peak must be in this range
  # ... add constraints for all 9 parameters
```

These are **hard limits** that never get violated, regardless of bound_fraction.

## Troubleshooting

### "Config file not found"
- Don't worry! The system auto-creates `app/config/baseline.yaml` with defaults
- Edit it to match your design and re-run

### "Bound inversion detected"
- Normal warning if baseline is very close to 0 (e.g., sweep_LE ≈ 0)
- System handles this automatically with tight epsilon-based bounds
- Safe to ignore

### "Baseline evaluation failed"
- The baseline point couldn't be evaluated (e.g., geometry error, stall detection)
- System continues with random sampling instead
- Check your baseline parameters for validity

## Testing

Validate the implementation:
```bash
python tests/validate_baseline_feature.py
```

Expected output: `Result: 6/6 tests passed`

## Files Created/Modified

**New Files:**
- `app/config/baseline_loader.py` — Config loading and bounds computation
- `app/config/baseline.yaml` — Baseline parameters and constraints
- `tests/validate_baseline_feature.py` — Validation tests
- `tests/test_baseline_loader.py` — Comprehensive pytest suite

**Modified Files:**
- `modules/CFD_machine_learning.py` — Added baseline tagging to observations
- `multi_fidelity_campaign.py` — Integrated baseline config and bounds setup

## For More Details

See `BASELINE_FEATURE_SUMMARY.md` for:
- Implementation architecture
- Edge case handling
- Checkpoint resume behavior
- Performance characteristics
- Future extensions
