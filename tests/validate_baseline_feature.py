"""
Quick validation script for baseline-anchored search space feature.
Tests core functionality without pytest.
"""

import sys
from pathlib import Path
import tempfile
import yaml
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "app"))
sys.path.insert(0, str(project_root / "app" / "config"))

try:
    # Try direct import first
    from baseline_loader import (
        BaselineConfig, 
        load_baseline_config, 
        create_default_baseline_config
    )
    print("✓ Successfully imported baseline_loader module (direct)")
except Exception as e1:
    try:
        # Try with app.config prefix
        from app.config.baseline_loader import (
            BaselineConfig, 
            load_baseline_config, 
            create_default_baseline_config
        )
        print("✓ Successfully imported baseline_loader module (app.config prefix)")
    except Exception as e2:
        print(f"✗ Failed to import: {e1}")
        print(f"  Alternative attempt: {e2}")
        sys.exit(1)


def test_bounds_computation():
    """Test basic bounds computation."""
    print("\n" + "="*70)
    print("TEST 1: Basic Bounds Computation (±12%)")
    print("="*70)
    
    param_names = [
        'semi_span', 'taper_ratio', 'twist_tip', 'sweep_LE',
        'root_tc', 'root_max_camber', 'root_camber_pos', 
        'tip_tc', 'tip_max_camber'
    ]
    
    baseline_params = {
        'semi_span': 0.9,
        'taper_ratio': 0.5,
        'twist_tip': -3.0,
        'sweep_LE': 0.0,
        'root_tc': 0.12,
        'root_max_camber': 0.02,
        'root_camber_pos': 0.3,
        'tip_tc': 0.10,
        'tip_max_camber': 0.01,
    }
    
    config = BaselineConfig(baseline_params, param_names, bound_fraction=0.12)
    bounds = config.compute_bounds()
    
    # Check semi_span: 0.9 * (1 ± 0.12) = [0.792, 1.008]
    lower, upper = bounds[0]
    expected_lower = 0.9 * 0.88
    expected_upper = 0.9 * 1.12
    
    if abs(lower - expected_lower) < 1e-6 and abs(upper - expected_upper) < 1e-6:
        print(f"✓ semi_span bounds correct: [{lower:.6f}, {upper:.6f}]")
        print(f"  Expected: [{expected_lower:.6f}, {expected_upper:.6f}]")
    else:
        print(f"✗ semi_span bounds incorrect")
        print(f"  Got:      [{lower:.6f}, {upper:.6f}]")
        print(f"  Expected: [{expected_lower:.6f}, {expected_upper:.6f}]")
        return False
    
    # Verify all bounds are valid (lower < upper)
    all_valid = True
    for i, (l, u) in enumerate(bounds):
        if l >= u:
            print(f"✗ Invalid bounds for {param_names[i]}: [{l}, {u}]")
            all_valid = False
    
    if all_valid:
        print("✓ All bounds are valid (lower < upper)")
    
    return all_valid


def test_physical_constraint_clamping():
    """Test that physical constraints clamp bounds."""
    print("\n" + "="*70)
    print("TEST 2: Physical Constraint Clamping")
    print("="*70)
    
    param_names = [
        'semi_span', 'taper_ratio', 'twist_tip', 'sweep_LE',
        'root_tc', 'root_max_camber', 'root_camber_pos', 
        'tip_tc', 'tip_max_camber'
    ]
    
    # Baseline close to upper physical bound of semi_span (2.5)
    baseline_params = {
        'semi_span': 2.4,
        'taper_ratio': 0.5,
        'twist_tip': -3.0,
        'sweep_LE': 0.0,
        'root_tc': 0.12,
        'root_max_camber': 0.02,
        'root_camber_pos': 0.3,
        'tip_tc': 0.10,
        'tip_max_camber': 0.01,
    }
    
    config = BaselineConfig(baseline_params, param_names, bound_fraction=0.12)
    bounds = config.compute_bounds()
    
    # semi_span upper should be clamped to 2.5 (physical constraint)
    lower, upper = bounds[0]
    if upper == 2.5:
        print(f"✓ semi_span upper bound clamped to physical limit: {upper}")
    else:
        print(f"✗ semi_span upper bound not clamped: {upper} (expected 2.5)")
        return False
    
    if lower < 2.4:
        print(f"✓ semi_span lower bound is below baseline: {lower:.6f}")
    else:
        print(f"✗ semi_span lower bound should be below baseline")
        return False
    
    return True


def test_config_file_loading():
    """Test loading config from YAML file."""
    print("\n" + "="*70)
    print("TEST 3: Config File Loading (YAML)")
    print("="*70)
    
    param_names = [
        'semi_span', 'taper_ratio', 'twist_tip', 'sweep_LE',
        'root_tc', 'root_max_camber', 'root_camber_pos', 
        'tip_tc', 'tip_max_camber'
    ]
    
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "baseline.yaml"
        
        # Create test config
        config_data = {
            'bound_fraction': 0.15,
            'baseline_params': {
                'semi_span': 1.0,
                'taper_ratio': 0.4,
                'twist_tip': -2.5,
                'sweep_LE': 2.0,
                'root_tc': 0.14,
                'root_max_camber': 0.025,
                'root_camber_pos': 0.35,
                'tip_tc': 0.11,
                'tip_max_camber': 0.012,
            }
        }
        
        with open(config_path, 'w') as f:
            yaml.dump(config_data, f)
        
        print(f"✓ Created test config at {config_path}")
        
        # Load config
        try:
            config = load_baseline_config(config_path, param_names)
            print(f"✓ Loaded config successfully")
            print(f"  bound_fraction: {config.bound_fraction}")
            print(f"  semi_span baseline: {config.baseline_params['semi_span']}")
            
            if config.bound_fraction == 0.15:
                print("✓ bound_fraction loaded correctly")
            else:
                print(f"✗ bound_fraction mismatch: {config.bound_fraction} != 0.15")
                return False
            
        except Exception as e:
            print(f"✗ Failed to load config: {e}")
            return False
    
    return True


def test_baseline_override():
    """Test bound_fraction override at runtime."""
    print("\n" + "="*70)
    print("TEST 4: Runtime Bound Fraction Override")
    print("="*70)
    
    param_names = [
        'semi_span', 'taper_ratio', 'twist_tip', 'sweep_LE',
        'root_tc', 'root_max_camber', 'root_camber_pos', 
        'tip_tc', 'tip_max_camber'
    ]
    
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "baseline.yaml"
        
        config_data = {
            'bound_fraction': 0.12,  # Default in config
            'baseline_params': {
                'semi_span': 0.9,
                'taper_ratio': 0.5,
                'twist_tip': -3.0,
                'sweep_LE': 0.0,
                'root_tc': 0.12,
                'root_max_camber': 0.02,
                'root_camber_pos': 0.3,
                'tip_tc': 0.10,
                'tip_max_camber': 0.01,
            }
        }
        
        with open(config_path, 'w') as f:
            yaml.dump(config_data, f)
        
        # Load with override
        config = load_baseline_config(config_path, param_names, bound_fraction_override=0.25)
        
        if config.bound_fraction == 0.25:
            print(f"✓ bound_fraction override successful: {config.bound_fraction}")
        else:
            print(f"✗ Override failed: {config.bound_fraction} != 0.25")
            return False
        
        # Verify bounds expand accordingly
        bounds = config.compute_bounds()
        lower, upper = bounds[0]
        expected_lower = 0.9 * 0.75  # (1 - 0.25)
        expected_upper = 0.9 * 1.25  # (1 + 0.25)
        
        if abs(lower - expected_lower) < 1e-6 and abs(upper - expected_upper) < 1e-6:
            print(f"✓ Bounds computed with override: [{lower:.6f}, {upper:.6f}]")
        else:
            print(f"✗ Bounds incorrect with override")
            return False
    
    return True


def test_default_config_creation():
    """Test creating default config file."""
    print("\n" + "="*70)
    print("TEST 5: Default Config File Creation")
    print("="*70)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "baseline.yaml"
        
        try:
            create_default_baseline_config(config_path)
            print(f"✓ Created default config at {config_path}")
            
            if config_path.exists():
                print("✓ Config file exists")
                with open(config_path) as f:
                    data = yaml.safe_load(f)
                
                if 'baseline_params' in data and 'bound_fraction' in data:
                    print("✓ Config has required sections")
                    print(f"  Default bound_fraction: {data['bound_fraction']}")
                else:
                    print("✗ Config missing required sections")
                    return False
            else:
                print("✗ Config file not created")
                return False
                
        except Exception as e:
            print(f"✗ Failed to create default config: {e}")
            return False
    
    return True


def test_baseline_vector_ordering():
    """Test that baseline vector is correctly ordered."""
    print("\n" + "="*70)
    print("TEST 6: Baseline Vector Ordering")
    print("="*70)
    
    param_names = [
        'semi_span', 'taper_ratio', 'twist_tip', 'sweep_LE',
        'root_tc', 'root_max_camber', 'root_camber_pos', 
        'tip_tc', 'tip_max_camber'
    ]
    
    baseline_params = {
        'semi_span': 0.9,
        'taper_ratio': 0.5,
        'twist_tip': -3.0,
        'sweep_LE': 0.0,
        'root_tc': 0.12,
        'root_max_camber': 0.02,
        'root_camber_pos': 0.3,
        'tip_tc': 0.10,
        'tip_max_camber': 0.01,
    }
    
    config = BaselineConfig(baseline_params, param_names)
    baseline_vec = config.get_baseline_vector()
    
    print(f"Parameter order: {param_names}")
    print(f"Baseline vector: {baseline_vec}")
    
    # Verify ordering
    assert baseline_vec[0] == 0.9, "semi_span mismatch"
    assert baseline_vec[1] == 0.5, "taper_ratio mismatch"
    assert baseline_vec[2] == -3.0, "twist_tip mismatch"
    
    print("✓ Baseline vector ordering is correct")
    return True


def main():
    """Run all tests."""
    print("\n" + "="*70)
    print("BASELINE-ANCHORED SEARCH SPACE VALIDATION")
    print("="*70)
    
    tests = [
        ("Bounds Computation", test_bounds_computation),
        ("Physical Constraint Clamping", test_physical_constraint_clamping),
        ("Config File Loading", test_config_file_loading),
        ("Runtime Override", test_baseline_override),
        ("Default Config Creation", test_default_config_creation),
        ("Baseline Vector Ordering", test_baseline_vector_ordering),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n✗ {test_name} FAILED with exception: {e}")
            import traceback
            traceback.print_exc()
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status:8s} {test_name}")
    
    print("-" * 70)
    print(f"Result: {passed}/{total} tests passed")
    print("="*70)
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
