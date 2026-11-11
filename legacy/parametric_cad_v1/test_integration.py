"""
Quick Test Script for OpenFOAM Integration

Run this BEFORE the full optimization to verify everything is connected properly.
"""

import numpy as np
import sys
import os

print("="*70)
print("OpenFOAM Integration Test")
print("="*70)

# Test 1: Check OpenFOAM runner modules
print("\n[Test 1] Checking openfoam_runner modules...")
try:
    from openfoam_runner import case_generator, runner, extractor
    print("✓ openfoam_runner modules imported successfully")
except ImportError as e:
    print(f"✗ FAILED: {e}")
    print("\nAction required:")
    print("1. Create openfoam_runner/__init__.py")
    print("2. Ensure case_generator.py, runner.py, extractor.py exist")
    print("3. Add openfoam_runner to Python path")
    sys.exit(1)

# Test 2: Check integration module
print("\n[Test 2] Checking openfoam_integration module...")
try:
    from openfoam_integration import OpenFOAMCFDEvaluator
    print("✓ openfoam_integration imported successfully")
except ImportError as e:
    print(f"✗ FAILED: {e}")
    sys.exit(1)

# Test 3: Check wing parametric model
print("\n[Test 3] Checking parametric wing model...")
try:
    from parametric_CAD_baseline import ParametricWing, wing_to_openvsp
    print("✓ ParametricWing imported successfully")
except ImportError as e:
    print(f"✗ FAILED: {e}")
    print("\nAction required:")
    print("Replace 'your_main_script' with actual filename in:")
    print("  - openfoam_integration.py")
    print("  - test_integration.py (this file)")
    sys.exit(1)

# Test 4: Create a test wing
print("\n[Test 4] Creating test wing geometry...")
try:
    wing = ParametricWing()
    wing.span = 10.0
    wing.root_chord = 2.0
    wing.tip_chord = 1.0
    wing.sweep_LE = 25.0
    wing.dihedral = 5.0
    print(f"✓ Test wing created:")
    print(f"    Span: {wing.span} m")
    print(f"    AR: {wing.aspect_ratio:.2f}")
    print(f"    Area: {wing.area:.2f} m²")
except Exception as e:
    print(f"✗ FAILED: {e}")
    sys.exit(1)

# Test 5: Export geometry
print("\n[Test 5] Testing geometry export...")
try:
    test_dir = "./test_geometry"
    os.makedirs(test_dir, exist_ok=True)
    
    step_file = os.path.join(test_dir, "test_wing.step")
    stl_file = step_file.replace('.step', '.stl') # Moved this line up
    
    try:
        wing_to_openvsp(wing, step_file)
    except Exception as e:
        print(f"✗ wing_to_openvsp failed: {e}")
        print("  OpenVSP may not be configured correctly or encountered an error.")
        import traceback
        traceback.print_exc()
        # Optionally re-raise or exit if this is critical
        # sys.exit(1)
    
    if os.path.exists(stl_file):
        file_size = os.path.getsize(stl_file)
        print(f"✓ STL exported successfully ({file_size} bytes)")
    else:
        print("✗ STL file not created")
        print("  OpenVSP may not be configured correctly")
except Exception as e:
    print(f"✗ FAILED: {e}")
    import traceback
    traceback.print_exc()

# Test 6: Check required functions in openfoam_runner
print("\n[Test 6] Checking openfoam_runner function signatures...")

required_functions = {
    'case_generator': ['generate_case'],
    'runner': ['run_simulation'],
    'extractor': ['extract_coefficients']
}

all_ok = True
for module_name, func_names in required_functions.items():
    module = {'case_generator': case_generator, 
              'runner': runner, 
              'extractor': extractor}[module_name]
    
    for func_name in func_names:
        if hasattr(module, func_name):
            print(f"✓ {module_name}.{func_name} exists")
        else:
            print(f"✗ {module_name}.{func_name} NOT FOUND")
            all_ok = False

if not all_ok:
    print("\nAction required:")
    print("Add missing functions to your openfoam_runner modules")
    print("See INTEGRATION_GUIDE.md for required signatures")

# Test 7: Create evaluator (don't run CFD yet)
print("\n[Test 7] Creating CFD evaluator...")
try:
    evaluator = OpenFOAMCFDEvaluator(
        base_case_dir="./test_cases",
        cleanup=False
    )
    print("✓ OpenFOAMCFDEvaluator created successfully")
except Exception as e:
    print(f"✗ FAILED: {e}")
    import traceback
    traceback.print_exc()

# Test 8: Test parameter vector conversion
print("\n[Test 8] Testing parameter vector conversion...")
try:
    params = wing.to_parameter_vector()
    print(f"✓ Parameter vector has {len(params)} elements")
    
    wing2 = ParametricWing()
    wing2.from_parameter_vector(params)
    
    # Verify reconstruction
    assert abs(wing2.span - wing.span) < 1e-6
    assert abs(wing2.root_chord - wing.root_chord) < 1e-6
    print("✓ Parameter conversion is reversible")
except Exception as e:
    print(f"✗ FAILED: {e}")
    import traceback
    traceback.print_exc()

# Summary
print("\n" + "="*70)
print("TEST SUMMARY")
print("="*70)

print("\nIf all tests passed, you're ready to run optimization!")
print("\nNext steps:")
print("1. Test with mock CFD first:")
print("   python wing_optimization_main.py  (with USE_REAL_CFD=False)")
print()
print("2. Run ONE real CFD case manually to verify OpenFOAM works:")
print("   cd test_cases/")
print("   # Check case setup, run blockMesh, snappyHexMesh, solver")
print()
print("3. If manual case works, enable real CFD:")
print("   python wing_optimization_main.py  (with USE_REAL_CFD=True)")

print("\n" + "="*70)

# Optional: Dry run of case creation (no actual CFD)
print("\n[Optional Test] Would you like to test case generation?")
print("This will create an OpenFOAM case directory but NOT run the simulation.")
response = input("Type 'yes' to test case generation (or 'no' to skip): ").strip().lower()

if response == 'yes':
    print("\nGenerating test case...")
    try:
        # This will call your case_generator but not run CFD
        test_case_dir = "./test_cases/dry_run_case"
        os.makedirs(test_case_dir, exist_ok=True)
        
        # Create dummy STL if needed
        if os.path.exists(stl_file):
            import shutil
            stl_dest = os.path.join(test_case_dir, "constant", "triSurface")
            os.makedirs(stl_dest, exist_ok=True)
            shutil.copy(stl_file, os.path.join(stl_dest, "wing.stl"))
            
            case_generator.generate_case(
                case_dir=test_case_dir,
                stl_file=os.path.join(stl_dest, "wing.stl"),
                velocity=50.0,
                alpha=5.0,
                rho=1.225,
                nu=1.5e-5,
                reference_area=wing.area,
                reference_length=wing.root_chord
            )
            
            print(f"✓ Test case generated at: {test_case_dir}")
            print(f"  Check: {test_case_dir}/system/")
            print(f"  Check: {test_case_dir}/constant/")
            print(f"  Check: {test_case_dir}/0/")
            
    except Exception as e:
        print(f"✗ Case generation failed: {e}")
        import traceback
        traceback.print_exc()

print("\nTest complete!")
