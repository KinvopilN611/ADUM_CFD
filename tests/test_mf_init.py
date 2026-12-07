"""
test_mf_init.py
===============
Verifies that all components of the multi-fidelity campaign can be initialized.
"""
import sys
import os

# Add local directories to path
sys.path.append(os.getcwd())

try:
    print("--- Testing Imports ---")
    from CFD_machine_learning import WingOptimizer
    print("✓ WingOptimizer imported")
    
    from xflr5_integration.parametric_wing import ParametricWing, CSTAirfoil
    print("✓ ParametricWing/CSTAirfoil imported")
    
    from xflr5_integration.xflr5_runner import XFLR5Runner
    print("✓ XFLR5Runner imported")
    
    from openfoam_runner.runner import OpenFOAMRunner
    print("✓ OpenFOAMRunner imported")
    
    from multi_fidelity_campaign import build_wing_from_vector
    print("✓ multi_fidelity_campaign internal functions imported")

    print("\n--- Testing Class Initialization ---")
    # Initialize Optimizer
    param_bounds = [(1.5, 2.5)] * 29 # 29 parameters
    param_names = [f"p{i}" for i in range(29)]
    optimizer = WingOptimizer(param_bounds, param_names)
    print("✓ WingOptimizer initialized")

    # Initialize Wing
    import numpy as np
    X = np.random.uniform(1.5, 2.0, 29)
    wing = build_wing_from_vector(X)
    print(f"✓ Wing built from vector: Span={wing.span:.2f}, AR={wing.aspect_ratio:.2f}")

    # Initialize Solver Wrappers (Check paths)
    xfl_runner = XFLR5Runner()
    print(f"✓ XFLR5Runner initialized (Path: {xfl_runner.xflr5_path})")
    
    # OpenFOAMRunner test with mock paths
    of_runner = OpenFOAMRunner(base_work_dir=".", stl_path="test.stl")
    print("✓ OpenFOAMRunner initialized")

    print("\n--- SUCCESS: All components initialized correctly ---")

except Exception as e:
    print(f"\n✗ FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
