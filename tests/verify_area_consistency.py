
import numpy as np
import sys
import os

# Add project root to sys.path
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(root_dir)

from multi_fidelity_campaign import build_wing_from_vector

def test_area_consistency():
    target_area = 0.3
    n_tests = 50
    
    print(f"Running {n_tests} area consistency tests for target_area={target_area}...")
    
    # 29 parameter vector (CST)
    # [semi_span, taper, sweep, dihedral, twist_tip, au_root(6), al_root(6), au_tip(6), al_tip(6)]
    for i in range(n_tests):
        semi_span = np.random.uniform(0.6, 1.0)
        taper = np.random.uniform(0.2, 1.0)
        x = np.zeros(29)
        x[0] = semi_span
        x[1] = taper
        # Fill airfoils with random small values
        x[5:] = np.random.uniform(-0.1, 0.1, 24)
        
        try:
            wing = build_wing_from_vector(x, target_area=target_area)
            # ParametricWing calculates actual area as span * (root + tip) / 2
            actual_area = wing.span * (wing.root_chord + wing.tip_chord) / 2.0
            
            error = abs(actual_area - target_area)
            if error > 1e-4:
                print(f"FAILED (CST) iter {i}: Area={actual_area:.6f}, Target={target_area}, Error={error:.2e}")
                return False
        except Exception as e:
            print(f"ERROR (CST) iter {i}: {e}")
            return False
            
    # 9 parameter vector (NACA)
    # [semi_span, taper, twist, sweep, root_tc, root_mc, root_mcp, tip_tc, tip_mc]
    for i in range(n_tests):
        semi_span = np.random.uniform(0.6, 1.0)
        taper = np.random.uniform(0.2, 1.0)
        x = np.zeros(9)
        x[0] = semi_span
        x[1] = taper
        x[4:] = [0.12, 0.02, 0.4, 0.12, 0.02] # NACA 2412 approx
        
        try:
            wing = build_wing_from_vector(x, target_area=target_area)
            actual_area = wing.span * (wing.root_chord + wing.tip_chord) / 2.0
            
            error = abs(actual_area - target_area)
            if error > 1e-4:
                print(f"FAILED (NACA) iter {i}: Area={actual_area:.6f}, Target={target_area}, Error={error:.2e}")
                return False
        except Exception as e:
            print(f"ERROR (NACA) iter {i}: {e}")
            return False

    print("SUCCESS: All area consistency tests passed!")
    return True

if __name__ == "__main__":
    test_area_consistency()
