import os
import sys
import math
import shutil

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "modules"))
from openfoam_runner.case_generator import CaseGenerator

def verify_xz():
    case_dir = "test_xz_case"
    wing_stl = "dummy.stl"
    
    # Create dummy STL file
    with open(wing_stl, "w") as f:
        f.write("solid wing\nendsolid wing\n")
    
    # Test with AoA = 5 degrees
    aoa = 5.0
    velocity = 10.0
    
    base_dir = "test_xz_base"
    case_dir = "test_xz_case"
    os.makedirs(base_dir, exist_ok=True)
    with open(os.path.join(base_dir, "mesh_stamp.json"), "w") as f:
        f.write('{"valid": true}')
    
    if os.path.exists(case_dir):
        shutil.rmtree(case_dir)

    generator = CaseGenerator(base_dir, case_dir)
    
    generator.generate_case(
        aoa=aoa, 
        velocity_mag=velocity
    )
    
    # Check U file
    u_path = os.path.join(case_dir, "0", "U")
    if os.path.exists(u_path):
        with open(u_path, "r") as f:
            content = f.read()
            rad = math.radians(aoa)
            vx = velocity * math.cos(rad)
            vz = velocity * math.sin(rad)
            import re
            match = re.search(r"internalField\s+uniform\s*\(([^)]+)\);", content)
            if match:
                vals = [float(x) for x in match.group(1).split()]
                if math.isclose(vals[0], vx, rel_tol=1e-5) and math.isclose(vals[2], vz, rel_tol=1e-5):
                    print(f"[OK] U internalField is ({vals[0]:.6f} 0.0 {vals[2]:.6f})")
                else:
                    print(f"[FAIL] U internalField wrong: {vals}")
            else:
                print(f"[FAIL] U internalField not found")
    
    # Check controlDict
    cd_path = os.path.join(case_dir, "system", "controlDict")
    if os.path.exists(cd_path):
        with open(cd_path, "r") as f:
            content = f.read()
            if "pitchAxis       (0 1 0);" in content:
                print("[OK] pitchAxis is (0 1 0)")
            else:
                print("[FAIL] pitchAxis wrong")
                
            rad = math.radians(aoa)
            drag_x = math.cos(rad)
            drag_z = math.sin(rad)
            lift_x = -math.sin(rad)
            lift_z = math.cos(rad)
            
            drag_str = f"({drag_x:.6f} 0.0 {drag_z:.6f})"
            lift_str = f"({lift_x:.6f} 0.0 {lift_z:.6f})"
            
            if f"dragDir         {drag_str};" in content:
                print(f"[OK] dragDir is {drag_str}")
            else:
                print(f"[FAIL] dragDir wrong")
                print(f"Expected: {drag_str}")
                
            if f"liftDir         {lift_str};" in content:
                print(f"[OK] liftDir is {lift_str}")
            else:
                print(f"[FAIL] liftDir wrong")
                print(f"Expected: {lift_str}")

    # Cleanup
    if os.path.exists(wing_stl):
        os.remove(wing_stl)
    shutil.rmtree(base_dir, ignore_errors=True)
    shutil.rmtree(case_dir, ignore_errors=True)

if __name__ == "__main__":
    verify_xz()
