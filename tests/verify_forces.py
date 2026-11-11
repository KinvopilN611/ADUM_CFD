import os
import math
import shutil
from openfoam_runner.case_generator import CaseGenerator

def verify_forces():
    case_dir = "test_force_case"
    wing_stl = "dummy.stl"
    
    # Create dummy STL file
    with open(wing_stl, "w") as f:
        f.write("solid wing\nendsolid wing\n")
    
    # Test with AoA = 10 degrees, Ref Area = 2.0, Ref Length = 1.5
    aoa = 10.0
    ref_area = 2.0
    ref_length = 1.5
    
    if os.path.exists(case_dir):
        shutil.rmtree(case_dir)

    generator = CaseGenerator(case_dir, wing_stl)
    
    generator.generate_case(
        aoa=aoa, 
        velocity_mag=20.0, 
        ref_area=ref_area, 
        ref_length=ref_length
    )
    
    path = os.path.join(case_dir, "system", "controlDict")
    if os.path.exists(path):
        with open(path, "r") as f:
            content = f.read()
            
            # Check reference values
            if f"Aref            {ref_area};" in content:
                print(f"[OK] Aref is {ref_area}")
            else:
                print(f"[FAIL] Aref missing or wrong")
                
            if f"lRef            {ref_length};" in content:
                print(f"[OK] lRef is {ref_length}")
            else:
                print(f"[FAIL] lRef missing or wrong")
                
            # Check directions
            rad = math.radians(aoa)
            drag_x = math.cos(rad)
            drag_y = math.sin(rad)
            lift_x = -math.sin(rad)
            lift_y = math.cos(rad)
            
            drag_str = f"({drag_x:.6f} {drag_y:.6f} 0.0)"
            lift_str = f"({lift_x:.6f} {lift_y:.6f} 0.0)"
            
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
    else:
        print("[FAIL] controlDict not found")
        
    # Cleanup
    if os.path.exists(wing_stl):
        os.remove(wing_stl)
    # shutil.rmtree(case_dir)

if __name__ == "__main__":
    verify_forces()
