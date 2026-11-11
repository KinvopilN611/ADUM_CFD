import os
import shutil
from openfoam_runner.case_generator import CaseGenerator

def test_fix():
    test_case_dir = "test_case_rho_fix"
    stl_path = "dummy_rho.stl"
    with open(stl_path, "w") as f:
        f.write("solid dummy\nendsolid dummy\n")
        
    try:
        generator = CaseGenerator(test_case_dir, stl_path)
        test_vel = 35.0
        generator.generate_case(aoa=5.0, velocity_mag=test_vel)
        
        cd_path = os.path.join(test_case_dir, "system", "controlDict")
        print(f"Checking for {cd_path}...")
        
        if os.path.exists(cd_path):
            print("SUCCESS: controlDict exists.")
            with open(cd_path, "r") as f:
                content = f.read()
                if "rhoName         rhoInf;" in content:
                    print("SUCCESS: rhoName is rhoInf.")
                else:
                    print("FAILURE: rhoName is NOT rhoInf.")
                    
                if f"magUInf         {test_vel};" in content:
                    print(f"SUCCESS: magUInf is {test_vel}.")
                else:
                    # Check for float precision issues
                    if f"magUInf         {float(test_vel)};" in content:
                         print(f"SUCCESS: magUInf is {test_vel} (float).")
                    else:
                        print(f"FAILURE: magUInf is NOT {test_vel}. Found something else.")
                        # Print forceCoeffs block for debugging
                        start = content.find("forceCoeffs")
                        end = content.find("}", start + 100)
                        print("Content Snippet:")
                        print(content[start:end+20])
        else:
            print("FAILURE: controlDict does not exist.")
            
    finally:
        if os.path.exists(test_case_dir):
            shutil.rmtree(test_case_dir)
        if os.path.exists(stl_path):
            os.remove(stl_path)

if __name__ == "__main__":
    test_fix()
