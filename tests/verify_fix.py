import os
import shutil
from openfoam_runner.case_generator import CaseGenerator

def verify():
    case_dir = "test_verification_case"
    # Create dummy STL files
    os.makedirs("dummy_stl", exist_ok=True)
    with open("dummy_stl/wing.stl", "w") as f:
        f.write("solid wing\nendsolid wing\n")
    with open("dummy_stl/farField.stl", "w") as f:
        f.write("solid farField\nendsolid farField\n")
    
    wing_stl = os.path.abspath("dummy_stl/wing.stl")
    far_field_stl = os.path.abspath("dummy_stl/farField.stl")
    
    generator = CaseGenerator(case_dir, wing_stl, far_field_stl_path=far_field_stl)
    generator.generate_case(aoa=5.0, velocity_mag=20.0)
    
    print(f"Case generated in {case_dir}")
    
    # Check if files exist
    files_to_check = [
        "system/blockMeshDict",
        "system/snappyHexMeshDict",
        "system/surfaceFeatureExtractDict",
        "0/U",
        "0/p",
        "constant/triSurface/farField.stl"
    ]
    
    for f in files_to_check:
        path = os.path.join(case_dir, f)
        if os.path.exists(path):
            print(f"[OK] {f} exists")
            # Sample check for snappyHexMeshDict
            if "snappyHexMeshDict" in f:
                with open(path, "r") as fd:
                    content = fd.read()
                    if "farField.stl" in content and "locationInMesh (25 4 5)" in content:
                        print(f"[OK] {f} contains farField and correct locationInMesh")
                    else:
                        print(f"[FAIL] {f} missing content")
            # Sample check for blockMeshDict
            if "blockMeshDict" in f:
                with open(path, "r") as fd:
                    content = fd.read()
                    if "x_min" not in content and "-10 -10 -5" in content:
                        print(f"[OK] {f} has expanded dimensions")
                    else:
                        # For blockMeshDict, we formatted with values, so check for values
                        if "-10 -10 -5" in content:
                             print(f"[OK] {f} has expanded dimensions")
                        else:
                             print(f"[FAIL] {f} dimensions check failed")
        else:
            print(f"[FAIL] {f} is missing")

    # Cleanup
    # shutil.rmtree(case_dir)
    # shutil.rmtree("dummy_stl")

if __name__ == "__main__":
    verify()
