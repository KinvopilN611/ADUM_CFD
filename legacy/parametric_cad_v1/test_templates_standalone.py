import os
import shutil
from openfoam_runner import case_generator

def test_templates():
    test_dir = os.path.abspath("test_templates_case")
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)
    os.makedirs(test_dir)
    
    # Create dummy STL
    stl_path = os.path.join(test_dir, "dummy.stl")
    with open(stl_path, "w") as f:
        f.write("solid dummy\nfacet normal 0 0 0\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid dummy\n")
        
    print(f"Generating case in {test_dir}...")
    case_generator.generate_case(
        case_dir=test_dir,
        stl_file=stl_path,
        velocity=50.0,
        alpha=5.0,
        rho=1.225,
        nu=1.5e-5,
        reference_area=1.0,
        reference_length=1.0
    )
    
    # Check blockMeshDict
    bm_path = os.path.join(test_dir, "system", "blockMeshDict")
    if os.path.exists(bm_path):
        print("\n--- blockMeshDict ---")
        with open(bm_path, "r") as f:
            print(f.read())
    else:
        print("ERROR: blockMeshDict missing")
        
    # Check snappyHexMeshDict
    shm_path = os.path.join(test_dir, "system", "snappyHexMeshDict")
    if os.path.exists(shm_path):
        print("\n--- snappyHexMeshDict ---")
        with open(shm_path, "r") as f:
            print(f.read())
    else:
        print("ERROR: snappyHexMeshDict missing")

    # Check 0/p
    p_path = os.path.join(test_dir, "0", "p")
    if os.path.exists(p_path):
        print("\n--- 0/p boundaryField ---")
        with open(p_path, "r") as f:
            content = f.read()
            start = content.find("boundaryField")
            print(content[start:])
    else:
        print("ERROR: 0/p missing")

    # Check 0/U
    u_path = os.path.join(test_dir, "0", "U")
    if os.path.exists(u_path):
        print("\n--- 0/U boundaryField ---")
        with open(u_path, "r") as f:
            content = f.read()
            start = content.find("boundaryField")
            print(content[start:])
    else:
        print("ERROR: 0/U missing")

if __name__ == "__main__":
    test_templates()
