import sys
import os
import shutil
from pathlib import Path
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(root_dir)
sys.path.append(os.path.join(root_dir, 'modules'))

from openfoam_runner.runner import OpenFOAMRunner

def test_meshing_skip():
    work_dir = Path("./tmp_test_skip")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir()
    
    # Mock STL
    stl_path = work_dir / "test.stl"
    stl_path.write_text("dummy stl")
    
    runner = OpenFOAMRunner(base_work_dir=str(work_dir), stl_path=str(stl_path))
    
    # Pre-create polyMesh directory to simulate existing mesh
    mesh_dir = work_dir / "base_mesh" / "constant" / "polyMesh"
    mesh_dir.mkdir(parents=True)
    
    print("--- Running first sweep (should see 'Reusing existing mesh') ---")
    # We mock _execute_bash_script and check_environment to avoid actually running WSL
    runner._execute_bash_script = lambda d, s: True 
    runner.check_environment = lambda: True
    
    # We need to mock CaseGenerator too or just let it fail after Step 1
    from unittest.mock import MagicMock
    import modules.openfoam_runner.runner as runner_mod
    runner_mod.CaseGenerator = MagicMock()
    runner_mod.MeshGenerator = MagicMock()
    
    runner.run_sweep(aoa_list=[0.0])
    
    # If Step 1 prints "Reusing existing mesh", it works.
    # Since I'm running this in the background, I'll check the output.

if __name__ == "__main__":
    test_meshing_skip()
