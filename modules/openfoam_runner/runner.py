import os
import subprocess
import shutil
from .case_generator import CaseGenerator, MeshGenerator
from .extractor import Extractor

class OpenFOAMRunner:
    def __init__(self, base_work_dir, stl_info, velocity_mag=20.0, ref_area=0.3, ref_length=0.4, n_cores=4):
        self.base_work_dir = base_work_dir
        self.stl_path = stl_info  # Now stl_info: can be string or dict
        self.velocity_mag = velocity_mag
        self.ref_area = ref_area
        self.ref_length = ref_length
        self.n_cores = n_cores

    def check_environment(self):
        """
        Checks if WSL and OpenFOAM are accessible.
        """
        print("Checking WSL and OpenFOAM environment...")
        
        # 1. Check WSL
        try:
            subprocess.run(["wsl", "echo", "WSL is working"], check=True, capture_output=True)
        except Exception:
            print("CRITICAL: WSL is not working or not installed.")
            return False
            
        # 2. Check OpenFOAM sourcing
        check_script = (
            "{ source /opt/OpenFOAM/OpenFOAM-v2012/etc/bashrc || "
            "  source /opt/openfoam2012/etc/bashrc || "
            "  source /usr/lib/openfoam/openfoam2012/etc/bashrc || "
            "  echo 'OF_NOT_FOUND'; } && "
            "which blockMesh || echo 'BLOCKMESH_NOT_FOUND'"
        )
        try:
            res = subprocess.run(["wsl", "bash", "-c", check_script], capture_output=True, text=True)
            stdout = res.stdout.strip()
            if "OF_NOT_FOUND" in stdout:
                print("WARNING: Could not source OpenFOAM bashrc. Check paths in runner.py.")
            if "BLOCKMESH_NOT_FOUND" in stdout or not stdout:
                print("CRITICAL: 'blockMesh' command not found. Environment not sourced.")
                return False
        except Exception as e:
            print(f"Error checking OpenFOAM: {e}")
            return False
            
        print("Environment seems OK.")
        return True

    def run_sweep(self, aoa_list, mesh_settings=None, solver_settings=None, ref_area=None, ref_length=None):
        """
        Runs an Angle of Attack sweep using the optimized mesh-once-solve-many strategy.
        """
        if not self.check_environment():
            raise EnvironmentError("WSL or OpenFOAM environment check failed.")

        # 1. Generate Base Mesh (once for the whole sweep)
        if str(self.base_work_dir).lower().startswith('c:') or '/mnt/c/' in str(self.base_work_dir).lower():
            print("WARNING: You are running OpenFOAM on the C: drive (/mnt/c/).")
            print("  This is known to cause IO errors and slow performance in WSL.")
            print("  It is highly recommended to use D:\\Runs or the Linux filesystem (~/).")
            
        base_dir = os.path.join(self.base_work_dir, "base_mesh")
        
        # 1. Generate Base Mesh (once for the whole sweep)
        # Optimization: Check if mesh exists to avoid redundant meshing in adaptive extensions
        mesh_exists = os.path.exists(os.path.join(base_dir, "constant", "polyMesh"))
        
        if not mesh_exists:
            print(f"--- Step 1: Generating Base Mesh in {base_dir} ---")
            mesher = MeshGenerator(base_dir, self.stl_path)
            default_mesh = {
                'nx': 96, 'ny': 40, 'nz': 48,
                'ref_min': 3, 'ref_max': 5,
                'ref_feature': 4,
            }
            mesher.generate(mesh_settings or default_mesh, n_cores=self.n_cores)
            
            # Actually run the meshing on WSL
            print("Running parallel meshing for base case...")
            if not self._execute_bash_script(base_dir, "Allmesh"):
                print(f"CRITICAL ERROR: Meshing failed in {base_dir}")
                print("Check log.snappyHexMesh and log.blockMesh in the base_mesh directory.")
                raise RuntimeError(f"OpenFOAM meshing failed for {self.stl_path}")
        else:
            print(f"--- Step 1: Reusing existing mesh in {base_dir} ---")

        # Final check for polyMesh
        if not os.path.exists(os.path.join(base_dir, "constant", "polyMesh")):
            print(f"CRITICAL ERROR: Mesh directory 'constant/polyMesh' was not created in {base_dir}")
            raise FileNotFoundError("Meshing completed but polyMesh is missing. snappyHexMesh likely failed silently.")

        # 2. Loop through AoA cases
        results = {}
        print(f"\n--- Step 2: Running {len(aoa_list)} AoA Cases ---")
        for aoa in aoa_list:
            case_name = f"case_aoa_{aoa}"
            case_dir = os.path.join(self.base_work_dir, case_name)
            
            print(f"  > Setting up and solving {case_name}...")
            
            # Generate solver-ready case (clones mesh from base_mesh)
            generator = CaseGenerator(base_dir, case_dir)
            generator.generate_case(
                aoa=aoa, 
                velocity_mag=self.velocity_mag,
                mesh_settings=mesh_settings,
                solver_settings=solver_settings,
                ref_area=ref_area or self.ref_area,
                ref_length=ref_length or self.ref_length,
                n_cores=self.n_cores
            )
            
            # Run Solver
            if self._execute_bash_script(case_dir, "Allrun"):
                # Extract Results
                extractor = Extractor(case_dir)
                coeffs = extractor.get_force_coeffs()
                if coeffs:
                    # Extractor uses OpenFOAM-style keys Cl/Cd/Cm; campaign expects cl/cd
                    results[aoa] = {
                        "cl": float(coeffs.get("Cl", coeffs.get("cl", coeffs.get("CL", 0.0)))),
                        "cd": float(coeffs.get("Cd", coeffs.get("cd", coeffs.get("CD", 0.0)))),
                        "cm": float(coeffs.get("Cm", coeffs.get("cm", coeffs.get("CM", 0.0)))),
                    }
                else:
                    results[aoa] = None
            else:
                print(f"Simulation failed for AoA {aoa}")
                results[aoa] = None
                
        return results

    def _execute_bash_script(self, working_dir, script_name):
        """Executes a bash script in the specified directory via WSL."""
        try:
            cmd = ["wsl", "bash", script_name]
            process = subprocess.Popen(
                cmd, cwd=working_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            for line in process.stdout:
                print(line.strip(), flush=True)
            returncode = process.wait()
            print(f"DEBUG: Script '{script_name}' in {working_dir} finished with EXIT CODE {returncode}")
            return returncode == 0
        except Exception as e:
            print(f"EXCEPTION during {script_name} in {working_dir}: {e}")
            return False

    def _run_simulation(self, case_dir, wsl_env=True):
        """
        Runs the OpenFOAM commands.
        If wsl_env is True, uses 'wsl' prefix for commands.
        """
        
        # Standard OpenFOAM parallel workflow
        if self.n_cores > 1:
            script_content = f"""#!/bin/bash
source /opt/OpenFOAM/OpenFOAM-v2012/etc/bashrc || source /opt/openfoam2012/etc/bashrc || source /usr/lib/openfoam/openfoam2012/etc/bashrc || echo "Warning: OpenFOAM bashrc not found"

# Stop on error
set -e
set -o pipefail

echo "Running surfaceFeatureExtract..."
surfaceFeatureExtract | tee log.surfaceFeatureExtract

echo "Running blockMesh..."
blockMesh | tee log.blockMesh

echo "Cleaning old processor directories..."
rm -rf processor*

echo "Decomposing for parallel run..."
decomposePar -copyZero -force | tee log.decomposePar

echo "Running snappyHexMesh in parallel ({self.n_cores} cores)..."
mpirun -np {self.n_cores} snappyHexMesh -parallel -overwrite | tee log.snappyHexMesh

echo "Running simpleFoam solver in parallel ({self.n_cores} cores)..."
mpirun -np {self.n_cores} simpleFoam -parallel | tee log.simpleFoam

echo "Reconstructing mesh and solution..."
reconstructParMesh -constant -mergeTol 1e-06 | tee log.reconstructParMesh
reconstructPar -latestTime | tee log.reconstructPar
"""
        else:
            script_content = """#!/bin/bash
source /opt/OpenFOAM/OpenFOAM-v2012/etc/bashrc || source /opt/openfoam2012/etc/bashrc || source /usr/lib/openfoam/openfoam2012/etc/bashrc || echo "Warning: OpenFOAM bashrc not found"

# Stop on error
set -e
set -o pipefail

# Run commands
echo "Running surfaceFeatureExtract..."
surfaceFeatureExtract | tee log.surfaceFeatureExtract

echo "Running blockMesh..."
blockMesh | tee log.blockMesh

echo "Running snappyHexMesh..."
snappyHexMesh -overwrite | tee log.snappyHexMesh

echo "Running simpleFoam..."
simpleFoam | tee log.simpleFoam
"""
        script_path_win = os.path.join(case_dir, "run_openfoam.sh")
        # Write with LF line endings for Linux
        with open(script_path_win, "w", newline='\n') as f:
            f.write(script_content)
            
        try:
            # Execute via wsl bash for consistency
            cmd = ["wsl", "bash", "run_openfoam.sh"]
            
            print(f"Executing: {' '.join(cmd)} in {case_dir}")
            
            # Use Popen to capture and print output in real-time
            process = subprocess.Popen(
                cmd,
                cwd=case_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            
            # Read and print output as it arrives
            full_output = []
            while True:
                line = process.stdout.readline()
                if not line and process.poll() is not None:
                    break
                if line:
                    print(line.strip(), flush=True)
                    full_output.append(line)
            
            returncode = process.wait()
            
            if returncode != 0:
                print(f"Error running simulation (Exit Code {returncode})")
                return False
                
            return True
            
        except Exception as e:
            print(f"Exception during execution: {e}")
            import traceback
            traceback.print_exc()
            return False


def run_simulation(case_dir, solver='simpleFoam', parallel=True, n_processors=4):
    """
    Top-level wrapper for OpenFOAMRunner to match the integration signature.
    Note: Current implementation ignore 'parallel' and 'n_processors' as they 
    need to be implemented in the run_openfoam.sh script generation.
    """
    # Now we pass parallel settings to the runner
    runner = OpenFOAMRunner(base_work_dir=os.path.dirname(case_dir), stl_path=None, n_cores=n_processors if parallel else 1)
    return runner._run_simulation(case_dir)
