import os
import subprocess
import shutil
from .case_generator import CaseGenerator
from .extractor import Extractor

class OpenFOAMRunner:
    def __init__(self, base_work_dir, stl_path, velocity_mag=20.0, ref_area=0.3889, ref_length=0.4):
        self.base_work_dir = base_work_dir
        self.stl_path = stl_path
        self.velocity_mag = velocity_mag
        self.ref_area = ref_area
        self.ref_length = ref_length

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
        # We try to source bashrc and check for a command like 'blockMesh -help'
        # Use a single line command to avoid any multiline/indentation issues with wsl bash -c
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
            stderr = res.stderr.strip()
            
            if "OF_NOT_FOUND" in stdout:
                print("WARNING: Could not source OpenFOAM bashrc. Check paths in runner.py.")
            
            if "BLOCKMESH_NOT_FOUND" in stdout or not stdout:
                print("CRITICAL: 'blockMesh' command not found. OpenFOAM might not be installed or sourced correctly.")
                print(f"DEBUG: stdout: {stdout}")
                print(f"DEBUG: stderr: {stderr}")
                return False
        except Exception as e:
            print(f"Error checking OpenFOAM: {e}")
            return False
            
        print("Environment seems OK.")
        return True

    def run_sweep(self, aoa_list, mesh_settings=None, solver_settings=None, ref_area=None, ref_length=None):
        """
        Runs an Angle of Attack sweep.
        
        Args:
            aoa_list (list): List of angles of attack (floats).
            mesh_settings (dict): Optional mesh settings.
            solver_settings (dict): Optional solver settings.
            ref_area (float): Optional reference area override.
            ref_length (float): Optional reference length override.
            
        Returns:
            dict: Results keyed by AoA.
        """
        if not self.check_environment():
            raise EnvironmentError("WSL or OpenFOAM environment check failed. Check console logs.")

        results = {}
        for aoa in aoa_list:
            case_name = f"case_aoa_{aoa}"
            case_dir = os.path.join(self.base_work_dir, case_name)
            
            print(f"Preparing case for AoA {aoa} in {case_dir}...")
            
            # Generate Case
            generator = CaseGenerator(case_dir, self.stl_path)
            generator.generate_case(
                aoa=aoa, 
                velocity_mag=self.velocity_mag,
                mesh_settings=mesh_settings,
                solver_settings=solver_settings,
                ref_area=ref_area or self.ref_area,
                ref_length=ref_length or self.ref_length
            )
            
            # Run Simulation
            print(f"Running simulation for AoA {aoa}...")
            if self._run_simulation(case_dir):
                # Extract Results
                print(f"Extracting results for AoA {aoa}...")
                extractor = Extractor(case_dir)
                coeffs = extractor.get_force_coeffs()
                results[aoa] = coeffs
                print(f"Result for AoA {aoa}: {coeffs}")
            else:
                print(f"Simulation failed for AoA {aoa}")
                results[aoa] = None
                
        return results

    def _run_simulation(self, case_dir, wsl_env=True):
        """
        Runs the OpenFOAM commands.
        If wsl_env is True, uses 'wsl' prefix for commands.
        """
        
        # Create a shell script to run all commands in sequence inside the Linux environment
        # This avoids overhead of calling wsl multiple times and handles environment better.
        script_content = """#!/bin/bash
source /opt/OpenFOAM/OpenFOAM-v2012/etc/bashrc || source /opt/openfoam2012/etc/bashrc || source /usr/lib/openfoam/openfoam2012/etc/bashrc || echo "Warning: OpenFOAM bashrc not found"

# Stop on error
set -e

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
    # For now, we use a dummy runner instance just to call _run_simulation
    # In a real scenario, we might want to store these settings in the class.
    runner = OpenFOAMRunner(base_work_dir=os.path.dirname(case_dir), stl_path=None)
    return runner._run_simulation(case_dir)
