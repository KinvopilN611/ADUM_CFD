import subprocess
import os
import platform

def stop_all_simulations():
    """
    Forcefully terminates all Fluent and OpenFOAM simulation processes.
    """
    if platform.system() == "Windows":
        # Terminate Fluent processes
        # fl_node.exe is the worker process for Fluent
        fluent_processes = ["fluent.exe", "fl_node.exe"]
        for proc in fluent_processes:
            try:
                subprocess.run(["taskkill", "/F", "/IM", proc, "/T"], capture_output=True, text=True)
            except Exception as e:
                print(f"Error killing {proc}: {e}")
        
        # Terminate OpenFOAM processes in WSL
        of_processes = ["simpleFoam", "snappyHexMesh", "blockMesh", "surfaceFeatureExtract"]
        for proc in of_processes:
            try:
                subprocess.run(["wsl", "pkill", "-f", proc], capture_output=True, text=True)
            except Exception as e:
                print(f"Error killing OpenFOAM process {proc}: {e}")
                
    else:
        # For non-Windows (if ever used)
        try:
            subprocess.run(["pkill", "-f", "fluent"], capture_output=True)
            subprocess.run(["pkill", "-f", "simpleFoam"], capture_output=True)
            # ... and others
        except Exception as e:
            print(f"Error killing processes: {e}")

if __name__ == "__main__":
    # Test call
    stop_all_simulations()
