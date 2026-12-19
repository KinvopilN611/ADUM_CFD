import subprocess
import os
from pathlib import Path

vsp_exe = str(
    Path.home()
    / "Downloads"
    / "OpenVSP-3.49.0-win64-Python3.13"
    / "OpenVSP-3.49.0-win64"
    / "vsp.exe"
)

print(f"Checking if vsp.exe exists at: {vsp_exe}")
if os.path.exists(vsp_exe):
    try:
        print("Attempting to run vsp.exe -version (or similar)...")
        # Most VSP versions support some command line flags, but even just starting it is a test
        # We'll try to run it with -h to get help and see if it fails with a DLL dialog
        result = subprocess.run([vsp_exe, "-h"], capture_output=True, text=True, timeout=10)
        print(f"Return code: {result.returncode}")
        print(f"Stdout: {result.stdout[:100]}")
    except Exception as e:
        print(f"Failed to run vsp.exe: {e}")
else:
    print("VSP.EXE NOT FOUND")
