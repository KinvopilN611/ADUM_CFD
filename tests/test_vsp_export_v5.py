import sys
import os
from pathlib import Path

vsp_base = str(
    Path.home()
    / "Downloads"
    / "OpenVSP-3.49.0-win64-Python3.13"
    / "OpenVSP-3.49.0-win64"
)
python_folder = os.path.join(vsp_base, "python", "openvsp")

# Add to path
if python_folder not in sys.path:
    sys.path.insert(0, python_folder)

# Add DLL directory
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(vsp_base)
    os.add_dll_directory(os.path.join(python_folder, "openvsp"))

# Hack: Change directory to VSP root
old_cwd = os.getcwd()
os.chdir(vsp_base)
print(f"Changed CWD to: {os.getcwd()}")

try:
    print("Attempting import...")
    import openvsp as vsp
    print("SUCCESS: openvsp imported")
    print(f"File: {vsp.__file__}")
except Exception as e:
    print(f"FAILURE: {e}")
finally:
    os.chdir(old_cwd)
    print(f"Restored CWD to: {os.getcwd()}")
