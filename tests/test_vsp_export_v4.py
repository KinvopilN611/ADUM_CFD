import sys
import os
from pathlib import Path

# Root of the VSP installation
vsp_base = str(
    Path.home()
    / "Downloads"
    / "OpenVSP-3.49.0-win64-Python3.13"
    / "OpenVSP-3.49.0-win64"
)
python_root = os.path.join(vsp_base, "python")

# Add the directories containing the packages
# 1. The python root contains 'utilities', 'degen_geom', etc.
# 2. 'python/openvsp' contains the 'openvsp' package itself
paths_to_add = [
    python_root,
    os.path.join(python_root, "openvsp"),
    os.path.join(python_root, "utilities"),
    os.path.join(python_root, "degen_geom")
]

for p in paths_to_add:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)
        print(f"Added to sys.path: {p}")

# Add DLL directories
dll_dirs = [
    vsp_base,
    os.path.join(python_root, "openvsp", "openvsp") # Folder where _vsp.pyd is
]

if hasattr(os, "add_dll_directory"):
    for d in dll_dirs:
        if os.path.exists(d):
            os.add_dll_directory(d)
            print(f"Added DLL directory: {d}")

# Log environment
print(f"Current working directory: {os.getcwd()}")
print(f"Python version: {sys.version}")

try:
    print("Attempting to import openvsp...")
    import openvsp
    print(f"SUCCESS: openvsp imported from {openvsp.__file__}")
    print(f"ClearVSPModel exists: {hasattr(openvsp, 'ClearVSPModel')}")
except Exception as e:
    print(f"FAILURE: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    
    # Try importing _vsp directly to see where it fails
    print("\nAttempting to import _vsp directly...")
    try:
        sys.path.insert(0, os.path.join(python_root, "openvsp", "openvsp"))
        import _vsp
        print("SUCCESS: _vsp imported directly")
    except Exception as e2:
        print(f"FAILURE direct import: {e2}")
