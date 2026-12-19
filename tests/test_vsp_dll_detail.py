import sys
import os
import ctypes
from pathlib import Path

vsp_root = str(
    Path.home()
    / "Downloads"
    / "OpenVSP-3.49.0-win64-Python3.13"
    / "OpenVSP-3.49.0-win64"
)
pyd_path = os.path.join(vsp_root, "python", "openvsp", "openvsp", "_vsp.pyd")

print(f"Checking for _vsp.pyd at: {pyd_path}")
if not os.path.exists(pyd_path):
    print("CRITICAL: _vsp.pyd not found")
    sys.exit(1)

# Add DLL directory
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(vsp_root)

# Also add to PATH
os.environ["PATH"] = vsp_root + os.pathsep + os.environ["PATH"]

# Try loading with ctypes to see detail
try:
    print(f"Attempting to LoadLibrary {pyd_path}...")
    # Get last error info if possible
    handle = ctypes.windll.kernel32.LoadLibraryW(pyd_path)
    if handle == 0:
        err = ctypes.GetLastError()
        print(f"LoadLibrary failed. OS Error: {err}")
        if err == 126:
            print("Error 126: ERROR_MOD_NOT_FOUND - One of the dependent DLLs was not found.")
        elif err == 193:
            print("Error 193: %1 is not a valid Win32 application (Likely 32/64 bit mismatch).")
    else:
        print(f"SUCCESS: ctypes loaded _vsp.pyd (Handle: {handle})")
        ctypes.windll.kernel32.FreeLibrary(handle)
except Exception as e:
    print(f"ctypes exception: {e}")

# Try normal import with full paths
vsp_pkg_parent = os.path.join(vsp_root, "python", "openvsp")
sys.path.insert(0, vsp_pkg_parent)
try:
    import openvsp
    print("SUCCESS: import openvsp worked")
except Exception as e:
    print(f"FAILURE: import openvsp: {e}")
