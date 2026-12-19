import sys
import os
import inspect
from pathlib import Path

# Add VSP path
vsp_python_path = (
    Path.home()
    / "Downloads"
    / "OpenVSP-3.49.0-win64-Python3.13"
    / "OpenVSP-3.49.0-win64"
    / "python"
)
sys.path.append(str(vsp_python_path))
try:
    import openvsp as vsp
    print("OpenVSP loaded successfully")
except ImportError:
    print("OpenVSP not found")
    sys.exit(1)

def check_export():
    vsp.ClearVSPModel()
    wing_id = vsp.AddGeom("WING")
    vsp.Update()
    
    filename = "test_export.step"
    abs_path = os.path.abspath(filename)
    print(f"Attempting to export to: {abs_path}")
    
    # Check constants
    print(f"EXPORT_STEP constant: {vsp.EXPORT_STEP}")
    
    res = vsp.ExportFile(abs_path, vsp.EXPORT_STEP)
    print(f"Export return value: {res}")
    
    if os.path.exists(abs_path):
        print(f"File created successfully: {abs_path}")
        os.remove(abs_path)
    else:
        print("File NOT created")

if __name__ == "__main__":
    check_export()
