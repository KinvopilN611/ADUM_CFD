import sys
import os
import inspect
from pathlib import Path

# Add DLL directory for Win64
root_path = str(
    Path.home()
    / "Downloads"
    / "OpenVSP-3.49.0-win64-Python3.13"
    / "OpenVSP-3.49.0-win64"
)
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(root_path)
    # Also add the python subdirectory just in case
    os.add_dll_directory(os.path.join(root_path, "python"))

# Add the deeper path
vsp_path = os.path.join(root_path, "python", "openvsp")
sys.path.insert(0, vsp_path)

try:
    print(f"Attempting import from: {vsp_path}")
    import openvsp as vsp
    print(f"OpenVSP loaded successfully from: {vsp.__file__}")
    
    # Check if we have the functions
    print(f"Available in vsp space: {[a for a in dir(vsp) if 'Model' in a or 'Export' in a]}")
    
    if hasattr(vsp, 'VSPCheckVSPVersion'):
         print(f"VSP Version: {vsp.VSPCheckVSPVersion()}")

    vsp.ClearVSPModel()
    print("ClearVSPModel() OK")
    
    wing_id = vsp.AddGeom("WING")
    vsp.Update()
    print(f"Geometry added: {wing_id}")
    
    filename = "test_export_from_script.step"
    abs_path = os.path.abspath(filename)
    print(f"Exporting to: {abs_path}")
    
    # In some versions it might be vsp.EXPORT_STEP, in others something else
    export_type = getattr(vsp, 'EXPORT_STEP', None)
    if export_type is not None:
        res = vsp.ExportFile(abs_path, export_type)
        print(f"Export result: {res}")
        if os.path.exists(abs_path):
             print("SUCCESS: STEP file created")
             os.remove(abs_path)
        else:
             print("FAILURE: STEP file NOT created")
    else:
        print("CRITICAL: EXPORT_STEP not found in module")

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
