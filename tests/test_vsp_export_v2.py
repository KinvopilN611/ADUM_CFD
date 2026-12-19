import sys
import os
import inspect
from pathlib import Path

# Try the deeper path
vsp_path = str(
    Path.home()
    / "Downloads"
    / "OpenVSP-3.49.0-win64-Python3.13"
    / "OpenVSP-3.49.0-win64"
    / "python"
    / "openvsp"
)
sys.path.insert(0, vsp_path)

try:
    import openvsp as vsp
    print(f"OpenVSP loaded from: {vsp.__file__}")
    print(f"Has ClearVSPModel: {hasattr(vsp, 'ClearVSPModel')}")
    
    if hasattr(vsp, 'ClearVSPModel'):
        vsp.ClearVSPModel()
        print("ClearVSPModel() executed successfully")
        
        # Test export
        wing_id = vsp.AddGeom("WING")
        vsp.Update()
        
        filename = "test_export.step"
        abs_path = os.path.abspath(filename)
        print(f"Attempting to export to: {abs_path}")
        
        # In modern VSP, EXPORT_STEP constant name check
        print(f"Available EXPORT constants: {[a for a in dir(vsp) if 'EXPORT' in a]}")
        
        if hasattr(vsp, 'EXPORT_STEP'):
            res = vsp.ExportFile(abs_path, vsp.EXPORT_STEP)
            print(f"Export return value: {res}")
            if os.path.exists(abs_path):
                 print(f"SUCCESS: File created")
                 os.remove(abs_path)
            else:
                 print("FAILURE: File not created")
        else:
            print("EXPORT_STEP constant not found")
            
except Exception as e:
    print(f"Error during VSP test: {e}")
    import traceback
    traceback.print_exc()
