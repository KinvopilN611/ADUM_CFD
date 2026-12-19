import sys
import os
from pathlib import Path

try:
    vsp_root = str(
        Path.home()
        / 'Downloads'
        / 'OpenVSP-3.49.0-win64-Python3.13'
        / 'OpenVSP-3.49.0-win64'
    )
    if hasattr(os, 'add_dll_directory'):
        os.add_dll_directory(vsp_root)
    os.environ['PATH'] = vsp_root + os.pathsep + os.environ['PATH']
    python_base = str(Path(vsp_root) / 'python')
    package_dirs = [
        os.path.join(python_base, 'openvsp'),
        os.path.join(python_base, 'openvsp_config'),
        os.path.join(python_base, 'degen_geom'),
        os.path.join(python_base, 'utilities'),
    ]
    for pkg_dir in package_dirs:
        if os.path.exists(pkg_dir):
            sys.path.insert(0, pkg_dir)
    import openvsp as vsp

    vsp.ClearVSPModel()
    wing_id = vsp.AddGeom("WING")
    
    # Try different ways to set tessellation
    print("Parameters for WING:")
    for parm in vsp.FindParmGroup(wing_id): # Wait, FindParm doesn't work like this maybe
        pass

    parms = vsp.GetParmList(wing_id)
    for p in parms:
        print(f"Name: {vsp.GetParmName(p)}, Group: {vsp.GetParmGroupName(p)}")
        if 'tess' in vsp.GetParmName(p).lower() or 'num' in vsp.GetParmName(p).lower():
             print(f"  --> MATCH: {vsp.GetParmName(p)} in {vsp.GetParmGroupName(p)}")

except Exception as e:
    print("Error:", e)
