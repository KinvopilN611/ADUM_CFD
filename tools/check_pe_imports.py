import sys
import os
import re
from pathlib import Path

def get_imports(filepath):
    print(f"Analyzing {filepath}...")
    try:
        with open(filepath, 'rb') as f:
            data = f.read()
        
        # Look for things that look like DLL names (.dll, .pyd)
        # This is very rough but might show the python version
        matches = re.findall(rb'[A-Za-z0-9_\-\.]+\.(?:dll|DLL|pyd|PYD)', data)
        dlls = sorted(list(set([m.decode('ascii').lower() for m in matches])))
        
        print("Potential DLL dependencies found in binary:")
        for d in dlls:
            if 'python' in d:
                print(f"  [PYTHON] {d}")
            elif 'vsp' in d:
                print(f"  [VSP] {d}")
            else:
                # Filter out garbage
                if len(d) > 5 and d.endswith('.dll'):
                    print(f"  {d}")
                    
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    pyd = str(
        Path.home()
        / "Downloads"
        / "OpenVSP-3.49.0-win64-Python3.13"
        / "OpenVSP-3.49.0-win64"
        / "python"
        / "openvsp"
        / "openvsp"
        / "_vsp.pyd"
    )
    get_imports(pyd)
