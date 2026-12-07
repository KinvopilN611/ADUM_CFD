import sys
import os
import inspect

# Add root to path
sys.path.append(os.getcwd())

try:
    from openfoam_runner.runner import OpenFOAMRunner
    print(f"Imported OpenFOAMRunner from: {inspect.getfile(OpenFOAMRunner)}")
    sig = inspect.signature(OpenFOAMRunner.__init__)
    print(f"Signature: {sig}")
    
    source = inspect.getsource(OpenFOAMRunner.__init__)
    print("--- Source ---")
    print(source)
    print("--------------")
except Exception as e:
    print(f"Error: {e}")
