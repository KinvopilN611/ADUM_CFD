import os
import subprocess
import shutil

def test_runner():
    case_dir = os.path.abspath("test_debug_case")
    if os.path.exists(case_dir):
        shutil.rmtree(case_dir)
    os.makedirs(case_dir)
    
    script_content = """#!/bin/bash
echo "Current directory: $(pwd)"
echo "Hello from WSL"
touch result_from_wsl.txt
"""
    script_path = os.path.join(case_dir, "run_test.sh")
    with open(script_path, "w", newline='\n') as f:
        f.write(script_content)
        
    print(f"Executing wsl bash run_test.sh in {case_dir}")
    try:
        # Try without CREATE_NEW_CONSOLE first to see output here
        result = subprocess.run(
            ["wsl", "bash", "run_test.sh"],
            cwd=case_dir,
            capture_output=True,
            text=True
        )
        print("STDOUT:", result.stdout)
        print("STDERR:", result.stderr)
        print("Return Code:", result.returncode)
        
        if os.path.exists(os.path.join(case_dir, "result_from_wsl.txt")):
            print("SUCCESS: result_from_wsl.txt found!")
        else:
            print("FAILURE: result_from_wsl.txt MISSING!")
            
    except Exception as e:
        print(f"Exception: {e}")

if __name__ == "__main__":
    test_runner()
