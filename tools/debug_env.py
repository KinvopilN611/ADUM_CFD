import subprocess
import os

print("Running reproduction script...")

check_script = """
source /opt/OpenFOAM/OpenFOAM-v2012/etc/bashrc || echo "OF_NOT_FOUND"
echo "Done."
"""

# Try running with subprocess as-is (might have CRLF if file is CRLF)
print("--- Raw Check ---")
try:
    # Explicitly using \r\n to mimic what might be happening
    check_script_crlf = check_script.replace('\n', '\r\n')
    cmd = ["wsl", "bash", "-c", check_script]
    res = subprocess.run(cmd, capture_output=True, text=True)
    print("STDOUT:", res.stdout)
    print("STDERR:", res.stderr)
    print("Return Code:", res.returncode)
except Exception as e:
    print(e)
    
print("\n--- Stripped/Clean Check ---")
try:
    # Clean check
    clean_script = 'source /opt/OpenFOAM/OpenFOAM-v2012/etc/bashrc || echo "OF_NOT_FOUND"\nwhich blockMesh'
    cmd = ["wsl", "bash", "-c", clean_script]
    res = subprocess.run(cmd, capture_output=True, text=True)
    print("STDOUT:", res.stdout)
    print("STDERR:", res.stderr)
    print("Return Code:", res.returncode)
except Exception as e:
    print(e)
