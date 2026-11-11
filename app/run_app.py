# run_app.py - Cleaned-up for PyInstaller
import subprocess
import sys
import os
import platform
import time

# --- Setup Paths ---
if getattr(sys, "frozen", False):
    # Running as a PyInstaller executable
    base_dir = sys._MEIPASS
    python_exe = sys.executable
else:
    # Running as a regular Python script
    base_dir = os.path.dirname(__file__)
    python_exe = sys.executable 
    
app_path = os.path.join(base_dir, "nicegui_app.py")

# --- Build Command ---
cmd = [python_exe, app_path]

# --- Launch NiceGUI ---
try:
    # Use Popen to start the process without waiting for it to finish.
    if platform.system() == "Windows":
        # Launch NiceGUI with the console window hidden
        subprocess.Popen(cmd, creationflags=subprocess.SW_HIDE)
    else:
        # Standard launch for Unix/Linux/macOS
        subprocess.Popen(cmd)

    # Wait briefly for server to start before the launcher script exits.
    time.sleep(5) 
    sys.exit(0)

except Exception as e:
    # If anything goes wrong, open the cmd window to show the error
    print(f"Error launching NiceGUI: {e}")
    time.sleep(10) # Keep window open to read error
    sys.exit(1)