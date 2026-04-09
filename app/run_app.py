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
    # For a clean EXE, we must run streamlit as a module using the bundled python.
    # We use the embedded python interpreter path
    python_exe = os.path.join(sys.prefix, "python.exe") 
    
app_path = os.path.join(base_dir, "app.py")

# --- Build Command ---
cmd = [python_exe, "-m", "streamlit", "run", app_path,
       "--server.headless", "true",
       "--server.port", "8501",
       "--browser.gatherUsageStats", "false"] # Optional: prevent usage stats prompt

# --- Launch Streamlit ---
try:
    # Use Popen to start the process without waiting for it to finish.
    # We use subprocess.SW_HIDE for Windows to hide the new console window.
    if platform.system() == "Windows":
        # Launch Streamlit with the console window hidden
        subprocess.Popen(cmd, creationflags=subprocess.SW_HIDE)
    else:
        # Standard launch for Unix/Linux/macOS
        subprocess.Popen(cmd)

    # Wait briefly for Streamlit server to start before the launcher script exits.
    time.sleep(5) 
    sys.exit(0)

except Exception as e:
    # If anything goes wrong, open the cmd window to show the error
    print(f"Error launching Streamlit: {e}")
    time.sleep(10) # Keep window open to read error
    sys.exit(1)