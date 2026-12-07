import sys
import os
from pathlib import Path

# Add root to sys.path
root_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(root_dir)

print("Attempting to import multi_fidelity_campaign...")
try:
    import multi_fidelity_campaign
    print("SUCCESS: multi_fidelity_campaign imported.")
except Exception as e:
    print(f"FAILED: {e}")
    import traceback
    traceback.print_exc()

print("\nAttempting to import app.nicegui_app...")
try:
    import app.nicegui_app
    print("SUCCESS: app.nicegui_app imported.")
except Exception as e:
    print(f"FAILED: {e}")
