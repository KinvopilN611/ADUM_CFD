import sys
import os
from pathlib import Path

# Add app to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../app')))

from journaling.journal_generator import generate_aoa_journal

def test_visualization_toggle():
    output_dir = Path("test_output")
    journal_dir = Path("test_journal")
    case_path = Path("test_case.cas")
    
    # Clean up potentially existing files
    if output_dir.exists():
        import shutil
        shutil.rmtree(output_dir)
    if journal_dir.exists():
        import shutil
        shutil.rmtree(journal_dir)

    # Test 1: Visualization Enabled (Default)
    print("Testing Enable Visualization = True...")
    j_path_on = generate_aoa_journal(
        case_path, -5, 5, 2, 10, 10, 1, 1, 
        output_dir, journal_dir, "z1", "z2", "z3", "z4",
        enable_visualization=True
    )
    
    content_on = j_path_on.read_text()
    if "display/objects/create contour" in content_on:
        print("[PASS] Visualization commands present when enabled.")
    else:
        print("[FAIL] Visualization commands missing when enabled.")
        
    if "display/surface/plane-surface" in content_on:
        print("[PASS] Surface creation commands present when enabled.")
    else:
        print("[FAIL] Surface creation commands missing when enabled.")


    # Test 2: Visualization Disabled
    print("\nTesting Enable Visualization = False...")
    j_path_off = generate_aoa_journal(
        case_path, -5, 5, 2, 10, 10, 1, 1, 
        output_dir, journal_dir, "z1", "z2", "z3", "z4",
        enable_visualization=False
    )
    
    content_off = j_path_off.read_text()
    if "display/objects/create contour" not in content_off:
        print("[PASS] Visualization commands absent when disabled.")
    else:
        print("[FAIL] Visualization commands present when disabled.")
        
    if "display/surface/plane-surface" not in content_off:
        print("[PASS] Surface creation commands absent when disabled.")
    else:
        print("[FAIL] Surface creation commands present when disabled.")

if __name__ == "__main__":
    test_visualization_toggle()
