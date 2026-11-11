#!/usr/bin/env python
import sys
from pathlib import Path

# Ensure we're in the right directory
code_dir = Path(__file__).parent.parent
sys.path.insert(0, str(code_dir))

try:
    from app.config.baseline_loader import BaselineConfig, load_baseline_config
    print("✓ Import successful")
except Exception as e:
    print(f"✗ Import failed: {e}")
    import traceback
    traceback.print_exc()
