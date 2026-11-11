import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'app')))
from analysis.richardson import calculate_richardson

print("Running Batch GCI Verification (Scalar Grid / Vector Values)...")

# Scalar Grid Inputs (0-d arrays effectively)
n1, n2, n3 = 400, 200, 100

# Vector Values (1-d arrays)
# Simulating a sweep: 3 points
# Pt 1: Monotonic
# Pt 2: Oscillatory
# Pt 3: Divergent
f1 = [1.0, 1.0, 1.0]
f2 = [1.1, 1.2, 1.05]
f3 = [1.3, 1.1, 1.08]

# Broadcast expected
# Point 1: 1.3 -> 1.1 -> 1.0 (Monotonic)
# Point 2: 1.1 -> 1.2 -> 1.0 (Oscillatory: up then down)
# Point 3: 1.08 -> 1.05 -> 1.0 (Monotonic? eps21=0.05, eps32=0.03. Ratio = 1.6 > 1? Divergent? |e21| > |e32|?)

try:
    res = calculate_richardson(n1, f1, n2, f2, n3, f3)
    print("Success! No IndexError.")
    print("Convergence Types:", res['convergence_type'])
except Exception as e:
    print(f"FAILED with Error: {e}")
    import traceback
    traceback.print_exc()
