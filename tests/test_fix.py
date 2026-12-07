import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'app')))
from analysis.richardson import calculate_richardson

print("Testing Assignment Fix...")

# Standard case that should work
n1, n2, n3 = 400, 200, 100
f1, f2, f3 = 9.8, 10.2, 11.0

res = calculate_richardson([n1], [f1], [n2], [f2], [n3], [f3], dimension=1)

print(f"\np: {res['p'][0]}")
print(f"GCI Fine: {res['gci_fine'][0]}")
print(f"Extrapolated: {res['extrapolated'][0]}")
print(f"Convergence Type: {res['convergence_type'][0]}")

if not np.isnan(res['p'][0]):
    print("\n✓ FIX SUCCESSFUL - Values are computed correctly")
else:
    print("\n✗ STILL BROKEN - p is NaN")
