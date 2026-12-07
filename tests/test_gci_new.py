import numpy as np
import sys
import os

# Add path to internal modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'app')))

from analysis.richardson import calculate_richardson, generate_gci_report

print("Running GCI Verification...")

# Test Case 1: Monotonic Convergence (Example from Celik)
# N1=18000, N2=9000, N3=4500 (r=2)
# f1, f2, f3 = 9.8, 10.2, 11.0 (Same as before)
n1, n2, n3 = 4, 2, 1
f1, f2, f3 = 9.8, 10.2, 11.0 

res = calculate_richardson([n1], [f1], [n2], [f2], [n3], [f3], dimension=1)

print("\n--- Test Case 1: Monotonic (p=1, r=2) ---")
print(f"Convergence Type: {res['convergence_type'][0]}")
print(f"p expected: 1.0, Got: {res['p'][0]:.4f}")
print(f"Extrap expected: 9.4, Got: {res['extrapolated'][0]:.4f}")
print(f"GCI Fine: {res['gci_fine'][0]:.4f}%")

# Test Case 2: Oscillatory
f1o, f2o, f3o = 10.0, 11.0, 10.5
res_o = calculate_richardson([n1], [f1o], [n2], [f2o], [n3], [f3o], dimension=1)
print("\n--- Test Case 2: Oscillatory ---")
print(f"Convergence Type: {res_o['convergence_type'][0]}")
print(f"p: {res_o['p'][0]}") # Should be NaN
print(f"GCI Fine: {res_o['gci_fine'][0]}") # Should be NaN

# Test Case 3: Divergent
f1d, f2d, f3d = 10.0, 10.1, 10.15
res_d = calculate_richardson([n1], [f1d], [n2], [f2d], [n3], [f3d], dimension=1)
print("\n--- Test Case 3: Divergent Check ---")
print(f"Convergence Type: {res_d['convergence_type'][0]}")
print(f"p: {res_d['p'][0]}") # Should be NaN
