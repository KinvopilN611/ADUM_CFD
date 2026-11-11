import numpy as np
import sys
sys.path.append('app')
from analysis.richardson import calculate_richardson

# Force high p by having very small, exponentially decreasing errors
# This mimics what happens when grids are near-asymptotic with high order
n1, n2, n3 = 400, 200, 100
r = 2**(1/2)  # r21 = r32 = sqrt(2)

# Create values that give extremely high order
# f = 1 + C*h^p where p is very large
h1, h2, h3 = 1/400, 1/200, 1/100
p_target = 20  # Target very high order

f1 = 1.0 + 0.001 * h1**p_target
f2 = 1.0 + 0.001 * h2**p_target  
f3 = 1.0 + 0.001 * h3**p_target

print(f"Target p: {p_target}")
print(f"f1={f1:.12f}, f2={f2:.12f}, f3={f3:.12f}")
print(f"eps21={f2-f1:.2e}, eps32={f3-f2:.2e}")

res = calculate_richardson([n1], [f1], [n2], [f2], [n3], [f3], dimension=2)

print(f"\nType: {res['convergence_type'][0]}")
print(f"Calculated p: {res['p'][0]}")
print(f"GCI: {res['gci_fine'][0]}")
