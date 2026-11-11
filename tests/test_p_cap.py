import numpy as np
import sys
sys.path.append('app')
from analysis.richardson import calculate_richardson

# Test case that should give very high p (near grid-converged)
# Small differences -> high p
n1, n2, n3 = 400, 200, 100
f1, f2, f3 = 1.0, 1.00001, 1.00003

res = calculate_richardson([n1], [f1], [n2], [f2], [n3], [f3], dimension=2)

print(f"f1={f1}, f2={f2}, f3={f3}")
print(f"eps21={f2-f1:.2e}, eps32={f3-f2:.2e}")
print(f"Type: {res['convergence_type'][0]}")
print(f"p: {res['p'][0]}")
print(f"GCI: {res['gci_fine'][0]}")

if res['p'][0] > 10:
    print(f"\n✓ NO CAP - p={res['p'][0]:.2f}")
else:
    print(f"\n✗ STILL CAPPED or converged")
