import numpy as np
import sys
sys.path.append('app')
from extraction.stall_detection import detect_stall

alpha = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18])
CL = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.15, 1.25, 1.15, 0.95, 0.85])

result = detect_stall(alpha, CL)
print(f"Result: {result}")
if result:
    print("WORKS")
else:
    print("BROKEN - returning None")
