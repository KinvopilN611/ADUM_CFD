import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'app')))
from extraction.stall_detection import detect_stall

print("Testing Stall Detection...")

# Typical airfoil data with clear stall at ~12 degrees
alpha = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20])
CL = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.15, 1.25, 1.15, 0.95, 0.85, 0.80])
# Clear peak at alpha=12, then drop

print("\nTest Data:")
print(f"Alpha: {alpha}")
print(f"CL: {CL}")
print(f"Max CL: {np.max(CL)} at alpha={alpha[np.argmax(CL)]}")

result = detect_stall(alpha, CL)

print(f"\nDetected Stall Angle: {result}")
if result is None:
    print("❌ FAILED - No stall detected")
else:
    print(f"✓ Detected stall at {result}°")
    
# Test edge case: not enough data
alpha_short = np.array([0, 2, 4])
CL_short = np.array([0.2, 0.4, 0.6])
result_short = detect_stall(alpha_short, CL_short)
print(f"\nShort data test: {result_short} (expected: None)")
