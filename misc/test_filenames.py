import re

def extract_aoa(filename):
    # Pattern 1: aoa followed by optional separator (excluding -) and number
    # We exclude - from separator to ensure negative numbers are captured by the number group
    aoa_match = re.search(r"aoa[_=]*(-?\d+\.?\d*)", filename, re.IGNORECASE)
    if aoa_match:
        return float(aoa_match.group(1))
        
    # Pattern 2: cl_ or cd_ followed by number (fallback)
    # This handles cl_10.frp, cl_-5.frp
    prefix_match = re.search(r"(?:cl|cd)[_=]*(-?\d+\.?\d*)", filename, re.IGNORECASE)
    if prefix_match:
        return float(prefix_match.group(1))
        
    return None

filenames = [
    "cl_aoa_10.frp",
    "cl_aoa-5.frp",      # Should be -5.0
    "cl_aoa=2.5.frp",
    "cl_aoa2.frp",       # Should be 2.0
    "cl_10.frp",         # Should be 10.0
    "cl_-5.frp",         # Should be -5.0
    "cd_aoa_0.frp",
    "random_name.frp"
]

print("Testing new logic:")
for f in filenames:
    print(f"{f}: {extract_aoa(f)}")
