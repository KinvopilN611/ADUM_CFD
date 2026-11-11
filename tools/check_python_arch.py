import platform
import sys
import struct

print(f"Platform: {platform.platform()}")
print(f"Python Version: {sys.version}")
print(f"Python Architecture: {platform.architecture()}")
print(f"Struct Calcsize (8 for 64-bit): {struct.calcsize('P')}")
