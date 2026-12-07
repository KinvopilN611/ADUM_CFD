import sys
import os
import pkgutil

print("Searching for 'openfoam_runner' in sys.path...")
found = []
for importer, modname, ispkg in pkgutil.iter_modules():
    if modname == "openfoam_runner":
        spec = importer.find_spec(modname)
        if spec:
            found.append(spec.origin)

if not found:
    print("No 'openfoam_runner' found via pkgutil.")
else:
    print(f"Found {len(found)} instance(s):")
    for f in found:
        print(f" - {f}")

# Check manual paths
print("\nManual check of sys.path:")
for path in sys.path:
    target = os.path.join(path, "openfoam_runner")
    if os.path.exists(target):
        print(f" - [EXISTS] {target}")
