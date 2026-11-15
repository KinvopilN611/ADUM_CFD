import re, sys
import numpy as np

data = open(sys.argv[1], "rb").read()
head = data[:2000].decode("ascii", "replace")
fmt = re.search(r"format\s+(\w+)", head)
arch = re.search(r'arch\s+"([^"]+)"', head)
fmt = fmt.group(1) if fmt else "?"
arch = arch.group(1) if arch else ""
print("format:", fmt, "| arch:", arch)

bf = data.find(b"boundaryField")
if bf < 0:
    sys.exit("boundaryField not found")
m = re.search(rb"\bwing_surface\s*\{", data[bf:])
if not m:
    sys.exit("wing_surface block not found")
start = bf + m.end()
m2 = re.search(rb"value\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(", data[start:start + 3000])
if not m2:
    sys.exit("no nonuniform scalar list found for wing_surface")
n = int(m2.group(1))
pos = start + m2.end()

if fmt == "binary":
    size = 4 if "scalar=32" in arch else 8
    dt = ("<" if "LSB" in arch or not arch else ">") + ("f4" if size == 4 else "f8")
    v = np.frombuffer(data[pos:pos + n * size], dtype=dt).astype(float)
    tail = data[pos + n * size:pos + n * size + 1]
    if tail != b")":
        sys.exit(f"unexpected byte after the list ({tail!r}); layout assumption is wrong")
else:
    end = data.index(b")", pos)
    v = np.array(data[pos:end].split(), dtype=float)

if v.size != n:
    sys.exit(f"expected {n} values, got {v.size}")
p = np.percentile(v, [50, 90, 99])
print(f"faces: {n}")
print(f"min {v.min():.3f}   mean {v.mean():.3f}   max {v.max():.3f}")
print(f"P50 {p[0]:.3f}   P90 {p[1]:.3f}   P99 {p[2]:.3f}")
for lim in (1.5, 5, 30):
    print(f"fraction of faces with y+ < {lim}: {(v < lim).mean():.1%}")
