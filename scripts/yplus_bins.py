import csv, re, sys
import numpy as np

def read_yplus(path):
    data = open(path, "rb").read()
    bf = data.find(b"boundaryField")
    m = re.search(rb"\bwing_surface\s*\{", data[bf:])
    start = bf + m.end()
    m2 = re.search(rb"value\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(", data[start:start + 3000])
    n = int(m2.group(1)); pos = start + m2.end()
    assert data[pos + n * 8:pos + n * 8 + 1] == b")"
    return np.frombuffer(data[pos:pos + n * 8], dtype="<f8")

yp = read_yplus(sys.argv[1])
rows = list(csv.DictReader(open(sys.argv[2], newline="", encoding="utf-8")))
print("csv columns:", list(rows[0].keys()))
print("yplus faces:", yp.size, "| csv rows:", len(rows))
if len(rows) != yp.size:
    sys.exit("row count mismatch, cannot join")
x = np.array([float(r["x"]) for r in rows])
h1 = np.array([float(r["h1_um"]) for r in rows])
rk = lambda a: np.argsort(np.argsort(a)).astype(float)
print(f"rank correlation h1 vs y+: {np.corrcoef(rk(h1), rk(yp))[0, 1]:.3f}  (should be strongly positive)")
xc = (x - x.min()) / (x.max() - x.min())
print("x/c bin | n | median y+ | P90 | max | frac > 5")
for i in range(10):
    s = (xc >= i / 10) & (xc <= (i + 1) / 10 if i == 9 else xc < (i + 1) / 10)
    v = yp[s]
    print(f"{i/10:.1f}-{(i+1)/10:.1f} | {v.size} | {np.median(v):.2f} | {np.percentile(v, 90):.1f} | {v.max():.1f} | {(v > 5).mean():.0%}")
