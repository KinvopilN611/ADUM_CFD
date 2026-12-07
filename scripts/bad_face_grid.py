import csv, sys
import numpy as np
rows = list(csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8")))
x = np.array([float(r["x"]) for r in rows]); y = np.array([float(r["y"]) for r in rows]); h = np.array([float(r["h1_um"]) for r in rows])
bad = h > 3 * 13.6
ix = np.minimum(((x - x.min()) / (x.max() - x.min()) * 10).astype(int), 9)
iy = np.minimum(((y - y.min()) / (y.max() - y.min()) * 10).astype(int), 9)
print("% of faces with h1 > 40.8 um   (columns: x/c 0.0 ... 0.9, rows: y/span 0.0 ... 0.9)")
print("span\\x/c " + " ".join(f"{i/10:4.1f}" for i in range(10)))
for j in range(10):
    cells = []
    for i in range(10):
        s = (ix == i) & (iy == j)
        cells.append(f"{100 * bad[s].mean():4.0f}" if s.any() else "   -")
    print(f"{j/10:4.1f}     " + " ".join(cells))
print(f"overall: {bad.mean():.1%} of {bad.size} faces")
