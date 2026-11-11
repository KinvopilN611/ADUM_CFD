"""Post-mesh report of where wing_surface faces received fewer than n_surface_layers layers.

Run on a case that still has constant/polyMesh and a reconstructed <time>/nSurfaceLayers
(the master mesh keeps both):  python layer_report.py <case_dir> --n-layers 20
Needs the field written by snappyHexMesh (MeshConfig.write_layer_fields=True). Stdlib only.
"""

from __future__ import annotations

import argparse
import logging
import re
import struct
import sys
from array import array
from pathlib import Path

try:
    from .parse_mesh_summary import _patch_nfaces, layer_field_files, read_patch_scalar_field
except ImportError:  # executed as a plain script next to parse_mesh_summary.py
    from parse_mesh_summary import _patch_nfaces, layer_field_files, read_patch_scalar_field

logger = logging.getLogger(__name__)

TE_FRACTION = 0.05
TE_SHARE_WARNING = 0.5


def _header(data: bytes) -> tuple[bool, int, int]:
    head = data[:2048]
    binary = re.search(rb"format\s+binary", head) is not None
    label = re.search(rb"label=(\d+)", head)
    scalar = re.search(rb"scalar=(\d+)", head)
    return binary, (int(label.group(1)) // 8 if label else 4), (int(scalar.group(1)) // 8 if scalar else 8)


def _list_start(data: bytes, pos: int = 0) -> tuple[int, int]:
    """(count, offset of first payload byte) of the next 'N (' list at or after pos."""
    if pos == 0:
        pos = data.find(b"}") + 1
    match = re.compile(rb"(\d+)\s*\(").search(data, pos)
    if match is None:
        raise ValueError("list not found")
    return int(match.group(1)), match.end()


def _read_points(path: Path) -> list[tuple[float, float, float]]:
    data = path.read_bytes()
    binary, _, width = _header(data)
    count, offset = _list_start(data)
    if binary:
        values = struct.unpack("<%d%s" % (3 * count, "d" if width == 8 else "f"), data[offset:offset + 3 * count * width])
        return [tuple(values[i:i + 3]) for i in range(0, 3 * count, 3)]
    body = data[offset:data.rfind(b")")]
    numbers = [float(t) for t in re.findall(rb"[-+]?\d[\d.]*(?:[eE][-+]?\d+)?", body)]
    return [tuple(numbers[i:i + 3]) for i in range(0, 3 * count, 3)]


def _read_faces(path: Path, start: int, count: int) -> list[list[int]]:
    """Faces [start, start+count) from an ascii faceList or a binary faceCompactList."""
    data = path.read_bytes()
    binary, label_width, _ = _header(data)
    if binary:
        n_offsets, offset = _list_start(data)
        code = "i" if label_width == 4 else "q"
        offsets = array(code)
        offsets.frombytes(data[offset:offset + n_offsets * label_width])
        _, labels_at = _list_start(data, offset + n_offsets * label_width)
        labels = array(code)
        labels.frombytes(data[labels_at:labels_at + offsets[-1] * label_width])
        return [list(labels[offsets[i]:offsets[i + 1]]) for i in range(start, start + count)]
    _, offset = _list_start(data)
    faces: list[list[int]] = []
    for index, match in enumerate(re.finditer(rb"\d+\(([^)]*)\)", data[offset:])):
        if index >= start + count:
            break
        if index >= start:
            faces.append([int(t) for t in match.group(1).split()])
    return faces


def wing_face_centres(case_dir: Path, patch: str = "wing_surface") -> list[tuple[float, float, float]]:
    info = _patch_nfaces(case_dir, patch)
    if info is None:
        raise FileNotFoundError(f"patch {patch} not found in {case_dir / 'constant' / 'polyMesh' / 'boundary'}")
    start, count = info
    mesh = case_dir / "constant" / "polyMesh"
    points = _read_points(mesh / "points")
    centres = []
    for face in _read_faces(mesh / "faces", start, count):
        n = len(face)
        centres.append(tuple(sum(points[i][k] for i in face) / n for k in range(3)))
    return centres


def analyse(centres, layers, n_layers: int, x_bins: int = 10, span_bins: int = 10) -> dict:
    """Bin faces with fewer than n_layers layers by local x/c and span fraction (y)."""
    y_min = min(c[1] for c in centres)
    y_span = (max(c[1] for c in centres) - y_min) or 1.0
    span_index = [min(span_bins - 1, int((c[1] - y_min) / y_span * span_bins)) for c in centres]

    x_range: dict[int, list[float]] = {}
    for c, s in zip(centres, span_index):
        low, high = x_range.setdefault(s, [c[0], c[0]])
        x_range[s] = [min(low, c[0]), max(high, c[0])]

    grid_total = [[0] * x_bins for _ in range(span_bins)]
    grid_short = [[0] * x_bins for _ in range(span_bins)]
    missing = {"TE": 0.0, "LE": 0.0, "tip": 0.0, "root": 0.0, "total": 0.0}
    for c, s, value in zip(centres, span_index, layers):
        low, high = x_range[s]
        xc = (c[0] - low) / ((high - low) or 1.0)
        xi = min(x_bins - 1, int(xc * x_bins))
        grid_total[s][xi] += 1
        shortfall = max(0.0, n_layers - value)
        if shortfall <= 0:
            continue
        grid_short[s][xi] += 1
        missing["total"] += shortfall
        if xc >= 1.0 - TE_FRACTION:
            missing["TE"] += shortfall
        if xc <= TE_FRACTION:
            missing["LE"] += shortfall
        if s == span_bins - 1:
            missing["tip"] += shortfall
        if s == 0:
            missing["root"] += shortfall
    te_share = missing["TE"] / missing["total"] if missing["total"] else 0.0
    return {
        "grid_total": grid_total,
        "grid_short": grid_short,
        "missing": missing,
        "te_share_of_missing": te_share,
        "faces": len(centres),
        "faces_short": sum(sum(row) for row in grid_short),
    }


def format_report(result: dict, n_layers: int) -> str:
    x_bins = len(result["grid_total"][0])
    lines = [
        f"Faces with < {n_layers} layers: {result['faces_short']} of {result['faces']}",
        "Rows: span fraction (root -> tip); columns: local x/c (LE -> TE); cell = short faces / faces",
        "span\\x/c " + " ".join(f"{(i + 0.5) / x_bins:>9.2f}" for i in range(x_bins)),
    ]
    span_bins = len(result["grid_total"])
    for s in range(span_bins):
        cells = " ".join(
            f"{result['grid_short'][s][i]:>4d}/{result['grid_total'][s][i]:<4d}" for i in range(x_bins)
        )
        lines.append(f"{(s + 0.5) / span_bins:>8.2f} {cells}")
    missing = result["missing"]
    total = missing["total"] or 1.0
    lines.append(
        "Missing layers by region (share of total): "
        + ", ".join(f"{k}={missing[k]:.0f} ({missing[k] / total:.0%})" for k in ("LE", "TE", "tip", "root"))
    )
    return "\n".join(lines)


def layer_report(case_dir: Path, n_layers: int, patch: str = "wing_surface", x_bins: int = 10, span_bins: int = 10) -> dict:
    case_dir = Path(case_dir)
    files = layer_field_files(case_dir)
    if not files:
        raise FileNotFoundError(
            f"No nSurfaceLayers field in {case_dir} (needs write_layer_fields=True and a reconstructed field)"
        )
    field_path, root = files[0]
    info = _patch_nfaces(root, patch)
    values = read_patch_scalar_field(field_path, patch, info[1] if info else None)
    if values is None:
        raise ValueError(f"Could not read {patch} values from {field_path}")
    centres = wing_face_centres(root, patch)
    if len(centres) != len(values):
        raise ValueError(f"{patch}: {len(centres)} face centres but {len(values)} field values")
    result = analyse(centres, values, n_layers, x_bins, span_bins)
    if result["te_share_of_missing"] > TE_SHARE_WARNING:
        logger.warning(
            "%.0f%% of the missing layers lie within %.0f%% chord of the trailing edge; "
            "consider a finite trailing-edge thickness in the wing generator",
            result["te_share_of_missing"] * 100, TE_FRACTION * 100,
        )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("--n-layers", type=int, default=20)
    parser.add_argument("--patch", default="wing_surface")
    parser.add_argument("--x-bins", type=int, default=10)
    parser.add_argument("--span-bins", type=int, default=10)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    try:
        result = layer_report(args.case_dir, args.n_layers, args.patch, args.x_bins, args.span_bins)
    except (OSError, ValueError) as exc:
        print(f"layer_report: {exc}", file=sys.stderr)
        return 1
    print(format_report(result, args.n_layers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
