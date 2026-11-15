"""Parse snappyHexMesh and checkMesh logs into a stable JSON summary.

This file is copied into the case directory and run by the cluster's system python3
(3.6), so it must stay valid Python 3.6 (see tests/test_cluster_python36_compat.py).
"""

import argparse
import json
import re
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def parse_checkmesh_cell_count(text):
    """Return a standalone checkMesh total-cell count, ignoring unrelated cell metrics."""
    matches = re.findall(
        r"^\s*(?:nCells|cells)\s*[:=]\s*([\d,]+)\s*$",
        text,
        re.IGNORECASE | re.MULTILINE,
    )
    return int(matches[-1].replace(",", "")) if matches else None


def is_minor_check_mesh_failure(
    passed: bool,
    failed_checks: List[str],
    max_non_ortho: Optional[float],
    max_skewness: Optional[float],
    ortho_limit: float = 80.0,
    skew_limit: float = 6.0,
) -> bool:
    """True when checkMesh failed exactly one check with only mildly excessive ortho/skew."""
    return (
        not passed
        and len(failed_checks) == 1
        and "failed 1 checks" in failed_checks[0]
        and max_non_ortho is not None and max_non_ortho <= ortho_limit
        and max_skewness is not None and max_skewness <= skew_limit
    )


def _scalar_size(header: bytes) -> int:
    match = re.search(rb"scalar=(\d+)", header)
    return int(match.group(1)) // 8 if match else 8


def _patch_nfaces(case_root: Path, patch: str) -> Optional[Tuple[int, int]]:
    """(startFace, nFaces) of a patch from constant/polyMesh/boundary, ascii only."""
    path = case_root / "constant" / "polyMesh" / "boundary"
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    block = re.search(re.escape(patch) + r"\s*\{(?P<body>[^}]*)\}", text)
    if not block:
        return None
    nfaces = re.search(r"nFaces\s+(\d+)", block.group("body"))
    start = re.search(r"startFace\s+(\d+)", block.group("body"))
    if not nfaces:
        return None
    return int(start.group(1)) if start else 0, int(nfaces.group(1))


def read_patch_scalar_field(path: Path, patch: str, n_faces: Optional[int] = None) -> Optional[List[float]]:
    """Values of a volScalarField boundaryField patch (ascii or binary); None if unreadable."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    start = data.find(b"boundaryField")
    if start < 0:
        return None
    block = re.search(re.escape(patch.encode()) + rb"\s*\{", data[start:])
    if not block:
        return None
    body = data[start + block.end():]
    uniform = re.match(rb"[^}]*?\bvalue\s+uniform\s+([-+\d.eE]+)\s*;", body)
    if uniform:
        if not n_faces:
            return None
        return [float(uniform.group(1))] * n_faces
    listing = re.search(rb"\bvalue\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(", body)
    if not listing:
        return None
    count = int(listing.group(1))
    payload = body[listing.end():]
    if re.search(rb"format\s+binary", data[:start]):
        width = _scalar_size(data[:start])
        raw = payload[:count * width]
        if len(raw) < count * width:
            return None
        return list(struct.unpack("<%d%s" % (count, "d" if width == 8 else "f"), raw))
    close = payload.find(b")")
    if close < 0:
        return None
    values = [float(token) for token in payload[:close].split()]
    return values if len(values) == count else None


def layer_field_files(case_dir: Path) -> List[Tuple[Path, Path]]:
    """(field file, owning case root); processor fields take precedence over a reconstructed one."""
    processor = sorted(case_dir.glob("processor*/*/nSurfaceLayers"))
    if processor:
        latest = {}  # type: Dict[Path, Path]
        for path in processor:
            root = path.parents[1]
            if root not in latest or path.parent.name > latest[root].parent.name:
                latest[root] = path
        return [(path, root) for root, path in latest.items()]
    serial = [p for p in case_dir.glob("*/nSurfaceLayers") if p.parent.name != "constant"]
    if serial:
        serial.sort(key=lambda p: p.parent.name)
        return [(serial[-1], case_dir)]
    return []


def faces_with_layers_histogram(case_dir: Path, patch: str = "wing_surface") -> Optional[Dict[str, int]]:
    histogram = {}  # type: Dict[str, int]
    files = layer_field_files(case_dir)
    for path, root in files:
        info = _patch_nfaces(root, patch)
        values = read_patch_scalar_field(path, patch, info[1] if info else None)
        if values is None:
            return None
        for value in values:
            key = str(int(round(value)))
            histogram[key] = histogram.get(key, 0) + 1
    return dict(sorted(histogram.items(), key=lambda item: int(item[0]))) if files and histogram else None


def parse_mesh_summary(case_dir: Path) -> dict:
    snappy_path = case_dir / "log.snappyHexMesh"
    check_path = case_dir / "log.checkMesh"
    snappy = snappy_path.read_text(encoding="utf-8", errors="replace") if snappy_path.exists() else ""
    check = check_path.read_text(encoding="utf-8", errors="replace") if check_path.exists() else ""
    summary = {
        "n_cells": 0,
        "castellated_cells": 0,
        "check_mesh_passed": False,
        "failed_checks": [],
        "max_non_ortho": None,
        "max_skewness": None,
        "patches": {},
        "final_extrusion_percent": None,
    }

    table = re.search(
        r"patch\s+faces\s+layers\s+overall thickness\s*\n"
        r"\s*\[m\]\s+\[%\]\s*\n[-+\s]+\n(?P<rows>(?:[^\n]*\n?)*)",
        snappy,
        re.IGNORECASE,
    )
    if table:
        raw_rows = []
        for row in table.group("rows").splitlines():
            match = re.match(
                r"\s*(\S+)\s+(\d+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)",
                row,
            )
            if match:
                raw_rows.append(row.strip())
                name, faces, avg_layers, thickness, thickness_percent = match.groups()
                summary["patches"][name] = {
                    "faces": int(faces),
                    "average_layers": float(avg_layers),
                    "overall_thickness_m": float(thickness),
                    "overall_thickness_percent": float(thickness_percent),
                    "coverage_fraction": None,
                }
            elif raw_rows:
                break
        summary["layer_table_raw"] = raw_rows

    extrusions = list(re.finditer(
        r"Extruding\s+(\d+)\s+out of\s+(\d+)\s+faces\s*\(([\d.eE+-]+)%\)[^\n]*",
        snappy,
        re.IGNORECASE,
    ))
    if extrusions:
        final = extrusions[-1]
        summary["final_extrusion_percent"] = float(final.group(3))
        summary["last_extrusion_line"] = final.group(0).strip()
        if "wing_surface" in summary["patches"]:
            summary["patches"]["wing_surface"]["coverage_fraction"] = float(final.group(3)) / 100.0

    try:
        histogram = faces_with_layers_histogram(case_dir)
    except Exception as exc:  # diagnostics must never prevent mesh_summary.json from being written
        histogram = None
        summary["faces_with_layers_error"] = str(exc)
    if histogram:
        summary["faces_with_layers_histogram"] = histogram

    cell_matches = list(re.finditer(
        r"(?:Layer mesh|Castellated mesh|Mesh)\s*:\s*cells:(\d+)",
        snappy,
        re.IGNORECASE,
    ))
    if cell_matches:
        summary["n_cells"] = int(cell_matches[-1].group(1))
    castellated_matches = re.findall(
        r"Castellated mesh\s*:\s*cells:(\d+)", snappy, re.IGNORECASE
    )
    if castellated_matches:
        summary["castellated_cells"] = int(castellated_matches[-1])
    elif cell_matches:
        first_extrusion = snappy.find("Extruding ")
        before_layers = [
            match for match in cell_matches
            if first_extrusion < 0 or match.start() < first_extrusion
        ]
        if before_layers:
            summary["castellated_cells"] = int(before_layers[-1].group(1))

    check_cells = parse_checkmesh_cell_count(check)
    if check_cells is not None:
        summary["n_cells"] = check_cells
    ortho = re.findall(r"Mesh non-orthogonality Max:\s*([\d.eE+-]+)", check)
    skew = re.findall(r"Max skewness\s*=\s*([\d.eE+-]+)", check)
    if ortho:
        summary["max_non_ortho"] = float(ortho[-1])
    if skew:
        summary["max_skewness"] = float(skew[-1])
    failed = re.findall(r"Failed\s+(\d+)\s+mesh checks?", check, re.IGNORECASE)
    summary["check_mesh_passed"] = bool(
        re.search(r"\bMesh OK\.", check)
        or (failed and int(failed[-1]) == 0)
    )
    if failed and int(failed[-1]) > 0:
        summary["failed_checks"].append(f"checkMesh failed {failed[-1]} checks")
    summary["check_mesh_minor_failure"] = is_minor_check_mesh_failure(
        summary["check_mesh_passed"], summary["failed_checks"],
        summary["max_non_ortho"], summary["max_skewness"],
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case_dir", nargs="?", type=Path, default=Path.cwd())
    args = parser.parse_args()
    case_dir = args.case_dir
    output = case_dir / "mesh_summary.json"
    temporary = output.with_suffix(".json.tmp")
    summary = parse_mesh_summary(case_dir)
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temporary.replace(output)
    print("mesh_summary: layer table:", summary.get("layer_table_raw"))
    print("mesh_summary: last extrusion:", summary.get("last_extrusion_line"))
    print("mesh_summary: faces_with_layers_histogram:", summary.get("faces_with_layers_histogram", "n/a"))


if __name__ == "__main__":
    main()
