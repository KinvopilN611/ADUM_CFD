"""Parse snappyHexMesh and checkMesh logs into a stable JSON summary."""

import argparse
import json
import re
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple


LOCAL_MAX_SEVERE_FRACTION = 0.005


class MeshPostValidationError(RuntimeError):
    """Raised when reconstructed mesh state does not match the snappy layer result."""


def parse_wing_surface_n_faces(boundary_text: str) -> int | None:
    """Return wing_surface nFaces from boundary text, or None when missing."""
    block = re.search(
        r"(?ms)^[ \t]*wing_surface[ \t]*\r?\n[ \t]*\{(?P<body>.*?)^[ \t]*\}",
        boundary_text,
    )
    if not block:
        return None
    nfaces = re.search(r"\bnFaces\s+(\d+)", block.group("body"))
    return int(nfaces.group(1)) if nfaces else None


def parse_layer_mesh_cell_count(text: str) -> int:
    matches = re.findall(r"Layer mesh\s*:\s*cells:(\d+)", text, re.IGNORECASE)
    return int(matches[-1]) if matches else 0


def parse_check_mesh_cell_count(text: str) -> int:
    matching_lines = []
    counts = []
    heading_matches = list(re.finditer(r"(?m)^[ \t]*Mesh stats[ \t]*\r?$", text))
    for heading in heading_matches:
        section = text[heading.end():]
        next_heading = re.search(r"(?m)^[^\t \r\n][^\r\n]*$", section)
        if next_heading:
            section = section[:next_heading.start()]
        for line in section.splitlines():
            match = re.fullmatch(r"[ \t]*cells:[ \t]*(\d+)[ \t]*", line)
            if match:
                matching_lines.append(line)
                counts.append(int(match.group(1)))

    if len(matching_lines) != 1:
        formatted = repr(matching_lines) if matching_lines else "<none>"
        raise MeshPostValidationError(
            "checkMesh Mesh stats parse error: expected exactly one line matching "
            "^[ \t]*cells:[ \t]*[0-9]+[ \t]*$; "
            f"matching lines: {formatted}"
        )
    return counts[0]


def parse_block_mesh_cell_count(text: str) -> int:
    matches = re.findall(
        r"(?:nCells|cells|Overall number of cells|Number of cells)\s*[:=]\s*(\d+)",
        text,
        re.IGNORECASE,
    )
    return int(matches[-1]) if matches else 0


def validate_post_mesh(case_dir: Path | str) -> dict:
    """Validate a reconstructed local mesh against boundary and mesh logs."""
    case_root = Path(case_dir)
    boundary_path = case_root / "constant" / "polyMesh" / "boundary"
    if boundary_path.exists():
        boundary_text = boundary_path.read_text(encoding="utf-8", errors="replace")
        wing_n_faces = parse_wing_surface_n_faces(boundary_text)
    else:
        wing_n_faces = None

    snappy_path = case_root / "log.snappyHexMesh"
    check_path = case_root / "log.checkMesh"
    block_path = case_root / "log.blockMesh"
    snappy_text = snappy_path.read_text(encoding="utf-8", errors="replace") if snappy_path.exists() else ""
    check_text = check_path.read_text(encoding="utf-8", errors="replace") if check_path.exists() else ""
    block_text = block_path.read_text(encoding="utf-8", errors="replace") if block_path.exists() else ""

    layer_cells = parse_layer_mesh_cell_count(snappy_text)
    check_cells = parse_check_mesh_cell_count(check_text)
    block_cells = parse_block_mesh_cell_count(block_text)

    if wing_n_faces is None:
        raise MeshPostValidationError(
            f"constant/polyMesh/boundary has no wing_surface patch "
            f"(wing_surface nFaces=missing)"
        )
    if wing_n_faces == 0:
        raise MeshPostValidationError(
            f"constant/polyMesh/boundary wing_surface patch has nFaces=0 "
            f"(wing_surface nFaces=0)"
        )
    if layer_cells > 0 and check_cells != layer_cells:
        raise MeshPostValidationError(
            f"checkMesh cell count={check_cells} does not equal "
            f"Layer mesh : cells={layer_cells} "
            f"(checkMesh cells={check_cells}, Layer mesh cells={layer_cells}, blockMesh cells={block_cells})"
        )
    if block_cells > 0 and check_cells == block_cells:
        raise MeshPostValidationError(
            f"checkMesh cell count={check_cells} equals blockMesh cell count={block_cells}; "
            f"snappy/wing surface mesh was lost "
            f"(checkMesh cells={check_cells}, Layer mesh cells={layer_cells}, blockMesh cells={block_cells})"
        )

    return {
        "wing_surface_n_faces": wing_n_faces,
        "check_mesh_cells": check_cells,
        "layer_mesh_cells": layer_cells,
        "block_mesh_cells": block_cells,
    }


def is_minor_check_mesh_failure(
    passed: bool,
    failed_checks,
    max_non_ortho,
    max_skewness,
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


def _patch_nfaces(case_root, patch):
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


def read_patch_scalar_field(path, patch, n_faces=None):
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


def layer_field_files(case_dir):
    """(field file, owning case root); processor fields take precedence over a reconstructed one."""
    processor = sorted(case_dir.glob("processor*/*/nSurfaceLayers"))
    if processor:
        latest = {}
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


def faces_with_layers_histogram(case_dir, patch="wing_surface"):
    histogram = {}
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


def parse_mesh_summary(case_dir):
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
        "severe_non_ortho_faces": None,
        "internal_faces": None,
        "severe_fraction": None,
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

    summary["n_cells"] = parse_check_mesh_cell_count(check)
    ortho = re.findall(r"Mesh non-orthogonality Max:\s*([\d.eE+-]+)", check)
    skew = re.findall(r"Max skewness\s*=\s*([\d.eE+-]+)", check)
    severe = re.findall(
        r"Number of severely non-orthogonal \(> 70 degrees\) faces:\s*(\d+)",
        check,
    )
    internal = re.findall(r"[ \t]*internal faces:[ \t]*(\d+)", check)
    if ortho:
        summary["max_non_ortho"] = float(ortho[-1])
    if skew:
        summary["max_skewness"] = float(skew[-1])
    if severe:
        summary["severe_non_ortho_faces"] = int(severe[-1])
    if internal:
        summary["internal_faces"] = int(internal[-1])
    if (
        summary["severe_non_ortho_faces"] is not None
        and summary["internal_faces"] is not None
        and summary["internal_faces"] > 0
    ):
        summary["severe_fraction"] = (
            summary["severe_non_ortho_faces"] / summary["internal_faces"]
        )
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


def main() -> None:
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
