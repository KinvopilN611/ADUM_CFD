"""STL helpers for OpenFOAM half-model meshing (symmetry at y = 0)."""
from __future__ import annotations

import logging
import os
import struct
from typing import Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

Triangle = dict  # keys: norm, v1, v2, v3 — each a 3-tuple of floats
Vec3 = Tuple[float, float, float]


def read_stl_triangles(stl_path: str) -> List[Triangle]:
    """Read ASCII or binary STL into a list of triangle dicts."""
    triangles: List[Triangle] = []
    with open(stl_path, "rb") as f:
        header = f.read(80)
        if not header:
            return []
        face_count_data = f.read(4)
        is_binary = False
        face_count = 0
        if len(face_count_data) == 4:
            face_count = struct.unpack("<I", face_count_data)[0]
            file_size = os.path.getsize(stl_path)
            is_binary = file_size == 84 + face_count * 50

    if is_binary:
        with open(stl_path, "rb") as f:
            f.seek(84)
            for _ in range(face_count):
                data = f.read(50)
                if len(data) < 50:
                    break
                d = struct.unpack("<12fH", data)
                triangles.append({
                    "norm": (d[0], d[1], d[2]),
                    "v1": (d[3], d[4], d[5]),
                    "v2": (d[6], d[7], d[8]),
                    "v3": (d[9], d[10], d[11]),
                })
        return triangles

    with open(stl_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    curr: dict = {}
    v_count = 0
    for line in lines:
        stripped = line.strip().lower()
        if stripped.startswith("facet normal"):
            parts = stripped.split()
            curr = {"norm": (float(parts[2]), float(parts[3]), float(parts[4]))}
            v_count = 0
        elif stripped.startswith("vertex"):
            parts = stripped.split()
            v_count += 1
            curr[f"v{v_count}"] = (float(parts[1]), float(parts[2]), float(parts[3]))
        elif stripped.startswith("endfacet") and curr:
            triangles.append(curr)
            curr = {}
    return triangles


def write_ascii_stl(path: str, solid_name: str, triangles: Iterable[Triangle]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"solid {solid_name}\n")
        for t in triangles:
            n, v1, v2, v3 = t["norm"], t["v1"], t["v2"], t["v3"]
            f.write(f"  facet normal {n[0]:e} {n[1]:e} {n[2]:e}\n")
            f.write("    outer loop\n")
            f.write(f"      vertex {v1[0]:e} {v1[1]:e} {v1[2]:e}\n")
            f.write(f"      vertex {v2[0]:e} {v2[1]:e} {v2[2]:e}\n")
            f.write(f"      vertex {v3[0]:e} {v3[1]:e} {v3[2]:e}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write(f"endsolid {solid_name}\n")


def triangle_bbox(triangles: List[Triangle]) -> Optional[Tuple[Vec3, Vec3]]:
    if not triangles:
        return None
    xs, ys, zs = [], [], []
    for t in triangles:
        for key in ("v1", "v2", "v3"):
            x, y, z = t[key]
            xs.append(x)
            ys.append(y)
            zs.append(z)
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def _mirror_y(tri: Triangle) -> Triangle:
    """Reflect through y = 0 and reverse winding so normals stay consistent."""
    n = tri["norm"]
    return {
        "norm": (n[0], -n[1], n[2]),
        "v1": (tri["v1"][0], -tri["v1"][1], tri["v1"][2]),
        "v2": (tri["v3"][0], -tri["v3"][1], tri["v3"][2]),
        "v3": (tri["v2"][0], -tri["v2"][1], tri["v2"][2]),
    }


def orient_stl_to_positive_y(stl_path: str, solid_name: str = "wing_surface",
                             y_eps: float = 1e-4) -> bool:
    """
    The OpenFOAM half-model has a symmetry plane at y = 0 and fluid in y >= 0.
    If the STL lies entirely in y <= 0, mirror it into y >= 0 in place.

    Returns True if the file was rewritten.
    """
    triangles = read_stl_triangles(stl_path)
    bbox = triangle_bbox(triangles)
    if not bbox:
        raise ValueError(f"STL has no triangles: {stl_path}")

    (xmin, ymin, zmin), (xmax, ymax, zmax) = bbox
    logger.info(
        f"STL bbox [{os.path.basename(stl_path)}]: "
        f"({xmin:.6g} {ymin:.6g} {zmin:.6g}) -> ({xmax:.6g} {ymax:.6g} {zmax:.6g})"
    )

    if ymax <= y_eps and ymin < -y_eps:
        mirrored = [_mirror_y(t) for t in triangles]
        write_ascii_stl(stl_path, solid_name, mirrored)
        new_bb = triangle_bbox(mirrored)
        logger.warning(
            f"STL span was in y <= 0 (outside the symmetry mesh). "
            f"Mirrored about y=0. New bbox y: {new_bb[0][1]:.6g} -> {new_bb[1][1]:.6g}"
        )
        return True
    return False


def stl_overlaps_half_model(stl_path: str, y_eps: float = 1e-4) -> Tuple[bool, str]:
    """Return (ok, reason) whether the surface can intersect a y >= 0 blockMesh."""
    triangles = read_stl_triangles(stl_path)
    bbox = triangle_bbox(triangles)
    if not bbox:
        return False, f"STL is empty: {stl_path}"
    (xmin, ymin, zmin), (xmax, ymax, zmax) = bbox
    if ymax <= y_eps:
        return False, (
            f"STL does not enter y > 0 (bbox y {ymin:.6g} .. {ymax:.6g}). "
            "The half-model mesh lives in y >= 0, so snappyHexMesh will never "
            "capture wing_surface and will delete the empty patch."
        )
    return True, ""
