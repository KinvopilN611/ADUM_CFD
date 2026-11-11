import os
import tempfile
import unittest

from modules.openfoam_runner.stl_geometry import (
    orient_stl_to_positive_y,
    read_stl_triangles,
    stl_overlaps_half_model,
    triangle_bbox,
    write_ascii_stl,
)
from modules.openfoam_runner.runner import wing_patch_missing_reason


def _tri(y1, y2, y3):
    return {
        "norm": (0.0, 1.0, 0.0),
        "v1": (0.0, y1, 0.0),
        "v2": (0.1, y2, 0.0),
        "v3": (0.0, y3, 0.05),
    }


class TestStlGeometry(unittest.TestCase):
    def test_mirrors_negative_y_semi_span(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "wing_surface.stl")
            write_ascii_stl(path, "wing_surface", [_tri(-0.5, -0.4, 0.0)])
            self.assertTrue(orient_stl_to_positive_y(path))
            bbox = triangle_bbox(read_stl_triangles(path))
            self.assertGreaterEqual(bbox[0][1], -1e-9)
            self.assertGreater(bbox[1][1], 0.1)
            ok, reason = stl_overlaps_half_model(path)
            self.assertTrue(ok, reason)

    def test_leaves_positive_y_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "wing_surface.stl")
            write_ascii_stl(path, "wing_surface", [_tri(0.0, 0.4, 0.5)])
            self.assertFalse(orient_stl_to_positive_y(path))
            bbox = triangle_bbox(read_stl_triangles(path))
            self.assertAlmostEqual(bbox[0][1], 0.0)
            self.assertAlmostEqual(bbox[1][1], 0.5)

    def test_snappy_log_explains_removed_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "log.snappyHexMesh"), "w", encoding="utf-8") as f:
                f.write(
                    "Number of intersected edges : 0\n"
                    "Removing zero-sized patches:\n"
                    "    wing_surface type wall at position 4\n"
                    "Finished meshing without any errors\n"
                )
            msg = wing_patch_missing_reason(tmp)
            self.assertIn("removed the empty wing_surface patch", msg)
            self.assertIn("y>=0", msg)


if __name__ == "__main__":
    unittest.main()
