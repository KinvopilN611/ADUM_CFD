import logging
import os
import sys

import numpy as np
import pandas as pd

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root_dir)
sys.path.insert(0, os.path.join(root_dir, "modules"))

from lf_evaluator import fit_cdcl_coefficients
from modules.avl_integration.avl_runner import AVLRunner


class _SyntheticAirfoil:
    def compute_coords(self, n_points=100):
        x = np.linspace(0.0, 1.0, n_points)
        y = 0.1 * np.sin(np.pi * x)
        return x, y


class _SyntheticWing:
    span = 2.0
    root_chord = 1.0
    tip_chord = 0.5
    sweep_LE = 5.0
    dihedral = 0.0
    twist_root = 0.0
    twist_tip = -2.0

    def get_section_at_span(self, eta):
        return _SyntheticAirfoil()


def test_written_avl_cdcl_value_lines_have_three_cl_cd_pairs(tmp_path):
    runner = AVLRunner(avl_path="unused-avl", work_dir=str(tmp_path))
    avl_file = tmp_path / "wing_test.avl"
    cdcl = (0.1, 0.020, 0.5, 0.010, 1.0, 0.025)

    runner._generate_avl_geometry(
        _SyntheticWing(),
        avl_file,
        "wing_test",
        cdcl_root=cdcl,
        cdcl_tip=cdcl,
    )

    lines = avl_file.read_text(encoding="utf-8").splitlines()
    cdcl_value_lines = [
        lines[index + 1]
        for index, line in enumerate(lines[:-1])
        if line == "CDCL"
    ]

    assert len(cdcl_value_lines) == 2
    for value_line in cdcl_value_lines:
        values = [float(value) for value in value_line.split()]
        assert len(values) == 6
        assert np.all(np.isfinite(values))
        cls = values[0::2]
        assert cls[0] < cls[1] < cls[2]


def test_too_few_converged_polar_points_omit_cdcl_and_warn(caplog):
    polar = pd.DataFrame(
        {
            "AoA": [0.0, 2.0],
            "Cl": [0.2, 0.4],
            "Cd": [0.020, 0.015],
            "Cm": [0.0, 0.0],
        }
    )

    with caplog.at_level(logging.WARNING):
        points = fit_cdcl_coefficients(
            polar,
            stall_aoa=None,
            section_name="root",
            converged=True,
        )

    assert points is None
    assert "omitting CDCL block" in caplog.text
    assert "AVL will run inviscid for this section" in caplog.text
