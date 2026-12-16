import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root_dir)
sys.path.insert(0, os.path.join(root_dir, "modules"))

from lf_evaluator import (
    LF_REYNOLDS_MAX,
    LF_REYNOLDS_MIN,
    clamp_lf_reynolds,
    fit_cdcl_coefficients,
)
from modules.avl_integration.avl_runner import format_cdcl_block


def test_cdcl_block_formatting_for_synthetic_polar():
    polar = pd.DataFrame(
        {
            "AoA": [0.0, 2.0, 4.0, 6.0],
            "Cl": [0.20, 0.50, 0.80, 1.00],
            "Cd": [0.020, 0.030, 0.045, 0.070],
            "Cm": [0.0, 0.0, 0.0, 0.0],
        }
    )

    coefficients = fit_cdcl_coefficients(polar, stall_aoa=4.0)

    assert coefficients is not None
    block = format_cdcl_block(coefficients)
    assert block.startswith("CDCL\n")
    values = block.splitlines()[1].split()
    assert len(values) == 6
    assert np.all(np.isfinite([float(value) for value in values]))


def test_lf_reynolds_clamp():
    normal_re, normal_clamped = clamp_lf_reynolds(0.4)
    low_re, low_clamped = clamp_lf_reynolds(0.05)
    high_re, high_clamped = clamp_lf_reynolds(1.0)

    assert normal_re == pytest.approx(20.0 * 0.4 / 1.5e-5)
    assert not normal_clamped
    assert low_re == LF_REYNOLDS_MIN
    assert low_clamped
    assert high_re == LF_REYNOLDS_MAX
    assert high_clamped


def test_old_lf_checkpoint_is_refused(tmp_path):
    from multi_fidelity_campaign import LF_DATA_VERSION, MultiFidelityCampaign

    checkpoint = tmp_path / "old_lf_checkpoint.json"
    checkpoint.write_text(
        json.dumps(
            {
                "data_version": "ld-at-4deg-v1",
                "objective_aoa_deg": 4.0,
            }
        ),
        encoding="utf-8",
    )

    campaign = object.__new__(MultiFidelityCampaign)
    campaign.data_version = "ld-at-4deg-v1"
    campaign.profile_name = "cluster"
    campaign.objective_aoa_deg = 4.0

    with pytest.raises(ValueError, match="LF data_version"):
        campaign.load_checkpoint(checkpoint)

    assert LF_DATA_VERSION == "ld-at-4deg-v3-lf-viscous"
