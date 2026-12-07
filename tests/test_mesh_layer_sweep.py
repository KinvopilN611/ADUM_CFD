from __future__ import annotations

from multi_fidelity_campaign import build_wing_from_vector
from scripts.mesh_layer_sweep import _set_te_coefficient


def test_sweep_sets_te_coefficient_on_root_and_tip() -> None:
    wing = build_wing_from_vector(
        [0.9, 0.5, -3.0, 2.0, 0.12, 0.02, 0.3, 0.10, 0.01],
        target_area=0.3,
    )

    assert wing.airfoil_root.te_thickness_coefficient == -0.1015
    assert wing.airfoil_tip.te_thickness_coefficient == -0.1015
    _set_te_coefficient(wing, -0.1036)

    for airfoil in (wing.airfoil_root, wing.airfoil_tip):
        x, y = airfoil.compute_coords(101)
        assert airfoil.te_thickness_coefficient == -0.1036
        assert x[0] == x[-1] == 1.0
        assert abs(y[0] - y[-1]) < 1e-12
