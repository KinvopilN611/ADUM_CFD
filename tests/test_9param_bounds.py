import numpy as np

from app.pages.mf_optim import (
    DEFAULT_NACA_PROFILES,
    MFOptimState,
    TARGET_AREA_DEFAULT,
    _build_naca_profiles_figure,
    _checkpoint_matches_naca_profiles,
    _naca_profile_vector_values,
    _parse_naca4_code,
)
from multi_fidelity_campaign import build_wing_from_vector


def test_runtime_bounds_respect_min_aspect_ratio_for_9param_mode():
    state = MFOptimState()
    bounds = state.runtime_param_bounds()
    semi_span_min = bounds[0][0]
    min_ar_span = np.sqrt(4.0 * TARGET_AREA_DEFAULT) / 2.0

    assert semi_span_min >= min_ar_span - 1e-9


def test_default_9param_bounds_do_not_generate_invalid_asp_ratio():
    state = MFOptimState()
    bounds = state.runtime_param_bounds()
    x = np.array([
        bounds[0][0],
        0.5,
        -3.0,
        5.0,
        0.12,
        0.03,
        0.45,
        0.10,
        0.03,
    ], dtype=float)

    span = 2.0 * x[0]
    area = 0.3
    ar = (span ** 2) / area
    assert ar >= 4.0


def test_runtime_bounds_follow_selected_root_and_tip_profiles():
    state = MFOptimState()
    state.naca_profiles = {"root": "2412", "tip": "0010"}
    bounds = state.runtime_param_bounds()

    assert bounds[:4][0][0] < bounds[:4][0][1]
    assert bounds[:4][1][0] < bounds[:4][1][1]
    expected = _naca_profile_vector_values(state.naca_profiles)
    assert tuple(low for low, _ in bounds[4:]) == expected
    assert tuple(high for _, high in bounds[4:]) == expected


def test_naca4_parser_and_preview_render_both_sections():
    assert _parse_naca4_code("2412") == (0.02, 0.4, 0.12)
    assert _parse_naca4_code("0010") == (0.0, 0.0, 0.1)
    figure = _build_naca_profiles_figure({"root": "2412", "tip": "0010"})

    assert len(figure.data) == 2
    assert [trace.name for trace in figure.data] == ["Root NACA 2412", "Tip NACA 0010"]


def test_wing_builder_uses_independent_root_and_tip_profiles():
    profiles = {"root": "0012", "tip": "2412"}
    design = [0.9, 0.5, -3.0, 2.0, *_naca_profile_vector_values(profiles)]
    wing = build_wing_from_vector(design, target_area=0.3)

    assert wing.airfoil_root.m == 0.0
    assert wing.airfoil_root.p == 0.4
    assert wing.airfoil_root.t == 0.12
    assert wing.airfoil_tip.m == 0.02
    assert wing.airfoil_tip.p == 0.4
    assert wing.airfoil_tip.t == 0.12


def test_two_cambered_profiles_must_share_position_digit():
    try:
        _naca_profile_vector_values({"root": "2412", "tip": "1210"})
    except ValueError as exc:
        assert "same second NACA digit" in str(exc)
    else:
        raise AssertionError("Conflicting camber positions must not be accepted.")


def test_checkpoint_resume_requires_matching_profiles():
    profiles = {"root": "2412", "tip": "0010"}
    design = [0.9, 0.5, -3.0, 2.0, *_naca_profile_vector_values(profiles)]
    matching = {"naca_profiles": profiles, "lf_X": [design], "hf_X": [design]}
    changed_pair = {**matching, "naca_profiles": DEFAULT_NACA_PROFILES}
    legacy_checkpoint = {"lf_X": [design], "hf_X": [design]}

    assert _checkpoint_matches_naca_profiles(matching, profiles)
    assert not _checkpoint_matches_naca_profiles(changed_pair, profiles)
    assert _checkpoint_matches_naca_profiles(legacy_checkpoint, profiles)


def test_legacy_default_profile_checkpoint_remains_compatible():
    design = [0.9, 0.5, -3.0, 2.0, *_naca_profile_vector_values(DEFAULT_NACA_PROFILES)]
    legacy_checkpoint = {"lf_X": [design], "hf_X": [design]}

    assert _checkpoint_matches_naca_profiles(legacy_checkpoint, DEFAULT_NACA_PROFILES)
