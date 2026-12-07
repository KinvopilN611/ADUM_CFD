from __future__ import annotations

import numpy as np
import pytest
import trimesh

from tools.check_te_gap import analyze_te_gap, predict_naca_te_gap, _target_passes


def _blunt_wing(
    gap_fraction: float = 0.003,
    span_segments: int = 16,
    te_chord_offset_fraction: float = 0.0,
) -> trimesh.Trimesh:
    profile = (
        (0.0, 0.0),
        (1.0, gap_fraction / 2.0),
        (1.0 - te_chord_offset_fraction, -gap_fraction / 2.0),
    )
    vertices = [
        (x, index / span_segments, z)
        for index in range(span_segments + 1)
        for x, z in profile
    ]
    faces = []
    for index in range(span_segments):
        for point in range(3):
            next_point = (point + 1) % 3
            a = index * 3 + point
            b = index * 3 + next_point
            c = (index + 1) * 3 + next_point
            d = (index + 1) * 3 + point
            faces.extend(((a, b, c), (a, c, d)))
    faces.extend(((0, 2, 1), (span_segments * 3, span_segments * 3 + 1, span_segments * 3 + 2)))
    return trimesh.Trimesh(vertices=np.asarray(vertices), faces=np.asarray(faces), process=True)


def test_te_gap_reports_blunt_base_and_target_tolerance() -> None:
    expected_fraction = 0.003
    report = analyze_te_gap(_blunt_wing(expected_fraction))

    assert report["min_gap_fraction"] == pytest.approx(expected_fraction)
    assert report["mean_gap_fraction"] == pytest.approx(expected_fraction)
    assert report["te_base_triangles"] == 2 * 16
    assert report["watertight"] is True
    assert _target_passes(report, expected_fraction, 1.0e-5)
    assert not _target_passes(report, expected_fraction + 0.001, 1.0e-5)


def test_naca_te_gap_prediction_uses_polynomial_endpoint() -> None:
    predicted = predict_naca_te_gap(-0.1015, thickness_ratio=0.12, chord=0.2)

    assert predicted == pytest.approx(0.000504)


def test_te_gap_includes_camber_rotated_te_endpoint_offset() -> None:
    report = analyze_te_gap(_blunt_wing(te_chord_offset_fraction=6.0e-5))

    assert report["mean_gap_fraction"] == pytest.approx(0.003)
