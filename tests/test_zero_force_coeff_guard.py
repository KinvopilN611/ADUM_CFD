from modules.openfoam_runner.extractor import (
    ZeroForceCoeffsError,
    force_coefficients_zero_last_20,
)
from modules.openfoam_runner.extractor import Extractor


def test_zero_force_guard_requires_twenty_exact_zero_records():
    cl = [0.1] * 19 + [0.0]
    cd = [0.01] * 19 + [0.0]

    assert force_coefficients_zero_last_20(cl, cd) is False


def test_zero_force_guard_detects_last_twenty_exact_zeros():
    cl = [0.1] * 5 + [0.0] * 20
    cd = [0.01] * 5 + [0.0] * 20

    assert force_coefficients_zero_last_20(cl, cd) is True


def test_zero_force_guard_does_not_treat_near_zero_as_zero():
    cl = [1e-15] * 20
    cd = [1e-15] * 20

    assert force_coefficients_zero_last_20(cl, cd) is False


def test_extractor_last_lines_raise_clear_zero_force_error(tmp_path):
    post_processing = tmp_path / "postProcessing" / "forceCoeffs" / "0"
    post_processing.mkdir(parents=True)
    lines = ["# Time Cd Cl Cm", "1 0.0 0.0 0.0"]
    lines += [
        f"{iteration + 2} 0.0 0.0 0.0"
        for iteration in range(20)
    ]
    (post_processing / "coefficient.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        Extractor(str(tmp_path)).get_force_coeffs()
    except ZeroForceCoeffsError as exc:
        assert "last 20 recorded iterations" in str(exc)
    else:
        raise AssertionError("ZeroForceCoeffsError was not raised")
