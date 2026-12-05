"""Thick-solenoid field: closed form vs Biot-Savart vs textbook limits."""

import numpy as np
import pytest

from uedgun import solenoid_field as sf


@pytest.mark.parametrize("name", ["C1", "C2"])
def test_closed_form_matches_biot_savart(name):
    coil = sf.COILS[name]
    z = coil["z_centre"] + np.array([-80.0, -20.0, 0.0, 15.0, 60.0])
    a = sf.bz_on_axis(z, coil)
    b = sf.bz_biot_savart(z, coil, n_r=300, n_z=300)
    np.testing.assert_allclose(a, b, rtol=1e-4)


def test_long_thin_solenoid_limit():
    coil = dict(z_centre=0.0, r_in=10.0, r_out=10.01, length=5000.0,
                turns=10000, current_A=1.0)
    expected = sf.MU0 * coil["turns"] / (coil["length"] * 1e-3)
    assert sf.bz_on_axis(0.0, coil) == pytest.approx(expected, rel=1e-4)


def test_field_is_symmetric_about_the_coil_centre():
    coil = sf.COILS["C1"]
    zc = coil["z_centre"]
    assert sf.bz_on_axis(zc - 37.0, coil) == pytest.approx(
        sf.bz_on_axis(zc + 37.0, coil))


def test_coil_1_per_amp_value():
    # 13.920 mT/A on axis for r = 30.0/51.0 mm, L = 51.7 mm, 1055 turns
    # (the value the original study compared with the Hall-probe 14.3 mT/A)
    coil = sf.COILS["C1"]
    assert sf.bz_on_axis(coil["z_centre"], coil, current_A=1.0) * 1e3 == \
        pytest.approx(13.920, abs=0.002)
