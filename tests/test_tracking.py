"""Relativistic single-electron tracker on a synthetic field map."""

import math

import numpy as np
import pytest

from uedgun import particle_tracking as pt
from uedgun import solve_model as sm

GAP = 11.4
V0 = -100e3          # cathode potential, V


def _uniform_map():
    r = np.linspace(0.0, 5.0, 51)
    z = np.linspace(0.0, GAP, 115)
    R, Z = np.meshgrid(r, z, indexing="ij")
    V = V0 * (1.0 - Z / GAP)
    fm = pt.FieldMap(r, z, V)
    fm.stop = lambda r_mm, z_mm: z_mm >= GAP - 0.05
    return fm


def test_fieldmap_gives_the_uniform_field():
    fm = _uniform_map()
    er, ez = fm(1.234, 5.678)
    assert er == pytest.approx(0.0, abs=1e-6)
    assert ez == pytest.approx(V0 / (GAP * 1e-3))     # -E points to -z here
    assert fm.potential(0.0, GAP / 2) == pytest.approx(V0 / 2)


def test_fieldmap_fills_conductor_cells():
    r = np.linspace(0.0, 1.0, 3)
    z = np.linspace(0.0, 1.0, 3)
    V = np.array([[np.nan, -50.0, 0.0]] * 3)
    fm = pt.FieldMap(r, z, V, fill=lambda rr, zz: np.full(len(rr), -100.0))
    assert fm.V[0, 0] == -100.0 and fm.valid[0, 0] == False  # noqa: E712


def test_energy_gain_and_relativistic_velocity():
    model, _, _ = sm.build_model("benchmark")
    fm = _uniform_map()
    df = pt.track(model, fm, r0_mm=0.0, z0_mm=0.0, max_z_mm=GAP - 0.1)
    z_end = df["z_mm"].iloc[-1]
    ke_expected = -V0 * z_end / GAP / 1e3              # keV
    assert df["KE_keV"].iloc[-1] == pytest.approx(ke_expected, rel=5e-4)
    assert df["r_mm"].abs().max() < 1e-9                # no radial kick
    # 100 keV electron: gamma = 1.1957, v = 0.548 c
    g = 1.0 + 100.0e3 / pt.MC2_EV
    assert math.sqrt(1.0 - 1.0 / g ** 2) == pytest.approx(0.548, abs=1e-3)


def test_off_axis_electron_stays_parallel_in_uniform_field():
    model, _, _ = sm.build_model("benchmark")
    fm = _uniform_map()
    df = pt.track(model, fm, r0_mm=2.0, z0_mm=0.0, max_z_mm=GAP - 0.1)
    assert df["r_mm"].iloc[-1] == pytest.approx(2.0, abs=1e-6)
    res = pt.analyse_track(model, df, aperture_r_mm=8.0,
                           aperture_z_mm=GAP / 2)
    assert res["passed_aperture"]
    assert res["final_rprime_mrad"] == pytest.approx(0.0, abs=1e-6)


def test_cathode_surface_z_follows_a_curved_cathode():
    model, _, _ = sm.build_model("actual_gun_shaped")
    z0 = pt.cathode_surface_z(model, 0.0)
    z3 = pt.cathode_surface_z(model, 3.0)
    assert z0 == pytest.approx(0.0, abs=1e-3)
    nose_R = 30.0                                       # actual_gun.yaml
    assert z3 == pytest.approx(math.sqrt(nose_R ** 2 - 9.0) - nose_R,
                               abs=5e-3)
