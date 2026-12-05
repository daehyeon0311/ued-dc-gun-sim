"""ASTRA deck writers and output parsers (no ASTRA needed)."""

import numpy as np
import pytest

from uedgun import astra_beamline as ab
from uedgun import export_astra as xa
from uedgun import profiles
from uedgun import run_astra as ra


def test_schottky_lowering():
    # sqrt(e^3 E / 4 pi eps0) = 0.133 eV at 12.2 MV/m
    assert ra.schottky_eV(12.2) == pytest.approx(0.1325, abs=5e-4)


def test_generator_deck_sets_mte_through_photon_energy(tmp_path):
    p = tmp_path / "gen.in"
    phi_eff, e_ph = ra.gen_input(str(p), q_pC=0.1, mte_eV=0.5)
    assert e_ph - phi_eff == pytest.approx(1.5)          # MTE = excess / 3
    txt = p.read_text()
    assert "Q_total=1.000000E-04" in txt                 # nC
    assert "Dist_pz='FD_300'" in txt
    assert "radial uniform" in txt
    ra.gen_input(str(p), 0.01, 0.5, transverse="gauss", sig_x_mm=0.025)
    assert "Dist_x='gauss'" in p.read_text()


def test_astra_deck_uses_negative_maxE(tmp_path):
    p = tmp_path / "a.in"
    ra.astra_input(str(p), 7, maxE=12.18)
    txt = p.read_text()
    assert "MaxE(1)=-12.18000" in txt
    assert "RUN=7" in txt and "LSPCH=T" in txt
    ra.astra_input(str(p), 7, maxE=-12.18, lspch=False)
    assert "MaxE(1)=-12.18000" in p.read_text()
    assert "LSPCH=F" in p.read_text()


def test_beamline_deck_lists_both_coils(tmp_path):
    p = tmp_path / "bl.in"
    ab.beamline_deck(str(p), 100, "t", i_c2_A=0.1, maxE=12.0)
    txt = p.read_text()
    assert "coil_C1_t.dat" in txt and "coil_C2_t.dat" in txt
    assert txt.count("S_noscale") == 2
    ab.beamline_deck(str(p), 100, "t", i_c2_A=0.0, maxE=12.0)
    assert "coil_C2_t.dat" not in p.read_text()


def test_read_table_skips_text_lines(tmp_path):
    p = tmp_path / "x.Xemit.001"
    p.write_text("garbage header\n"
                 "  1.0E-02  1.0E-04  0.0  0.50  10.0  0.25  1.0\n"
                 "  2.0E-02  2.0E-04  0.0  0.60  11.0  0.26  1.1\n")
    df = ra.read_table(str(p), ra.XEMIT)
    assert len(df) == 2
    assert df["emit_n_x_mm_mrad"].tolist() == [0.25, 0.26]
    assert ra.read_table(str(tmp_path / "missing"), ra.XEMIT) is None


def test_field_table_peak(tmp_path):
    p = tmp_path / "DCgun_Ez.dat"
    xa.write_table(str(p), ([0.0, 1e-3, 2e-3], [12.0, -13.5, 1.0]))
    assert ra.field_table_peak(str(p)) == pytest.approx(13.5)
    assert ra.field_table_peak(str(tmp_path / "none.dat"), 1.0) == 1.0


def test_export_flips_sign_and_converts_units(tmp_path):
    z_mm = np.linspace(0.0, 80.0, 81)
    ez_femm = -12.0 * np.exp(-z_mm / 10.0)
    z_m, ez = xa.astra_ez(z_mm, ez_femm, z_max_mm=60.0)
    assert z_m.max() == pytest.approx(0.060)
    assert np.all(ez > 0)
    p = xa.write_table(str(tmp_path / "t.dat"), (z_m, ez), header="! hdr\n")
    data = np.loadtxt(p)
    assert data.shape == (61, 2)
    assert open(p + ".README").read() == "! hdr\n"


def test_cathode_contour_has_unit_tangents():
    zr = profiles.example_cathode()
    zm, rm, tz, tr = xa.contour_from_profile(zr, n=50)
    np.testing.assert_allclose(np.hypot(tz, tr), 1.0)
    assert rm[0] == 0.0 and rm[-1] == pytest.approx(0.020)
    assert zm[0] == pytest.approx(0.0) and np.all(np.diff(zm) <= 1e-12)


def test_read_dist_undoes_reference_particle_convention(tmp_path):
    p = tmp_path / "run.0170.001"
    rows = [
        # x     y     z      px   py   pz       clock   q      idx flag
        [0.0, 0.0, 1.700, 0.0, 0.0, 3.34960e5, 10.0, -1e-5, 1, 5],
        [1e-3, 0.0, 1e-4, 100.0, 0.0, 50.0, 1e-4, -1e-5, 1, 5],
        [-1e-3, 0.0, -1e-4, -100.0, 0.0, -50.0, -1e-4, -1e-5, 1, 5],
        [0.0, 1e-3, 0.0, 0.0, 0.0, 0.0, 0.0, -1e-5, 1, -1],   # lost
    ]
    np.savetxt(p, rows)
    df = ab.read_dist(str(p))
    assert len(df) == 3                                  # lost one dropped
    assert df["z_m"].iloc[1] == pytest.approx(1.7001)   # made absolute
    assert df["Ekin_keV"].iloc[0] == pytest.approx(100.0, abs=0.05)
    assert df.attrs["beta"] == pytest.approx(0.548, abs=1e-3)


def test_magnetic_emittance_of_a_magnetised_cathode():
    # e B sigma^2 / (2 m c): 10.24 mT on a 0.25 mm rms spot -> ~188 nm rad
    assert ab.magnetic_emittance_nm(10.2367e-3, 0.25e-3) == pytest.approx(
        187.7, abs=0.2)


def test_thin_lens_focal_length_scales_with_current():
    f1, brho = ab.thin_lens_focal_length(ab.sf.COILS["C1"], 1.0)
    f2, _ = ab.thin_lens_focal_length(ab.sf.COILS["C1"], 2.0)
    assert brho == pytest.approx(1.1170e-3, rel=1e-3)     # 100 keV electron
    assert f1 / f2 == pytest.approx(4.0, rel=1e-6)          # 1/f ~ I^2
