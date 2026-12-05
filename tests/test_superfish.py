"""POISSON input writer, SF7 parser and the FEMM-vs-POISSON metrics."""

import os
import re

import numpy as np
import pandas as pd
import pytest

from uedgun import compare_femm_poisson as cfp
from uedgun import solve_model as sm
from uedgun import superfish_export as sf

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


def _po_points(text):
    return [(float(a), float(b)) for a, b in
            re.findall(r"&po x=([-\d.]+),y=([-\d.]+) &", text)]


@pytest.mark.parametrize("job", ["benchmark", "actual_gun", "pac2013",
                                 "pasmans_cad"])
def test_write_am_produces_valid_polygons(tmp_path, job):
    model, _, _ = sm.build_model(job)
    path, rect = sf.write_am(model, str(tmp_path / "m.am"), dx_mm=0.25)
    raw = open(path, "rb").read()
    assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")
    text = raw.decode("ascii")
    for key in ("kprob=0", "xjfact=0.0", "icylin=1", "conv=0.1",
                "nbslf=1", "nbsrt=0"):
        assert key in text
    assert "voltage=-100000.0" in text
    blocks = text.split("&reg")[1:]
    assert len(blocks) == 3                      # problem + cathode + anode
    for b in blocks[1:] + blocks[:1]:
        pts = _po_points(b)
        assert len(pts) >= 4
        assert pts[0] == pts[-1]                 # closed polygon
        assert all(x >= 0.0 for x, _ in pts)     # x = r is never negative
        for p, q in zip(pts, pts[1:]):           # AUTOMESH error 342
            assert p != q


def test_write_in7(tmp_path):
    p = sf.write_in7(str(tmp_path / "x.in7"), 0.0, 45.6, 0.0, npts=300)
    lines = open(p, "rb").read().decode().split("\r\n")
    assert lines[0] == "line plot"
    assert lines[1].split() == ["0.00000", "0.00000", "0.00000", "45.60000"]
    assert lines[2] == "300" and lines[3] == "end"


def test_parse_outsf7_converts_units():
    df = sf.parse_outsf7(os.path.join(FIX, "OUTSF7_synthetic.TXT"))
    assert list(df.columns) == ["r_mm", "z_mm", "Er_MVm", "Ez_MVm",
                                "Emag_MVm", "V_kV"]
    assert len(df) == 5
    assert df["z_mm"].iloc[-1] == pytest.approx(11.4)
    assert df["Emag_MVm"].to_numpy() == pytest.approx(100.0 / 11.4, rel=1e-5)
    assert df["V_kV"].iloc[0] == pytest.approx(-100.0)


def test_parse_outsf7_returns_none_without_table(tmp_path):
    f = tmp_path / "empty.txt"
    f.write_text("no table here\n")
    assert sf.parse_outsf7(str(f)) is None


def test_run_poisson_without_superfish_raises(monkeypatch):
    monkeypatch.setattr(sf, "available", lambda: False)
    with pytest.raises(RuntimeError, match="SFDIR"):
        sf.run_poisson("benchmark")


# ------------------------------------------------------------ comparison --
def _femm_axis(scale=1.0):
    z = np.linspace(0.0, 11.4, 201)
    ez = -100.0 / 11.4 * np.ones_like(z) * scale
    return dict(z_mm=z, Ez_MVm=ez, V_kV=-100.0 + 100.0 * z / 11.4)


def test_compare_axis_identical_profiles():
    poi = sf.parse_outsf7(os.path.join(FIX, "OUTSF7_synthetic.TXT"))
    df, m = cfp.compare_axis(_femm_axis(), poi)
    assert m["axis_rms_diff_pct"] == pytest.approx(0.0, abs=1e-3)
    assert m["E_cathode_diff_pct"] == pytest.approx(0.0, abs=1e-3)
    assert df["femm_V_kV"].to_numpy() == pytest.approx(
        df["poisson_V_kV"].to_numpy(), abs=1e-6)


def test_compare_axis_detects_a_one_percent_offset():
    poi = sf.parse_outsf7(os.path.join(FIX, "OUTSF7_synthetic.TXT"))
    df, m = cfp.compare_axis(_femm_axis(scale=1.0 / 1.01), poi)
    assert m["axis_rms_diff_pct"] == pytest.approx(1.0, rel=1e-3)
    assert m["axis_max_abs_diff_pct"] == pytest.approx(1.0, rel=1e-3)
