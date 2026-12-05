"""Geometry, configuration and model checks -- no FEMM needed."""

import math
import os

import pytest

from uedgun import geometry_builder as gb
from uedgun import paths
from uedgun import solve_model as sm
from uedgun.femm_interface import (Conductor, Edge, Model, ModelCheckError,
                                   check_model, fillet, point_in_polygon,
                                   polyline_to_edges)


# ---------------------------------------------------------------- config --
@pytest.mark.parametrize("raw, value, tag", [
    (11.4, 11.4, "DESIGN_INPUT"),
    ("ASSUMED_2.0", 2.0, "ASSUMED"),
    ("TO_BE_MEASURED_5.0", 5.0, "TO_BE_MEASURED"),
    ("FIGURE_DIGITIZED_30.7", 30.7, "FIGURE_DIGITIZED"),
    ("PUBLISHED_8.0", 8.0, "PUBLISHED"),
    ("flat", "flat", "DESIGN_INPUT"),
])
def test_parse_value_provenance(raw, value, tag):
    p = gb.parse_value(raw)
    assert p.value == value
    assert p.provenance == tag


def test_config_placeholders_and_overrides():
    cfg = gb.Config.load(os.path.join(paths.CONFIG_DIR, "actual_gun.yaml"))
    ph = cfg.placeholders()
    assert "cathode_edge_radius_mm" in ph
    assert "gap_mm" not in ph                       # a design input
    c2 = cfg.copy_with(gap_mm=12.0)
    assert c2.f("gap_mm") == 12.0 and cfg.f("gap_mm") == 11.4
    with pytest.raises(KeyError):
        cfg.f("no_such_key")


# ---------------------------------------------------------------- models --
@pytest.mark.parametrize("job", list(sm.JOBS))
def test_every_model_builds_and_passes_checks(job):
    model, cfg, _ = sm.build_model(job)
    assert check_model(model, strict=True) == []
    rmin, rmax, zmin, zmax = model.bbox()
    assert rmin >= -1e-9                            # never crosses the axis
    assert model.meta["min_electrode_separation_mm"] > 1.0
    names = {c.name for c in model.conductors}
    assert names == {"Cathode", "Ground"}


def test_benchmark_analytic_reference():
    model, _, _ = sm.build_model("benchmark")
    assert model.meta["analytic_E_MVm"] == pytest.approx(100.0 / 11.4)


def test_overrides_change_geometry():
    m1, _, _ = sm.build_model("actual_gun")
    m2, _, _ = sm.build_model("actual_gun", overrides={"gap_mm": 15.0})
    assert m2.meta["gap_mm"] == 15.0
    anode_z = min(e.z1 for e in m2.edges if e.name.startswith("anode"))
    assert anode_z == pytest.approx(15.0, abs=1e-6)
    assert m1.meta["vd_MVm"] > m2.meta["vd_MVm"]


def test_shaped_cathode_has_no_flat_rim():
    flat, _, _ = sm.build_model("actual_gun")
    shaped, _, _ = sm.build_model("actual_gun_shaped")
    assert flat.meta["cathode_profile_type"] == "flat"
    assert shaped.meta["cathode_profile_type"] == "shaped"
    # the shaped cathode recedes from z = 0 everywhere off axis
    zs = [z for e in shaped.edges if e.name.startswith("cathode")
          for (r, z) in e.sample(9) if r > 0.5]
    assert max(zs) < 0.0


# ------------------------------------------------------ geometry helpers --
def test_fillet_is_tangent_with_requested_radius():
    t1, t2, sweep = fillet((10.0, 0.0), (0.0, 0.0), (0.0, 10.0), 2.0)
    assert t1 == pytest.approx((2.0, 0.0))
    assert t2 == pytest.approx((0.0, 2.0))
    assert abs(sweep) == pytest.approx(90.0)
    e = Edge(t1[0], t1[1], t2[0], t2[1], arc_deg=sweep)
    rc, zc, R = e.arc_center_radius()
    assert R == pytest.approx(2.0)
    assert (rc, zc) == pytest.approx((2.0, 2.0))
    # every sample lies on the circle
    for (r, z) in e.sample(15):
        assert math.hypot(r - rc, z - zc) == pytest.approx(2.0)


def test_fillet_that_does_not_fit_is_skipped():
    assert fillet((1.0, 0.0), (0.0, 0.0), (0.0, 1.0), 5.0) is None
    edges = polyline_to_edges([(1, 0), (0, 0), (0, 1)], "Ground", "x",
                              fillets={1: 5.0})
    assert len(edges) == 2 and not any(e.is_arc() for e in edges)


def test_point_in_polygon():
    model, _, _ = sm.build_model("benchmark")
    assert point_in_polygon(10.0, 5.0, model, loop=0)       # in the gap
    assert not point_in_polygon(10.0, -2.0, model, loop=0)  # in the cathode


# ----------------------------------------------------- model check traps --
def _square(bc="Ground", v_kV=-100.0, r0=0.0):
    pts = [(r0, 0.0), (10.0, 0.0), (10.0, 10.0), (r0, 10.0)]
    e = []
    for (a, b) in zip(pts, pts[1:] + pts[:1]):
        on_axis = abs(a[0]) < 1e-12 and abs(b[0]) < 1e-12
        e.append(Edge(a[0], a[1], b[0], b[1], "" if on_axis else bc,
                      name="axis" if on_axis else "wall"))
    from uedgun.femm_interface import BlockLabel
    return Model("sq", edges=e, labels=[BlockLabel(5, 5, "Vacuum")],
                 conductors=[Conductor("Ground", 0.0),
                             Conductor("Cathode", v_kV)])


def test_check_model_accepts_closed_square():
    assert check_model(_square(), strict=False) == []


def test_check_model_catches_open_boundary():
    m = _square()
    m.edges[1].r2 += 0.5                       # break the chain
    with pytest.raises(ModelCheckError, match="not closed"):
        check_model(m)


def test_check_model_catches_volts_entered_as_kilovolts():
    m = _square(v_kV=-0.1)
    probs = check_model(m, strict=False)
    assert any("suspiciously small" in p for p in probs)


def test_check_model_catches_negative_radius():
    m = _square(r0=-1.0)
    probs = check_model(m, strict=False)
    assert any("r = " in p and "< 0" in p for p in probs)
