"""
femm_interface.py
=================
Thin, *documented* wrapper around pyFEMM for **axisymmetric electrostatic**
problems (FEMM 4.2 "Electrostatics" problem type).

Everything in this file uses only functions that are documented in

  * the FEMM 4.2 User's Manual (shipped with FEMM)
  * the OctaveFEMM manual (shipped with FEMM) -- the authoritative
    reference for the ei_* / eo_* scripting command set
  * pyFEMM 0.1.3 (https://pypi.org/project/pyfemm/)

No FEMM function or option is invented here.

COORDINATE CONVENTION  (IMPORTANT)
----------------------------------
FEMM's scripting API always calls the two in-plane coordinates ``x`` and ``y``.
For an **axisymmetric** problem FEMM interprets them as

    x  ->  r   (radius,  mm)   horizontal, r = 0 is the symmetry axis
    y  ->  z   (axial,   mm)   vertical

Inside this project we *always* pass ``(r, z)`` in that order to the FEMM
functions, and we *always* label plots and reports with ``r`` and ``z``.
Never write "x" or "y" in a user-facing figure or table.

UNITS
-----
* Geometry .................. millimetres  (ei_probdef 'millimeters')
* Potentials ................ VOLTS  (FEMM has no kV option -- a very common
                                      source of 1000x errors, so every entry
                                      point of this module takes kV and
                                      converts once, in one place)
* Field returned by FEMM .... V/m  (FEMM always returns SI field, regardless
                                    of the length unit chosen for geometry)
* Field we report ........... MV/m  =  (V/m) / 1e6
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence

try:                       # pyFEMM drives an installed FEMM 4.2 (Windows).
    import femm            # The geometry code below does not need it, so the
except ImportError:        # package stays importable (and testable) without.
    femm = None


def require_femm():
    """Raise a clear error if pyFEMM is not available."""
    if femm is None:
        raise RuntimeError(
            "pyFEMM is not installed. Install FEMM 4.2 (Windows) and "
            "'pip install pyfemm' to solve models; geometry generation, "
            "model checks and the input-deck writers work without it.")
    return femm

# --------------------------------------------------------------------------
# unit constants -- defined once, used everywhere
# --------------------------------------------------------------------------
KV_TO_V = 1.0e3
VPM_TO_MVPM = 1.0e-6
MVPM_TO_VPM = 1.0e6


# ==========================================================================
#  Geometry primitives
# ==========================================================================
@dataclass
class Edge:
    """One edge of the closed vacuum boundary.

    Parameters
    ----------
    r1, z1, r2, z2 : float
        End points in mm.
    bc : str
        Name of the FEMM boundary property applied to this edge
        (``''`` -> no property, i.e. natural/Neumann; used for the r = 0 axis).
    arc_deg : float
        0 for a straight segment.  Otherwise the arc sweep in degrees, going
        **counter-clockwise from (r1, z1) to (r2, z2)** -- this is exactly the
        convention of ``ei_addarc(x1,y1,x2,y2,angle,maxseg)``.
    max_seg_deg : float
        Discretisation of the arc (degrees per element).
    mesh_mm : float or None
        Local element size constraint on this edge (mm).  ``None`` -> automesh.
    name : str
        Human readable tag, used for surface field extraction and reports.
    """

    r1: float
    z1: float
    r2: float
    z2: float
    bc: str = ""
    arc_deg: float = 0.0
    max_seg_deg: float = 2.0
    mesh_mm: float | None = None
    name: str = ""
    loop: int = 0          # 0 = outer vacuum boundary, >=1 = internal conductor
    no_bc_ok: bool = False # True for material interfaces and model truncations

    # -- geometry helpers --------------------------------------------------
    def is_arc(self) -> bool:
        return abs(self.arc_deg) > 1e-12

    def arc_center_radius(self) -> tuple[float, float, float]:
        """Centre (rc, zc) and radius R of the circle carrying this arc."""
        if not self.is_arc():
            raise ValueError("not an arc")
        a = math.radians(self.arc_deg)
        dr, dz = self.r2 - self.r1, self.z2 - self.z1
        chord = math.hypot(dr, dz)
        R = chord / (2.0 * math.sin(a / 2.0))
        # midpoint of the chord
        mr, mz = 0.5 * (self.r1 + self.r2), 0.5 * (self.z1 + self.z2)
        # unit vector along the chord and its left normal
        ur, uz = dr / chord, dz / chord
        nr, nz = -uz, ur
        h = R * math.cos(a / 2.0)
        return mr + h * nr, mz + h * nz, abs(R)

    def midpoint(self) -> tuple[float, float]:
        """A point that lies *on* the edge -- used to select it in FEMM."""
        if not self.is_arc():
            return 0.5 * (self.r1 + self.r2), 0.5 * (self.z1 + self.z2)
        rc, zc, R = self.arc_center_radius()
        a1 = math.atan2(self.z1 - zc, self.r1 - rc)
        am = a1 + math.radians(self.arc_deg) / 2.0
        return rc + R * math.cos(am), zc + R * math.sin(am)

    def sample(self, n: int = 40) -> list[tuple[float, float]]:
        """n points along the edge (mm), for surface-field extraction."""
        if not self.is_arc():
            return [
                (self.r1 + (self.r2 - self.r1) * t, self.z1 + (self.z2 - self.z1) * t)
                for t in (i / (n - 1) for i in range(n))
            ]
        rc, zc, R = self.arc_center_radius()
        a1 = math.atan2(self.z1 - zc, self.r1 - rc)
        sweep = math.radians(self.arc_deg)
        return [
            (rc + R * math.cos(a1 + sweep * t), zc + R * math.sin(a1 + sweep * t))
            for t in (i / (n - 1) for i in range(n))
        ]

    def outward_normal_at(self, r: float, z: float, inside: tuple[float, float]):
        """Unit normal at (r, z) pointing *away* from the metal, i.e. into the
        vacuum.  ``inside`` is any point known to be inside the vacuum."""
        if not self.is_arc():
            dr, dz = self.r2 - self.r1, self.z2 - self.z1
            L = math.hypot(dr, dz)
            nr, nz = -dz / L, dr / L
        else:
            rc, zc, _ = self.arc_center_radius()
            nr, nz = r - rc, z - zc
            L = math.hypot(nr, nz)
            nr, nz = nr / L, nz / L
        # orient towards the vacuum reference point
        if (inside[0] - r) * nr + (inside[1] - z) * nz < 0:
            nr, nz = -nr, -nz
        return nr, nz


@dataclass
class BlockLabel:
    r: float
    z: float
    material: str
    mesh_mm: float | None = None
    group: int = 0
    name: str = ""


@dataclass
class Conductor:
    """A FEMM 'conductor property' = a fixed-voltage boundary property."""

    name: str
    voltage_kV: float


@dataclass
class Model:
    """Complete description of one axisymmetric electrostatic model."""

    name: str
    edges: list[Edge] = field(default_factory=list)
    labels: list[BlockLabel] = field(default_factory=list)
    materials: dict[str, float] = field(default_factory=lambda: {"Vacuum": 1.0})
    conductors: list[Conductor] = field(default_factory=list)
    vacuum_point: tuple[float, float] = (0.0, 0.0)  # a point inside the vacuum
    meta: dict = field(default_factory=dict)

    # convenience -----------------------------------------------------------
    def edges_named(self, *tags: str) -> list[Edge]:
        return [e for e in self.edges if any(t in e.name for t in tags)]

    def bbox(self) -> tuple[float, float, float, float]:
        rs, zs = [], []
        for e in self.edges:
            for (r, z) in e.sample(9):
                rs.append(r)
                zs.append(z)
        return min(rs), max(rs), min(zs), max(zs)


# ==========================================================================
#  Fillet helper -- exact tangent arc between two straight legs
# ==========================================================================
def fillet(p_prev, p_corner, p_next, radius):
    """Return ``(t1, t2, sweep_deg)`` for a circular fillet of ``radius`` that
    is tangent to segment (p_prev -> p_corner) and (p_corner -> p_next).

    ``t1`` is on the incoming leg, ``t2`` on the outgoing leg, and ``sweep_deg``
    is the **counter-clockwise** sweep from ``t1`` to ``t2`` in the sense
    required by ``ei_addarc``.  Returns ``None`` if the fillet does not fit or
    the corner is (nearly) straight.
    """
    (ar, az), (br, bz), (cr, cz) = p_prev, p_corner, p_next
    # unit vectors pointing away from the corner
    u1r, u1z = ar - br, az - bz
    u2r, u2z = cr - br, cz - bz
    l1, l2 = math.hypot(u1r, u1z), math.hypot(u2r, u2z)
    if l1 < 1e-12 or l2 < 1e-12:
        return None
    u1r, u1z = u1r / l1, u1z / l1
    u2r, u2z = u2r / l2, u2z / l2
    cosang = max(-1.0, min(1.0, u1r * u2r + u1z * u2z))
    ang = math.acos(cosang)                      # interior angle at the corner
    if ang < 1e-6 or abs(ang - math.pi) < 1e-6:
        return None                              # straight -> nothing to do
    tan_len = radius / math.tan(ang / 2.0)       # distance corner -> tangency
    if tan_len > 0.999 * min(l1, l2):
        return None                              # fillet does not fit
    t1 = (br + u1r * tan_len, bz + u1z * tan_len)
    t2 = (br + u2r * tan_len, bz + u2z * tan_len)
    # bisector direction -> circle centre
    bisr, bisz = u1r + u2r, u1z + u2z
    lb = math.hypot(bisr, bisz)
    bisr, bisz = bisr / lb, bisz / lb
    dist = radius / math.sin(ang / 2.0)
    cxr, cxz = br + bisr * dist, bz + bisz * dist
    a1 = math.atan2(t1[1] - cxz, t1[0] - cxr)
    a2 = math.atan2(t2[1] - cxz, t2[0] - cxr)
    sweep = math.degrees((a2 - a1) % (2 * math.pi))
    if sweep > 180.0:                            # take the minor arc
        sweep -= 360.0
    return t1, t2, sweep


def polyline_to_edges(points, bc, name, fillets=None, mesh_mm=None,
                      max_seg_deg=2.0, loop=0, no_bc_ok=False):
    """Convert an open polyline ``[(r, z), ...]`` into a list of :class:`Edge`,
    optionally rounding interior corners.

    ``fillets`` is a dict ``{index_of_corner: radius_mm}``.  Index ``i`` refers
    to ``points[i]`` and must satisfy ``0 < i < len(points) - 1``.
    """
    fillets = fillets or {}
    pts = list(points)
    edges: list[Edge] = []
    cursor = pts[0]
    for i in range(1, len(pts)):
        p = pts[i]
        rad = fillets.get(i)
        if rad and 0 < i < len(pts) - 1:
            f = fillet(cursor, p, pts[i + 1], rad)
            if f is not None:
                t1, t2, sweep = f
                edges.append(Edge(cursor[0], cursor[1], t1[0], t1[1], bc,
                                  mesh_mm=mesh_mm, name=name, loop=loop,
                                  no_bc_ok=no_bc_ok))
                edges.append(Edge(t1[0], t1[1], t2[0], t2[1], bc, arc_deg=sweep,
                                  max_seg_deg=max_seg_deg, mesh_mm=mesh_mm,
                                  name=name + "_fillet", loop=loop,
                                  no_bc_ok=no_bc_ok))
                cursor = t2
                continue
        edges.append(Edge(cursor[0], cursor[1], p[0], p[1], bc,
                          mesh_mm=mesh_mm, name=name, loop=loop,
                          no_bc_ok=no_bc_ok))
        cursor = p
    return edges


# ==========================================================================
#  Model sanity checks
# ==========================================================================
class ModelCheckError(RuntimeError):
    pass


def check_model(model: Model, tol: float = 1e-6, strict: bool = True) -> list[str]:
    """Run the geometry / boundary-condition checks required by the project
    specification and return the list of problems found."""
    problems: list[str] = []

    # -- 1. topology: the ordered outer chain must close, and every edge
    #       endpoint must be shared by at least two edges (otherwise the
    #       vacuum region is not closed and the mesher will leak) ----------
    outer = [e for e in model.edges if e.loop == 0]
    for i, e in enumerate(outer):
        nxt = outer[(i + 1) % len(outer)]
        if math.hypot(e.r2 - nxt.r1, e.z2 - nxt.z1) > 1e-6:
            problems.append(
                f"outer vacuum boundary not closed: edge {i} ('{e.name}') ends "
                f"at (r={e.r2:.4f}, z={e.z2:.4f}) but the next edge "
                f"('{nxt.name}') starts at (r={nxt.r1:.4f}, z={nxt.z1:.4f})")
    degree: dict[tuple[float, float], int] = {}
    for e in model.edges:
        for p in ((e.r1, e.z1), (e.r2, e.z2)):
            k = (round(p[0], 6), round(p[1], 6))
            degree[k] = degree.get(k, 0) + 1
    for k, n in degree.items():
        if n < 2:
            problems.append(f"dangling boundary end at (r={k[0]}, z={k[1]}) -- "
                            f"only {n} edge attached; the region is not closed")

    # -- 2. no edge may cross the symmetry axis into r < 0 -------------------
    for e in model.edges:
        for (r, _z) in e.sample(9):
            if r < -tol:
                problems.append(
                    f"edge '{e.name}' reaches r = {r:.4f} mm < 0 -- the "
                    f"symmetry axis is cutting through a conductor")
                break

    # -- 3. zero-length edges ------------------------------------------------
    for i, e in enumerate(model.edges):
        if math.hypot(e.r2 - e.r1, e.z2 - e.z1) < 1e-9:
            problems.append(f"edge {i} ('{e.name}') has zero length")

    # -- 4. at least one block label, and it must be inside the loop ---------
    if not model.labels:
        problems.append("no material block label defined -- FEMM will refuse "
                        "to mesh the region")
    for lb in model.labels:
        if lb.material not in model.materials:
            problems.append(f"block label '{lb.name}' uses undefined material "
                            f"'{lb.material}'")
        sub = sorted({e.loop for e in model.edges if e.loop > 0})
        if lb.material == "Vacuum":
            if not point_in_polygon(lb.r, lb.z, model, loop=0):
                problems.append(f"block label '{lb.name}' at (r={lb.r}, "
                                f"z={lb.z}) is OUTSIDE the outer vacuum "
                                f"boundary (loop 0)")
            for lid in sub:
                if point_in_polygon(lb.r, lb.z, model, loop=lid):
                    problems.append(
                        f"vacuum block label '{lb.name}' at (r={lb.r}, "
                        f"z={lb.z}) lies INSIDE region loop {lid} -- vacuum "
                        f"mesh would be generated inside another material")
        else:
            if not any(point_in_polygon(lb.r, lb.z, model, loop=lid)
                       for lid in sub):
                problems.append(f"block label '{lb.name}' (material "
                                f"'{lb.material}') at (r={lb.r}, z={lb.z}) is "
                                f"not inside any sub-region loop")

    # -- 5. every non-axis edge must carry a boundary property ---------------
    cond_names = {c.name for c in model.conductors}
    for e in model.edges:
        if e.bc and e.bc not in cond_names:
            problems.append(f"edge '{e.name}' references undefined conductor "
                            f"'{e.bc}'")
        if not e.bc and not e.no_bc_ok and abs(e.r1) > tol and abs(e.r2) > tol:
            problems.append(f"edge '{e.name}' has NO boundary condition, is not "
                            f"on the axis r = 0, and is not flagged as an "
                            f"internal interface")

    # -- 6. cathode and anode must not touch --------------------------------
    cath = [e for e in model.edges if e.bc and _kv_of(model, e.bc) < -1.0]
    gnd = [e for e in model.edges if e.bc and abs(_kv_of(model, e.bc)) < 1e-9]
    dmin = math.inf
    for a in cath:
        for pa in a.sample(25):
            for b in gnd:
                for pb in b.sample(25):
                    dmin = min(dmin, math.hypot(pa[0] - pb[0], pa[1] - pb[1]))
    if cath and gnd:
        if dmin < 1e-3:
            problems.append(f"cathode and grounded electrodes touch "
                            f"(minimum separation {dmin:.2e} mm)")
        model.meta["min_electrode_separation_mm"] = dmin

    # -- 7. voltage magnitude sanity  (the -100 kV -> -100 V trap) ----------
    for c in model.conductors:
        if 0.0 < abs(c.voltage_kV) < 0.5:
            problems.append(
                f"conductor '{c.name}' is at {c.voltage_kV} kV -- suspiciously "
                f"small; did a kV value get entered as volts?")

    # -- 8. length-unit sanity  (the mm -> m trap) --------------------------
    # the problem is declared in millimetres; a model whose overall size is
    # far outside the range a photogun can occupy almost always means that
    # metres or centimetres leaked into a dimension somewhere
    rmin, rmax, zmin, zmax = model.bbox()
    span = max(rmax - rmin, zmax - zmin)
    if span > 5000.0:
        problems.append(f"model spans {span:.1f} mm -- far too large for a "
                        f"photogun declared in millimetres; a dimension is "
                        f"probably in metres")
    if span < 1.0:
        problems.append(f"model spans only {span:.4f} mm -- far too small; a "
                        f"dimension is probably in metres where millimetres "
                        f"were meant")
    gap = model.meta.get("gap_mm")
    if gap is not None and not (0.5 <= gap <= 200.0):
        problems.append(f"cathode-anode gap is {gap} mm, outside the plausible "
                        f"0.5 - 200 mm range for a dc photogun; check the unit")

    # -- 9. the anode aperture must be open ---------------------------------
    # the symmetry axis has to run unbroken through vacuum from the cathode
    # to the anode plane, otherwise the hole is blocked
    axis_edges = [e for e in model.edges
                  if e.loop == 0 and abs(e.r1) < tol and abs(e.r2) < tol]
    if axis_edges:
        zs = sorted((min(e.z1, e.z2), max(e.z1, e.z2)) for e in axis_edges)
        merged = [list(zs[0])]
        for a, b in zs[1:]:
            if a <= merged[-1][1] + 1e-6:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        model.meta["axis_vacuum_runs_mm"] = merged
        if gap is not None and not any(lo <= 1e-6 and hi >= gap - 1e-6
                                       for lo, hi in merged):
            problems.append(
                f"the symmetry axis is not continuously in vacuum from the "
                f"cathode (z = 0) to the anode plane (z = {gap} mm): the anode "
                f"aperture appears to be blocked. Axis vacuum runs: {merged}")
    if problems and strict:
        raise ModelCheckError("model check failed:\n  - " + "\n  - ".join(problems))
    return problems


def _kv_of(model: Model, cond_name: str) -> float:
    for c in model.conductors:
        if c.name == cond_name:
            return c.voltage_kV
    return float("nan")


def point_in_polygon(r: float, z: float, model: Model, loop: int = 0) -> bool:
    """Ray-casting test against the polygonal approximation of one loop."""
    poly: list[tuple[float, float]] = []
    for e in model.edges:
        if e.loop != loop:
            continue
        poly.extend(e.sample(12)[:-1])
    if len(poly) < 3:
        return False
    inside = False
    n = len(poly)
    for i in range(n):
        r1, z1 = poly[i]
        r2, z2 = poly[(i + 1) % n]
        if (z1 > z) != (z2 > z):
            rx = r1 + (z - z1) * (r2 - r1) / (z2 - z1)
            if rx > r:
                inside = not inside
    return inside


# ==========================================================================
#  FEMM session
# ==========================================================================
class FemmSession:
    """Context manager that owns one FEMM instance.

    Usage::

        with FemmSession(hide=True) as s:
            s.build(model, mesh)
            s.solve(fem_path)
            ...
    """

    def __init__(self, hide: bool = True, use_boundprop: bool = False):
        # use_boundprop=False -> voltages applied through FEMM 'conductor
        # properties' exactly as in the official electrostatics tutorial
        # (this also makes the total charge on each electrode available).
        self.hide = hide
        self.use_boundprop = use_boundprop
        self.open = False
        self.solve_seconds = 0.0

    def __enter__(self):
        require_femm()
        femm.openfemm(1 if self.hide else 0)
        self.open = True
        return self

    def __exit__(self, *exc):
        try:
            femm.closefemm()
        except Exception:
            pass
        self.open = False
        return False

    # -- build ------------------------------------------------------------
    def build(self, model: Model, mesh_mm: float | None = None,
              precision: float = 1e-8, min_angle: float = 30.0,
              smartmesh: bool = True, block_scale: float = 4.0) -> None:
        """Create the FEMM document for ``model``.

        ``mesh_mm`` is the element size (mm) imposed **on the boundaries**,
        where the accuracy of the surface field is decided.  The interior of
        each region is meshed ``block_scale`` times more coarsely and FEMM's
        smart mesher grades between the two; this keeps the element count
        manageable without degrading the surface field.  ``None`` lets FEMM
        choose everything (automesh).  Per-edge and per-block constraints
        stored in the model always take precedence.
        """
        femm.newdocument(1)                       # 1 = electrostatics
        # ei_probdef(units, type, precision, depth, minangle)
        femm.ei_probdef("millimeters", "axi", precision, 0, min_angle)
        try:
            femm.ei_smartmesh(1 if smartmesh else 0)
        except Exception:
            pass                                   # older FEMM builds

        # materials -- ei_addmaterial(name, ex, ey, qv)
        for mname, eps in model.materials.items():
            femm.ei_addmaterial(mname, eps, eps, 0)

        # conductors -- ei_addconductorprop(name, Vc, qc, type) type 1 = voltage
        # and a matching *boundary* property, because we apply the potential to
        # the boundary of the vacuum region rather than meshing the metal.
        for c in model.conductors:
            v = c.voltage_kV * KV_TO_V
            # ei_addconductorprop(name, Vc, qc, conductortype) 1 = fixed voltage
            femm.ei_addconductorprop(c.name, v, 0, 1)
            # ei_addboundprop(name, Vs, qs, c0, c1, BdryFormat) 0 = fixed voltage
            femm.ei_addboundprop("BC_" + c.name, v, 0, 0, 0, 0)

        # nodes
        seen: set[tuple[float, float]] = set()
        for e in model.edges:
            for p in ((e.r1, e.z1), (e.r2, e.z2)):
                key = (round(p[0], 7), round(p[1], 7))
                if key not in seen:
                    seen.add(key)
                    femm.ei_addnode(p[0], p[1])

        # edges
        for e in model.edges:
            if e.is_arc():
                # FEMM draws arcs counter-clockwise from the first to the
                # second point and requires a POSITIVE sweep angle, so a
                # clockwise fillet has to be entered with its ends swapped.
                if e.arc_deg > 0:
                    femm.ei_addarc(e.r1, e.z1, e.r2, e.z2,
                                   e.arc_deg, e.max_seg_deg)
                else:
                    femm.ei_addarc(e.r2, e.z2, e.r1, e.z1,
                                   -e.arc_deg, e.max_seg_deg)
            else:
                femm.ei_addsegment(e.r1, e.z1, e.r2, e.z2)

        # edge properties
        for e in model.edges:
            mr, mz = e.midpoint()
            femm.ei_clearselected()
            bprop = ("BC_" + e.bc) if (e.bc and self.use_boundprop) else "<None>"
            incond = e.bc if e.bc else "<None>"
            if e.is_arc():
                femm.ei_selectarcsegment(mr, mz)
                # ei_setarcsegmentprop(maxsegdeg, propname, hide, group, incond)
                femm.ei_setarcsegmentprop(e.max_seg_deg, bprop, 0, 0, incond)
            else:
                femm.ei_selectsegment(mr, mz)
                size = e.mesh_mm if e.mesh_mm else (mesh_mm or 0)
                auto = 0 if size else 1
                # ei_setsegmentprop(name, elmsize, automesh, hide, group, incond)
                femm.ei_setsegmentprop(bprop, size, auto, 0, 0, incond)
            femm.ei_clearselected()

        # block labels
        for lb in model.labels:
            femm.ei_addblocklabel(lb.r, lb.z)
            femm.ei_clearselected()
            femm.ei_selectlabel(lb.r, lb.z)
            size = lb.mesh_mm if lb.mesh_mm else (
                mesh_mm * block_scale if mesh_mm else 0)
            auto = 0 if size else 1
            # ei_setblockprop(blockname, automesh, meshsize, group)
            femm.ei_setblockprop(lb.material, auto, size, lb.group)
            femm.ei_clearselected()

    # -- solve ------------------------------------------------------------
    def solve(self, fem_path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(fem_path)), exist_ok=True)
        femm.ei_saveas(fem_path)
        t0 = time.perf_counter()
        femm.ei_analyze(1)                        # 1 = solver window minimised
        femm.ei_loadsolution()
        self.solve_seconds = time.perf_counter() - t0

    # -- post-processing --------------------------------------------------
    @staticmethod
    def point(r: float, z: float):
        """Return ``(V_volt, Er_Vpm, Ez_Vpm, |E|_Vpm)`` at (r, z) in mm."""
        v = femm.eo_getpointvalues(r, z)
        if v is None or len(v) < 5:
            return math.nan, math.nan, math.nan, math.nan
        V, Er, Ez = v[0], v[3], v[4]
        return V, Er, Ez, math.hypot(Er, Ez)

    @staticmethod
    def mesh_size() -> tuple[int, int]:
        return int(femm.eo_numnodes()), int(femm.eo_numelements())

    @staticmethod
    def mesh_triangles(max_elems: int = 250000):
        """Return ``(nodes, triangles)`` of the solved mesh for plotting."""
        nn, ne = int(femm.eo_numnodes()), int(femm.eo_numelements())
        if ne > max_elems:
            return None, None
        nodes = [femm.eo_getnode(i + 1) for i in range(nn)]
        tris = []
        for i in range(ne):
            el = femm.eo_getelement(i + 1)
            tris.append((int(el[0]) - 1, int(el[1]) - 1, int(el[2]) - 1))
        return nodes, tris

    @staticmethod
    def save_bitmap(path: str) -> None:
        femm.eo_savebitmap(path)

    @staticmethod
    def close_postprocessor() -> None:
        try:
            femm.eo_close()
        except Exception:
            pass
        try:
            femm.ei_close()
        except Exception:
            pass

    @staticmethod
    def conductor_properties(name: str):
        """``(voltage_V, charge_C)`` of a named conductor after solving."""
        v = femm.eo_getconductorproperties(name)
        if v is None or len(v) < 2:
            return math.nan, math.nan
        return v[0], v[1]
