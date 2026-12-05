"""
extract_results.py
==================
Pulls physical quantities out of a solved FEMM electrostatic model and writes
them as CSV.  All lengths are millimetres, potentials kilovolts, fields MV/m.

Surface fields
--------------
``eo_getpointvalues`` evaluates inside the finite element that contains the
point.  Exactly *on* a Dirichlet boundary the result depends on which element
FEMM happens to pick, so every surface field here is obtained by evaluating at
a few small offsets **along the outward normal, into the vacuum** and linearly
extrapolating back to the surface.  That is mesh-robust and is what
:func:`surface_field` does.
"""

from __future__ import annotations

import csv
import math
import os

import numpy as np

from uedgun.femm_interface import FemmSession

VPM_TO_MVPM = 1.0e-6


# --------------------------------------------------------------------------
def _pt(r, z):
    V, Er, Ez, Em = FemmSession.point(r, z)
    return V, Er, Ez, Em


def surface_field(r, z, nr, nz, delta):
    """Field magnitude extrapolated to the electrode surface at (r, z).

    ``(nr, nz)`` is the outward unit normal (pointing into the vacuum) and
    ``delta`` the base offset in mm.
    """
    offs = np.array([1.0, 2.0, 3.0, 4.0]) * delta
    vals = []
    for o in offs:
        rr, zz = r + nr * o, z + nz * o
        if rr < 0:
            rr = 0.0
        _, _, _, Em = _pt(rr, zz)
        vals.append(Em)
    vals = np.array(vals)
    good = np.isfinite(vals) & (vals > 0)
    if good.sum() < 2:
        return float("nan")
    p = np.polyfit(offs[good], vals[good], 1)
    return float(np.polyval(p, 0.0)) * VPM_TO_MVPM


# --------------------------------------------------------------------------
def axis_profile(model, z0, z1, n=901):
    """On-axis (r = 0) potential and field.

    Sampled at a very small radius rather than exactly r = 0, because the
    axisymmetric formulation is singular at r = 0 for the *radial* component;
    the axial component and the potential are well behaved.
    """
    zs = np.linspace(z0, z1, n)
    r_probe = 1e-4 * max(1.0, abs(z1 - z0))
    V, Ez, Em = [], [], []
    for z in zs:
        v, er, ez, em = _pt(r_probe, z)
        V.append(v * 1e-3)                    # V -> kV
        Ez.append(ez * VPM_TO_MVPM)
        Em.append(em * VPM_TO_MVPM)
    return dict(z_mm=zs, V_kV=np.array(V), Ez_MVm=np.array(Ez),
                Emag_MVm=np.array(Em))


def cathode_centre_field(model, gap):
    """|E| at the cathode centre, extrapolated from the axis towards z = 0."""
    d = 0.01 * gap
    zs = np.array([1.0, 2.0, 3.0, 4.0]) * d
    vals = [_pt(1e-5, z)[3] for z in zs]
    vals = np.array(vals, dtype=float)
    good = np.isfinite(vals) & (vals > 0)
    if good.sum() < 2:
        return float("nan")
    p = np.polyfit(zs[good], vals[good], 1)
    return float(np.polyval(p, 0.0)) * VPM_TO_MVPM


# --------------------------------------------------------------------------
def electrode_surface_fields(model, tags, delta=None, n_per_edge=41):
    """Field along every edge whose ``name`` contains one of ``tags``.

    Returns ``(r, z, s, E_MVm)`` arrays; ``s`` is the arclength from the first
    sample point, useful as a plotting abscissa.
    """
    gap = model.meta.get("gap_mm", 10.0)
    delta = delta if delta else 0.005 * gap
    rs, zs, Es = [], [], []
    inside = model.vacuum_point
    for e in model.edges:
        if not any(t in e.name for t in tags):
            continue
        for (r, z) in e.sample(n_per_edge):
            nr, nz = e.outward_normal_at(r, z, inside)
            Es.append(surface_field(r, z, nr, nz, delta))
            rs.append(r); zs.append(z)
    rs, zs, Es = np.array(rs), np.array(zs), np.array(Es)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(rs), np.diff(zs)))])
    return rs, zs, s, Es


def global_maximum_field(model, delta=None, n_per_edge=121, grid=None):
    """Scan every conductor surface (and optionally a volume grid) for |E|max.

    Returns a dict with the value, its (r, z) location and the name of the
    surface it sits on.
    """
    gap = model.meta.get("gap_mm", 10.0)
    delta = delta if delta else 0.005 * gap
    inside = model.vacuum_point
    best = dict(E_MVm=-1.0, r_mm=math.nan, z_mm=math.nan, where="")
    per_surface: dict[str, dict] = {}
    for e in model.edges:
        if not e.bc:
            continue
        for (r, z) in e.sample(n_per_edge):
            nr, nz = e.outward_normal_at(r, z, inside)
            E = surface_field(r, z, nr, nz, delta)
            if not math.isfinite(E):
                continue
            rec = per_surface.setdefault(
                e.name, dict(E_MVm=-1.0, r_mm=math.nan, z_mm=math.nan))
            if E > rec["E_MVm"]:
                rec.update(E_MVm=E, r_mm=r, z_mm=z)
            if E > best["E_MVm"]:
                best.update(E_MVm=E, r_mm=r, z_mm=z, where=e.name)
    if grid is not None:
        Em = grid["Emag_MVm"]
        i, j = np.unravel_index(np.nanargmax(Em), Em.shape)
        if Em[i, j] > best["E_MVm"]:
            best.update(E_MVm=float(Em[i, j]), r_mm=float(grid["r"][i]),
                        z_mm=float(grid["z"][j]), where="volume grid")
    best["per_surface"] = per_surface
    return best


# --------------------------------------------------------------------------
def sample_grid(model, r0, r1, z0, z1, nr=220, nz=320):
    """Rectangular sample of V and E for the field maps.

    Points that fall inside a conductor (i.e. outside the meshed vacuum
    region) are returned as NaN so that the maps show bare metal rather than
    a misleading zero-field patch.
    """
    from matplotlib.path import Path
    rs = np.linspace(r0, r1, nr)
    zs = np.linspace(z0, z1, nz)
    poly = []
    for e in model.edges:
        if e.loop == 0:
            poly.extend(e.sample(14)[:-1])
    inside_path = Path(np.array(poly))
    sub = [Path(np.array([p for e in model.edges if e.loop == lid
                          for p in e.sample(14)[:-1]]))
           for lid in sorted({e.loop for e in model.edges if e.loop > 0})]
    RR, ZZ = np.meshgrid(rs, zs, indexing="ij")
    pts = np.column_stack([RR.ravel(), ZZ.ravel()])
    ok = inside_path.contains_points(pts, radius=1e-6)
    for sp in sub:                            # dielectric regions are meshed
        ok |= sp.contains_points(pts, radius=1e-6)
    ok = ok.reshape(RR.shape)

    V = np.full((nr, nz), np.nan)
    Er = np.full((nr, nz), np.nan)
    Ez = np.full((nr, nz), np.nan)
    for i, r in enumerate(rs):
        for j, z in enumerate(zs):
            if not ok[i, j]:
                continue
            v, er, ez, _ = _pt(max(r, 0.0), z)
            V[i, j], Er[i, j], Ez[i, j] = v, er, ez
    return dict(r=rs, z=zs, V_kV=V * 1e-3, Er=Er * VPM_TO_MVPM,
                Ez=Ez * VPM_TO_MVPM,
                Emag_MVm=np.hypot(Er, Ez) * VPM_TO_MVPM)


# --------------------------------------------------------------------------
def write_csv(path, header, rows, preamble=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        if preamble:
            for line in preamble:
                fh.write("# " + line + "\n")
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return path


def write_axis_csvs(model, axis, outdir):
    pre = [f"model: {model.name}",
           f"V(cathode) = {model.meta.get('voltage_kV')} kV",
           "z = 0 at the cathode surface; r = 0 is the symmetry axis",
           "Ez < 0 means the field accelerates electrons towards +z"]
    p1 = write_csv(os.path.join(outdir, "axis_potential.csv"),
                   ["z_mm", "V_kV"],
                   list(zip(axis["z_mm"], axis["V_kV"])), pre)
    p2 = write_csv(os.path.join(outdir, "axis_field.csv"),
                   ["z_mm", "Ez_MVm", "Emag_MVm"],
                   list(zip(axis["z_mm"], axis["Ez_MVm"], axis["Emag_MVm"])),
                   pre)
    return p1, p2
