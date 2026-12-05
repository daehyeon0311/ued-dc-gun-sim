"""
superfish_export.py
===================
Cross-validation of the FEMM results with the LANL **Poisson Superfish**
package (POISSON, the electrostatic/magnetostatic solver -- *not* the SUPERFISH
RF solver).

The exporter takes exactly the same :class:`Model` object that FEMM solves, so
both codes see the same geometry, the same voltages and the same materials.
Nothing is typed twice.

POISSON conventions used here (all verified against the official
electrostatic examples shipped with Poisson Superfish):

* ``kprob=0, xjfact=0.0``            -> electrostatic Poisson problem
* ``icylin=1``                       -> cylindrical (axi)symmetry
* ``conv=0.1``                       -> input coordinates are in MILLIMETRES
* **x is the RADIAL coordinate r, y is the AXIAL coordinate z** -- the same
  convention as FEMM.  AUTOMESH enforces this and refuses negative x for
  ``icylin=1`` ("No radial coordinates (X in Poisson) can be negative").
  The symmetry axis is therefore the LEFT edge, ``x = 0``, and needs
  ``nbslf=1`` (Neumann).
* ``nbs__ = 0`` Dirichlet, ``= 1`` Neumann on the four edges of the bounding
  rectangle.
* A conductor is ``&reg mat=0, ibound=-1, voltage=V &`` followed by a closed
  ``&po`` polygon.
* Arcs are written out as short straight chords, which removes any ambiguity
  about POISSON's arc direction convention.  The chord error of a fillet is
  below 1 % of its radius with the default 12 chords.

Run (needs Poisson Superfish; set SFDIR to its installation folder):
    python -m uedgun.superfish_export benchmark
    python -m uedgun.superfish_export all

The geometry export (:func:`write_am`), the SF7 request writer
(:func:`write_in7`) and the output parser (:func:`parse_outsf7`) are pure
Python and are covered by the test suite.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd


from uedgun import paths
from uedgun import solve_model as sm

PROJECT = sm.PROJECT
SFDIR = paths.SUPERFISH_EXE_DIR          # set the SFDIR environment variable
AUTOMESH = os.path.join(SFDIR, "AUTOMESH.EXE")
POISSON = os.path.join(SFDIR, "POISSON.EXE")
SF7 = os.path.join(SFDIR, "SF7.EXE")
SFINDIR = os.path.join(paths.SUPERFISH_DIR, "inputs")
SFOUTDIR = os.path.join(paths.SUPERFISH_DIR, "results")

ARC_CHORDS = 8
CRLF = chr(13) + chr(10)   # POISSON input files are read as DOS text


def available() -> bool:
    return all(os.path.isfile(p) for p in (AUTOMESH, POISSON, SF7))


def _require():
    if not available():
        raise RuntimeError(
            f"Poisson Superfish not found in '{SFDIR}'. Install it and set the "
            f"SFDIR environment variable to its folder.")


# --------------------------------------------------------------------------
#  geometry -> POISSON polygons
# --------------------------------------------------------------------------
def _run_points(model, names, n_arc=ARC_CHORDS):
    """Ordered (r, z) points of the loop-0 edges whose name matches."""
    pts = []
    for e in model.edges:
        if e.loop != 0 or not any(n in e.name for n in names):
            continue
        s = e.sample(n_arc + 1) if e.is_arc() else [(e.r1, e.z1), (e.r2, e.z2)]
        for p in s:
            if not pts or math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > 1e-7:
                pts.append((float(p[0]), float(p[1])))
    return pts


def _decimate(pts, min_step):
    """Drop points closer together than ``min_step`` (keeps the first/last)."""
    if len(pts) < 3:
        return pts
    out = [pts[0]]
    for p in pts[1:-1]:
        if math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= min_step:
            out.append(p)
    out.append(pts[-1])
    return out


def conductor_polygons(model):
    """Return ``(rect, cathode_poly, anode_poly, voltage_kV)`` in (r, z) mm.

    ``rect`` = (z_min, z_max, r_max) of the POISSON bounding rectangle.
    """
    fam = model.meta.get("family", "")
    rmin, rmax, zmin, zmax = model.bbox()

    cath = _run_points(model, ["cathode", "hv_stalk"])
    # NOTE: "pipe_cap" is deliberately excluded.  It lies on the downstream
    # edge of the problem rectangle, which already carries a Dirichlet 0 V
    # condition (nbsup=0); including it would make the anode polygon
    # traverse that edge twice and AUTOMESH cannot route such a path
    # ("Error 360: logical path finding failed").
    gnd = _run_points(model, ["pipe_wall", "anode"])

    if fam == "benchmark":
        # two coaxial discs inside a grounded box; the cathode run goes
        # (0,0) -> rim -> (0,-t), so close it along the axis
        z_up, z_dn, r_out = zmin, zmax, rmax
        cath_poly = list(cath)
        if abs(cath_poly[0][0]) > 1e-9:
            cath_poly.insert(0, (0.0, cath_poly[0][1]))
        if abs(cath_poly[-1][0]) > 1e-9:
            cath_poly.append((0.0, cath_poly[-1][1]))
        an = _run_points(model, ["anode"])
        an_poly = list(an)
        if abs(an_poly[0][0]) > 1e-9:
            an_poly.insert(0, (0.0, an_poly[0][1]))
        if abs(an_poly[-1][0]) > 1e-9:
            an_poly.append((0.0, an_poly[-1][1]))
        return (z_up, z_dn, r_out), cath_poly, an_poly

    # ---- diode family (pasmans / pac2013 / actual_gun) --------------------
    z_up = min(e.z1 for e in model.edges if e.loop == 0)
    z_dn = max(e.z1 for e in model.edges if e.loop == 0)
    r_out = max(e.r1 for e in model.edges if e.loop == 0)
    # cathode body: the surface polyline closed along the symmetry axis and
    # the upstream truncation plane
    cath_poly = list(cath)
    if abs(cath_poly[0][0]) > 1e-9:
        # runs from the HV body down to the axis -> close along the axis
        cath_poly.append((0.0, z_up))
    else:
        # runs from the axis out to the HV body -> open it on the axis
        cath_poly.insert(0, (0.0, z_up))
    cath_poly = _decimate(cath_poly, 1e-7)

    # anode + downstream pipe body: the surface polyline closed against the
    # downstream and outer edges of the bounding rectangle
    an_poly = list(gnd)
    if an_poly[0][0] > an_poly[-1][0]:
        an_poly = list(reversed(an_poly))
    an_poly.append((r_out, z_dn))
    an_poly = _decimate(an_poly, 1e-7)
    return (z_up, z_dn, r_out), cath_poly, an_poly


# --------------------------------------------------------------------------
#  .am writer
# --------------------------------------------------------------------------
def _po(r, z):
    """One POISSON &po line.  POISSON x = r (radial), y = z (axial)."""
    return f"&po x={max(r, 0.0):.5f},y={z:.5f} &"


def write_am(model, path, dx_mm=0.25, title=None, min_step=None):
    """Write a POISSON AUTOMESH input file for ``model``."""
    (z_up, z_dn, r_out), cath, an = conductor_polygons(model)
    # the upstream end is a grounded cap in the benchmark and a Neumann
    # truncation plane in the diode models -- exactly as in the FEMM model
    bc_lo = 0 if model.meta.get('family') == 'benchmark' else 1
    V = model.meta.get("voltage_kV", -100.0) * 1000.0
    min_step = min_step if min_step else 2.5 * dx_mm
    cath = _decimate(cath, min_step)
    an = _decimate(an, min_step)

    L = [(title or f"FEMM cross-check: {model.name}")[:79],
         f"V(cathode) = {model.meta.get('voltage_kV')} kV,  "
         f"gap = {model.meta.get('gap_mm')} mm",
         "Generated by superfish_export.py from the same geometry FEMM used.",
         "POISSON convention: x = r (radial), y = z (axial); units mm.",
         "",
         "&reg kprob=0,      ! Poisson problem",
         "xjfact=0.0,        ! electrostatic",
         "icylin=1,          ! cylindrical symmetry (axisymmetric)",
         "conv=0.1,          ! input coordinates are in millimetres",
         f"dx={dx_mm},",
         "nbslf=1,           ! Neumann on the symmetry axis r = 0 (left edge)",
         f"nbslo={bc_lo},           ! upstream end   (lower edge, z = zmin)",
         "nbsup=0,           ! Dirichlet 0 V downstream end (upper, z = zmax)",
         "nbsrt=0 &          ! Dirichlet 0 V grounded wall  (right, r = rmax)",
         ""]
    for (r, z) in [(0.0, z_up), (r_out, z_up), (r_out, z_dn), (0.0, z_dn),
                   (0.0, z_up)]:
        L.append(_po(r, z))
    L.append("")
    L.append(f"&reg mat=0,ibound=-1,voltage={V:.1f} &  ! cathode / HV electrode")
    for (r, z) in cath:
        L.append(_po(r, z))
    if cath[0] != cath[-1]:
        L.append(_po(*cath[0]))
    L.append("")
    L.append("&reg mat=0,ibound=-1,voltage=0.0 &      ! anode / grounded body")
    for (r, z) in an:
        L.append(_po(r, z))
    if an[0] != an[-1]:
        L.append(_po(*an[0]))
    L.append("")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="ascii", newline="") as fh:
        fh.write("".join(x + CRLF for x in L))
    return path, (z_up, z_dn, r_out)


def write_in7(path, z0_mm, z1_mm, r_mm, npts=200):
    """SF7 line-plot request.

    Coordinates are in the problem units (mm) and in the POISSON order
    (x = r, y = z).  For a cylindrical problem SF7 labels the output columns
    R, Z, Er, Ez and reports the field in V/cm.
    """
    L = ["line plot",
         f"{r_mm:.5f} {z0_mm:.5f} {r_mm:.5f} {z1_mm:.5f}",
         str(int(npts)), "end"]
    with open(path, "w", encoding="ascii", newline="") as fh:
        fh.write("".join(x + CRLF for x in L))
    return path


# --------------------------------------------------------------------------
#  driver
# --------------------------------------------------------------------------
def _run(exe, stem, cwd):
    env = dict(os.environ, SFDIR=SFDIR + os.sep)
    p = subprocess.run([exe, stem], cwd=cwd, env=env, capture_output=True,
                       text=True, timeout=1800)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def parse_outsf7(path):
    """Parse the SF7 line-plot table.  Returns a DataFrame in mm and MV/m."""
    rows = []
    started = False
    len_to_mm, field_to_MVm = 10.0, 1.0e-4      # defaults: cm and V/cm
    with open(path, "r", encoding="latin-1") as fh:
        for line in fh:
            if re.search(r"^\s*[XR]\s+[YZ]\s+E[xr]\s+E[yz]\s+\|E\|", line):
                started = True
                continue
            if not started:
                continue
            if re.search(r"\((cm|mm)\)", line):
                len_to_mm = 1.0 if "(mm)" in line else 10.0
                if "V/mm" in line:
                    field_to_MVm = 1.0e-3       # V/mm  -> MV/m
                elif "V/cm" in line:
                    field_to_MVm = 1.0e-4       # V/cm  -> MV/m
                elif "V/m" in line:
                    field_to_MVm = 1.0e-6
                continue
            t = line.split()
            if len(t) == 6:
                try:
                    rows.append([float(x) for x in t])
                except ValueError:
                    pass
    if not rows:
        return None
    a = np.array(rows)
    # columns: X(=r) Y(=z) Ex(=Er) Ey(=Ez) |E| V, in the units read above
    return pd.DataFrame(dict(r_mm=a[:, 0] * len_to_mm,
                             z_mm=a[:, 1] * len_to_mm,
                             Er_MVm=a[:, 2] * field_to_MVm,
                             Ez_MVm=a[:, 3] * field_to_MVm,
                             Emag_MVm=a[:, 4] * field_to_MVm,
                             V_kV=a[:, 5] * 1e-3))


def run_poisson(job, dx_mm=0.25, npts=300):
    """Generate, mesh and solve the POISSON model; return the on-axis table."""
    _require()
    model, cfg, jd = sm.build_model(job)
    stem = job[:8].lower().replace("_", "")
    work = os.path.join(SFOUTDIR, job)
    os.makedirs(work, exist_ok=True)
    am = os.path.join(work, stem + ".am")
    write_am(model, am, dx_mm=dx_mm)
    shutil.copy(am, os.path.join(SFINDIR, job + ".am"))

    gap = model.meta.get("gap_mm", 10.0)
    z0, z1 = 0.0, min(4.0 * gap, model.bbox()[3] - 0.5)
    # SF7 wants the coordinates in the same units as the .am file (mm)
    write_in7(os.path.join(work, stem + ".in7"), z0, z1, 0.0, npts)

    log = []
    for exe, name in ((AUTOMESH, "AUTOMESH"), (POISSON, "POISSON"),
                      (SF7, "SF7")):
        rc, out = _run(exe, stem, work)
        log.append(f"--- {name} rc={rc}\n{out[-1500:]}")
        if rc != 0:
            with open(os.path.join(work, "run_log.txt"), "w",
                      encoding="utf-8") as fh:
                fh.write("\n".join(log))
            raise RuntimeError(f"{name} failed for {job} (rc={rc}); see "
                               f"{work}/run_log.txt and OUTAUT.TXT")
    with open(os.path.join(work, "run_log.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(log))
    df = parse_outsf7(os.path.join(work, "OUTSF7.TXT"))
    if df is None:
        raise RuntimeError(f"could not parse OUTSF7.TXT for {job}")
    df.to_csv(os.path.join(work, "poisson_axis_field.csv"), index=False)
    return model, df, work


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=list(sm.JOBS) + ["all"])
    ap.add_argument("--dx", type=float, default=0.25)
    a = ap.parse_args()
    jobs = list(sm.JOBS) if a.job == "all" else [a.job]
    for j in jobs:
        print(f"\n=== POISSON: {j} " + "=" * (40 - len(j)))
        try:
            model, df, work = run_poisson(j, dx_mm=a.dx)
            print(f"   wrote {work}")
            print(df.head(4).to_string(index=False))
        except Exception as ex:
            print(f"   FAILED: {type(ex).__name__}: {ex}")


if __name__ == "__main__":
    main()
