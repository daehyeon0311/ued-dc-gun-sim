"""
export_astra.py
===============
Writes the FEMM result out in the form ASTRA reads, so the next step (a real
bunch simulation with space charge) can start from this field map.

What ASTRA needs, and where it comes from
-----------------------------------------
* **On-axis longitudinal field table** — ASTRA's ``&CAVITY`` namelist takes a
  table of position and on-axis Ez and derives the radial component from its
  derivative.  The manual: *"the field ... has to be given in form of a table
  in case of standing wave structures and electrostatic fields.  The radial and
  magnetic field components are deduced from the derivative of the longitudinal
  field w.r.t. the longitudinal position."*
  A static field is marked either by naming the file ``DC...`` or by setting
  ``Nue() = 0`` — we do both.  ``MaxE()`` is in MV/m and *"the absolute maximum,
  on-axis, longitudinal electric ... field amplitude ... is scaled to this
  value"*, so the table's own scale is only a shape.

* **Curved-cathode contour** — this gun's cathode is a dome, not a plane, and
  ASTRA has an option for exactly that: ``&CHARGE  L_Curved_Cathode = T``,
  ``Cathode_Contour = '<file>'``, ``R_zero`` (*"on-axis curvature of a curved
  cathode"*).  The manual: *"The table contains in the first two columns the
  longitudinal and radial position of a number of points describing the contour
  of the cathode.  The third and fourth column of the table contains the
  components of the tangential unit vector of the cathode at the same points."*

Units the manual states explicitly: ``MaxE`` MV/m, ``C_pos`` m, ``Nue`` GHz,
z in metres throughout ASTRA's I/O.  The manual does **not** spell out the units
of the cathode-contour table; metres are assumed here to match the rest of
ASTRA's I/O, and that assumption is flagged in the file's sidecar header.

ASTRA will not read a table that carries comment lines, so every table is
written as bare numbers and its provenance goes into ``<table>.README``.

    python -m uedgun.export_astra          # after uedgun.asis_field
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from uedgun import geometry_builder as gb
from uedgun import paths
from uedgun import profiles

OUT = paths.ASTRA_DIR
ASIS = os.path.join(paths.RESULTS_DIR, "asis")

MM = 1.0e-3


def astra_ez(z_mm, ez_femm_MVm, z_max_mm=60.0):
    """Convert a FEMM on-axis profile into ASTRA's convention.

    Returns ``(z_m, ez)``.  ASTRA expects the on-axis Ez of a gun to be
    POSITIVE for a field that accelerates electrons towards +z.  FEMM returns
    Ez < 0 there for a cathode at negative potential (the force on an
    electron, -e*Ez, points towards +z), so the sign is flipped.  With the
    FEMM sign ASTRA reports "particle travels backwards" and stops.
    """
    z_mm = np.asarray(z_mm, dtype=float)
    ez = -np.asarray(ez_femm_MVm, dtype=float)
    keep = z_mm <= z_max_mm
    return z_mm[keep] * MM, ez[keep]


def write_table(path, columns, header=""):
    """Write whitespace-separated numeric columns (ASTRA format) and, if a
    header is given, a ``<path>.README`` sidecar."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cols = [np.asarray(c, dtype=float) for c in columns]
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        for row in zip(*cols):
            fh.write(" ".join(f"{v: .8E}" for v in row) + "\n")
    if header:
        with open(path + ".README", "w", encoding="ascii", newline="\n") as fh:
            fh.write(header)
    return path


def field_table(axis_csv=None, z_max_mm=60.0, out_dir=None):
    """ASTRA &CAVITY field table: z [m], Ez [MV/m]."""
    axis_csv = axis_csv or os.path.join(ASIS, "axis_field.csv")
    df = pd.read_csv(axis_csv, comment="#")
    z_m, ez = astra_ez(df["z_mm"], df["Ez_MVm"], z_max_mm)
    p = os.path.join(out_dir or OUT, "DCgun_Ez.dat")
    write_table(p, (z_m, ez))
    return p, z_m, ez


def contour_from_profile(zr_mm, n=120, r_max_mm=20.0):
    """Curved-cathode table from a cathode profile ``[[z_mm, r_mm], ...]``.

    Returns ``(z_m, r_m, t_z, t_r)`` -- position and unit tangent."""
    zr = np.asarray(zr_mm, dtype=float)
    z, r = zr[:, 0], zr[:, 1]
    o = np.argsort(r)
    z, r = z[o], r[o]
    rr = np.linspace(r.min(), min(r.max(), r_max_mm), n)
    zz = np.interp(rr, r, z)
    dz = np.gradient(zz, rr)
    norm = np.hypot(dz, 1.0)
    return zz * MM, rr * MM, dz / norm, 1.0 / norm


def cathode_contour(cfg=None, n=120, out_dir=None):
    """ASTRA &CHARGE curved-cathode table: z [m], r [m], t_z, t_r, built from
    the same cathode profile file the FEMM model uses."""
    cfg = cfg or gb.Config.load(os.path.join(paths.CONFIG_DIR,
                                             "pasmans_reference.yaml"))
    prof = profiles.load_profile(cfg.s("cad_cathode_profile",
                                       "example_cathode_profile.csv"))
    zm, rm, tz, tr = contour_from_profile(prof, n=n)
    p = os.path.join(out_dir or OUT, "cathode_contour.dat")
    write_table(p, (zm, rm, tz, tr))
    R0 = cfg.f("cad_nose_radius_mm")          # on-axis curvature radius, mm
    return p, R0, rm / MM, zm / MM


def deck(maxE_MVm, R0_mm, z_stop_m, out_dir=None):
    p = os.path.join(out_dir or OUT, "dcgun.in")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    txt = f"""! ---------------------------------------------------------------------
! ASTRA input deck -- 100 kV DC photogun, field map from FEMM
!
!   generated by uedgun.export_astra
!   field map  : DCgun_Ez.dat        (on-axis Ez, z in m, Ez in MV/m)
!   cathode    : cathode_contour.dat (curved cathode, z/r in m, unit tangent)
!
!   z = 0 is the cathode apex; electrons travel towards +z.
!   The peak on-axis field of the map is {maxE_MVm:.4f} MV/m at -100 kV.
!
! BEFORE RUNNING, three things still have to be supplied -- none of them can
! come from an electrostatic field calculation:
!     Q_total      bunch charge
!     sig_x/sig_y  laser spot size on the cathode
!     sig_t / Lt   laser pulse duration
! and, for a physical answer, the initial transverse energy of the copper
! photocathode at 267 nm (the 'mean transverse energy', set through the
! generator's Nemit / sig_px).
! ---------------------------------------------------------------------

&NEWRUN
  Head='100 kV DC photogun, FEMM field map'
  RUN=1
  Distribution='dcgun.ini'
  Xoff=0.0, Yoff=0.0
  TRACK_ALL=T, Auto_Phase=T
  H_max=0.001, H_min=0.0
/

&OUTPUT
  ZSTART=0.0, ZSTOP={z_stop_m:.4f}
  Zemit=500, Zphase=1
  RefS=T, EmitS=T, PhaseS=T, TrackS=T
  LandFS=T, CathodeS=T
/

&CHARGE
  LSPCH=T                 ! space charge ON -- this is the whole point
  Lmirror=T               ! image charge in the cathode
  L_Curved_Cathode=T      ! the cathode is a dome, not a plane
  Cathode_Contour='cathode_contour.dat'
  R_zero={R0_mm * 1e-3:.6f}          ! on-axis curvature radius of the cathode, m
  Nrad=32, Cell_var=2.0, Nlong_in=32
  min_grid=0.0
  Max_Scale=0.05
/

&CAVITY
  LEfield=T
  File_Efield(1)='DCgun_Ez.dat'
  C_pos(1)=0.0
  Nue(1)=0.0              ! 0 = electrostatic (the file name also starts 'DC')
  MaxE(1)={-abs(maxE_MVm):.4f}         ! MV/m, scales the table; negative = accelerating
  Phi(1)=0.0
/

&SOLENOID
  LBfield=F
!  File_Bfield(1)='solenoid.dat'
!  S_pos(1)=0.058          ! the Eindhoven gun has its first coil 58 mm
!  MaxB(1)=...             ! behind the cathode -- add it when you have the map
/
"""
    open(p, "w", encoding="ascii", newline="\n").write(txt)
    return p


def main():
    fp, z_m, ez = field_table()
    cp, R0, rr, zz = cathode_contour()
    maxE = float(np.max(np.abs(ez)))
    dp = deck(maxE, R0, float(z_m.max()))

    hdr = ("! on-axis longitudinal electric field of the 100 kV DC photogun\n"
           "! computed with FEMM 4.2, axisymmetric electrostatics\n"
           "! geometry: model 'pasmans_cad' (electrode profile files)\n"
           "! column 1: z [m], z = 0 at the cathode apex, beam travels to +z\n"
           "! column 2: Ez [MV/m] at V(cathode) = -100 kV\n"
           "! ASTRA normalises this table by its absolute maximum (here\n"
           f"! {maxE:.4f} MV/m) and takes the direction from the sign of MaxE,\n"
           "! which must be NEGATIVE for an electron gun.\n")
    with open(fp + ".README", "w", encoding="ascii", newline="\n") as fh:
        fh.write(hdr)

    hdr2 = ("! cathode contour for ASTRA's curved-cathode mirror-charge\n"
            "! correction (&CHARGE  L_Curved_Cathode=T, Cathode_Contour=...)\n"
            "! columns: z, r, t_z, t_r   -- position and unit tangent\n"
            "! UNITS ASSUMED METRES (the manual does not state them for this\n"
            "! table; metres match the rest of ASTRA's I/O). Verify once.\n"
            f"! dome radius on axis R_zero = {R0:.1f} mm\n")
    with open(cp + ".README", "w", encoding="ascii", newline="\n") as fh:
        fh.write(hdr2)

    print(f"wrote {fp}\n   {len(z_m)} points, z = 0 .. {z_m.max()*1000:.1f} mm,"
          f" |Ez|max = {maxE:.4f} MV/m")
    print(f"wrote {cp}\n   {len(rr)} points, r = 0 .. {rr.max():.1f} mm, "
          f"dome sag {zz.min():.3f} mm, R_zero = {R0:.1f} mm")
    print(f"wrote {dp}")
    print("\nstill needed before this can run: bunch charge, laser spot size,\n"
          "laser pulse duration, and the mean transverse energy of Cu at 267 nm")


if __name__ == "__main__":
    main()
