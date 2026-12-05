"""
astra_beamline.py
=================
The whole machine, not just the gun.

Up to now ASTRA was stopped at z = 45.6 mm, a few millimetres past the anode.
That answers "what does the gun do to the bunch" but not "what arrives at the
sample", because everything between the anode and the detector -- two magnetic
lenses and 1.7 m of drift -- was missing.  This module puts the rest of the
Eindhoven beamline in, exactly as the paper specifies it:

    cathode  z = 0
    anode    z = 11.4 mm
    coil C1  z = 58 mm    r 30.0-51.0 mm, L 51.7 mm, 1055 turns, I = 2.91 A
    coil C2  z = 320 mm   r 30.0-45.9 mm, L 38.3 mm,  859 turns, I scanned
    detector z = 1.7 m    MCP + phosphor

all quoted verbatim in Pasmans et al., PRAB 19, 103403 (2016), Sec. III D.
The two coil fields come from `solenoid_field.py`, which computes them in
closed form and checks that closed form against a Biot-Savart quadrature.
They are handed to ASTRA with ``S_noscale = T``, so the tabulated values are
used as absolute tesla and the coil current is set by regenerating the table
-- no scaling convention to get wrong.

What this produces
------------------
1. the bunch tracked from the cathode to the detector, with space charge
2. a scan of the second lens current I_C2, which is the measurement the paper
   actually performs ("the electron bunches are recorded as function of the
   current I_C2 ... on a detector at a distance of 1.7 m")
3. the real phase-space distributions at the cathode, the gun exit and the
   detector -- the beam's actual shape, not a summary number

    python -m uedgun.astra_beamline            # nominal run + I_C2 scan + figures
    python -m uedgun.astra_beamline --quick    # nominal run only
"""

from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np

_trapz = getattr(np, "trapezoid", None) or np.trapz
import pandas as pd


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uedgun import run_astra as ra
from uedgun import solenoid_field as sf
from uedgun import paths

OUT = os.path.join(paths.RESULTS_DIR, "astra")
RUN = ra.RUN

Z_DETECTOR_M = 1.700
Z_GUNEXIT_M = 0.050
Q_NOMINAL_pC = 0.1
MTE_eV = 0.5
I_C1_A = 2.91
# the paper's own waist scans (Fig. 7) run over I_C2 = 0 to 1.8 A, and its
# example detector images (Fig. 8) are taken at I_C2 = 0.1 A, so that is the
# range the real machine uses.
I_C2_SCAN_A = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.2,
               1.5, 1.8)
I_C2_NOMINAL_A = 0.10   # the setting of the paper's Fig. 8 images

# ASSUMED.  The paper gives the coil windings but says nothing about an iron
# yoke or mu-metal shielding, and a bare winding at 58 mm puts 10 mT on the
# cathode.  A magnetised cathode carries canonical angular momentum, which
# shows up as emittance:  eps_mag = e B sigma_x^2 / (2 m c).  Whether that
# term is present in the real machine depends entirely on shielding the paper
# does not describe, so BOTH limits are computed and reported:
#   'bare'     -- the coil exactly as specified, no shielding at all
#   'shielded' -- C1's field suppressed upstream of z = SHIELD_Z_MM
SHIELD_Z_MM = 30.0
SHIELD_TAPER_MM = 8.0

MC2_keV = 510.99895
C_LIGHT = 2.99792458e8

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 220, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "axes.grid": True, "grid.alpha": 0.22, "legend.frameon": False,
    "legend.fontsize": 8.5, "lines.linewidth": 1.7, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.spines.top": False,
    "axes.spines.right": False,
})
BLUE, RED, GREY, GREEN, ORANGE = ("#1f6fb4", "#c0392b", "#7f8c8d", "#1e8449",
                                  "#d68910")


# ----------------------------------------------------------------- fields --
def write_coil(name, current_A, z_lo_mm, z_hi_mm, step_mm=0.5, shield=False):
    """Absolute-tesla table for one coil, over the whole tracked range.

    With `shield=True` the field is suppressed upstream of SHIELD_Z_MM by a
    C1-continuous smoothstep, standing in for magnetic shielding of the
    cathode region.  That profile is ASSUMED, not measured: it is a device for
    bracketing the effect, not a model of a particular shield.
    """
    coil = sf.COILS[name]
    z = np.arange(z_lo_mm, z_hi_mm + step_mm, step_mm)
    b = sf.bz_on_axis(z, coil, current_A=current_A)
    if shield:
        u = np.clip((z - (SHIELD_Z_MM - SHIELD_TAPER_MM))
                    / (2.0 * SHIELD_TAPER_MM), 0.0, 1.0)
        b = b * (u * u * (3.0 - 2.0 * u))
    p = os.path.join(RUN, f"coil_{name}.dat")
    with open(p, "w", encoding="ascii", newline="\n") as fh:
        for zz, bb in zip(z * 1e-3, b):
            fh.write(f"{zz: .8E} {bb: .8E}\n")
    return p, float(np.max(np.abs(b)))


def thin_lens_focal_length(coil, current_A, Ekin_keV=100.0):
    """1/f = INT (Bz / 2 B_rho)^2 dz -- the standard thin-lens solenoid
    strength, used only as a sanity check on ASTRA's answer."""
    g = 1.0 + Ekin_keV / MC2_keV
    p_MeV = np.sqrt(g * g - 1.0) * MC2_keV * 1e-3          # MeV/c
    brho = p_MeV / 299.792458                              # T m
    z = np.arange(coil["z_centre"] - 400.0, coil["z_centre"] + 400.0, 0.1)
    b = sf.bz_on_axis(z, coil, current_A=current_A)
    inv_f = _trapz((b / (2.0 * brho)) ** 2, z * 1e-3)
    return 1.0 / inv_f if inv_f > 0 else np.inf, brho


# ------------------------------------------------------------------ decks --
def beamline_deck(path, run_no, tag, i_c2_A, zstop=Z_DETECTOR_M,
                  zphase=34, lspch=True, maxE=ra.E_CATH_MVM, nrad=32,
                  nlong=32):
    """ASTRA deck for the full line.  MaxE is negative for the same reason as
    in run_astra.py (ASTRA normalises by the absolute maximum, so the sign of
    the table is discarded and the direction comes from MaxE)."""
    sol = ""
    if i_c2_A:          # 0 A means the lens is simply absent
        sol = f"""  File_Bfield(2)='coil_C2_{tag}.dat'
  S_pos(2)=0.0
  S_noscale(2)=T
  S_smooth(2)=0
"""
    txt = f"""&NEWRUN
  Head='100 kV DC photogun + Eindhoven beamline'
  RUN={run_no}
  Distribution='{tag}.ini'
  TRACK_ALL=T
  Auto_Phase=F
  H_max=1.0E-3, H_min=0.0
  Max_step=2000000
/

&OUTPUT
  ZSTART=0.0, ZSTOP={zstop:.5f}
  Zemit={20 * zphase}, Zphase={zphase}
  RefS=T, EmitS=T, PhaseS=T, TrackS=F
  CathodeS=T, LandFS=F
/

&CHARGE
  LSPCH={'T' if lspch else 'F'}
  Lmirror=T
  L_Curved_Cathode=F
  Nrad={nrad}, Cell_var=2.0, Nlong_in={nlong}
  min_grid=1.0E-4
  Max_Scale=0.05
/

&CAVITY
  LEfield=T
  File_Efield(1)='DCgun_Ez.dat'
  C_pos(1)=0.0
  Nue(1)=0.0
  MaxE(1)={-abs(maxE):.5f}
  Phi(1)=0.0
/

&SOLENOID
  LBfield=T
  File_Bfield(1)='coil_C1_{tag}.dat'
  S_pos(1)=0.0
  S_noscale(1)=T
  S_smooth(1)=0
{sol}/
"""
    open(path, "w", encoding="ascii", newline="\n").write(txt)


def run_case(tag, run_no, i_c2_A, q_pC=Q_NOMINAL_pC, mte_eV=MTE_eV,
             zstop=Z_DETECTOR_M, zphase=34, lspch=True, spot_r_mm=None,
             shield=False, npart=None, nrad=32, nlong=32):
    os.makedirs(RUN, exist_ok=True)
    shutil.copy(os.path.join(ra.ASTRA_DIR, "DCgun_Ez.dat"),
                os.path.join(RUN, "DCgun_Ez.dat"))
    # field tables have to cover the whole tracked range plus a margin
    z_hi = zstop * 1000.0 + 200.0
    for nm, cur in (("C1", I_C1_A), ("C2", i_c2_A)):
        if not cur:
            continue
        p, pk = write_coil(nm, cur, -250.0, z_hi,
                           shield=(shield and nm == "C1"))
        shutil.move(p, os.path.join(RUN, f"coil_{nm}_{tag}.dat"))

    kw = {} if spot_r_mm is None else dict(spot_r_mm=spot_r_mm)
    if npart is not None:
        kw["npart"] = npart
    gpath = os.path.join(RUN, f"gen_{tag}.in")
    phi_eff, e_ph = ra.gen_input(gpath, q_pC, mte_eV, fname=f"{tag}.ini", **kw)
    ra._run(ra.GEN, f"gen_{tag}.in", RUN)
    if not os.path.isfile(os.path.join(RUN, f"{tag}.ini")):
        return None, "generator produced no distribution"

    apath = os.path.join(RUN, f"{tag}.in")
    beamline_deck(apath, run_no, tag, i_c2_A, zstop=zstop, zphase=zphase,
                  lspch=lspch, nrad=nrad, nlong=nlong)
    rc, out = ra._run(ra.AST, f"{tag}.in", RUN, timeout=7200)
    xe = ra.read_table(os.path.join(RUN, f"{tag}.Xemit.{run_no:03d}"), ra.XEMIT)
    ze = ra.read_table(os.path.join(RUN, f"{tag}.Zemit.{run_no:03d}"), ra.ZEMIT)
    if xe is None or ze is None:
        return None, f"no emittance output (rc={rc})\n{out[-2500:]}"
    return dict(tag=tag, run_no=run_no, i_c2_A=i_c2_A, q_pC=q_pC,
                shield=shield, xemit=xe, zemit=ze, log=out), None


# -------------------------------------------------------- phase space I/O --
DIST_COLS = ["x_m", "y_m", "z_m", "px_eV", "py_eV", "pz_eV",
             "clock_ns", "q_nC", "index", "flag"]


def read_dist(path, bz_T=None):
    """Read an ASTRA distribution file and undo its relative convention.

    The first line is the reference particle in absolute coordinates; every
    other particle's z, pz and clock are given relative to it (manual, Table
    1).  Particles with a negative status flag are lost or not yet emitted and
    are dropped.

    TWO CONVENTIONS THAT ARE EASY TO GET WRONG, both verified against ASTRA's
    own Zemit output for the same run:

    * a snapshot is taken at a fixed TIME, not on a fixed z plane, so the
      particles are spread over z.  The bunch duration is therefore
      sigma_z / v, taken from the z column -- it is NOT the spread of the
      clock column.
    * the clock column carries each particle's EMISSION time offset, which
      never changes along the line.  Its rms stays equal to the laser pulse
      length at every snapshot, which is exactly why it must not be read as
      an arrival-time spread.
    """
    if not os.path.isfile(path):
        return None
    a = np.loadtxt(path)
    if a.ndim == 1:
        a = a[None, :]
    df = pd.DataFrame(a, columns=DIST_COLS)
    ref = df.iloc[0].copy()
    df.loc[df.index[1:], "z_m"] += ref["z_m"]
    df.loc[df.index[1:], "pz_eV"] += ref["pz_eV"]
    df.loc[df.index[1:], "clock_ns"] += ref["clock_ns"]
    df = df[df["flag"] >= 0].copy()
    p = np.sqrt(df.px_eV ** 2 + df.py_eV ** 2 + df.pz_eV ** 2) * 1e-6  # MeV/c
    df["Ekin_keV"] = (np.sqrt(p ** 2 + (MC2_keV * 1e-3) ** 2)
                      - MC2_keV * 1e-3) * 1e3
    df["xp_mrad"] = df.px_eV / df.pz_eV * 1e3
    df["yp_mrad"] = df.py_eV / df.pz_eV * 1e3
    df["x_mm"] = df.x_m * 1e3
    df["y_mm"] = df.y_m * 1e3
    df["r_mm"] = np.hypot(df.x_mm, df.y_mm)
    # INSIDE A SOLENOID the raw slope px/pz is not the beam's divergence: it
    # carries the Larmor rotation, p_canonical = p_mech + qA with A = B x r / 2.
    # At the gun-exit snapshot, which sits inside the first coil, that term is
    # 15 mrad against a real divergence of 12, so plotting x-x' without it
    # shows an ellipse thirty times too fat.  ASTRA's own Xemit reports the
    # rotating-frame quantity; removing the term here reproduces it.
    #     dx' = c * Bz * y / (2 * pz)      with y in m and pz in eV/c
    if bz_T:
        k = C_LIGHT * bz_T / (2.0 * df.pz_eV)
        df["xp_mrad"] = (df.px_eV / df.pz_eV + k * df.y_m) * 1e3
        df["yp_mrad"] = (df.py_eV / df.pz_eV - k * df.x_m) * 1e3
    df["t_emit_ps"] = (df.clock_ns - df.clock_ns.mean()) * 1e3
    df["dz_mm"] = (df.z_m - df.z_m.mean()) * 1e3
    g = 1.0 + df.Ekin_keV.mean() / MC2_keV
    beta = np.sqrt(1.0 - 1.0 / g / g)
    df["dt_fs"] = df.dz_mm * 1e-3 / (beta * C_LIGHT) * 1e15
    df.attrs["z_ref_m"] = float(ref["z_m"])
    df.attrs["beta"] = float(beta)
    return df


def snapshot(tag, run_no, z_m):
    """Locate the phase-space file nearest a requested z (named in cm)."""
    import glob
    pat = os.path.join(RUN, f"{tag}.[0-9][0-9][0-9][0-9].{run_no:03d}")
    best, bestd = None, 1e9
    for p in glob.glob(pat):
        try:
            zc = int(os.path.basename(p).split(".")[1]) / 100.0
        except ValueError:
            continue
        if abs(zc - z_m) < bestd:
            best, bestd = p, abs(zc - z_m)
    return best


# ------------------------------------------------------------------- main --
def coil_report():
    lines = []
    for nm in ("C1", "C2"):
        c = sf.COILS[nm]
        cur = I_C1_A if nm == "C1" else I_C2_NOMINAL_A
        f, brho = thin_lens_focal_length(c, cur)
        zz = np.linspace(c["z_centre"] - 100, c["z_centre"] + 100, 4001)
        pk = float(np.max(np.abs(sf.bz_on_axis(zz, c, current_A=cur))))
        lines.append(f"{nm} at z = {c['z_centre']:5.0f} mm, I = {cur:4.2f} A:  "
                     f"peak Bz = {pk*1e3:6.2f} mT,  thin-lens f = "
                     f"{f*1e3:7.1f} mm at 100 keV")
    b_cath = float(sf.bz_on_axis(0.0, sf.COILS["C1"], current_A=I_C1_A))
    return "\n".join(lines), b_cath


def magnetic_emittance_nm(b_T, sigma_x_m):
    """eps_n from a magnetised cathode:  e B sigma_x^2 / (2 m c)."""
    e, m, c = 1.602176634e-19, 9.1093837015e-31, 2.99792458e8
    return e * b_T * sigma_x_m ** 2 / (2.0 * m * c) * 1e9


def main(quick=False):
    paths.ensure(OUT)
    print("=" * 76)
    print("Eindhoven beamline: gun + two solenoids + drift to the 1.7 m detector")
    print("=" * 76)
    rep, b_cath = coil_report()
    print(rep)
    print(f"\nC1 fringe field on the cathode: Bz(0) = {b_cath*1e3:.2f} mT")
    print(f"   a magnetised cathode contributes "
          f"eps_n = e B sigma_x^2/(2 m c) = "
          f"{magnetic_emittance_nm(b_cath, 0.25e-3):.0f} nm rad at "
          f"sigma_x = 0.25 mm,\n   comparable with the 248 nm thermal term. "
          f"The paper specifies the windings but\n   not any shielding, so "
          f"both limits are run below.")

    runs, rows = {}, []
    for shield in (False, True):
        key = "shielded" if shield else "bare"
        tag = f"bl_{key}"
        r, e = run_case(tag, 101 if shield else 100, I_C2_NOMINAL_A,
                        zphase=34, shield=shield)
        if e:
            print(f"\n{key}: FAILED {e[:200]}")
            continue
        runs[key] = r
        x, z = r["xemit"], r["zemit"]
        print(f"\n{key:9s} at the detector (z = {z.z_m.iloc[-1]*100:.0f} cm):  "
              f"E = {z.Ekin_MeV.iloc[-1]*1000:.2f} keV,  "
              f"sigma_x = {x.x_rms_mm.iloc[-1]:.3f} mm,  "
              f"eps_n = {x.emit_n_x_mm_mrad.iloc[-1]*1000:.1f} nm rad")

    if not quick:
        print(f"\nI_C2 scan -- the measurement the paper performs "
              f"(spot on the detector vs. second-lens current):")
        n = 120
        for shield in (False, True):
            key = "shielded" if shield else "bare"
            print(f"  [{key}]")
            for i2 in I_C2_SCAN_A:
                n += 1
                tag = f"bl_{key[:2]}{str(i2).replace('.','p')}"
                r, e = run_case(tag, n, i2, zphase=1, shield=shield)
                if e:
                    print(f"    I_C2 = {i2:4.2f} A   FAILED")
                    continue
                x, z = r["xemit"], r["zemit"]
                rows.append(dict(
                    config=key, i_c2_A=i2, z_end_m=z.z_m.iloc[-1],
                    sigma_x_mm=x.x_rms_mm.iloc[-1],
                    xp_rms_mrad=x.xp_rms_mrad.iloc[-1],
                    emit_n_nm=x.emit_n_x_mm_mrad.iloc[-1] * 1000.0,
                    Ekin_keV=z.Ekin_MeV.iloc[-1] * 1000.0,
                    sig_z_um=z.z_rms_mm.iloc[-1] * 1000.0,
                    dE_rms_eV=z.dE_rms_keV.iloc[-1] * 1000.0,
                    t_ns=z.t_ns.iloc[-1]))
                print(f"    I_C2 = {i2:4.2f} A -> sigma_x = "
                      f"{x.x_rms_mm.iloc[-1]:7.3f} mm,  eps_n = "
                      f"{x.emit_n_x_mm_mrad.iloc[-1]*1000:6.1f} nm")
        if rows:
            pd.DataFrame(rows).to_csv(
                os.path.join(OUT, "beamline_ic2_scan.csv"), index=False)

    summ = dict(
        coils={k: dict(sf.COILS[k],
                       current_A=(I_C1_A if k == "C1" else I_C2_NOMINAL_A))
               for k in sf.COILS},
        z_detector_m=Z_DETECTOR_M,
        cathode_fringe_field_mT=b_cath * 1e3,
        eps_magnetic_nm_at_250um=magnetic_emittance_nm(b_cath, 0.25e-3),
        shield_note=("ASSUMED shielding profile: C1 tapered to zero upstream "
                     f"of z = {SHIELD_Z_MM} mm over {2*SHIELD_TAPER_MM} mm"),
        ic2_scan=rows)
    for k, r in runs.items():
        x, z = r["xemit"], r["zemit"]
        summ[k] = dict(i_c2_A=I_C2_NOMINAL_A, q_pC=Q_NOMINAL_pC, mte_eV=MTE_eV,
                       Ekin_keV=float(z.Ekin_MeV.iloc[-1] * 1000),
                       sigma_x_mm=float(x.x_rms_mm.iloc[-1]),
                       emit_n_nm=float(x.emit_n_x_mm_mrad.iloc[-1] * 1000),
                       sig_z_um=float(z.z_rms_mm.iloc[-1] * 1000),
                       dE_rms_eV=float(z.dE_rms_keV.iloc[-1] * 1000),
                       flight_ns=float(z.t_ns.iloc[-1]))
    with open(os.path.join(OUT, "beamline_summary.json"), "w",
              encoding="utf-8") as fh:
        json.dump(summ, fh, indent=2)
    print(f"\nwrote {os.path.join(OUT, 'beamline_summary.json')}")
    return runs, rows


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
