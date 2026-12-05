"""
run_astra.py
============
Runs ASTRA on the FEMM field map: a real bunch, with space charge, emitted from
the curved copper cathode.

Beam parameters and where each one comes from
---------------------------------------------
=========================  =======================  ========================
quantity                   value                    source
=========================  =======================  ========================
laser wavelength           267 nm  (hv = 4.65 eV)   Pasmans PRAB 19, 103403
                                                    (2016) p. 5, PUBLISHED
Cu work function  phi_0    4.31 eV                  same paper (it quotes the
                                                    range 4.31-4.91 eV and
                                                    uses 4.31 in its numbers)
Schottky lowering          0.133 eV at 12.2 MV/m    computed here from
                                                    sqrt(e^3 E / 4 pi eps0)
effective work function    4.177 eV                 phi_0 - Schottky
excess energy              0.473 eV                 hv - phi_eff
MTE, Dowell-Schmerge       0.158 eV = excess/3      the model ASTRA's
                                                    'FD_300' implements
MTE actually assumed by    0.5 eV                   *"In our calculations and
the authors                                         simulations we assume
                                                    k_B T_b = 0.5 eV"* -- the
                                                    experimental thermal
                                                    emittance of a real
                                                    cathode is 2-3x theory
laser pulse length         100 fs rms               the value used in the
                                                    paper's own modelling
                                                    (its IR is 60 fs FWHM)
laser spot                 1 mm diameter,           DESIGN CHOICE: the spot 
                           flat-top on the          is matched to the 1 mm
                           cathode's central flat   machined flat
bunch charge               0.01 - 10 pC scanned;    0.1 pC is the design point
                           0.1 pC nominal           of the Eindhoven gun
=========================  =======================  ========================

The two MTE cases are both run, because they bracket what the cathode will
actually do:  'theory' uses the real photon energy and work function in
ASTRA's Fermi-Dirac model;  'measured' raises the excess energy so that
MTE = 0.5 eV, reproducing the assumption the paper's own simulations made.

    python -m uedgun.run_astra

ASTRA (DESY) is free for non-commercial use but not redistributable; put
``Astra.exe`` and ``generator.exe`` in ``astra/bin`` or point
``UEDGUN_ASTRA_BIN`` at them.  The deck writers and output parsers in this
module are pure Python and are covered by the test suite.
"""

from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np
import pandas as pd

from uedgun import paths

ASTRA_DIR = paths.ASTRA_DIR
BIN = paths.ASTRA_BIN
RUN = os.path.join(ASTRA_DIR, "run")
GEN = os.path.join(BIN, "generator.exe")
AST = os.path.join(BIN, "Astra.exe")


def field_table_peak(path, default=None):
    """Largest |Ez| [MV/m] in an ASTRA field table (column 2), or ``default``
    if the table does not exist yet."""
    if not os.path.isfile(path):
        return default
    a = np.loadtxt(path, comments="!", ndmin=2)
    return float(np.max(np.abs(a[:, 1])))


# ---- photoemission constants ---------------------------------------------
HV_EV = 4.65            # 267 nm
PHI0_EV = 4.31          # Cu work function used by Pasmans et al.
# peak on-axis field of the FEMM map at -100 kV, read from the exported table
# (12.1794 MV/m for the digitised geometry of the original study)
E_CATH_MVM = field_table_peak(os.path.join(ASTRA_DIR, "DCgun_Ez.dat"),
                              default=12.1794)
MC2_EV = 510998.95

SPOT_RADIUS_MM = 0.5    # the laser spot fills the 1 mm machined flat
SIG_CLOCK_NS = 1.0e-4   # 100 fs rms
R_CATHODE_M = 0.0239    # cathode dome radius
NPART = 10000
Z_STOP_M = 0.0456


def schottky_eV(E_MVm):
    """Work-function reduction sqrt(e^3 E / 4 pi eps0), in eV."""
    return 3.7947e-5 * np.sqrt(E_MVm * 1.0e6)


def gen_input(path, q_pC, mte_eV, sig_clock_ns=SIG_CLOCK_NS,
              spot_r_mm=SPOT_RADIUS_MM, npart=NPART, fname="dcgun.ini",
              transverse="flattop", sig_x_mm=0.025, c_sig=3.0):
    """ASTRA generator deck.  ASTRA's 'FD_300' distribution implements the
    Dowell-Schmerge model, for which MTE = (E_photon - phi_eff)/3, so an
    experimentally realistic MTE is imposed by raising E_photon accordingly.

    `transverse` selects the laser profile: 'flattop' is the uniform disc that
    fills the machined flat on this cathode (the case of interest here), while
    'gauss' with `sig_x_mm` reproduces the Gaussian spot Pasmans et al. used
    for their published GPT runs, so that those can be checked against.
    """
    phi_eff = PHI0_EV - schottky_eV(E_CATH_MVM)
    e_photon = phi_eff + 3.0 * mte_eV
    if transverse == "gauss":
        # C_sig cuts the Gaussian at that many sigma.  The Eindhoven thesis
        # uses "a Gaussian transverse profile with a standard deviation of
        # sigma_x = 50 um truncated at a radius of 50 um, corresponding to the
        # one-sigma point", i.e. c_sig = 1.0.
        prof = (f"  Dist_x='gauss', sig_x={sig_x_mm:.5f}, C_sig_x={c_sig:.2f}\n"
                f"  Dist_y='gauss', sig_y={sig_x_mm:.5f}, C_sig_y={c_sig:.2f}")
    else:
        prof = (f"  Dist_x='radial uniform', Lx={spot_r_mm:.4f}\n"
                f"  Dist_y='radial uniform', Ly={spot_r_mm:.4f}")
    txt = f"""&INPUT
  FNAME='{fname}'
  Add=FALSE, N_add=0
  IPart={npart}, Species='electrons'
  Probe=True, Noise_reduc=T
  Cathode=T
  Q_total={q_pC * 1e-3:.6E}
  Ref_zpos=0.0E0, Ref_clock=0.0E0, Ref_Ekin=0.0E0
  Dist_z='g', sig_clock={sig_clock_ns:.6E}, C_sig_clock=3.0
  Dist_pz='FD_300', phi_eff={phi_eff:.4f}, E_photon={e_photon:.4f}
{prof}
  R_cathode=0.0
/
"""
    open(path, "w", encoding="ascii", newline="\n").write(txt)
    return phi_eff, e_photon


def astra_input(path, run_no, maxE=E_CATH_MVM, zstop=Z_STOP_M, lspch=True,
                dist="dcgun.ini"):
    """NOTE ON THE FIELD SIGN.  ASTRA normalises the table by its ABSOLUTE
    maximum, so the sign of the table itself is discarded; the direction is
    set by the sign of MaxE.  For an electron gun accelerating towards +z
    MaxE must be NEGATIVE -- with a positive MaxE (either sign of table)
    ASTRA reports "particle travels backwards" and stops.  Verified by
    direct test: MaxE = -12.1794 MV/m puts the reference particle at
    z = 45.6 mm with p = 0.3348 MeV/c, i.e. 99.9 keV."""
    txt = f"""&NEWRUN
  Head='100 kV DC photogun, FEMM field map'
  RUN={run_no}
  Distribution='{dist}'
  TRACK_ALL=T
  Auto_Phase=F
  H_max=1.0E-3, H_min=0.0
  Max_step=2000000
/

&OUTPUT
  ZSTART=0.0, ZSTOP={zstop:.5f}
  Zemit=200, Zphase=1
  RefS=T, EmitS=T, PhaseS=T, TrackS=F
  CathodeS=T, LandFS=F
/

&CHARGE
  LSPCH={'T' if lspch else 'F'}
  Lmirror=T
  L_Curved_Cathode=F
  Nrad=32, Cell_var=2.0, Nlong_in=32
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
  LBfield=F
/
"""
    open(path, "w", encoding="ascii", newline="\n").write(txt)


def _run(exe, arg, cwd, timeout=3600):
    """Both programs end with "Press return to continue", so stdin must
    supply newlines; without them they exit with a Fortran end-of-file
    error (24) even though the run itself succeeded.  Success is therefore
    judged from the output files, never from the return code."""
    if not os.path.isfile(exe):
        raise RuntimeError(f"ASTRA executable '{exe}' not found; set "
                           f"UEDGUN_ASTRA_BIN or copy it into astra/bin")
    p = subprocess.run([exe, arg], cwd=cwd, capture_output=True,
                       text=True, timeout=timeout, input="\n" * 8)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def read_table(path, cols):
    if not os.path.isfile(path):
        return None
    a = []
    for line in open(path, encoding="latin-1"):
        t = line.split()
        if len(t) < len(cols):
            continue
        try:
            a.append([float(x) for x in t[:len(cols)]])
        except ValueError:
            continue
    return pd.DataFrame(a, columns=cols) if a else None


XEMIT = ["z_m", "t_ns", "x_avg_mm", "x_rms_mm", "xp_rms_mrad",
         "emit_n_x_mm_mrad", "xxp_mrad"]
ZEMIT = ["z_m", "t_ns", "Ekin_MeV", "z_rms_mm", "dE_rms_keV",
         "emit_n_z_keV_mm", "zzp"]


def one_case(tag, q_pC, mte_eV, run_no, lspch=True, **kw):
    os.makedirs(RUN, exist_ok=True)
    for f in ("DCgun_Ez.dat", "cathode_contour.dat"):
        shutil.copy(os.path.join(ASTRA_DIR, f), os.path.join(RUN, f))
    gpath = os.path.join(RUN, f"gen_{tag}.in")
    phi_eff, e_ph = gen_input(gpath, q_pC, mte_eV, fname=f"{tag}.ini", **kw)
    rc, out = _run(GEN, f"gen_{tag}.in", RUN)
    if not os.path.isfile(os.path.join(RUN, f"{tag}.ini")):
        return None, ("generator produced no distribution\n"
                      + out[-1500:])
    gen_log = out
    apath = os.path.join(RUN, f"{tag}.in")
    astra_input(apath, run_no, lspch=lspch, dist=f"{tag}.ini")
    rc, out = _run(AST, f"{tag}.in", RUN)
    xe = read_table(os.path.join(RUN, f"{tag}.Xemit.{run_no:03d}"), XEMIT)
    ze = read_table(os.path.join(RUN, f"{tag}.Zemit.{run_no:03d}"), ZEMIT)
    if xe is None or ze is None:
        return None, f"astra produced no emittance output (rc={rc})\n{out[-2500:]}"
    return dict(tag=tag, q_pC=q_pC, mte_eV=mte_eV, phi_eff=phi_eff,
                E_photon=e_ph, xemit=xe, zemit=ze, log=out,
                gen_log=gen_log), None


if __name__ == "__main__":
    print(f"phi_eff = {PHI0_EV:.3f} - {schottky_eV(E_CATH_MVM):.3f} = "
          f"{PHI0_EV - schottky_eV(E_CATH_MVM):.3f} eV  "
          f"(Schottky at {E_CATH_MVM:.2f} MV/m)")
    res, err = one_case("t01", 0.1, 0.5, 1)
    if err:
        print("FAILED:\n", err)
    else:
        xe, ze = res["xemit"], res["zemit"]
        print(xe.tail(3).to_string(index=False))
        print(ze.tail(3).to_string(index=False))
