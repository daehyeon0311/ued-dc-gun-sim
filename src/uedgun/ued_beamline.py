"""
ued_beamline.py
===============
Where do you put the focusing coil?

Two things live here.  The first is a small library of magnetic lenses and
beamline layouts taken from the literature, so that the machinery can be
checked against something that was actually built.  The second is the design
question this project is really for: for *our* gun, with *our* laser spot,
where should a focusing solenoid go and how hard should it be driven?

--------------------------------------------------------------------------
The lenses
--------------------------------------------------------------------------
There is a trap in the sources.  Table 4.1 of the Eindhoven thesis lists
"rho_in / rho_out" of the three solenoids as 60.0/102.0, 60.0/91.8 and
58.4/91.6 mm, while Pasmans et al. give the same coils (same length, same
number of turns) as 30.0/51.0 and 30.0/45.9 mm.  Exactly a factor two: one of
the two is quoting diameters.

The thesis settles it, because it also prints Hall-probe measurements --
14.3, 13.1 and 8.9 mT per amp on axis -- and remarks that the measured value
near z = 0 runs "about 3% higher than the theoretical value".  Feeding the two
readings into the exact thick-solenoid formula:

    coil          radii used        calculated   x1.03    measured
    solenoid 1    30.0 / 51.0 mm    13.920 mT     14.34    14.3     +0.3%
    solenoid 1    60.0 / 102.0 mm    7.936 mT      8.17    14.3    -43%
    solenoid 2    30.0 / 45.9 mm    12.801 mT     13.18    13.1     +0.7%
    solenoid 2    60.0 / 91.8 mm     6.983 mT      7.19    13.1    -45%
    solenoid 3    29.2 / 45.8 mm     8.841 mT      9.11     8.9     +2.3%

so **Pasmans' radii are radii and the thesis table is quoting diameters**, and
the solenoid model used here is now checked against a Hall probe, not just
against its own algebra.  (Solenoid 3's turn count is quoted as 600 +/- 20, so
2.3% is inside its own uncertainty.)

--------------------------------------------------------------------------
The published layouts
--------------------------------------------------------------------------
`thesis_design` -- van Oudheusden thesis Sec. 3.3-3.4, the design that became
Phys. Rev. Lett. 105, 264801 (2010).  Verbatim: "a table-top UED setup ...
consisting of a DC photogun, two solenoidal magnetic lenses S1 and S2, and a
RF cavity.  **The bucking coil is to null the magnetic field at the cathode
surface.**"  Numbers, all quoted in Sec. 3.4:

    solenoid S1   z =  50 mm, on-axis 0.05 T   "to collimate the beam"
    solenoid S2   z = 334 mm, on-axis 0.03 T   sets the waist at the sample
    RF cavity     z = 430 mm, 3 GHz, E0 = 4 MV/m, 1 cm long,
                  phase 11 degrees off the zero crossing (decelerating)
    sample        z ~ 615 mm (read off the Fig. 3.1(b) inset)
    bunch         0.1 pC, Gaussian sigma_x = 50 um truncated at 1 sigma,
                  30 fs FWHM, isotropic 0.4 eV initial momentum
    gun           raised from 100 to 120 kV to pay for the rf deceleration

The bucking coil is worth noting here: this project found that the first coil,
taken as the bare winding the papers describe, puts 10 mT on the cathode and
nearly doubles the emittance.  The thesis design has a coil there precisely to
cancel it.  That is the answer to a question this project could only bracket.

`thesis_diffraction` -- the machine as actually run for single-shot diffraction
(Sec. 7.5).  Only the first solenoid focuses ("The second solenoid is not
used"), the sample sits at the beam waist, and a third solenoid images the
pattern onto the MCP.  Measured at the sample (Table 7.2):

    sigma_x = 440 +/- 20 um,  sigma_y = 300 +/- 20 um,
    L_perp  = 4 +/- 1 nm,  Q = 0.2 pC,  U_k = 90.0 keV

with a 54 um rms spot on the cathode and a stated thermal emittance of 40 nm.
That 40 nm pins the emission model: an isotropic 0.4 eV distribution has a
transverse MTE of (2/3) x 0.4 = 0.267 eV, and 54 um x sqrt(0.267/mc^2) =
39.0 nm.  So the thesis' "0.4 eV isotropic" is MTE = 0.267 eV here.

--------------------------------------------------------------------------
The design study
--------------------------------------------------------------------------
For a diffraction experiment with no lens after the sample, the beam has to be
focused *on the detector*: the width of a Bragg ring is then set by the size of
the direct beam there, not by how big the beam was at the sample.  That fixes
the coil current once its position is chosen, and leaves the position itself
free.  So the question "where should the coil go" has a real answer, and this
module finds it by tracking, not by a thin-lens estimate -- at 0.1 pC in a
100 keV pancake bunch, space charge is not a perturbation.

Reported at the optimum: the spot on the detector, the spot at the sample, the
transverse coherence length there, and the bunch duration.

    python -m uedgun.ued_beamline --check      # lens library vs the Hall probe
    python -m uedgun.ued_beamline --optimise   # the design scan (slow)
    python -m uedgun.ued_beamline --reference  # reproduce the published layouts
"""

from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np
import pandas as pd


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uedgun import astra_beamline as ab
from uedgun import run_astra as ra
from uedgun import solenoid_field as sf
from uedgun import solve_model as sm

OUT = os.path.join(sm.RESDIR, "ued_beamline")
RUN = ra.RUN
os.makedirs(OUT, exist_ok=True)

HBAR_OVER_MC = 3.8615926744e-13      # reduced Compton wavelength, m
MTE_DEFAULT = 0.5                    # eV; what Pasmans et al. assume
MC2_keV = 510.99895

# ------------------------------------------------------------------ lenses --
LENSES = {
    "S1": dict(r_in=30.0, r_out=51.0, length=51.7, turns=1055,
               measured_mT_per_A=14.3,
               note="Eindhoven solenoid 1; radii from Pasmans Sec. III D, "
                    "Hall probe from thesis Table 4.1"),
    "S2": dict(r_in=30.0, r_out=45.9, length=38.3, turns=859,
               measured_mT_per_A=13.1,
               note="Eindhoven solenoid 2"),
    "S3": dict(r_in=29.2, r_out=45.8, length=42.0, turns=600,
               measured_mT_per_A=8.9,
               note="Eindhoven solenoid 3, the post-sample imaging lens; "
                    "N = 600 +/- 20"),
}


def lens_spec(name, z_mm, current_A):
    d = dict(LENSES[name])
    d.update(z_centre=z_mm, current_A=current_A)
    return d


def peak_mT(name, current_A=1.0):
    return float(sf.bz_on_axis(0.0, lens_spec(name, 0.0, current_A))) * 1e3


def current_for_peak_T(name, b_T):
    """Coil current that gives a required on-axis peak field."""
    return b_T / (peak_mT(name, 1.0) * 1e-3)


def check_lenses():
    print("lens library against the thesis Hall-probe measurements")
    print(f"{'coil':6s} {'radii [mm]':>14s} {'calc [mT/A]':>12s} "
          f"{'x1.03':>8s} {'measured':>9s} {'diff':>8s}")
    for k, d in LENSES.items():
        b = peak_mT(k)
        m = d["measured_mT_per_A"]
        print(f"{k:6s} {d['r_in']:6.1f}/{d['r_out']:<7.1f} {b:12.3f} "
              f"{b*1.03:8.2f} {m:9.1f} {100*(b*1.03-m)/m:+7.2f}%")


# ------------------------------------------------------------------- runs --
def write_lens_table(spec, tag, slot, z_lo_mm, z_hi_mm, step_mm=0.5):
    z = np.arange(z_lo_mm, z_hi_mm + step_mm, step_mm)
    b = sf.bz_on_axis(z, spec, current_A=spec["current_A"])
    p = os.path.join(RUN, f"lens{slot}_{tag}.dat")
    with open(p, "w", encoding="ascii", newline="\n") as fh:
        for zz, bb in zip(z * 1e-3, b):
            fh.write(f"{zz: .8E} {bb: .8E}\n")
    return p


def deck(path, run_no, tag, n_lens, zstop, lspch=True, zphase=1,
         maxE=ra.E_CATH_MVM, nrad=32, nlong=32, zemit=None):
    sol = "\n".join(
        f"  File_Bfield({i})='lens{i}_{tag}.dat'\n"
        f"  S_pos({i})=0.0\n  S_noscale({i})=T\n  S_smooth({i})=0"
        for i in range(1, n_lens + 1))
    lb = "T" if n_lens else "F"
    ze = zemit if zemit else max(200, int(zstop * 1000))
    txt = f"""&NEWRUN
  Head='100 kV DC photogun + UED beamline'
  RUN={run_no}
  Distribution='{tag}.ini'
  TRACK_ALL=T
  Auto_Phase=F
  H_max=1.0E-3, H_min=0.0
  Max_step=4000000
/

&OUTPUT
  ZSTART=0.0, ZSTOP={zstop:.5f}
  Zemit={ze}, Zphase={zphase}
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
  LBfield={lb}
{sol}
/
"""
    open(path, "w", encoding="ascii", newline="\n").write(txt)


def run_line(tag, run_no, lenses, zstop_m, q_pC=0.1, mte_eV=0.5,
             spot="flattop", spot_mm=0.5, npart=10000, lspch=True,
             zphase=1, c_sig=3.0, hv_kV=100.0):
    """One ASTRA run of gun + an arbitrary set of solenoids.

    `lenses` is a list of specs from `lens_spec`.  `spot_mm` is the flat-top
    RADIUS for spot='flattop' and the rms sigma for spot='gauss'.
    """
    os.makedirs(RUN, exist_ok=True)
    shutil.copy(os.path.join(ra.ASTRA_DIR, "DCgun_Ez.dat"),
                os.path.join(RUN, "DCgun_Ez.dat"))
    lo = min([0.0] + [l["z_centre"] for l in lenses]) - 300.0
    hi = zstop_m * 1000.0 + 300.0
    for i, spec in enumerate(lenses, start=1):
        write_lens_table(spec, tag, i, lo, hi)

    gpath = os.path.join(RUN, f"gen_{tag}.in")
    kw = dict(npart=npart, fname=f"{tag}.ini")
    if spot == "gauss":
        kw.update(transverse="gauss", sig_x_mm=spot_mm, c_sig=c_sig)
    else:
        kw.update(transverse="flattop", spot_r_mm=spot_mm)
    ra.gen_input(gpath, q_pC, mte_eV, **kw)
    ra._run(ra.GEN, f"gen_{tag}.in", RUN)
    if not os.path.isfile(os.path.join(RUN, f"{tag}.ini")):
        return None, "generator produced no distribution"

    # the field map is scaled to the cathode field, which is proportional to
    # the applied voltage
    maxE = ra.E_CATH_MVM * hv_kV / 100.0
    apath = os.path.join(RUN, f"{tag}.in")
    deck(apath, run_no, tag, len(lenses), zstop_m, lspch=lspch, zphase=zphase,
         maxE=maxE)
    rc, out = ra._run(ra.AST, f"{tag}.in", RUN, timeout=7200)
    xe = ra.read_table(os.path.join(RUN, f"{tag}.Xemit.{run_no:03d}"), ra.XEMIT)
    ze = ra.read_table(os.path.join(RUN, f"{tag}.Zemit.{run_no:03d}"), ra.ZEMIT)
    if xe is None or ze is None:
        return None, f"no output (rc={rc})\n{out[-2000:]}"
    return dict(tag=tag, run_no=run_no, xemit=xe, zemit=ze), None


# --------------------------------------------------------------- analysis --
def envelope_waist(xe, z_after_m, z_max_m):
    """Waist of the beam downstream of the lens.

    Returns (z, sigma, edge) where `edge` is 'before' if the minimum sits at
    the start of the search window (the beam is already diverging, so the real
    waist is upstream), 'after' if it sits at the end (the beam is still
    converging, so the waist is beyond the tracked range), and '' otherwise.
    """
    d = xe[(xe.z_m > z_after_m) & (xe.z_m <= z_max_m)]
    if len(d) < 3:
        return None, None, "short"
    i = d.x_rms_mm.idxmin()
    edge = ""
    if i <= d.index[1]:
        edge = "before"
    elif i >= d.index[-2]:
        edge = "after"
    return float(d.z_m[i]), float(d.x_rms_mm[i]), edge


def at_z(xe, ze, z_m):
    """Beam parameters on one plane, including the transverse coherence length.

    L_perp = (hbar / m c) * sigma_x / eps_n  -- the same definition the
    Eindhoven group uses: their Table 7.2 quotes sigma_x = 440 um and
    L_perp = 4 nm, which back out to eps_n = 42 nm against their stated 40 nm
    thermal emittance.
    """
    i = int(np.argmin(np.abs(xe.z_m.to_numpy() - z_m)))
    j = int(np.argmin(np.abs(ze.z_m.to_numpy() - z_m)))
    x, z = xe.iloc[i], ze.iloc[j]
    g = 1.0 + z.Ekin_MeV / 0.51099895
    beta = np.sqrt(1.0 - 1.0 / g / g)
    eps_n_m = x.emit_n_x_mm_mrad * 1e-6                # mm mrad -> m rad
    sig_x_m = x.x_rms_mm * 1e-3
    L = HBAR_OVER_MC * sig_x_m / eps_n_m if eps_n_m > 0 else np.nan
    return dict(z_m=float(x.z_m),
                sigma_x_um=float(x.x_rms_mm * 1e3),
                xp_rms_mrad=float(x.xp_rms_mrad),
                eps_n_nm=float(x.emit_n_x_mm_mrad * 1e3),
                Ekin_keV=float(z.Ekin_MeV * 1e3),
                sigma_t_ps=float(z.z_rms_mm * 1e-3 / (beta * 2.99792458e8) * 1e12),
                dE_rms_eV=float(z.dE_rms_keV * 1e3),
                L_perp_nm=float(L * 1e9))


def waist_of(xe, z_lens_mm, z_max_m, back_mm=30.0):
    """Waist position and size downstream of the lens, or None if there is none.

    The search window deliberately starts BEFORE the lens.  Then the shape of
    sigma(z) says unambiguously what the lens is doing: a lens too weak to
    focus leaves sigma rising monotonically, so the minimum sits at the window
    start; a lens strong enough to focus puts the minimum in the interior; and
    a lens so weak that the focus is past the tracked range puts it at the end.
    The first and last cases both mean "not focused yet", which makes the waist
    position a monotonically decreasing function of B with no ambiguity, and
    that is what lets a bisection work.
    """
    z0 = max(z_lens_mm - back_mm, 5.0) * 1e-3
    d = xe[(xe.z_m >= z0) & (xe.z_m <= z_max_m)]
    if len(d) < 5:
        return None
    i = d.x_rms_mm.idxmin()
    if i <= d.index[1] or i >= d.index[-2]:
        return None                      # not focused inside the window
    return float(d.z_m[i]), float(d.x_rms_mm[i])


def focus_at(z_lens_mm, z_target_m, lens="S1", tag="fa", run_no=800,
             b_min=0.002, b_max=0.22, nbisect=13, polish=4, verbose=False,
             **kw):
    """Coil current that puts the beam waist on the target plane.

    Bisection on the peak field, using the waist position as the monotone
    quantity: a stronger lens always focuses earlier.  Minimising
    sigma(z_target) directly, which is the obvious thing to do, does NOT work
    here -- that function has several local minima (an over-focused beam makes
    a tight crossover, space charge blows it apart, and the re-expanded beam
    can be small again at the target by accident) and a ladder search lands on
    the wrong one.  The waist position has no such trap.

    A short polish afterwards minimises sigma(z_target) locally, which moves
    the answer by less than a percent but removes the bisection residual.
    """
    zstop = z_target_m + 0.08
    n = [0]
    seen = {}

    def probe(b):
        b = float(b)
        if b in seen:
            return seen[b]
        n[0] += 1
        cur = current_for_peak_T(lens, b)
        r, e = run_line(f"{tag}{n[0]}", run_no + (n[0] % 180),
                        [lens_spec(lens, z_lens_mm, cur)], zstop, **kw)
        if e:
            return None
        xe = r["xemit"]
        w = waist_of(xe, z_lens_mm, zstop)
        i = int(np.argmin(np.abs(xe.z_m.to_numpy() - z_target_m)))
        s = float(xe.x_rms_mm.iloc[i])
        seen[b] = dict(B_T=b, current_A=cur, z_waist=w[0] if w else None,
                       sigma_waist=w[1] if w else None,
                       sigma_target=s, result=r)
        if verbose:
            zw = f"{w[0]*100:6.1f} cm" if w else "  none  "
            print(f"      B = {b*1e3:7.3f} mT  I = {cur:6.3f} A  "
                  f"waist {zw}  sigma(target) = {s*1e3:9.1f} um")
        return seen[b]

    hi = probe(b_max)
    if hi is None:
        return None, "strong-end probe failed"
    if hi["z_waist"] is None or hi["z_waist"] > z_target_m:
        return None, (f"{b_max*1e3:.0f} mT still cannot focus at "
                      f"{z_target_m:.2f} m with the lens at {z_lens_mm:.0f} mm")
    lo = probe(b_min)
    if lo is None:
        return None, "weak-end probe failed"
    if lo["z_waist"] is not None and lo["z_waist"] < z_target_m:
        return None, f"{b_min*1e3:.1f} mT already focuses too early"

    a, c = b_min, b_max
    for _ in range(nbisect):
        mid = 0.5 * (a + c)
        m = probe(mid)
        if m is None:
            return None, "probe failed during bisection"
        if m["z_waist"] is None or m["z_waist"] > z_target_m:
            a = mid                       # not focused yet: go stronger
        else:
            c = mid
    b = 0.5 * (a + c)
    probe(b)

    # local polish on the quantity we actually care about
    step = (c - a) if (c - a) > 0 else 1e-4
    for _ in range(polish):
        for bb in (b - step, b + step):
            if bb > 0:
                probe(bb)
        cand = {k: v for k, v in seen.items() if abs(k - b) <= 3.0 * step}
        b = min(cand.values(), key=lambda v: v["sigma_target"])["B_T"]
        step *= 0.5

    best = min((v for k, v in seen.items()),
               key=lambda v: v["sigma_target"])
    return dict(z_lens_mm=z_lens_mm, B_T=best["B_T"],
                current_A=best["current_A"],
                z_waist_m=best["z_waist"],
                sigma_target_um=best["sigma_target"] * 1e3,
                n_runs=n[0], result=best["result"]), None


# ------------------------------------------------------------ the study --
Z_LENS_SCAN_MM = (50.0, 70.0, 100.0, 130.0, 160.0, 200.0, 250.0, 320.0,
                  400.0, 500.0)
SPOT_DIAMETERS_MM = (0.1, 0.25, 0.5, 1.0)
DETECTOR_M = (0.5, 1.0, 1.5)
CAMERA_LENGTH_M = 0.30          # sample-to-detector; sets the pattern radius
NOMINAL_SPOT_MM = 1.0           # the machined flat on this cathode
NOMINAL_DET_M = 1.0
NPART_SEARCH = 2000
NPART_FINAL = 10000


def fom(res, z_det_m, z_sample_m, coil_z_mm=None):
    """The numbers a diffraction experiment is actually judged on."""
    xe, ze = res["xemit"], res["zemit"]
    det = at_z(xe, ze, z_det_m)
    smp = at_z(xe, ze, z_sample_m)
    d = dict(
        sigma_det_um=det["sigma_x_um"],
        sigma_sample_um=smp["sigma_x_um"],
        L_perp_sample_nm=smp["L_perp_nm"],
        eps_n_nm=smp["eps_n_nm"],
        sigma_t_sample_ps=smp["sigma_t_ps"],
        dE_sample_eV=smp["dE_rms_eV"],
        Ekin_keV=smp["Ekin_keV"])
    if coil_z_mm is not None:
        d["B_cathode_mT"] = np.nan      # filled in by the caller
    return d


def cathode_fringe_mT(z_lens_mm, b_peak_T, lens="S1"):
    """On-axis field the coil leaves on the cathode.  A magnetised cathode
    adds eps_n = e B sigma_x^2 / (2 m c); the Eindhoven design cancels it with
    a bucking coil, which this project can only note, not model."""
    cur = current_for_peak_T(lens, b_peak_T)
    return float(sf.bz_on_axis(0.0, lens_spec(lens, z_lens_mm, cur))) * 1e3


def eps_magnetic_nm(b_T, sigma_x_m):
    e, m, c = 1.602176634e-19, 9.1093837015e-31, 2.99792458e8
    return e * b_T * sigma_x_m ** 2 / (2.0 * m * c) * 1e9


def scan_positions(z_det_m=NOMINAL_DET_M, spot_mm=NOMINAL_SPOT_MM,
                   positions=Z_LENS_SCAN_MM, q_pC=0.1, mte_eV=0.5,
                   npart=NPART_SEARCH, tag="ps", run_no=200, verbose=True):
    z_s = z_det_m - CAMERA_LENGTH_M
    rows = []
    for k, z in enumerate(positions):
        f, e = focus_at(z, z_det_m, tag=f"{tag}{k}", run_no=run_no,
                        npart=npart, q_pC=q_pC, mte_eV=mte_eV,
                        spot="flattop", spot_mm=spot_mm / 2.0)
        if e:
            if verbose:
                print(f"  lens at {z:5.0f} mm: FAILED {e[:110]}")
            continue
        d = fom(f["result"], z_det_m, z_s)
        bc = cathode_fringe_mT(z, f["B_T"])
        d.update(z_lens_mm=z, B_T=f["B_T"], current_A=f["current_A"],
                 B_cathode_mT=bc,
                 eps_mag_nm=eps_magnetic_nm(bc * 1e-3, spot_mm / 4.0 * 1e-3),
                 z_det_m=z_det_m, z_sample_m=z_s, spot_mm=spot_mm,
                 q_pC=q_pC, n_runs=f["n_runs"])
        rows.append(d)
        if verbose:
            print(f"  lens at {z:5.0f} mm: I = {f['current_A']:5.2f} A "
                  f"({f['B_T']*1e3:5.1f} mT) -> spot on detector "
                  f"{d['sigma_det_um']:7.1f} um, at sample "
                  f"{d['sigma_sample_um']:7.1f} um, "
                  f"eps_n {d['eps_n_nm']:6.1f} nm, L_perp "
                  f"{d['L_perp_sample_nm']:5.2f} nm, "
                  f"B(cathode) {bc:5.2f} mT")
    return pd.DataFrame(rows)


# ------------------------------------------------------- published layouts --
LAYOUTS = {
    "thesis_design": dict(
        source="van Oudheusden thesis (2010) Sec. 3.3-3.4; the design behind "
               "Phys. Rev. Lett. 105, 264801 (2010)",
        hv_kV=120.0, q_pC=0.1, mte_eV=0.4 * 2.0 / 3.0,
        spot="gauss", spot_mm=0.050, c_sig=1.0,
        lenses=[("S1", 50.0, 0.05), ("S2", 334.0, 0.03)],
        z_stop_m=0.70, z_sample_m=0.615,
        note="an rf compression cavity sits at z = 430 mm in the real design "
             "(3 GHz, 4 MV/m, 11 deg off the zero crossing); it is NOT "
             "modelled here, so the bunch duration below is the uncompressed "
             "one and is expected to be picoseconds, not the design's <30 fs. "
             "A bucking coil nulls the field on the cathode.",
    ),
    "thesis_diffraction": dict(
        source="van Oudheusden thesis (2010) Sec. 7.5, the single-shot gold "
               "diffraction experiment; measured values in Table 7.2",
        hv_kV=90.0, q_pC=0.2, mte_eV=0.4 * 2.0 / 3.0,
        spot="gauss", spot_mm=0.054, c_sig=3.0,
        lenses=[("S1", 50.0, None)],
        z_stop_m=0.70, z_sample_m=None,
        measured=dict(sigma_x_um=440, sigma_x_err_um=20, L_perp_nm=4.0,
                      L_perp_err_nm=1.0, eps_n_th_nm=40.0),
        note="'The second solenoid is not used.'  The first solenoid is set so "
             "that the waist lands on the screen, and the sample is then moved "
             "to the waist, so the lens current is a free parameter here and "
             "is chosen to put the waist where the measured spot size matches.",
    ),
}


def run_layout(name, tag=None, run_no=900, npart=NPART_FINAL, zphase=1):
    """Track one of the published layouts."""
    L = LAYOUTS[name]
    tag = tag or name[:8]
    lenses = [lens_spec(n, z, current_for_peak_T(n, b))
              for (n, z, b) in L["lenses"] if b is not None]
    kw = dict(q_pC=L["q_pC"], mte_eV=L["mte_eV"], spot=L["spot"],
              spot_mm=L["spot_mm"], npart=npart, hv_kV=L["hv_kV"],
              zphase=zphase)
    if L["spot"] == "gauss":
        kw["c_sig"] = L.get("c_sig", 3.0)
    return run_line(tag, run_no, lenses, L["z_stop_m"], **kw)


# ----------------------------------------------------------------- figures --
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 220, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "axes.grid": True, "grid.alpha": 0.22, "legend.frameon": False,
    "legend.fontsize": 8.5, "lines.linewidth": 1.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.spines.top": False,
    "axes.spines.right": False,
})
BLUE, RED, GREY, GREEN, ORANGE = ("#1f6fb4", "#c0392b", "#7f8c8d", "#1e8449",
                                  "#d68910")


def figure_design(dpos, dspot=None, ddet=None):
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.0),
                             gridspec_kw=dict(wspace=0.28, hspace=0.34))
    (a0, a1), (a2, a3) = axes

    # (a) the answer: spot on the detector against coil position
    d = dpos.sort_values("z_lens_mm")
    a0.plot(d.z_lens_mm, d.sigma_det_um, "o-", color=RED, label="on the detector")
    a0.plot(d.z_lens_mm, d.sigma_sample_um, "s--", color=BLUE,
            label="at the sample (0.30 m upstream)")
    i = d.sigma_det_um.idxmin()
    a0.plot([d.z_lens_mm[i]], [d.sigma_det_um[i]], "*", ms=16, color=GREEN,
            zorder=5)
    a0.annotate(f"best: {d.z_lens_mm[i]:.0f} mm\n{d.sigma_det_um[i]:.0f} "
                f"$\\mu$m at {d.current_A[i]:.2f} A",
                (d.z_lens_mm[i], d.sigma_det_um[i]), xytext=(10, 18),
                textcoords="offset points", fontsize=8.5, color=GREEN)
    a0.set_yscale("log")
    a0.set_xlabel("coil centre position  z  [mm]")
    a0.set_ylabel("rms beam size  $\\sigma_x$  [$\\mu$m]")
    a0.set_title("(a)  where to put the coil", loc="left", pad=8)
    a0.legend()

    # (b) the current it needs, and the field on the cathode
    a1.plot(d.z_lens_mm, d.current_A, "o-", color=RED, label="coil current")
    a1.set_xlabel("coil centre position  z  [mm]")
    a1.set_ylabel("optimum coil current  [A]", color=RED)
    a1.tick_params(axis="y", labelcolor=RED)
    tw = a1.twinx()
    tw.plot(d.z_lens_mm, d.B_cathode_mT, "s--", color=BLUE)
    tw.set_ylabel("stray field on the cathode  [mT]", color=BLUE)
    tw.tick_params(axis="y", labelcolor=BLUE)
    tw.set_yscale("log"); tw.grid(False)
    a1.set_title("(b)  what it costs to put the coil close", loc="left", pad=8)

    # (c) emittance, and how much of it the magnetised cathode is
    a2.plot(d.z_lens_mm, d.eps_n_nm, "o-", color=RED, label="ASTRA, at the sample")
    a2.plot(d.z_lens_mm, np.hypot(248.0, d.eps_mag_nm), "--", color=GREY,
            label=r"$\sqrt{\epsilon_{th}^2+\epsilon_{mag}^2}$, analytic")
    a2.axhline(248.0, color=GREEN, ls=":", lw=1.2)
    a2.annotate("thermal limit for a 1 mm spot, 248 nm", (d.z_lens_mm.max(), 248),
                xytext=(-6, 6), textcoords="offset points", ha="right",
                fontsize=8, color=GREEN)
    a2.set_xlabel("coil centre position  z  [mm]")
    a2.set_ylabel("$\\epsilon_{n,x}$ at the sample  [nm rad]")
    a2.set_yscale("log")
    a2.annotate("too close:" + chr(10) + "the coil magnetises" + chr(10) +
                "the cathode", (55, 700), fontsize=8.2, color=GREY,
                va="top")
    a2.annotate("too far:" + chr(10) + "the beam fills the lens" + chr(10) +
                "and aberration destroys" + chr(10) + "the emittance",
                (250, 2900), fontsize=8.2, color=GREY, va="top")
    a2.set_title("(c)  emittance: two ways to lose it", loc="left", pad=8)
    a2.legend(fontsize=8)

    # (d) what the laser spot buys
    if dspot is not None and len(dspot):
        s = dspot.sort_values("spot_mm")
        a3.plot(s.spot_mm, s.L_perp_sample_nm, "o-", color=RED,
                label="ASTRA, coil re-optimised")
        a3.axhline(2.0, color=GREY, ls=":", lw=1.2)
        a3.annotate("2 nm: a workable floor for simple crystals",
                    (s.spot_mm.max(), 2.0), xytext=(-6, 6),
                    textcoords="offset points", ha="right", fontsize=8,
                    color=GREY)
        a3.axvline(1.0, color=GREEN, ls=":", lw=1.2)
        a3.annotate("the 1 mm machined flat", (1.0, a3.get_ylim()[1]),
                    xytext=(-6, -14), textcoords="offset points", ha="right",
                    fontsize=8, color=GREEN)
        a3.set_xlabel("laser spot diameter on the cathode  [mm]")
        a3.set_ylabel("transverse coherence length at the sample  [nm]")
        a3.set_title("(d)  coherence is set by the laser, not by the coil",
                     loc="left", pad=8)
        a3.legend(fontsize=8)
    else:
        a3.axis("off")

    fig.suptitle("Designing the focusing optics for this gun", y=0.985,
                 fontsize=13.5, fontweight="bold")
    fig.text(0.5, -0.02,
             "ASTRA on the FEMM field map, 0.1 pC with space charge, "
             "detector at 1.0 m, sample 0.30 m upstream of it.  Coil geometry "
             "is the Eindhoven solenoid 1,\nwhose field model is checked "
             "against that group's Hall-probe measurement to 0.3 %.  At each "
             "coil position the current is re-optimised to minimise the spot "
             "on the detector.",
             ha="center", fontsize=8.3, color="#555555")
    p = os.path.join(OUT, "coil_design.png")
    fig.savefig(p); plt.close(fig)
    print("wrote", p)


def figure_layout_and_fringe():
    """The published layout drawn to scale, and the coil-placement rule that
    follows from the stray field it leaves on the cathode."""
    fig = plt.figure(figsize=(12.6, 7.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.25], hspace=0.42,
                          wspace=0.26)
    ax = fig.add_subplot(gs[0, :])

    # ---- (a) the Eindhoven layout, to scale -------------------------------
    L = LAYOUTS["thesis_design"]
    ax.set_xlim(-45, 700); ax.set_ylim(-1.75, 1.45)
    ax.axhline(0, color="#bbbbbb", lw=1.0, ls=(0, (6, 4)))
    ax.plot([0, 0], [-0.55, 0.55], color="#c0392b", lw=5, solid_capstyle="butt")
    ax.annotate("cathode\n$-$100 kV", (0, -0.62), ha="center", va="top",
                fontsize=8.4, color="#c0392b")
    ax.plot([11.4, 11.4], [-0.55, -0.16], color="#333333", lw=5,
            solid_capstyle="butt")
    ax.plot([11.4, 11.4], [0.16, 0.55], color="#333333", lw=5,
            solid_capstyle="butt")
    ax.annotate("anode, 11.4 mm", (18, 0.58), ha="left", va="bottom",
                fontsize=8.2)
    ax.annotate("a bucking coil at the cathode nulls the stray field there",
                (-45, 1.40), ha="left", va="top", fontsize=8.2,
                color="#1e8449")

    for (name, z, b) in L["lenses"]:
        c = LENSES[name]
        for s in (+1, -1):
            ax.add_patch(plt.Rectangle(
                (z - c["length"] / 2.0, s * c["r_in"] / 60.0),
                c["length"], s * (c["r_out"] - c["r_in"]) / 60.0,
                facecolor="#1f6fb4", alpha=0.30, edgecolor="#1f6fb4", lw=1.2))
        ax.annotate(f"{name}   z = {z:.0f} mm,  {b*1e3:.0f} mT", (z, -1.70),
                    ha="center", va="bottom", fontsize=8.2, color="#1f6fb4")
    ax.add_patch(plt.Rectangle((425, -0.62), 10, 1.24, facecolor="#d68910",
                               alpha=0.35, edgecolor="#d68910", lw=1.2))
    ax.annotate("rf cavity   z = 430 mm\n3 GHz, 4 MV/m, 1 cm long", (430, 0.68),
                ha="center", va="bottom", fontsize=8.2, color="#a1690b")
    ax.plot([615, 615], [-0.45, 0.45], color="#6a2d80", lw=3)
    ax.annotate("sample  $\\approx$ 615 mm", (615, -0.52), ha="center",
                va="top", fontsize=8.2, color="#6a2d80")
    ax.set_xlabel("distance from the cathode  [mm]")
    ax.set_yticks([])
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.grid(False)
    ax.set_title("(a)  the published table-top setup, drawn to scale "
                 "(van Oudheusden thesis Sec. 3.3-3.4)", loc="left", pad=9)

    # ---- (b) stray field on the cathode ----------------------------------
    a1 = fig.add_subplot(gs[1, 0])
    z = np.linspace(40, 500, 400)
    for b_pk, col in ((0.02, "#1f6fb4"), (0.03, "#c0392b"), (0.05, "#d68910")):
        f = np.array([cathode_fringe_mT(zz, b_pk) for zz in z])
        a1.plot(z, f, color=col, label=f"coil peak {b_pk*1e3:.0f} mT")
    a1.set_yscale("log")
    a1.set_xlabel("coil centre position  z  [mm]")
    a1.set_ylabel("stray field on the cathode  [mT]")
    a1.set_title("(b)  what the coil leaves on the cathode", loc="left", pad=8)
    a1.legend(fontsize=8)

    # ---- (c) what that costs in emittance --------------------------------
    a2 = fig.add_subplot(gs[1, 1])
    sig = 0.25e-3                       # rms of a 1 mm flat-top spot
    for b_pk, col in ((0.02, "#1f6fb4"), (0.03, "#c0392b"), (0.05, "#d68910")):
        f = np.array([cathode_fringe_mT(zz, b_pk) for zz in z])
        em = eps_magnetic_nm(f * 1e-3, sig)
        a2.plot(z, np.hypot(248.0, em), color=col,
                label=f"coil peak {b_pk*1e3:.0f} mT")
    a2.axhline(248.0, color="#1e8449", ls=":", lw=1.3)
    a2.annotate("thermal floor for a 1 mm spot, 248 nm", (500, 248),
                xytext=(-6, 6), textcoords="offset points", ha="right",
                fontsize=8, color="#1e8449")
    a2.axvline(120.0, color="#7f8c8d", ls="--", lw=1.1)
    a2.annotate("120 mm", (120, a2.get_ylim()[1]), xytext=(5, -12),
                textcoords="offset points", fontsize=8, color="#7f8c8d")
    a2.set_xlabel("coil centre position  z  [mm]")
    a2.set_ylabel("$\\epsilon_{n}$ including the magnetised cathode  [nm rad]")
    a2.set_title("(c)  and what that costs", loc="left", pad=8)
    a2.legend(fontsize=8)

    fig.suptitle("The reference setup, and where a focusing coil may sit",
                 y=0.99, fontsize=13.5, fontweight="bold")
    fig.text(0.5, -0.01,
             "A coil placed close to the gun magnetises the cathode, and the "
             "canonical angular momentum that follows appears as emittance, "
             "$\\epsilon_n = eB\\sigma_x^2/2mc$.\nThe published design cancels "
             "it with a bucking coil; without one, the coil has to sit beyond "
             "about 120 mm.  Coil geometry: Eindhoven solenoid 1.",
             ha="center", fontsize=8.3, color="#555555")
    p = os.path.join(OUT, "layout_and_fringe.png")
    fig.savefig(p); plt.close(fig)
    print("wrote", p)
