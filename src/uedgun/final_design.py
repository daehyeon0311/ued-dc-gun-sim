"""
final_design.py
===============
The finished machine, drawn.

`ued_beamline.py` finds where the focusing coil should sit and how hard to
drive it.  This module takes that answer, runs it once more at full statistics
with phase-space snapshots along the way, and draws the result: the beamline
to scale with the beam envelope through it, and the spot as the detector would
actually record it at three planes.

    python -m uedgun.final_design            # uses the optimum from the design scan
    python -m uedgun.final_design 160 1.84   # or a coil position [mm] and current [A]
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from uedgun import astra_beamline as ab
from uedgun import beam_shape as bshape
from uedgun import run_astra as ra
from uedgun import solenoid_field as sf
from uedgun import ued_beamline as ub

OUT = ub.OUT
RUN = ra.RUN

PHOSPHOR = LinearSegmentedColormap.from_list(
    "phosphor", ["#05070a", "#0b2b1c", "#1b7a41", "#5fd07a", "#e8fff0"])
BLUE, RED, GREY, GREEN, ORANGE, PURPLE = ("#1f6fb4", "#c0392b", "#7f8c8d",
                                          "#1e8449", "#d68910", "#6a2d80")

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 220, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "axes.grid": True, "grid.alpha": 0.22, "legend.frameon": False,
    "legend.fontsize": 8.5, "lines.linewidth": 1.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_optimum():
    p = os.path.join(OUT, "coil_position_scan.csv")
    if not os.path.isfile(p):
        return None
    d = pd.read_csv(p)
    return d.loc[d.sigma_det_um.idxmin()]


def final_run(z_lens_mm, current_A, z_det_m=1.0, spot_mm=1.0, q_pC=0.1,
              npart=10000, zphase=20, tag="final", run_no=990):
    """One full-statistics run of the chosen design, with snapshots."""
    return ub.run_line(tag, run_no,
                       [ub.lens_spec("S1", z_lens_mm, current_A)],
                       z_det_m, q_pC=q_pC, mte_eV=ub.MTE_DEFAULT,
                       spot="flattop", spot_mm=spot_mm / 2.0,
                       npart=npart, zphase=zphase)


def spot_panel(ax, x, y, title, span=None, note=""):
    if span is None:
        span = 3.2 * max(np.std(x), np.std(y))
    h, _, _ = np.histogram2d(x, y, bins=110,
                             range=[[-span, span], [-span, span]])
    ax.imshow(h.T, origin="lower", extent=[-span, span, -span, span],
              cmap=PHOSPHOR, aspect="equal", interpolation="bilinear")
    ax.set_facecolor("#05070a")
    ax.grid(False)
    ax.set_xlabel("x  [mm]")
    ax.set_ylabel("y  [mm]")
    ax.set_title(title, loc="left", pad=7)
    ax.text(0.04, 0.96,
            f"$\\sigma_x$ = {np.std(x)*1e3:.0f} $\\mu$m\n"
            f"$\\sigma_y$ = {np.std(y)*1e3:.0f} $\\mu$m" +
            (f"\n{note}" if note else ""),
            transform=ax.transAxes, va="top", fontsize=8.2, color="#e8fff0")


def figure_final(res, z_lens_mm, current_A, z_det_m=1.0, z_sample_m=0.70,
                 spot_mm=1.0, tag="final", run_no=990):
    xe, ze = res["xemit"], res["zemit"]
    fig = plt.figure(figsize=(13.2, 9.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.35, 0.95, 1.25],
                          hspace=0.52, wspace=0.30)

    # ---------------- (a) the line, to scale, with the envelope ----------
    ax = fig.add_subplot(gs[0, :])
    z = xe.z_m.to_numpy() * 1000.0
    s = xe.x_rms_mm.to_numpy()
    ax.fill_between(z, -s, s, color=BLUE, alpha=0.25, lw=0)
    ax.plot(z, s, color=BLUE, lw=1.4)
    ax.plot(z, -s, color=BLUE, lw=1.4)
    top = max(s.max() * 1.45, 2.2)
    ax.set_ylim(-top, top)
    ax.set_xlim(-30, z_det_m * 1000.0 + 30)

    ax.plot([0, 0], [-top * 0.42, top * 0.42], color=RED, lw=5,
            solid_capstyle="butt")
    ax.annotate("cathode\n$-$100 kV", (0, -top * 0.46), ha="center", va="top",
                fontsize=8.2, color=RED)
    for sgn in (+1, -1):
        ax.plot([11.4, 11.4], [sgn * top * 0.14, sgn * top * 0.42],
                color="#333333", lw=5, solid_capstyle="butt")
    ax.annotate("anode 11.4 mm", (22, top * 0.44), ha="left", va="bottom",
                fontsize=8.0)

    c = ub.LENSES["S1"]
    for sgn in (+1, -1):
        ax.add_patch(plt.Rectangle(
            (z_lens_mm - c["length"] / 2.0, sgn * top * 0.34),
            c["length"], sgn * top * 0.30,
            facecolor=BLUE, alpha=0.30, edgecolor=BLUE, lw=1.2))
    ax.annotate(f"focusing coil\nz = {z_lens_mm:.0f} mm,  "
                f"I = {current_A:.2f} A", (z_lens_mm, -top * 0.70),
                ha="center", va="top", fontsize=8.2, color=BLUE)

    ax.plot([z_sample_m * 1000] * 2, [-top * 0.5, top * 0.5], color=PURPLE,
            lw=3)
    ax.annotate(f"sample\n{z_sample_m*100:.0f} cm",
                (z_sample_m * 1000, top * 0.54), ha="center", va="bottom",
                fontsize=8.2, color=PURPLE)
    ax.plot([z_det_m * 1000] * 2, [-top * 0.85, top * 0.85], color=GREEN,
            lw=4)
    ax.annotate(f"detector\n{z_det_m*100:.0f} cm",
                (z_det_m * 1000, -top * 0.90), ha="center", va="top",
                fontsize=8.2, color=GREEN)

    ax.set_xlabel("distance from the cathode  [mm]")
    ax.set_ylabel("beam envelope  $\\pm\\sigma_x$  [mm]")
    ax.set_title("(a)  the optimised line, drawn to scale, with the beam it "
                 "carries", loc="left", pad=9)

    # ---------------- (b) the three curves that matter ------------------
    b0 = fig.add_subplot(gs[1, 0])
    b0.plot(xe.z_m * 100, xe.x_rms_mm * 1e3, color=BLUE)
    b0.set_yscale("log")
    b0.set_ylabel("$\\sigma_x$  [$\\mu$m]")
    b0.set_xlabel("z  [cm]")
    b0.set_title("(b)  beam size", loc="left", pad=7)
    for zz, col in ((z_sample_m * 100, PURPLE), (z_det_m * 100, GREEN)):
        b0.axvline(zz, color=col, ls=":", lw=1.1)

    b1 = fig.add_subplot(gs[1, 1])
    g = 1.0 + ze.Ekin_MeV / 0.51099895
    v = np.sqrt(1.0 - 1.0 / g / g)
    b1.plot(ze.z_m * 100, ze.z_rms_mm * 1e-3 / (v * 2.99792458e8) * 1e12,
            color=RED)
    b1.set_yscale("log")
    b1.set_ylabel("$\\sigma_t$  [ps]")
    b1.set_xlabel("z  [cm]")
    b1.set_title("(c)  bunch duration", loc="left", pad=7)
    for zz, col in ((z_sample_m * 100, PURPLE), (z_det_m * 100, GREEN)):
        b1.axvline(zz, color=col, ls=":", lw=1.1)

    b2 = fig.add_subplot(gs[1, 2])
    b2.plot(xe.z_m * 100, xe.emit_n_x_mm_mrad * 1e3, color=ORANGE)
    b2.axhline(248.0, color=GREY, ls=":", lw=1.2)
    b2.annotate("thermal floor 248 nm", (xe.z_m.max() * 100, 248),
                xytext=(-5, 5), textcoords="offset points", ha="right",
                fontsize=7.8, color=GREY)
    b2.set_ylabel("$\\epsilon_{n,x}$  [nm rad]")
    b2.set_xlabel("z  [cm]")
    b2.set_title("(d)  emittance", loc="left", pad=7)

    # ---------------- (c) what the screen sees --------------------------
    ini = os.path.join(RUN, f"{tag}.ini")
    d0 = bshape.read_ini(ini) if os.path.isfile(ini) else None
    p_s = ab.snapshot(tag, run_no, z_sample_m)
    p_d = ab.snapshot(tag, run_no, z_det_m)
    bz_s = float(sf.bz_on_axis(z_sample_m * 1000.0,
                               ub.lens_spec("S1", z_lens_mm, current_A)))
    bz_d = float(sf.bz_on_axis(z_det_m * 1000.0,
                               ub.lens_spec("S1", z_lens_mm, current_A)))
    ds = ab.read_dist(p_s, bz_T=bz_s) if p_s else None
    dd = ab.read_dist(p_d, bz_T=bz_d) if p_d else None

    c0 = fig.add_subplot(gs[2, 0])
    if d0 is not None:
        spot_panel(c0, d0.x_mm, d0.y_mm, "(e)  on the cathode",
                   span=spot_mm * 0.62,
                   note=f"{spot_mm:.2f} mm flat-top")
    c1 = fig.add_subplot(gs[2, 1])
    if ds is not None:
        L = (ub.HBAR_OVER_MC * np.std(ds.x_mm) * 1e-3
             / (np.std(ds.x_mm) * 1e-3 * np.std(ds.xp_mrad) * 1e-3 + 1e-30))
        a = ub.at_z(xe, ze, z_sample_m)
        spot_panel(c1, ds.x_mm, ds.y_mm,
                   f"(f)  at the sample, {z_sample_m*100:.0f} cm",
                   note=f"$L_\\perp$ = {a['L_perp_nm']:.2f} nm\n"
                        f"$\\sigma_t$ = {a['sigma_t_ps']:.1f} ps")
    c2 = fig.add_subplot(gs[2, 2])
    if dd is not None:
        a = ub.at_z(xe, ze, z_det_m)
        spot_panel(c2, dd.x_mm, dd.y_mm,
                   f"(g)  on the detector, {z_det_m*100:.0f} cm",
                   note=f"$\\epsilon_n$ = {a['eps_n_nm']:.0f} nm rad")

    fig.suptitle("The finished design for this gun", y=0.985, fontsize=14,
                 fontweight="bold")
    fig.text(0.5, -0.012,
             f"ASTRA on the FEMM field map, 10,000 macroparticles, "
             f"{0.1:.1f} pC with space charge, {spot_mm:.0f} mm flat-top laser "
             f"spot on the machined flat.  One Eindhoven-geometry solenoid at "
             f"z = {z_lens_mm:.0f} mm, {current_A:.2f} A, set to focus on the "
             f"detector.\nThe coil position was chosen by scanning it and "
             f"re-optimising the current at each point; the current is "
             f"critical to about a percent.",
             ha="center", fontsize=8.3, color="#555555")
    p = os.path.join(OUT, "final_design.png")
    fig.savefig(p)
    plt.close(fig)
    print("wrote", p)


def main(z_lens_mm=None, current_A=None):
    if z_lens_mm is None:
        o = load_optimum()
        if o is None:
            print("no design scan yet -- run ued_beamline / opt_scan first")
            return 1
        z_lens_mm, current_A = float(o.z_lens_mm), float(o.current_A)
        print(f"optimum from the scan: coil at {z_lens_mm:.0f} mm, "
              f"{current_A:.3f} A")
    res, err = final_run(z_lens_mm, current_A)
    if err:
        print("FAILED:", err[:400])
        return 1
    a_s = ub.at_z(res["xemit"], res["zemit"], 0.70)
    a_d = ub.at_z(res["xemit"], res["zemit"], 1.00)
    print(f"  at the sample (70 cm): sigma_x = {a_s['sigma_x_um']:.0f} um, "
          f"L_perp = {a_s['L_perp_nm']:.2f} nm, "
          f"sigma_t = {a_s['sigma_t_ps']:.1f} ps")
    print(f"  on the detector (1 m): sigma_x = {a_d['sigma_x_um']:.0f} um, "
          f"eps_n = {a_d['eps_n_nm']:.0f} nm")
    json.dump(dict(z_lens_mm=z_lens_mm, current_A=current_A,
                   sample=a_s, detector=a_d),
              open(os.path.join(OUT, "final_design.json"), "w"), indent=2)
    figure_final(res, z_lens_mm, current_A)
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(main(float(a[0]) if len(a) > 0 else None,
                  float(a[1]) if len(a) > 1 else None))
