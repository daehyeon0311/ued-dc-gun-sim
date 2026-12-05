"""
beam_shape.py
=============
What the bunch actually looks like -- not a summary number.

`astra_beamline.py` writes ASTRA phase-space snapshots along the line
(`&OUTPUT Zphase`).  Each is the full six-dimensional state of 10,000
macroparticles.  This module reads them and draws the beam:

* the transverse spot, as the MCP would record it
* trace space x-x', whose area is the emittance the other plots quote
* the longitudinal phase space t-E, whose width is the arrival-time spread
  that limits an ultrafast diffraction experiment
* the temporal current profile

Three planes are shown: the cathode (the generator's own distribution), the
gun exit, and the detector at 1.7 m.

    python -m uedgun.beam_shape
"""

from __future__ import annotations

import glob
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
from uedgun import solenoid_field as sf
from uedgun import solve_model as sm

OUT = os.path.join(sm.RESDIR, "astra")
RUN = ab.RUN
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 220, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 10.0, "axes.labelsize": 9.5,
    "axes.grid": False, "legend.frameon": False, "legend.fontsize": 8.5,
    "lines.linewidth": 1.7, "axes.axisbelow": True,
    "figure.facecolor": "white",
})
BLUE, RED, GREY, GREEN, ORANGE = ("#1f6fb4", "#c0392b", "#7f8c8d", "#1e8449",
                                  "#d68910")

# a phosphor-screen palette: black -> deep green -> white, which is roughly
# what a P43 screen behind an MCP looks like on camera
PHOSPHOR = LinearSegmentedColormap.from_list(
    "phosphor", ["#05070a", "#0b2b1c", "#1b7a41", "#5fd07a", "#e8fff0"])


def read_ini(path):
    """The generator's cathode distribution.  Particles waiting to be emitted
    carry a negative status flag, so the usual 'drop the lost ones' rule must
    not be applied here."""
    a = np.loadtxt(path)
    df = pd.DataFrame(a, columns=ab.DIST_COLS)
    ref = df.iloc[0].copy()
    df.loc[df.index[1:], "clock_ns"] += ref["clock_ns"]
    df["x_mm"] = df.x_m * 1e3
    df["y_mm"] = df.y_m * 1e3
    df["r_mm"] = np.hypot(df.x_mm, df.y_mm)
    df["t_emit_ps"] = (df.clock_ns - df.clock_ns.mean()) * 1e3
    df["Ekin_eV"] = (df.px_eV ** 2 + df.py_eV ** 2 + df.pz_eV ** 2) \
        / (2.0 * 510998.95)
    return df


def spot_panel(ax, x, y, nbin=110, span=None, cmap=PHOSPHOR, label=""):
    if span is None:
        span = 3.2 * max(np.std(x), np.std(y))
    h, xe, ye = np.histogram2d(x, y, bins=nbin,
                               range=[[-span, span], [-span, span]])
    ax.imshow(h.T, origin="lower", extent=[-span, span, -span, span],
              cmap=cmap, aspect="equal", interpolation="bilinear")
    ax.set_facecolor("#05070a")
    ax.set_xlabel("x  [mm]")
    ax.set_ylabel("y  [mm]")
    sx, sy = np.std(x), np.std(y)
    ax.text(0.035, 0.965,
            f"$\\sigma_x$ = {sx:.3f} mm\n$\\sigma_y$ = {sy:.3f} mm",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.4,
            color="#e8fff0")
    if label:
        ax.text(0.965, 0.035, label, transform=ax.transAxes, va="bottom",
                ha="right", fontsize=8.4, color="#9fe0b4")
    return sx, sy


def cloud(ax, x, y, nbin=90, cmap="magma"):
    h, xe, ye = np.histogram2d(x, y, bins=nbin)
    ax.pcolormesh(xe, ye, h.T, cmap=cmap, shading="auto")
    ax.set_facecolor(plt.get_cmap(cmap)(0.0))


# --------------------------------------------------------------- figure 1 --
def figure_beam_shape(tag="bl_bare", run_no=100):
    ini = os.path.join(RUN, f"{tag}.ini")
    if not os.path.isfile(ini):
        print("no cathode distribution for", tag)
        return
    d0 = read_ini(ini)
    p_gun = ab.snapshot(tag, run_no, 0.05)
    p_det = ab.snapshot(tag, run_no, ab.Z_DETECTOR_M)
    def bz(z_m):
        """On-axis Bz at a snapshot plane, so the Larmor rotation can be taken
        out of the trace-space plots (see read_dist)."""
        return float(sum(sf.bz_on_axis(z_m * 1000.0, sf.COILS[k],
                                       current_A=cur)
                         for k, cur in (("C1", ab.I_C1_A),
                                        ("C2", ab.I_C2_NOMINAL_A))))

    d1 = ab.read_dist(p_gun, bz_T=bz(0.05)) if p_gun else None
    d2 = ab.read_dist(p_det, bz_T=bz(ab.Z_DETECTOR_M)) if p_det else None
    if d1 is None or d2 is None:
        print("missing snapshots:", p_gun, p_det)
        return

    fig, axes = plt.subplots(3, 3, figsize=(12.4, 11.2),
                             gridspec_kw=dict(wspace=0.34, hspace=0.34))

    # ---- column 1: the transverse spot -------------------------------
    spot_panel(axes[0][0], d0.x_mm, d0.y_mm, span=0.62,
               label="10,000 macroparticles")
    axes[0][0].set_title("at the cathode  (z = 0)", loc="left", pad=7)
    spot_panel(axes[1][0], d1.x_mm, d1.y_mm)
    axes[1][0].set_title(f"gun exit  (z = {d1.attrs['z_ref_m']*1000:.0f} mm)",
                         loc="left", pad=7)
    spot_panel(axes[2][0], d2.x_mm, d2.y_mm)
    axes[2][0].set_title(f"detector  (z = {d2.attrs['z_ref_m']:.2f} m)",
                         loc="left", pad=7)

    # ---- column 2: trace space ---------------------------------------
    a = axes[0][1]
    cloud(a, d0.px_eV, d0.py_eV)
    a.set_xlabel("$p_x$  [eV/c]"); a.set_ylabel("$p_y$  [eV/c]")
    a.set_title("emission momenta  (Dowell-Schmerge)", loc="left", pad=7)
    a.text(0.035, 0.965, f"$\\sigma_{{p_x}}$ = {np.std(d0.px_eV):.0f} eV/c\n"
                         f"MTE = {ab.MTE_eV:.2f} eV",
           transform=a.transAxes, va="top", fontsize=8.4, color="w")
    for a, d in ((axes[1][1], d1), (axes[2][1], d2)):
        cloud(a, d.x_mm, d.xp_mrad)
        a.set_xlabel("x  [mm]"); a.set_ylabel("x'  [mrad]  (Larmor frame)")
        eg = np.sqrt(np.mean(d.x_mm ** 2) * np.mean(d.xp_mrad ** 2)
                     - np.mean(d.x_mm * d.xp_mrad) ** 2)
        bg = np.sqrt((1 + d.Ekin_keV.mean() / 511.0) ** 2 - 1)
        a.text(0.035, 0.965,
               f"$\\epsilon_{{geo}}$ = {eg*1000:.0f} nm rad\n"
               f"$\\epsilon_n$ = {eg*bg*1000:.0f} nm rad",
               transform=a.transAxes, va="top", fontsize=8.4, color="w")
    axes[1][1].set_title("trace space at the gun exit", loc="left", pad=7)
    axes[2][1].set_title("trace space at the detector", loc="left", pad=7)

    # ---- column 3: longitudinal --------------------------------------
    a = axes[0][2]
    a.hist(d0.t_emit_ps, bins=70, color=BLUE, alpha=0.85)
    a.set_xlabel("emission time  [ps]"); a.set_ylabel("electrons per bin")
    a.set_title("laser pulse on the cathode", loc="left", pad=7)
    a.grid(alpha=0.22)
    a.text(0.035, 0.965, f"$\\sigma_t$ = {np.std(d0.t_emit_ps)*1000:.0f} fs",
           transform=a.transAxes, va="top", fontsize=8.4)
    for a, d in ((axes[1][2], d1), (axes[2][2], d2)):
        cloud(a, d.dt_fs, d.Ekin_keV - d.Ekin_keV.mean(), cmap="inferno")
        a.set_xlabel("position within the bunch  [fs of flight]")
        a.set_ylabel("$E - \\langle E\\rangle$  [keV]")
        # the chirp is removable by an rf cavity; the residual after taking the
        # linear correlation out is not, so both are worth quoting
        e = d.Ekin_keV - d.Ekin_keV.mean()
        s = np.polyfit(d.dt_fs, e, 1)
        res = np.std(e - np.polyval(s, d.dt_fs))
        a.text(0.035, 0.965,
               f"$\\sigma_z$ = {np.std(d.dz_mm)*1000:.1f} $\\mu$m"
               f"  ({np.std(d.dt_fs):.0f} fs)\n"
               f"$\\sigma_E$ = {np.std(e)*1000:.0f} eV\n"
               f"uncorrelated {res*1000:.0f} eV",
               transform=a.transAxes, va="top", fontsize=8.4, color="w")
    axes[1][2].set_title("longitudinal phase space, gun exit", loc="left",
                         pad=7)
    axes[2][2].set_title("longitudinal phase space, detector", loc="left",
                         pad=7)

    fig.suptitle("What the bunch actually looks like", y=0.945,
                 fontsize=14, fontweight="bold")
    fig.text(0.5, 0.912,
             "ASTRA, 10,000 macroparticles, 0.1 pC, space charge on  |  "
             "1 mm flat-top laser spot on the machined flat  |  "
             "field map from FEMM  |  both coils energised",
             ha="center", fontsize=8.6, color="#555555")
    p = os.path.join(OUT, "beam_shape.png")
    fig.savefig(p); plt.close(fig)
    print("wrote", p)
    return d0, d1, d2


# --------------------------------------------------------------- figure 2 --
def figure_envelope(tags=(("bl_bare", 100, "no cathode shielding"),
                          ("bl_shielded", 101, "cathode shielded (assumed)"))):
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.2),
                             gridspec_kw=dict(wspace=0.26, hspace=0.32))
    (a0, a1), (a2, a3) = axes
    ok = False
    for (tag, run_no, lab), col in zip(tags, (RED, BLUE)):
        xe = ab.ra.read_table(os.path.join(RUN, f"{tag}.Xemit.{run_no:03d}"),
                              ab.ra.XEMIT)
        ze = ab.ra.read_table(os.path.join(RUN, f"{tag}.Zemit.{run_no:03d}"),
                              ab.ra.ZEMIT)
        if xe is None:
            continue
        ok = True
        a0.plot(xe.z_m * 100, xe.x_rms_mm, color=col, label=lab)
        a1.plot(xe.z_m * 100, xe.emit_n_x_mm_mrad * 1000, color=col, label=lab)
        v = np.sqrt(1 - 1 / (1 + ze.Ekin_MeV / 0.51099895) ** 2)
        a2.plot(ze.z_m * 100, ze.z_rms_mm * 1e-3 / (v * 2.99792458e8) * 1e15,
                color=col, label=lab)
        a3.plot(ze.z_m * 100, ze.Ekin_MeV * 1000, color=col, label=lab)
    if not ok:
        plt.close(fig); print("no envelope data"); return

    zz = np.linspace(-5, 175, 2000)
    bz = (sf.bz_on_axis(zz * 10, sf.COILS["C1"], current_A=ab.I_C1_A)
          + sf.bz_on_axis(zz * 10, sf.COILS["C2"],
                          current_A=ab.I_C2_NOMINAL_A)) * 1e3
    for a in (a0, a1, a2, a3):
        tw = a.twinx()
        tw.fill_between(zz, 0, bz, color=GREY, alpha=0.13, lw=0)
        tw.set_ylim(0, max(bz) * 4.2)
        tw.set_yticks([]); tw.grid(False)
        a.set_xlabel("axial position  [cm]")
        a.grid(alpha=0.22)
        a.set_zorder(tw.get_zorder() + 1); a.patch.set_visible(False)
    for a, txt in ((a0, "C1\n5.8 cm"), ):
        pass
    a0.annotate("C1", (5.8, a0.get_ylim()[1] * 0.92), fontsize=8.4,
                color=GREY, ha="center")
    a0.annotate("C2", (32.0, a0.get_ylim()[1] * 0.92), fontsize=8.4,
                color=GREY, ha="center")

    a0.set_ylabel("rms beam size  $\\sigma_x$  [mm]")
    a0.set_title("(a)  transverse envelope", loc="left", pad=8)
    a0.legend(fontsize=8)
    a1.set_ylabel("$\\epsilon_{n,x}$  [nm rad]")
    a1.set_title("(b)  normalised emittance", loc="left", pad=8)
    a1.legend(fontsize=8)
    a2.set_ylabel("bunch duration  $\\sigma_t$  [fs]")
    a2.set_yscale("log")
    a2.set_title("(c)  longitudinal expansion", loc="left", pad=8)
    a3.set_ylabel("kinetic energy  [keV]")
    a3.set_title("(d)  energy", loc="left", pad=8)

    fig.suptitle("Cathode to detector: 1.7 m of the real beamline",
                 y=0.985, fontsize=13.5, fontweight="bold")
    fig.text(0.5, -0.015,
             "shaded band: the on-axis field of the two coils, to scale in z  "
             "|  C1 at 5.8 cm and 2.91 A, C2 at 32 cm and "
             f"{ab.I_C2_NOMINAL_A:.2f} A  |  0.1 pC with space charge",
             ha="center", fontsize=8.4, color="#555555")
    p = os.path.join(OUT, "beamline_envelope.png")
    fig.savefig(p); plt.close(fig)
    print("wrote", p)


# --------------------------------------------------------------- figure 3 --
def figure_ic2_scan():
    f = os.path.join(OUT, "beamline_ic2_scan.csv")
    if not os.path.isfile(f):
        print("no I_C2 scan yet"); return
    df = pd.read_csv(f)
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11.6, 4.3),
                                 gridspec_kw=dict(wspace=0.27))
    for cfg, col, mk in (("bare", RED, "o"), ("shielded", BLUE, "s")):
        d = df[df.config == cfg].sort_values("i_c2_A")
        if not len(d):
            continue
        lab = ("no cathode shielding" if cfg == "bare"
               else "cathode shielded (assumed)")
        a0.plot(d.i_c2_A, d.sigma_x_mm, mk + "-", color=col, label=lab)
        a1.plot(d.i_c2_A, d.emit_n_nm, mk + "-", color=col, label=lab)
        i = d.sigma_x_mm.idxmin()
        a0.annotate(f"min {d.sigma_x_mm[i]:.2f} mm\nat {d.i_c2_A[i]:.2f} A",
                    (d.i_c2_A[i], d.sigma_x_mm[i]), xytext=(8, 16),
                    textcoords="offset points", fontsize=8, color=col)
    a0.set_xlabel("second-lens current  $I_{C2}$  [A]")
    a0.set_ylabel("rms spot on the detector  $\\sigma_x$  [mm]")
    # For the 1 mm flat-top spot of THIS gun the emittance is ten times the
    # paper's, so the first coil alone already over-focuses and the second lens
    # only makes the spot bigger -- there is no waist minimum inside the range
    # the machine can reach.  That is a result, not a missing data point.
    a0.set_title("(a)  spot at the detector vs. second-lens current",
                 loc="left", pad=8)
    a0.set_yscale("log"); a0.legend(fontsize=8); a0.grid(alpha=0.22)
    a1.set_xlabel("second-lens current  $I_{C2}$  [A]")
    a1.set_ylabel("$\\epsilon_{n,x}$ at the detector  [nm rad]")
    a1.set_title("(b)  emittance growth through the lens", loc="left", pad=8)
    a1.legend(fontsize=8); a1.grid(alpha=0.22)
    fig.suptitle("Spot on the 1.7 m detector as the second lens is scanned",
                 y=1.02, fontsize=12.5, fontweight="bold")
    fig.text(0.5, -0.05,
             "0.1 pC, 1 mm spot, space charge on; C1 fixed at 2.91 A as the "
             "paper specifies.  'bare' takes the coil exactly as published, "
             "which puts 10 mT on the cathode;\n'shielded' suppresses that "
             "fringe field -- an ASSUMED profile, since the paper describes "
             "no shielding either way.",
             ha="center", fontsize=8.2, color="#555555")
    p = os.path.join(OUT, "beamline_ic2_scan.png")
    fig.savefig(p); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    figure_beam_shape()
    figure_envelope()
    figure_ic2_scan()
