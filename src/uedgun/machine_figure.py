"""
machine_figure.py
=================
The machine as it would be drawn on paper, with the beam inside it.

Not a block diagram: the electrode profiles are the ones the field solver
actually uses -- the cathode dome, its holder, the anode with its 8 mm
aperture, the chamber wall and the beam pipe, all taken from the
``pasmans_cad`` model (i.e. from the electrode profile files).  The focusing
coil is drawn at its
real winding cross-section (Eindhoven solenoid 1, r 30.0-51.0 mm, 51.7 mm
long), and the beam envelope on top of it is the tracked rms size, not a
sketch.

Three rows:
  1  the whole line, cathode to detector, with the envelope through it
  2  the gun at true scale, so the electrodes are actually legible
  3  the beam cross-section as a screen would record it, at five planes

Everything downstream of z = 60 mm is drawn as a beam pipe continuing at the
digitised radius of 21.8 mm.  That is where the electrostatic model ends, so
the pipe beyond it is a reasonable continuation, not a measured dimension --
it is labelled as such on the figure.

    python -m uedgun.machine_figure                 # uses the design-scan optimum
    python -m uedgun.machine_figure 160 1.84        # coil position [mm], current [A]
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
from uedgun import solve_model as sm
from uedgun import ued_beamline as ub

OUT = ub.OUT
RUN = ra.RUN
os.makedirs(OUT, exist_ok=True)

PHOSPHOR = LinearSegmentedColormap.from_list(
    "phosphor", ["#05070a", "#0b2b1c", "#1b7a41", "#5fd07a", "#e8fff0"])
CATH, GND, BEAM = "#c0392b", "#3b3b42", "#1f6fb4"
COIL, SAMPLE, DET, GREY = "#1f6fb4", "#6a2d80", "#1e8449", "#7f8c8d"

PIPE_R_MM = 21.8          # FIGURE_DIGITIZED (Eindhoven diode beam pipe)
MODEL_END_MM = 60.0       # where the electrostatic model stops
MCP_ACTIVE_MM = 40.0      # Burle APD 6040FM: 40 mm active diameter
SAMPLE_GRID_MM = 3.0      # thesis Table 7.1: 3 mm TEM grid

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 230, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "axes.grid": True, "grid.alpha": 0.18, "legend.frameon": False,
    "legend.fontsize": 8.3, "lines.linewidth": 1.7, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.spines.top": False,
    "axes.spines.right": False,
})


# ------------------------------------------------------------- geometry --
def gun_edges():
    """Electrode polylines of the model of record, as (name, bc, z[], r[])."""
    m, cfg, _ = sm.build_model("pasmans_cad")
    out = []
    for e in m.edges:
        if e.name == "symmetry_axis":
            continue
        p = np.asarray(e.sample(40), float)
        out.append((e.name or "", e.bc or "", p[:, 1], p[:, 0]))
    return out


def draw_gun(ax, lw_electrode=1.9, lw_vessel=1.1, mirror=True,
             skip=("upstream_truncation",)):
    for name, bc, z, r in gun_edges():
        if name in skip:
            continue
        col = CATH if bc == "Cathode" else GND
        lw = lw_electrode if name in ("cathode", "anode", "hv_stalk") \
            else lw_vessel
        ax.plot(z, r, color=col, lw=lw, solid_joinstyle="round", zorder=4)
        if mirror:
            ax.plot(z, -r, color=col, lw=lw, solid_joinstyle="round", zorder=4)


def draw_coil(ax, z_mm, name="S1", label=None, color=COIL):
    c = ub.LENSES[name]
    for s in (+1, -1):
        y0 = s * c["r_in"]
        h = s * (c["r_out"] - c["r_in"])
        ax.add_patch(plt.Rectangle((z_mm - c["length"] / 2.0, y0),
                                   c["length"], h, facecolor=color,
                                   alpha=0.30, edgecolor=color, lw=1.2,
                                   zorder=3))
        for k in range(1, 7):            # a few winding hatches
            zz = z_mm - c["length"] / 2.0 + k * c["length"] / 7.0
            ax.plot([zz, zz], [y0, y0 + h], color=color, lw=0.6, alpha=0.55,
                    zorder=3)
    if label:
        ax.annotate(label, (z_mm, -c["r_out"] - 4), ha="center", va="top",
                    fontsize=8.2, color=color)


def draw_pipe(ax, z0, z1, r=PIPE_R_MM, color=GND, lw=1.1, ls="-"):
    for s in (+1, -1):
        ax.plot([z0, z1], [s * r, s * r], color=color, lw=lw, ls=ls, zorder=2)


# ---------------------------------------------------------------- figure --
def figure(res, z_lens_mm, current_A, z_det_m=1.0, z_sample_m=0.70,
           spot_mm=1.0, q_pC=0.1, tag="final", run_no=990):
    xe, ze = res["xemit"], res["zemit"]
    zmm = xe.z_m.to_numpy() * 1000.0
    sig = xe.x_rms_mm.to_numpy()
    z_s, z_d = z_sample_m * 1000.0, z_det_m * 1000.0

    fig = plt.figure(figsize=(13.6, 12.4))
    gs = fig.add_gridspec(3, 5, height_ratios=[1.15, 1.05, 0.95],
                          hspace=0.40, wspace=0.34)

    # ================= row 1: the whole line =========================
    ax = fig.add_subplot(gs[0, :])
    ax.axhline(0, color="#cccccc", lw=0.8, ls=(0, (7, 5)), zorder=1)
    draw_gun(ax)
    draw_pipe(ax, MODEL_END_MM, z_d, ls=(0, (5, 3)))
    draw_coil(ax, z_lens_mm,
              label=f"focusing solenoid\nz = {z_lens_mm:.0f} mm,  "
                    f"I = {current_A:.2f} A")

    for s in (+1, -1):                                   # sample holder
        ax.add_patch(plt.Rectangle((z_s - 3, s * SAMPLE_GRID_MM / 2.0), 6,
                                   s * (PIPE_R_MM - SAMPLE_GRID_MM / 2.0),
                                   facecolor=SAMPLE, alpha=0.35,
                                   edgecolor=SAMPLE, lw=1.0, zorder=3))
    ax.annotate(f"sample\n{SAMPLE_GRID_MM:.0f} mm TEM grid\nz = "
                f"{z_s/10:.0f} cm", (z_s, PIPE_R_MM + 3), ha="center",
                va="bottom", fontsize=8.2, color=SAMPLE)

    ax.add_patch(plt.Rectangle((z_d, -MCP_ACTIVE_MM / 2.0), 9,
                               MCP_ACTIVE_MM, facecolor=DET, alpha=0.30,
                               edgecolor=DET, lw=1.2, zorder=3))
    ax.annotate(f"MCP + P20 phosphor\n{MCP_ACTIVE_MM:.0f} mm active\n"
                f"z = {z_d/10:.0f} cm", (z_d + 5, -MCP_ACTIVE_MM / 2.0 - 4),
                ha="right", va="top", fontsize=8.2, color=DET)

    ax.fill_between(zmm, -sig, sig, color=BEAM, alpha=0.55, lw=0, zorder=5)
    ax.fill_between(zmm, -3 * sig, 3 * sig, color=BEAM, alpha=0.16, lw=0,
                    zorder=5)
    ax.plot(zmm, sig, color=BEAM, lw=1.0, zorder=5)
    ax.plot(zmm, -sig, color=BEAM, lw=1.0, zorder=5)

    ax.add_patch(plt.Rectangle((-5, -62), 70, 124, fill=False,
                               edgecolor=GREY, lw=1.0, ls=(0, (4, 3)),
                               zorder=6))
    ax.annotate("shown at true scale in (b)", (72, 47), fontsize=8,
                color=GREY)

    ax.set_xlim(-90, z_d + 70)
    ax.set_ylim(-66, 66)
    ax.set_xlabel("distance from the cathode  [mm]")
    ax.set_ylabel("radius  [mm]")
    ax.set_title("(a)  the machine, cathode to detector, with the beam it "
                 "carries", loc="left", pad=9)
    ax.annotate("dark band $\\pm\\sigma_x$,  pale band $\\pm3\\sigma_x$",
                (z_d, 58), ha="right", va="top", fontsize=8.2, color=BEAM)
    ax.grid(False)

    # ================= row 2: the gun, true scale ====================
    a2 = fig.add_subplot(gs[1, :3])
    a2.axhline(0, color="#cccccc", lw=0.8, ls=(0, (7, 5)), zorder=1)
    draw_gun(a2, lw_electrode=2.3, lw_vessel=1.3)
    m = zmm <= 62
    a2.fill_between(zmm[m], -sig[m], sig[m], color=BEAM, alpha=0.60, lw=0,
                    zorder=5)
    a2.fill_between(zmm[m], -3 * sig[m], 3 * sig[m], color=BEAM, alpha=0.18,
                    lw=0, zorder=5)
    a2.annotate("cathode $-$100 kV", (-13, 42), color=CATH, fontsize=8.4,
                ha="left", va="top")
    a2.annotate("anode, 8 mm aperture", (17, 42), color=GND, fontsize=8.4,
                va="top")
    a2.annotate("gap 11.4 mm", (5.7, -40), color="#111111", fontsize=8.2,
                ha="center", va="bottom")
    a2.annotate("beam pipe r = 21.8 mm", (62, -30), color=GND, fontsize=8.2,
                ha="right", va="top")
    a2.annotate("the beam is the thin blue line on the axis:\n"
                "$\\sigma_x$ = 249 $\\mu$m at the cathode",
                (62, 30), color=BEAM, fontsize=8.0, ha="right", va="top")
    a2.set_aspect("equal")
    a2.set_xlim(-14, 64)
    a2.set_ylim(-46, 46)
    a2.set_xlabel("z  [mm]")
    a2.set_ylabel("r  [mm]")
    a2.set_title("(b)  the gun at true scale", loc="left", pad=8)
    a2.grid(False)

    a3 = fig.add_subplot(gs[1, 3:])
    a3.plot(xe.z_m * 100, xe.x_rms_mm * 1e3, color=BEAM, label="$\\sigma_x$")
    a3.set_yscale("log")
    a3.set_ylabel("$\\sigma_x$  [$\\mu$m]", color=BEAM)
    a3.tick_params(axis="y", labelcolor=BEAM)
    a3.set_xlabel("z  [cm]")
    tw = a3.twinx()
    g = 1.0 + ze.Ekin_MeV / 0.51099895
    v = np.sqrt(1.0 - 1.0 / g / g)
    tw.plot(ze.z_m * 100, ze.z_rms_mm * 1e-3 / (v * 2.99792458e8) * 1e12,
            color=CATH)
    tw.set_ylabel("$\\sigma_t$  [ps]", color=CATH)
    tw.tick_params(axis="y", labelcolor=CATH)
    tw.set_yscale("log"); tw.grid(False)
    for zz, col, lab in ((z_lens_mm / 10, COIL, "coil"),
                         (z_s / 10, SAMPLE, "sample"),
                         (z_d / 10, DET, "detector")):
        a3.axvline(zz, color=col, ls=":", lw=1.2)
        a3.annotate(lab, (zz, a3.get_ylim()[1]), xytext=(3, -12),
                    textcoords="offset points", fontsize=7.8, color=col)
    a3.set_title("(c)  beam size and bunch duration", loc="left", pad=8)

    # ================= row 3: what a screen would see ================
    planes = [(0.0, "on the cathode"),
              (0.05, "gun exit, 5 cm"),
              (z_lens_mm / 1000.0, f"in the coil, {z_lens_mm/10:.0f} cm"),
              (z_sample_m, f"sample, {z_s/10:.0f} cm"),
              (z_det_m, f"detector, {z_d/10:.0f} cm")]
    ini = os.path.join(RUN, f"{tag}.ini")
    for k, (zp, title) in enumerate(planes):
        axk = fig.add_subplot(gs[2, k])
        if zp == 0.0 and os.path.isfile(ini):
            d = bshape.read_ini(ini)
            x, y = d.x_mm.to_numpy(), d.y_mm.to_numpy()
            span = spot_mm * 0.62
        else:
            p = ab.snapshot(tag, run_no, zp)
            if p is None:
                axk.axis("off"); continue
            bz = float(sf.bz_on_axis(zp * 1000.0,
                                     ub.lens_spec("S1", z_lens_mm, current_A)))
            d = ab.read_dist(p, bz_T=bz)
            x, y = d.x_mm.to_numpy(), d.y_mm.to_numpy()
            span = 3.1 * max(np.std(x), np.std(y))
        h, _, _ = np.histogram2d(x, y, bins=100,
                                 range=[[-span, span], [-span, span]])
        axk.imshow(h.T, origin="lower", extent=[-span, span, -span, span],
                   cmap=PHOSPHOR, aspect="equal", interpolation="bilinear")
        axk.set_facecolor("#05070a")
        axk.grid(False)
        axk.set_title(title, loc="left", pad=6, fontsize=9.2)
        axk.set_xlabel("x  [mm]")
        if k == 0:
            axk.set_ylabel("y  [mm]")
        axk.text(0.05, 0.95, f"$\\sigma$ = {np.std(x)*1e3:.0f} $\\mu$m",
                 transform=axk.transAxes, va="top", fontsize=8.2,
                 color="#e8fff0")

    fig.suptitle("The beamline, and the beam in it", y=0.982, fontsize=14.5,
                 fontweight="bold")
    fig.text(0.5, -0.008,
             f"ASTRA on the FEMM field map  |  {q_pC:.1f} pC with space "
             f"charge, 10,000 macroparticles  |  {spot_mm:.0f} mm flat-top "
             f"laser spot on the machined flat  |  one solenoid, Eindhoven "
             f"solenoid 1 geometry\n"
             f"Row 1 exaggerates the radius about eightfold against z; row 2 "
             f"is true scale.  The beam pipe beyond z = 60 mm is drawn dashed "
             f"because that is where the electrostatic model ends.",
             ha="center", fontsize=8.3, color="#555555")
    p = os.path.join(OUT, "machine_and_beam.png")
    fig.savefig(p)
    plt.close(fig)
    print("wrote", p)
    return p


def main(z_lens_mm=None, current_A=None, z_det_m=1.0, z_sample_m=0.70):
    if z_lens_mm is None:
        f = os.path.join(OUT, "coil_position_scan.csv")
        if not os.path.isfile(f):
            print("no design scan yet")
            return 1
        d = pd.read_csv(f)
        b = d.loc[d.sigma_det_um.idxmin()]
        z_lens_mm, current_A = float(b.z_lens_mm), float(b.current_A)
        print(f"design-scan optimum: coil at {z_lens_mm:.0f} mm, "
              f"{current_A:.3f} A")
    res, err = ub.run_line("final", 990,
                           [ub.lens_spec("S1", z_lens_mm, current_A)],
                           z_det_m, q_pC=0.1, mte_eV=ub.MTE_DEFAULT,
                           spot="flattop", spot_mm=0.5,
                           npart=10000, zphase=20)
    if err:
        print("FAILED:", err[:400])
        return 1
    a_s = ub.at_z(res["xemit"], res["zemit"], z_sample_m)
    a_d = ub.at_z(res["xemit"], res["zemit"], z_det_m)
    print(f"  sample  : sigma_x {a_s['sigma_x_um']:.0f} um, "
          f"L_perp {a_s['L_perp_nm']:.2f} nm, sigma_t {a_s['sigma_t_ps']:.1f} ps")
    print(f"  detector: sigma_x {a_d['sigma_x_um']:.0f} um, "
          f"eps_n {a_d['eps_n_nm']:.0f} nm")

    # does the beam actually fit through the hardware?
    xe = res["xemit"]
    z3 = xe.z_m.to_numpy() * 1000.0
    s3 = xe.x_rms_mm.to_numpy() * 3.0
    i = int(np.argmax(s3))
    c = ub.LENSES["S1"]
    j = int(np.argmin(np.abs(z3 - z_lens_mm)))
    clear = dict(max_3sigma_mm=float(s3[i]), at_z_mm=float(z3[i]),
                 pipe_radius_mm=PIPE_R_MM,
                 fits_pipe=bool(s3[i] < PIPE_R_MM),
                 three_sigma_in_coil_mm=float(s3[j]),
                 coil_bore_mm=c["r_in"],
                 fits_coil=bool(s3[j] < c["r_in"]))
    print(f"  clearance: widest 3-sigma {clear['max_3sigma_mm']:.1f} mm at "
          f"z = {clear['at_z_mm']/10:.0f} cm  vs pipe {PIPE_R_MM:.1f} mm "
          f"-> {'fits' if clear['fits_pipe'] else 'CLIPS'};  in the coil "
          f"{clear['three_sigma_in_coil_mm']:.1f} mm vs bore "
          f"{c['r_in']:.0f} mm -> "
          f"{'fits' if clear['fits_coil'] else 'CLIPS'}")
    json.dump(dict(z_lens_mm=z_lens_mm, current_A=current_A,
                   z_sample_m=z_sample_m, z_det_m=z_det_m,
                   sample=a_s, detector=a_d, clearance=clear),
              open(os.path.join(OUT, "final_design.json"), "w"), indent=2)
    figure(res, z_lens_mm, current_A, z_det_m=z_det_m, z_sample_m=z_sample_m)
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(main(float(a[0]) if len(a) > 0 else None,
                  float(a[1]) if len(a) > 1 else None))
