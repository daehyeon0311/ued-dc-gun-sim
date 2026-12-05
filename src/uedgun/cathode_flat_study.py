"""
cathode_flat_study.py
=====================
The machined flat at the centre of the cathode, and what it does to the field.

Pasmans *et al.*, PRAB **19**, 103403 (2016), p. 5:

    "The photocathode material is high-purity (99.99 %), oxygen-free copper
     (Outokumpu, ASTM C10100), which was machined using single-diamond
     turning. ... The cathode has a flat circular area in the center with a
     diameter of 1 mm.  The grooves from the diamond turning are used for
     alignment of the UV pulses onto the center of the cathode."

That flat is a PUBLISHED dimension and it sits exactly where the electrons are
emitted, but it is invisible in the mechanical drawing: the R = 23.9 mm dome
sags only r^2/2R = **5.2 um** over a 0.5 mm radius, while the drawing resolves
0.283 mm per pixel.  So it has to be put in by hand, and the sentence does not
say which of two things it means:

    flush   the flat is cut level with the dome at r = a, i.e. a 5.2 um deep
            dimple with no step
    proud   the flat lies in the dome's apex plane z = 0, so its rim stands
            5.2 um proud of the dome -- a small circular step

Both are computed here against the pure dome, on a ladder of local mesh sizes
down to 2.5 um, so that the reader can see which numbers converge and which do
not.

    python -m uedgun.cathode_flat_study
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uedgun import extract_results as ex
from uedgun import geometry_builder as gb
from uedgun import solve_model as sm
from uedgun.femm_interface import FemmSession, check_model

OUT = os.path.join(sm.RESDIR, "cathode_flat")
os.makedirs(OUT, exist_ok=True)

MODES = ("none", "flush", "proud")
LABEL = {"none": "pure dome (no flat)",
         "flush": "flush flat  (5.2 µm dimple, no step)",
         "proud": "proud flat  (5.2 µm step at the rim)"}
COLOR = {"none": "#1f6fb4", "flush": "#1e8449", "proud": "#c0392b"}
H_FLAT = (0.040, 0.020, 0.010, 0.005, 0.0025)      # local element size, mm
H_GLOBAL = 0.15

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 220, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "axes.grid": True, "grid.alpha": 0.22, "legend.frameon": False,
    "legend.fontsize": 8.5, "lines.linewidth": 1.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.spines.top": False,
    "axes.spines.right": False,
})


def build(mode):
    cfg = gb.Config.load(os.path.join(sm.CFGDIR, "pasmans_reference.yaml"))
    cfg = cfg.copy_with(cathode_centre_flat_mode=mode)
    m = gb.build_pasmans(cfg, "cad")
    m.name = "pasmans_cad_flat_" + mode
    m.meta["family"] = "pasmans"
    return m


def solve_one(s, mode, h_flat):
    m = build(mode)
    for e in m.edges:                       # refine only the first 1.2 mm
        if e.name.startswith("cathode") and max(e.r1, e.r2) < 1.2:
            e.mesh_mm = h_flat
    check_model(m)
    sm.solve(s, m, mesh_mm=H_GLOBAL)
    Ec = ex.cathode_centre_field(m, m.meta["gap_mm"])
    delta = max(0.5 * h_flat, 1e-3)
    rr, EE, best = [], [], (-1.0, np.nan)
    for e in m.edges:
        if not e.name.startswith("cathode") or max(e.r1, e.r2) > 1.5:
            continue
        for (r, z) in e.sample(81):
            nr, nz = e.outward_normal_at(r, z, m.vacuum_point)
            E = ex.surface_field(r, z, nr, nz, delta)
            if not np.isfinite(E):
                continue
            rr.append(r); EE.append(E)
            if E > best[0]:
                best = (E, r)
    o = np.argsort(rr)
    return m, Ec, best, np.array(rr)[o], np.array(EE)[o]


def profile(mode, n=400):
    """The modelled cathode surface near the axis, for the geometry panel."""
    m = build(mode)
    pts = []
    for e in m.edges:
        if e.name.startswith("cathode") and max(e.r1, e.r2) < 1.4:
            pts.extend(e.sample(60))
    p = np.array(sorted(pts))
    return p[:, 0], p[:, 1]


def main():
    rows, curves = [], {}
    with FemmSession(hide=True) as s:
        for mode in MODES:
            for h in H_FLAT:
                m, Ec, (Em, rm), rr, EE = solve_one(s, mode, h)
                rows.append(dict(mode=mode, h_flat_mm=h,
                                 n_elements=m.meta["n_elements"],
                                 E_centre_MVm=Ec, E_rim_max_MVm=Em,
                                 r_of_max_mm=rm))
                print(f"  {mode:6s} h={h:7.4f} mm {m.meta['n_elements']:8,d} el"
                      f"   E(centre)={Ec:8.4f}   E(max, r<1.5mm)={Em:8.4f}"
                      f" at r={rm:.4f} mm")
                if h == 0.005:
                    curves[mode] = (rr, EE)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "cathode_flat_study.csv"), index=False)

    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(13.6, 4.6))
    gs = fig.add_gridspec(1, 3, wspace=0.28)
    a0, a1, a2 = (fig.add_subplot(gs[0, i]) for i in range(3))

    for mode in MODES:
        r, z = profile(mode)
        a0.plot(r, z * 1000.0, color=COLOR[mode], label=LABEL[mode].split("  ")[0])
    a0.axvline(0.5, color="#7f8c8d", ls=":", lw=1.1)
    a0.annotate("flat radius\n0.5 mm", (0.5, -6.5), xytext=(5, 0),
                textcoords="offset points", fontsize=8.5, color="#7f8c8d")
    a0.set_xlabel("radius  r  [mm]")
    a0.set_ylabel("surface position  z  [µm]")
    a0.set_title("(a)  the three surfaces, z magnified ×1000", loc="left", pad=8)
    a0.set_xlim(0, 1.2); a0.set_ylim(-12, 3)
    a0.legend(loc="lower left")

    for mode in MODES:
        if mode in curves:
            r, E = curves[mode]
            a1.plot(r, E, color=COLOR[mode], label=LABEL[mode])
    a1.axvline(0.5, color="#7f8c8d", ls=":", lw=1.1)
    a1.set_xlabel("radius  r  [mm]")
    a1.set_ylabel("surface field  |E|  [MV/m]")
    a1.set_title("(b)  field on the emitting surface", loc="left", pad=8)
    a1.set_xlim(0, 1.4)
    a1.legend(loc="upper left", fontsize=7.8)

    for mode in MODES:
        d = df[df["mode"] == mode].sort_values("h_flat_mm")
        a2.plot(d["h_flat_mm"] * 1000.0, d["E_rim_max_MVm"], "o-",
                color=COLOR[mode], label=LABEL[mode].split("  ")[0])
        a2.plot(d["h_flat_mm"] * 1000.0, d["E_centre_MVm"], "s--",
                color=COLOR[mode], alpha=.55, ms=4)
    a2.set_xscale("log")
    a2.invert_xaxis()
    a2.set_xlabel("local element size on the flat  [µm]   (finer →)")
    a2.set_ylabel("electric field  [MV/m]")
    a2.set_title("(c)  does it converge?", loc="left", pad=8)
    a2.annotate("solid: maximum near the rim\ndashed: centre field",
                (0.97, 0.05), xycoords="axes fraction", ha="right",
                fontsize=8, color="#555555")
    a2.legend(loc="upper left", fontsize=7.8)

    fig.suptitle("The 1 mm machined flat at the centre of the cathode",
                 y=1.03, fontsize=12.5, fontweight="bold")
    fig.text(0.5, -0.05,
             "V(cathode) = -100 kV  |  dome R = 23.9 mm, so the sag over the "
             "0.5 mm flat radius is only 5.2 µm  |  the flat changes the "
             "EMITTING-SURFACE field by at most 1.5 %,\nbut a 5.2 µm step at "
             "its rim ('proud') is a sharp-edge singularity: its field keeps "
             "rising as the mesh is refined and is therefore NOT a physical "
             "prediction.", ha="center", fontsize=8, color="#555555")
    p = os.path.join(OUT, "cathode_flat_study.png")
    fig.savefig(p); plt.close(fig)
    print("\nwrote", p)
    print("wrote", os.path.join(OUT, "cathode_flat_study.csv"))
    return df


if __name__ == "__main__":
    main()
