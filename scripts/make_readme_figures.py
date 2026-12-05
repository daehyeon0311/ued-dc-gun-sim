"""Regenerate the three figures in docs/ from result files on disk.

Reads (relative to the project root, or to ``--root``):

    superfish/results/<model>/femm_vs_poisson_axis_<model>.csv
        written by  python -m uedgun.compare_femm_poisson
    results/<model>/cathode_surface_field.csv, summary_<model>.json
        written by  python -m uedgun.solve_model <model>
    astra/run/bl_bare.Xemit.100
        written by  python -m uedgun.astra_beamline

    python scripts/make_readme_figures.py [--root PATH] [--out docs]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from uedgun import run_astra as ra  # noqa: E402
from uedgun import solenoid_field as sf  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0, "figure.facecolor": "white",
})


def fig_femm_vs_poisson(root, out):
    models = [("benchmark", "parallel-plate benchmark", BLUE),
              ("actual_gun", "flat-holder gun", ORANGE),
              ("actual_gun_shaped", "shaped-cathode gun", AQUA)]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True,
                                 gridspec_kw=dict(height_ratios=[2.3, 1],
                                                  hspace=0.08))
    for key, label, col in models:
        p = os.path.join(root, "superfish", "results", key,
                         f"femm_vs_poisson_axis_{key}.csv")
        d = pd.read_csv(p)
        rms = float(np.sqrt(np.nanmean(d["diff_pct"] ** 2)))
        a1.plot(d["z_mm"], d["femm_Ez_MVm"], color=col,
                label=f"{label}  (rms diff {rms:.2f} %)")
        a1.plot(d["z_mm"][::10], d["poisson_Ez_MVm"][::10], "o", ms=5,
                mfc="white", mec=col, mew=1.4)
        a2.plot(d["z_mm"], d["diff_pct"], color=col, lw=1.4)
    a1.plot([], [], "o", ms=5, mfc="white", mec=INK2, label="POISSON (markers)")
    a1.plot([], [], "-", color=INK2, label="FEMM (lines)")
    a1.set_ylabel("on-axis field  |Ez|  [MV/m]")
    a1.set_title("FEMM 4.2 vs LANL POISSON, same geometry, V = -100 kV",
                 loc="left")
    a1.legend(fontsize=8.2, loc="upper right")
    a1.axvline(11.4, color=INK2, ls=":", lw=1)
    a1.annotate("anode plane", (11.4, 0.5), xytext=(4, 0),
                textcoords="offset points", fontsize=8, color=INK2)
    a2.axhline(0, color=INK2, lw=0.8)
    a2.set_ylim(-3, 3)
    a2.set_ylabel("POISSON - FEMM\n[% of FEMM]")
    a2.set_xlabel("axial position z [mm]  (z = 0 at the cathode)")
    p = os.path.join(out, "femm_vs_poisson_axis.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def _surface(root, key):
    d = pd.read_csv(os.path.join(root, "results", key,
                                 "cathode_surface_field.csv"), comment="#")
    # arclength measured from the cathode centre (r = 0) outwards
    i0 = int(np.argmin(d["r_mm"] + 1e-3 * np.abs(d["z_mm"])))
    s = np.abs(d["s_mm"] - d["s_mm"].iloc[i0])
    o = np.argsort(s)
    with open(os.path.join(root, "results", key, f"summary_{key}.json"),
              encoding="utf-8") as fh:
        summ = json.load(fh)
    return s.to_numpy()[o], d["E_MVm"].to_numpy()[o], summ


def fig_cathode_surface(root, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    for key, label, col in (("actual_gun", "flat holder, 2 mm rim fillet",
                             ORANGE),
                            ("actual_gun_shaped", "shaped (sphere + cone)",
                             AQUA)):
        s, E, summ = _surface(root, key)
        keep = s <= 40.0
        ax.plot(s[keep], E[keep], color=col, label=label)
        k = int(np.argmax(np.where(keep, E, -1)))
        ax.plot(s[k], E[k], "o", ms=8, color=col, mec="white", mew=2)
        if key == "actual_gun":
            ax.annotate(f"rim peak {E[k]:.1f} MV/m", (s[k], E[k]),
                        xytext=(8, -4), textcoords="offset points",
                        fontsize=8.5, color=INK)
        ax.annotate(f"centre {summ['E_cathode_MVm']:.2f} MV/m", (0, E[0]),
                    xytext=(6, -14 if key == "actual_gun" else 8),
                    textcoords="offset points", fontsize=8.5, color=INK2)
    ax.axhline(10.0, color=INK2, ls="--", lw=1)
    ax.annotate("10 MV/m design target", (24, 10.0), xytext=(0, 4),
                textcoords="offset points", ha="center", fontsize=8,
                color=INK2)
    ax.set_xlabel("distance along the cathode surface from the axis [mm]")
    ax.set_ylabel("surface field |E| [MV/m]")
    ax.set_title("Cathode surface field at -100 kV, 11.4 mm gap (FEMM)",
                 loc="left")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_xlim(0, 40)
    ax.set_ylim(0, None)
    p = os.path.join(out, "cathode_surface_field.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_astra_envelope(root, out):
    xe = ra.read_table(os.path.join(root, "astra", "run",
                                    "bl_bare.Xemit.100"), ra.XEMIT)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True,
                                 gridspec_kw=dict(hspace=0.10))
    z = xe["z_m"]
    a1.plot(z, xe["x_rms_mm"], color=BLUE)
    a2.plot(z, xe["emit_n_x_mm_mrad"] * 1e3, color=BLUE)
    for name, c in sf.COILS.items():
        lo = (c["z_centre"] - c["length"] / 2) * 1e-3
        hi = (c["z_centre"] + c["length"] / 2) * 1e-3
        for a in (a1, a2):
            a.axvspan(lo, hi, color=GRID, alpha=0.9, lw=0)
        a1.annotate(name, ((lo + hi) / 2, 0.02), xycoords=("data", "axes fraction"),
                    ha="center", fontsize=8, color=INK2)
    a1.set_ylabel("rms size  sigma_x [mm]")
    a1.set_title("ASTRA: 0.1 pC bunch, cathode to detector at 1.7 m "
                 "(space charge on, unshielded coils)", loc="left", pad=12)
    a2.set_ylabel("eps_n,x [nm rad]")
    a2.set_xlabel("z [m]   (shaded: solenoid windings C1, C2)")
    a1.set_ylim(0, None)
    a2.set_ylim(0, None)
    last = xe.iloc[-1]
    a1.annotate(f"{last.x_rms_mm:.2f} mm", (last.z_m, last.x_rms_mm),
                xytext=(-8, -2), textcoords="offset points", ha="right",
                fontsize=8.5, color=INK)
    a2.annotate(f"{last.emit_n_x_mm_mrad*1e3:.0f} nm rad",
                (last.z_m, last.emit_n_x_mm_mrad * 1e3), xytext=(-4, 6),
                textcoords="offset points", ha="right", fontsize=8.5,
                color=INK)
    p = os.path.join(out, "astra_beam_envelope.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(os.path.dirname(__file__),
                                                   ".."))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__),
                                                  "..", "docs"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for fn in (fig_femm_vs_poisson, fig_cathode_surface, fig_astra_envelope):
        print("wrote", fn(a.root, a.out))


if __name__ == "__main__":
    main()
