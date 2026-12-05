"""
compare_femm_poisson.py
=======================
Solves every model twice -- once with FEMM 4.2 and once with LANL POISSON --
from the *same* geometry object, and writes the comparison table, the overlay
plots and the summary table (superfish/results/femm_vs_poisson_summary.csv).

    python -m uedgun.compare_femm_poisson            # all models
    python -m uedgun.compare_femm_poisson benchmark

Needs FEMM and Poisson Superfish; :func:`compare_axis` (the comparison
metrics) is pure Python.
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
import matplotlib.pyplot as plt

from uedgun import extract_results as ex
from uedgun import plot_results as pr
from uedgun import solve_model as sm
from uedgun import superfish_export as sf
from uedgun.femm_interface import FemmSession

OUTDIR = sf.SFOUTDIR

# POISSON meshes on a structured logical grid, so a geometry with a shallow
# curved surface running almost tangent to the axis needs a finer interval
# than a flat-electrode model.  The CAD-based diode is the only such case:
# at dx = 0.25 mm AUTOMESH rounds off the cathode apex and the on-axis field
# collapses; at 0.15 mm it agrees with FEMM to 0.5 % rms.
DX_OVERRIDE = {"pasmans_cad": 0.15}


def compare_axis(femm_axis, poisson, femm_Ec=None, poisson_Ec=None):
    """Compare a FEMM and a POISSON on-axis profile.

    ``femm_axis``: mapping with arrays ``z_mm``, ``Ez_MVm``, ``V_kV``.
    ``poisson``: DataFrame with columns ``z_mm``, ``Ez_MVm``, ``V_kV``
    (as returned by :func:`superfish_export.parse_outsf7`).
    FEMM is interpolated onto the POISSON abscissa; the relative difference
    is expressed in per cent of FEMM.  Returns ``(table, metrics)``.
    """
    z = np.asarray(poisson["z_mm"], dtype=float)
    f_E = np.interp(z, femm_axis["z_mm"], np.abs(femm_axis["Ez_MVm"]))
    f_V = np.interp(z, femm_axis["z_mm"], femm_axis["V_kV"])
    df = pd.DataFrame(dict(z_mm=z, femm_Ez_MVm=f_E,
                           poisson_Ez_MVm=np.abs(np.asarray(poisson["Ez_MVm"],
                                                            dtype=float)),
                           femm_V_kV=f_V,
                           poisson_V_kV=np.asarray(poisson["V_kV"], float)))
    denom = np.where(np.abs(df["femm_Ez_MVm"]) > 1e-6, df["femm_Ez_MVm"],
                     np.nan)
    df["diff_pct"] = 100.0 * (df["poisson_Ez_MVm"] - df["femm_Ez_MVm"]) / denom
    if femm_Ec is None:
        femm_Ec = float(df["femm_Ez_MVm"].iloc[0])
    if poisson_Ec is None:
        poisson_Ec = float(df["poisson_Ez_MVm"].iloc[0])
    metrics = dict(
        femm_E_cathode_MVm=float(femm_Ec),
        poisson_E_cathode_MVm=float(poisson_Ec),
        E_cathode_diff_pct=100.0 * (poisson_Ec - femm_Ec) / femm_Ec,
        axis_rms_diff_pct=float(np.sqrt(np.nanmean(df["diff_pct"] ** 2))),
        axis_max_abs_diff_pct=float(np.nanmax(np.abs(df["diff_pct"]))))
    return df, metrics


def compare_one(job, session, dx_mm=0.25, mesh_mm=0.35):
    dx_mm = DX_OVERRIDE.get(job, dx_mm)
    # ---- FEMM ------------------------------------------------------------
    model, cfg, jd = sm.build_model(job)
    sm.solve(session, model, mesh_mm=mesh_mm)
    gap = model.meta.get("gap_mm", 10.0)
    z1 = min(4.0 * gap, model.bbox()[3] - 0.5)
    femm_axis = ex.axis_profile(model, 0.0, z1, n=301)
    femm_Ec = ex.cathode_centre_field(model, gap)
    femm_max = ex.global_maximum_field(model, n_per_edge=161)

    # ---- POISSON ---------------------------------------------------------
    _, poi, work = sf.run_poisson(job, dx_mm=dx_mm, npts=300)
    poi = poi[poi["z_mm"] <= z1 + 1e-6]
    poi_Ec = float(poi["Emag_MVm"].iloc[0])

    df, metrics = compare_axis(femm_axis, poi, femm_Ec, poi_Ec)
    df.to_csv(os.path.join(work, f"femm_vs_poisson_axis_{job}.csv"),
              index=False)
    rms = metrics["axis_rms_diff_pct"]
    summary = dict(model=job, **metrics,
                   femm_E_max_MVm=femm_max["E_MVm"],
                   femm_E_max_r_mm=femm_max["r_mm"],
                   femm_E_max_z_mm=femm_max["z_mm"],
                   femm_E_max_surface=femm_max["where"],
                   femm_elements=model.meta["n_elements"],
                   poisson_dx_mm=dx_mm)

    # ---- overlay plot ----------------------------------------------------
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.0, 5.6), sharex=True,
                                 gridspec_kw=dict(height_ratios=[2.4, 1],
                                                  hspace=0.10))
    a1.plot(df["z_mm"], df["femm_Ez_MVm"], "-", color="#1f77b4", lw=2.0,
            label=f"FEMM 4.2  ({model.meta['n_elements']:,} elements)")
    a1.plot(df["z_mm"][::6], df["poisson_Ez_MVm"][::6], "o", ms=3.6,
            mfc="none", color="#d62728",
            label=f"LANL POISSON  (dx = {dx_mm} mm)")
    a1.set_ylabel(r"axial field  $|E_z|$  [MV/m]")
    a1.legend()
    a1.set_title("Independent cross-check of the on-axis accelerating field",
                 pad=9)
    ref = model.meta.get("reference_E_cathode_MVm")
    if ref:
        a1.axhline(ref, color="#7f7f7f", ls="--", lw=1.0)
        a1.annotate(f"published {ref:.1f} MV/m", (df['z_mm'].iloc[-1], ref),
                    xytext=(-5, 4), textcoords="offset points", ha="right",
                    fontsize=7.5, color="#7f7f7f")
    a2.plot(df["z_mm"], df["diff_pct"], color="#555555", lw=1.2)
    a2.axhline(0, color="#999999", lw=0.7)
    a2.set_ylabel("POISSON - FEMM\n[% of FEMM]")
    a2.set_xlabel("axial position  z  [mm]   (z = 0 at the cathode surface)")
    fig.text(0.5, -0.02,
             f"model: {job}   |   V(cathode) = {model.meta['voltage_kV']:.0f} kV"
             f"   |   gap = {gap:.2f} mm   |   rms difference "
             f"{rms:.2f} %", ha="center", va="top", fontsize=7.4,
             color="#555555")
    p = os.path.join(work, f"femm_vs_poisson_{job}.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return summary, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", nargs="?", default="all")
    ap.add_argument("--dx", type=float, default=0.25)
    a = ap.parse_args()
    jobs = list(sm.JOBS) if a.job == "all" else [a.job]
    rows = []
    with FemmSession(hide=True) as s:
        for j in jobs:
            print(f"\n=== {j} " + "=" * (46 - len(j)))
            try:
                rec, df = compare_one(j, s, dx_mm=a.dx)
            except Exception as ex_:
                print(f"   FAILED: {type(ex_).__name__}: {ex_}")
                rows.append(dict(model=j, error=str(ex_)))
                continue
            rows.append(rec)
            print(f"   E(cathode)  FEMM {rec['femm_E_cathode_MVm']:8.4f} | "
                  f"POISSON {rec['poisson_E_cathode_MVm']:8.4f} MV/m  "
                  f"({rec['E_cathode_diff_pct']:+.3f} %)")
            print(f"   on-axis rms difference {rec['axis_rms_diff_pct']:.3f} %"
                  f"   (max {rec['axis_max_abs_diff_pct']:.3f} %)")
    df = pd.DataFrame(rows)
    out = os.path.join(OUTDIR, "femm_vs_poisson_summary.csv")
    df.to_csv(out, index=False)
    with open(os.path.join(OUTDIR, "femm_vs_poisson_summary.json"), "w",
              encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2, default=str)
    print(f"\nwrote {out}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
