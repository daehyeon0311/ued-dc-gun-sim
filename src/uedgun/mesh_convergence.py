"""
mesh_convergence.py
===================
Runs each model on a ladder of mesh densities and records, for every mesh:

    cathode centre field, cathode edge field, anode aperture field,
    global maximum field and its (r, z) location,
    element count, solve time.

It also runs the **fillet-radius study** : a
sharp geometric corner has a mathematically infinite field, so the field
computed there keeps growing as the mesh is refined.  Reporting such a number
as a physical maximum would be wrong.  The study replaces the corner by a
manufacturable fillet and shows the field converging.

    python -m uedgun.mesh_convergence benchmark
    python -m uedgun.mesh_convergence all
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd


from uedgun import extract_results as ex
from uedgun import plot_results as pr
from uedgun import solve_model as sm
from uedgun.femm_interface import FemmSession

PROJECT = sm.PROJECT
RESDIR = sm.RESDIR

# element size (mm) applied to the electrode surfaces and the gap
LADDERS = {
    "benchmark": [2.0, 1.2, 0.7, 0.4, 0.25],
    "pasmans_published": [1.6, 1.0, 0.6, 0.35, 0.22],
    "pasmans_reconstructed": [1.6, 1.0, 0.6, 0.35, 0.22],
    "pac2013": [1.6, 1.0, 0.6, 0.35, 0.22],
    "actual_gun": [1.6, 1.0, 0.6, 0.35, 0.22],
    "actual_gun_shaped": [1.6, 1.0, 0.6, 0.35, 0.22],
}
DEFAULT_LADDER = [1.6, 1.0, 0.6, 0.35, 0.22]
LEVEL_NAMES = ["very coarse", "coarse", "medium", "fine", "very fine"]


def _probe_points(model):
    """Named probe locations used for the convergence table."""
    gap = model.meta.get("gap_mm", 10.0)
    pts = {}
    # cathode edge = the point of the cathode surface with the largest field,
    # found once on the coarse mesh and then held fixed
    return pts, gap


def run_convergence(job, outdir=None, ladder=None, session=None):
    ladder = ladder or LADDERS.get(job, DEFAULT_LADDER)
    outdir = outdir or os.path.join(RESDIR, sm.JOBS[job]["out"])
    os.makedirs(outdir, exist_ok=True)
    own = session is None
    if own:
        session = FemmSession(hide=True)
        session.__enter__()
    rows = []
    try:
        for lvl, h in zip(LEVEL_NAMES[-len(ladder):], ladder):
            model, cfg, _ = sm.build_model(job)
            gap = model.meta.get("gap_mm", 10.0)
            sm.solve(session, model, mesh_mm=h)
            E_c = ex.cathode_centre_field(model, gap)
            gmax = ex.global_maximum_field(model, n_per_edge=161)
            per = gmax["per_surface"]

            def best(*tags):
                v = -1.0
                for k, rec in per.items():
                    if any(t in k for t in tags) and rec["E_MVm"] > v:
                        v = rec["E_MVm"]
                return v if v > 0 else float("nan")

            V = abs(model.meta.get("voltage_kV", 100.0))
            rows.append(dict(
                level=lvl, mesh_mm=h,
                n_nodes=model.meta["n_nodes"],
                n_elements=model.meta["n_elements"],
                solve_seconds=round(model.meta["solve_seconds"], 3),
                E_cathode_MVm=E_c,
                E_cathode_edge_MVm=best("cathode_fillet", "cathode"),
                E_anode_aperture_MVm=best("anode"),
                E_max_MVm=gmax["E_MVm"],
                E_max_r_mm=gmax["r_mm"], E_max_z_mm=gmax["z_mm"],
                E_max_surface=gmax["where"],
                beta=gmax["E_MVm"] / (V / gap)))
            print(f"   {lvl:<11s} h={h:5.2f} mm  {rows[-1]['n_elements']:>8,} el "
                  f" E_cath={E_c:7.4f}  E_max={gmax['E_MVm']:7.4f} MV/m "
                  f" ({gmax['where']})  {rows[-1]['solve_seconds']:.2f} s")
    finally:
        if own:
            session.__exit__(None, None, None)

    df = pd.DataFrame(rows)
    # relative change with respect to the finest mesh
    for c in ("E_cathode_MVm", "E_max_MVm"):
        df[c + "_relerr_pct"] = 100.0 * (df[c] - df[c].iloc[-1]) / df[c].iloc[-1]
    path = os.path.join(outdir, "mesh_convergence.csv")
    df.to_csv(path, index=False)
    pr.plot_mesh_convergence(rows, os.path.join(outdir, "mesh_convergence.png"),
                             model=model)
    return df, path


# --------------------------------------------------------------------------
def fillet_study(job, radii, key, outdir=None, session=None, mesh_mm=0.5):
    """Field at a rounded electrode corner versus the fillet radius."""
    outdir = outdir or os.path.join(RESDIR, sm.JOBS[job]["out"])
    own = session is None
    if own:
        session = FemmSession(hide=True)
        session.__enter__()
    rows = []
    try:
        for R in radii:
            model, cfg, _ = sm.build_model(job, overrides={key: R})
            gap = model.meta.get("gap_mm", 10.0)
            sm.solve(session, model, mesh_mm=min(mesh_mm, R / 4.0))
            E_c = ex.cathode_centre_field(model, gap)
            g = ex.global_maximum_field(model, n_per_edge=181,
                                        delta=min(0.02, R / 20.0))
            V = abs(model.meta.get("voltage_kV", 100.0))
            rows.append(dict(fillet_radius_mm=R, E_cathode_MVm=E_c,
                             E_max_MVm=g["E_MVm"], E_max_r_mm=g["r_mm"],
                             E_max_z_mm=g["z_mm"], E_max_surface=g["where"],
                             beta=g["E_MVm"] / (V / gap),
                             n_elements=model.meta["n_elements"]))
            print(f"   {key} = {R:5.2f} mm -> E_cath={E_c:7.4f}  "
                  f"E_max={g['E_MVm']:7.4f} MV/m  beta={rows[-1]['beta']:.3f}")
    finally:
        if own:
            session.__exit__(None, None, None)
    df = pd.DataFrame(rows)
    path = os.path.join(outdir, f"fillet_study_{key}.csv")
    df.to_csv(path, index=False)
    pr.plot_sweep(df, "fillet_radius_mm",
                  [("E_max_MVm", "global maximum field"),
                   ("E_cathode_MVm", "cathode centre field")],
                  os.path.join(outdir, f"fillet_study_{key}.png"),
                  "fillet radius  [mm]", "electric field  [MV/m]",
                  f"Effect of the {key.replace('_', ' ')} on the peak field",
                  subtitle=f"model: {job}   |   a sharp corner (radius -> 0) "
                           f"has no finite field: the peak value there is set "
                           f"by the mesh, not by physics")
    return df, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=list(sm.JOBS) + ["all"])
    a = ap.parse_args()
    jobs = list(sm.JOBS) if a.job == "all" else [a.job]
    with FemmSession(hide=True) as s:
        for j in jobs:
            print(f"\n=== mesh convergence: {j} " + "=" * (40 - len(j)))
            run_convergence(j, session=s)


if __name__ == "__main__":
    main()
