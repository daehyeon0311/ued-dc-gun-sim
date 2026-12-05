"""
solve_model.py
==============
Build -> check -> mesh -> solve -> extract -> plot, for one model.

Command line (needs FEMM 4.2 + pyFEMM)
--------------------------------------
    python -m uedgun.solve_model benchmark
    python -m uedgun.solve_model pasmans --variant published
    python -m uedgun.solve_model pasmans --variant reconstructed
    python -m uedgun.solve_model pac2013
    python -m uedgun.solve_model actual_gun
    python -m uedgun.solve_model all
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np


from uedgun import extract_results as ex
from uedgun import geometry_builder as gb
from uedgun import plot_results as pr
from uedgun import paths
from uedgun.femm_interface import FemmSession, check_model

PROJECT = paths.ROOT
CFGDIR = paths.CONFIG_DIR
RESDIR = paths.RESULTS_DIR
FEMDIR = paths.FEMM_DIR

JOBS = {
    "benchmark":   dict(family="benchmark", cfg="benchmark.yaml",
                        out="benchmark", kw={}),
    "pasmans_published": dict(family="pasmans", cfg="pasmans_reference.yaml",
                              out="pasmans", kw=dict(variant="published")),
    "pasmans_reconstructed": dict(family="pasmans",
                                  cfg="pasmans_reference.yaml", out="pasmans",
                                  kw=dict(variant="reconstructed")),
    "pasmans_cad": dict(family="pasmans", cfg="pasmans_reference.yaml",
                        out="pasmans", kw=dict(variant="cad")),
    "pac2013":     dict(family="pac2013", cfg="pac2013_reference.yaml",
                        out="pac2013", kw={}),
    "actual_gun":  dict(family="actual_gun", cfg="actual_gun.yaml",
                        out="actual_gun", kw={}),
    # design study: the same gun with an Eindhoven-style shaped cathode
    "actual_gun_shaped": dict(family="actual_gun", cfg="actual_gun.yaml",
                              out="actual_gun_shaped", kw={},
                              overrides={"cathode_profile_type": "shaped"}),
}


# --------------------------------------------------------------------------
def build_model(job_name: str, overrides: dict | None = None):
    job = JOBS[job_name]
    cfg = gb.Config.load(os.path.join(CFGDIR, job["cfg"]))
    if job.get("overrides"):
        cfg = cfg.copy_with(**job["overrides"])
    if overrides:
        cfg = cfg.copy_with(**overrides)
    model = gb.build(job["family"], cfg, **job["kw"])
    model.name = job_name
    return model, cfg, job


def solve(session: FemmSession, model, mesh_mm=None, fem_path=None,
          precision=1e-8):
    problems = check_model(model, strict=True)
    session.build(model, mesh_mm=mesh_mm, precision=precision)
    # keep the FEMM documents in the per-family folder laid out in the
    # project structure: femm_models/{benchmark,pasmans,pac2013,actual_gun}/
    fam = model.meta.get("family", "misc")
    fem_path = fem_path or os.path.join(FEMDIR, fam, model.name + ".fee")
    session.solve(fem_path)
    nn, ne = session.mesh_size()
    model.meta.update(n_nodes=nn, n_elements=ne,
                      solve_seconds=session.solve_seconds,
                      fem_file=fem_path, checks=problems)
    return model


# --------------------------------------------------------------------------
def analyse(model, outdir, make_plots=True, grid_res=(200, 300),
            zoom=None, extra_refs=None):
    """Extract the axis profiles, surface fields and field maxima of a solved
    model, write them as CSV/JSON and draw the standard figures."""
    os.makedirs(outdir, exist_ok=True)
    gap = model.meta.get("gap_mm", 10.0)
    fam = model.meta.get("family", "")

    # -- on-axis profiles ---------------------------------------------------
    z0 = 0.0
    z1 = model.meta.get("axis_zmax", gap * 4.0)
    axis = ex.axis_profile(model, z0, z1, n=901)
    ex.write_axis_csvs(model, axis, outdir)

    # -- cathode centre field ----------------------------------------------
    E_cath = ex.cathode_centre_field(model, gap)

    # -- electrode surface fields ------------------------------------------
    rc, zc, sc, Ec = ex.electrode_surface_fields(model, ["cathode"])
    ex.write_csv(os.path.join(outdir, "cathode_surface_field.csv"),
                 ["r_mm", "z_mm", "s_mm", "E_MVm"],
                 list(zip(rc, zc, sc, Ec)),
                 [f"model: {model.name}", "field on the cathode / HV electrode"])
    ra, za, sa, Ea = ex.electrode_surface_fields(model, ["anode"])
    if len(ra):
        ex.write_csv(os.path.join(outdir, "anode_surface_field.csv"),
                     ["r_mm", "z_mm", "s_mm", "E_MVm"],
                     list(zip(ra, za, sa, Ea)),
                     [f"model: {model.name}", "field on the grounded anode"])

    # -- global maximum -----------------------------------------------------
    gmax = ex.global_maximum_field(model)
    V = abs(model.meta.get("voltage_kV", 100.0))
    beta = gmax["E_MVm"] / (V / gap) if gap else float("nan")
    ex.write_csv(os.path.join(outdir, "maximum_field.csv"),
                 ["quantity", "value", "unit", "r_mm", "z_mm", "surface"],
                 [["cathode_centre_field", f"{E_cath:.4f}", "MV/m", 0.0, 0.0,
                   "cathode"],
                  ["global_maximum_field", f"{gmax['E_MVm']:.4f}", "MV/m",
                   f"{gmax['r_mm']:.4f}", f"{gmax['z_mm']:.4f}",
                   gmax["where"]],
                  ["uniform_field_V_over_d", f"{V/gap:.4f}", "MV/m", "", "",
                   "reference"],
                  ["field_enhancement_beta", f"{beta:.4f}", "-", "", "",
                   "Emax/(|V|/gap)"],
                  ["n_elements", model.meta.get("n_elements"), "-", "", "", ""],
                  ["solve_seconds",
                   f"{model.meta.get('solve_seconds', float('nan')):.2f}",
                   "s", "", "", ""]],
                 [f"model: {model.name}",
                  f"V(cathode) = {model.meta.get('voltage_kV')} kV, "
                  f"gap = {gap} mm"])

    summary = dict(model=model.name, family=fam,
                   voltage_kV=model.meta.get("voltage_kV"), gap_mm=gap,
                   E_cathode_MVm=E_cath, E_max_MVm=gmax["E_MVm"],
                   E_max_r_mm=gmax["r_mm"], E_max_z_mm=gmax["z_mm"],
                   E_max_surface=gmax["where"], beta=beta,
                   V_over_d_MVm=V / gap,
                   n_elements=model.meta.get("n_elements"),
                   n_nodes=model.meta.get("n_nodes"),
                   solve_seconds=model.meta.get("solve_seconds"),
                   per_surface={k: {kk: float(vv) for kk, vv in v.items()}
                                for k, v in gmax["per_surface"].items()})
    with open(os.path.join(outdir, f"summary_{model.name}.json"), "w",
              encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)

    if not make_plots:
        return summary, axis, None

    # -- field maps ---------------------------------------------------------
    rmin, rmax, zmin, zmax = model.bbox()
    if zoom is None:
        zoom = (0.0, min(rmax, 2.6 * gap + 12.0),
                max(zmin, -2.0 * gap - 6.0), min(zmax, 2.6 * gap + 6.0))
    grid = ex.sample_grid(model, zoom[0], zoom[1], zoom[2], zoom[3],
                          nr=grid_res[0], nz=grid_res[1])
    pr.plot_field_map(model, grid, os.path.join(outdir, "potential.png"),
                      kind="V", zoom=zoom)
    pr.plot_field_map(model, grid, os.path.join(outdir, "field.png"),
                      kind="E", zoom=zoom)
    pr.plot_field_map(model, grid, os.path.join(outdir, "field_vectors.png"),
                      kind="E", zoom=zoom, vector=True)

    refs = dict(extra_refs or {})
    if "reference_E_cathode_MVm" in model.meta:
        refs["published E(cathode)"] = model.meta["reference_E_cathode_MVm"]
    if "analytic_E_MVm" in model.meta:
        refs["analytic V/d"] = model.meta["analytic_E_MVm"]
    pr.plot_axis_profiles(model, axis, os.path.join(outdir, "axis_field.png"),
                          reference=refs or None)

    surf = {"cathode / HV electrode": (rc, Ec)}
    if len(ra):
        surf["grounded anode"] = (ra, Ea)
    pr.plot_surface_field(model, surf,
                          os.path.join(outdir, "surface_field.png"))

    nodes, tris = FemmSession.mesh_triangles()
    pr.plot_mesh(model, nodes, tris, os.path.join(outdir, "mesh.png"),
                 zoom=zoom)
    pr.plot_geometry(model, os.path.join(outdir, "geometry.png"))
    return summary, axis, grid


# --------------------------------------------------------------------------
def run_job(job_name, mesh_mm=None, make_plots=True, outdir=None,
            overrides=None, session=None):
    model, cfg, job = build_model(job_name, overrides)
    outdir = outdir or os.path.join(RESDIR, job["out"])
    own = session is None
    if own:
        session = FemmSession(hide=True)
        session.__enter__()
    try:
        solve(session, model, mesh_mm=mesh_mm)
        summary, axis, grid = analyse(model, outdir, make_plots=make_plots)
    finally:
        if own:
            session.__exit__(None, None, None)
    return model, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=list(JOBS) + ["all", "pasmans"])
    ap.add_argument("--variant", default=None)
    ap.add_argument("--mesh-mm", type=float, default=None)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()

    if a.job == "pasmans":
        names = [f"pasmans_{a.variant or 'reconstructed'}"]
    elif a.job == "all":
        names = list(JOBS)
    else:
        names = [a.job]

    with FemmSession(hide=True) as s:
        for n in names:
            t0 = time.perf_counter()
            print(f"\n=== {n} " + "=" * (60 - len(n)))
            model, summary = run_job(n, mesh_mm=a.mesh_mm,
                                     make_plots=not a.no_plots, session=s)
            print(f"  elements        : {summary['n_elements']:,}")
            print(f"  solve time      : {summary['solve_seconds']:.2f} s")
            print(f"  V/d             : {summary['V_over_d_MVm']:.4f} MV/m")
            print(f"  E(cathode centre): {summary['E_cathode_MVm']:.4f} MV/m")
            print(f"  E(max)          : {summary['E_max_MVm']:.4f} MV/m  at "
                  f"(r={summary['E_max_r_mm']:.3f}, "
                  f"z={summary['E_max_z_mm']:.3f}) mm on "
                  f"'{summary['E_max_surface']}'")
            print(f"  beta = Emax/(V/d): {summary['beta']:.4f}")
            print(f"  wall clock      : {time.perf_counter()-t0:.1f} s")


if __name__ == "__main__":
    main()
