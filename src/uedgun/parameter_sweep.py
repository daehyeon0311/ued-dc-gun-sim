"""
parameter_sweep.py
==================
Automated parameter sweeps of the axisymmetric FEMM model.

Sweeps 
--------------------------------------------
    voltage                 60, 80, 100, 120 kV
    cathode-anode gap        8, 10, 11.4, 12, 15 mm
    anode aperture radius    4, 6, 8, 10, 12 mm
    cathode holder edge R    0.5, 1, 2, 3, 5 mm
    anode edge radius        0.2, 0.5, 1, 2 mm

For every point it records the cathode centre field, the global maximum field
and where it sits, the field uniformity over the emitting spot, and the field
enhancement factor

        beta = E_max / (|V| / gap)

    python -m uedgun.parameter_sweep actual_gun
    python -m uedgun.parameter_sweep all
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

RESDIR = sm.RESDIR
SWEEPDIR = os.path.join(RESDIR, "parameter_sweep")

BEAM_RADIUS_MM = 2.0      # radius over which the emitting spot must see a
                          # uniform accelerating field

SWEEPS = {
    "voltage":        ("voltage_kV", [-60.0, -80.0, -100.0, -120.0],
                       "cathode potential  |V|  [kV]"),
    "gap":            ("gap_mm", [8.0, 10.0, 11.4, 12.0, 15.0],
                       "cathode-anode gap  [mm]"),
    "anode_aperture": ("anode_aperture_radius_mm", [4.0, 6.0, 8.0, 10.0, 12.0],
                       "anode aperture radius  [mm]"),
    "cathode_edge":   ("cathode_edge_radius_mm", [0.5, 1.0, 2.0, 3.0, 5.0],
                       "cathode holder edge fillet radius  [mm]"),
    "anode_edge":     ("anode_edge_radius_mm", [0.2, 0.5, 1.0, 2.0],
                       "anode aperture edge radius  [mm]"),
}


# --------------------------------------------------------------------------
def metrics(model, mesh_hint=0.4):
    """All figures of merit of one solved model."""
    gap = model.meta.get("gap_mm", 10.0)
    V = abs(model.meta.get("voltage_kV", 100.0))
    E_c = ex.cathode_centre_field(model, gap)

    # field uniformity across the emitting spot, measured on the cathode face
    delta = 0.005 * gap
    Es = []
    for rr in np.linspace(0.0, BEAM_RADIUS_MM, 9):
        _, _, _, Em = ex._pt(max(rr, 1e-5), 2.0 * delta)
        Es.append(Em * ex.VPM_TO_MVPM)
    Es = np.array(Es)
    uni = 100.0 * (Es[-1] - Es[0]) / Es[0] if Es[0] > 0 else math.nan

    g = ex.global_maximum_field(model, n_per_edge=161)
    per = g["per_surface"]

    def best(*tags):
        v = -1.0
        for k, rec in per.items():
            if any(t in k for t in tags) and rec["E_MVm"] > v:
                v = rec["E_MVm"]
        return v if v > 0 else math.nan

    # how far the accelerating field stays within 10 % of its cathode value
    axis = ex.axis_profile(model, 0.0, gap, n=201)
    Ez0 = abs(axis["Ez_MVm"][0])
    flat = axis["z_mm"][np.abs(axis["Ez_MVm"]) >= 0.9 * Ez0]
    flat_len = float(flat.max() - flat.min()) if len(flat) else 0.0

    return dict(
        E_cathode_MVm=E_c,
        E_cathode_edge_MVm=best("cathode_fillet"),
        E_cathode_surface_max_MVm=best("cathode"),
        E_anode_MVm=best("anode"),
        E_max_MVm=g["E_MVm"], E_max_r_mm=g["r_mm"], E_max_z_mm=g["z_mm"],
        E_max_surface=g["where"],
        V_over_d_MVm=V / gap,
        beta=g["E_MVm"] / (V / gap),
        cathode_enhancement=E_c / (V / gap),
        uniformity_over_2mm_pct=uni,
        axis_flat_length_mm=flat_len,
        meets_10MVm=bool(E_c >= 10.0),
        n_elements=model.meta.get("n_elements"),
        solve_seconds=round(model.meta.get("solve_seconds", math.nan), 3),
    )


# --------------------------------------------------------------------------
def run_sweep(job, sweep_name, session, mesh_mm=0.4, values=None):
    key, vals, xlabel = SWEEPS[sweep_name]
    vals = values if values is not None else vals
    rows = []
    for v in vals:
        model, cfg, _ = sm.build_model(job, overrides={key: v})
        h = mesh_mm
        if "edge_radius" in key:
            h = min(mesh_mm, float(v) / 4.0)
        sm.solve(session, model, mesh_mm=h)
        rec = dict(sweep=sweep_name, parameter=key, value=abs(float(v)),
                   signed_value=float(v))
        rec.update(metrics(model))
        rows.append(rec)
        print(f"   {key} = {v:<8g} -> E_cath = {rec['E_cathode_MVm']:7.4f}  "
              f"E_max = {rec['E_max_MVm']:7.4f} MV/m  beta = {rec['beta']:5.3f}"
              f"  at (r={rec['E_max_r_mm']:6.2f}, z={rec['E_max_z_mm']:6.2f}) "
              f"on '{rec['E_max_surface']}'")
    return pd.DataFrame(rows)


def plot_one(df, sweep_name, job, outdir):
    key, _, xlabel = SWEEPS[sweep_name]
    refs = {}
    if sweep_name in ("gap", "voltage", "anode_aperture", "cathode_edge"):
        refs = {"design target 10 MV/m": 10.0}
    pr.plot_sweep(
        df, "value",
        [("E_cathode_MVm", "cathode centre field  $E_c$"),
         ("E_max_MVm", "global maximum field  $E_{max}$"),
         ("V_over_d_MVm", "uniform-field reference  |V|/d")],
        os.path.join(outdir, f"sweep_{job}_{sweep_name}_field.png"),
        xlabel, "electric field  [MV/m]",
        f"{sweep_name.replace('_', ' ')} sweep",
        subtitle=f"model: {job}   |   FEMM 4.2 axisymmetric electrostatics",
        refs=refs)
    pr.plot_sweep(
        df, "value",
        [("beta", r"$\beta = E_{max}/(|V|/d)$"),
         ("cathode_enhancement", r"$E_c/(|V|/d)$")],
        os.path.join(outdir, f"sweep_{job}_{sweep_name}_beta.png"),
        xlabel, "field enhancement factor  [-]",
        f"Field enhancement vs. {sweep_name.replace('_', ' ')}",
        subtitle=f"model: {job}")


def run_all(job, sweeps=None, mesh_mm=0.4):
    os.makedirs(SWEEPDIR, exist_ok=True)
    sweeps = sweeps or list(SWEEPS)
    frames = []
    with FemmSession(hide=True) as s:
        for name in sweeps:
            print(f"\n--- sweep '{name}' on model '{job}' "
                  + "-" * (34 - len(name)))
            df = run_sweep(job, name, s, mesh_mm=mesh_mm)
            df["model"] = job
            frames.append(df)
            plot_one(df, name, job, SWEEPDIR)
    out = pd.concat(frames, ignore_index=True)
    path = os.path.join(SWEEPDIR, f"parameter_sweep_{job}.csv")
    out.to_csv(path, index=False)
    print(f"\nwrote {path}")
    return out, path


# --------------------------------------------------------------------------
def plate_radius_study(session=None, radii=(15, 20, 30, 45, 60, 90, 120),
                       mesh_mm=0.6):
    """Benchmark-only: does the centre field approach V/d as the plate grows?"""
    own = session is None
    if own:
        session = FemmSession(hide=True); session.__enter__()
    rows = []
    try:
        for Rp in radii:
            model, cfg, _ = sm.build_model(
                "benchmark", overrides={"plate_radius_mm": float(Rp)})
            sm.solve(session, model, mesh_mm=mesh_mm)
            gap = model.meta["gap_mm"]
            Ec = ex.cathode_centre_field(model, gap)
            an = model.meta["analytic_E_MVm"]
            g = ex.global_maximum_field(model, n_per_edge=161)
            rows.append(dict(plate_radius_mm=float(Rp),
                             plate_radius_over_gap=Rp / gap,
                             E_centre_MVm=Ec, analytic_MVm=an,
                             error_pct=100.0 * (Ec - an) / an,
                             E_edge_MVm=g["E_MVm"],
                             n_elements=model.meta["n_elements"]))
            print(f"   R_plate = {Rp:6.1f} mm (R/d = {Rp/gap:5.2f}) -> "
                  f"E_centre = {Ec:8.5f} MV/m  "
                  f"({rows[-1]['error_pct']:+.4f} % vs V/d)")
    finally:
        if own:
            session.__exit__(None, None, None)
    df = pd.DataFrame(rows)
    out = os.path.join(RESDIR, "benchmark", "plate_radius_study.csv")
    df.to_csv(out, index=False)
    pr.plot_sweep(df, "plate_radius_mm",
                  [("E_centre_MVm", "FEMM centre field"),
                   ("analytic_MVm", "analytic  V/d")],
                  os.path.join(RESDIR, "benchmark", "plate_radius_study.png"),
                  "plate radius  [mm]", "electric field  [MV/m]",
                  "Parallel-plate benchmark: centre field vs. plate radius",
                  subtitle="gap = 11.4 mm, V = -100 kV, "
                           "analytic V/d = 8.7719 MV/m")
    return df, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=list(sm.JOBS) + ["all"])
    ap.add_argument("--sweeps", nargs="*", default=None)
    ap.add_argument("--mesh-mm", type=float, default=0.4)
    a = ap.parse_args()
    jobs = ["actual_gun"] if a.job == "all" else [a.job]
    for j in jobs:
        run_all(j, sweeps=a.sweeps, mesh_mm=a.mesh_mm)


if __name__ == "__main__":
    main()
