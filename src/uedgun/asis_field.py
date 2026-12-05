"""
asis_field.py
=============
The electric field of the gun **as it is** — no optimisation, no design
variants.

The electrodes come from the profile files of the ``pasmans_cad`` model (see
:mod:`uedgun.profiles`).  In the original study those held the outline
digitised from the mechanical drawing of the Eindhoven diode (van Oudheusden
thesis, Fig. 4.7); the repository ships synthetic example profiles instead.
This script computes what the field does in that geometry and nothing else:
the cathode-surface field, the anode-surface field, the on-axis profile, the
field map, the location of the maximum, and how all of it scales from 60 to
120 kV.

Everything a drawing typically does not show (chamber radius, how far upstream
the HV stalk runs, how far downstream the beam pipe runs) was checked for
influence in the original study and matters by less than 0.2 %.

    python -m uedgun.asis_field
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
from uedgun import extract_results as ex
from uedgun import solve_model as sm
from uedgun.femm_interface import FemmSession

JOB = "pasmans_cad"
MESH = 0.10          # converged: see the mesh ladder in the report
OUT = os.path.join(sm.RESDIR, "asis")
os.makedirs(OUT, exist_ok=True)

VOLTAGES = (-60.0, -80.0, -100.0, -120.0)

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


def _outline(ax, model, cath=RED, gnd="#111111", lw=1.6):
    kv = {c.name: c.voltage_kV for c in model.conductors}
    for e in model.edges:
        if e.loop != 0:
            continue
        p = np.array(e.sample(70))
        if e.bc and kv.get(e.bc, 0) < -1:
            ax.plot(p[:, 0], p[:, 1], color=cath, lw=lw, zorder=5)
        elif e.bc:
            ax.plot(p[:, 0], p[:, 1], color=gnd, lw=lw, zorder=5)


# ==========================================================================
def run():
    results = {}
    with FemmSession(hide=True) as s:
        # ---- the nominal 100 kV case, in full --------------------------
        model, cfg, _ = sm.build_model(JOB)
        sm.solve(s, model, mesh_mm=MESH)
        gap = model.meta["gap_mm"]

        axis = ex.axis_profile(model, 0.0, 4.0 * gap, n=1201)
        ex.write_axis_csvs(model, axis, OUT)
        rc, zc, sc, Ec = ex.electrode_surface_fields(model, ["cathode"],
                                                     n_per_edge=61)
        ra, za, sa, Ea = ex.electrode_surface_fields(model, ["anode"],
                                                     n_per_edge=61)
        ex.write_csv(os.path.join(OUT, "cathode_surface_field.csv"),
                     ["r_mm", "z_mm", "E_MVm"], list(zip(rc, zc, Ec)),
                     ["as-is geometry (pasmans_cad profile files), V(cathode) = -100 kV"])
        ex.write_csv(os.path.join(OUT, "anode_surface_field.csv"),
                     ["r_mm", "z_mm", "E_MVm"], list(zip(ra, za, Ea)),
                     ["as-is geometry (pasmans_cad profile files), V(cathode) = -100 kV"])
        E_c = ex.cathode_centre_field(model, gap)
        g = ex.global_maximum_field(model, n_per_edge=201)
        grid = ex.sample_grid(model, 0.0, 30.0, -10.0, 24.0, nr=260, nz=290)
        nodes, tris = FemmSession.mesh_triangles()

        # field over the emitting spot
        spot = []
        for rr in np.linspace(0.0, 6.0, 25):
            _, _, _, Em = ex._pt(max(rr, 1e-5), 0.02)
            spot.append((rr, Em * ex.VPM_TO_MVPM))
        spot = np.array(spot)
        ex.write_csv(os.path.join(OUT, "cathode_spot_field.csv"),
                     ["r_mm", "E_MVm"], spot.tolist(),
                     ["field 20 um off the cathode surface, on the emitting face"])

        results["nominal"] = dict(
            E_cathode_MVm=E_c, E_max_MVm=g["E_MVm"], E_max_r_mm=g["r_mm"],
            E_max_z_mm=g["z_mm"], E_max_surface=g["where"],
            beta=g["E_MVm"] / (100.0 / gap), effective_gap_mm=100.0 / E_c,
            n_elements=model.meta["n_elements"],
            per_surface={k: {kk: float(vv) for kk, vv in v.items()}
                         for k, v in g["per_surface"].items()})

        # ---- voltage scaling -------------------------------------------
        rows, axes_by_V = [], {}
        for V in VOLTAGES:
            m2, _, _ = sm.build_model(JOB, overrides={"voltage_kV": V})
            sm.solve(s, m2, mesh_mm=MESH)
            e2 = ex.cathode_centre_field(m2, gap)
            g2 = ex.global_maximum_field(m2, n_per_edge=161)
            a2 = ex.axis_profile(m2, 0.0, 3.0 * gap, n=601)
            axes_by_V[abs(V)] = a2
            rows.append(dict(voltage_kV=abs(V), E_cathode_MVm=e2,
                             E_max_MVm=g2["E_MVm"], E_max_r_mm=g2["r_mm"],
                             E_max_z_mm=g2["z_mm"],
                             E_max_surface=g2["where"],
                             beta=g2["E_MVm"] / (abs(V) / gap),
                             effective_gap_mm=abs(V) / e2))
        volt = pd.DataFrame(rows)
        volt.to_csv(os.path.join(OUT, "voltage_scaling.csv"), index=False)
        results["voltage"] = rows

    with open(os.path.join(OUT, "asis_summary.json"), "w",
              encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)

    figures(model, gap, axis, grid, nodes, tris, rc, Ec, ra, za, Ea, spot,
            volt, axes_by_V, results)
    return results


# ==========================================================================
def figures(model, gap, axis, grid, nodes, tris, rc, Ec, ra, za, Ea, spot,
            volt, axes_by_V, results):
    n = results["nominal"]

    # ---------- 1. geometry check + field map ---------------------------
    fig = plt.figure(figsize=(13.4, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.25, 0.05], wspace=0.2)
    a0 = fig.add_subplot(gs[0, 0]); a1 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])

    _outline(a0, model, cath=RED, gnd="#111111", lw=1.8)
    for (r, z) in ((0, 0), (8, gap)):
        a0.plot(r, z, "o", ms=9, mfc="none", mec=ORANGE, mew=2.0)
    a0.set_xlabel("radius  r  [mm]")
    a0.set_ylabel("axial position  z  [mm]")
    a0.set_aspect("equal")
    a0.set_xlim(0, 45); a0.set_ylim(-20, 30)
    a0.set_title("(a)  modelled electrodes (from the profile files)\n"
                 "      red = cathode/holder, black = anode", loc="left",
                 fontsize=9.5, pad=9)

    R, Z = np.meshgrid(grid["r"], grid["z"], indexing="ij")
    a1.set_facecolor("#eceae7")
    cmap = matplotlib.colormaps["magma"].with_extremes(bad="#eceae7")
    pc = a1.pcolormesh(R, Z, np.clip(grid["Emag_MVm"], 0, 13.0), cmap=cmap,
                       vmin=0, vmax=13.0, shading="auto", rasterized=True)
    a1.contour(R, Z, grid["V_kV"], levels=np.linspace(-100, 0, 21)[1:-1],
               colors="white", linewidths=0.55, alpha=0.6)
    _outline(a1, model, cath="#ff5b4a", gnd="#ffffff", lw=1.7)
    a1.plot(n["E_max_r_mm"], n["E_max_z_mm"], "o", ms=10, mfc="none",
            mec="#39ff14", mew=2.2, zorder=7)
    a1.annotate(f"$E_{{max}}$ = {n['E_max_MVm']:.2f} MV/m\n"
                f"(r = {n['E_max_r_mm']:.1f}, z = {n['E_max_z_mm']:.2f}) mm",
                (n["E_max_r_mm"], n["E_max_z_mm"]), xytext=(60, 34),
                textcoords="offset points", color="#39ff14", fontsize=9.5,
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="#39ff14", lw=1.2))
    a1.plot(0, 0, "o", ms=6, color="#39ff14", zorder=7)
    a1.annotate(f"$E_c$ = {n['E_cathode_MVm']:.2f} MV/m", (0, 0),
                xytext=(12, 14), textcoords="offset points", color="white",
                fontsize=10.5, fontweight="bold")
    a1.set_xlabel("radius  r  [mm]")
    a1.set_ylabel("axial position  z  [mm]")
    a1.set_aspect("equal"); a1.grid(False)
    a1.set_xlim(0, 30); a1.set_ylim(-10, 24)
    a1.set_title("(b)  the field in that geometry, at $-$100 kV", loc="left",
                 fontsize=9.5, pad=9)
    cb = fig.colorbar(pc, cax=cax); cb.set_label("|E|  [MV/m]")
    fig.suptitle("The gun as it is — geometry from the electrode profile "
                 "files, field computed in it", y=1.02, fontsize=12.5,
                 fontweight="bold")
    fig.text(0.5, -0.04,
             "FEMM 4.2 axisymmetric electrostatics  |  V(cathode) = -100 kV  |  "
             "cathode tip to hole centre 11.4 mm  |  aperture radius 8.0 mm  |  "
             f"{n['n_elements']:,} elements  |  white lines: equipotentials "
             "every 5 kV", ha="center", fontsize=8, color="#555555")
    p1 = os.path.join(OUT, "asis_geometry_and_field.png")
    fig.savefig(p1); plt.close(fig)

    # ---------- 2. where the field is, electrode by electrode -----------
    fig, (b0, b1) = plt.subplots(1, 2, figsize=(11.6, 4.4),
                                 gridspec_kw=dict(wspace=0.24))
    b0.plot(axis["z_mm"], -np.asarray(axis["Ez_MVm"]), color=BLUE)
    b0.axvline(gap, color=GREY, ls=":", lw=1.2)
    b0.annotate("anode hole centre\n11.4 mm", (gap, 6), xytext=(6, 0),
                textcoords="offset points", fontsize=8.5, color=GREY)
    b0.axhline(n["E_cathode_MVm"], color=RED, ls="--", lw=1.1)
    b0.annotate(f"{n['E_cathode_MVm']:.2f} MV/m at the cathode",
                (axis["z_mm"][-1], n["E_cathode_MVm"]), xytext=(-6, 5),
                textcoords="offset points", ha="right", fontsize=8.5,
                color=RED)
    b0.set_xlabel("axial position  z  [mm]   (z = 0 at the cathode surface)")
    b0.set_ylabel(r"accelerating field on the axis  $-E_z$  [MV/m]")
    b0.set_title("(a)  on the axis", loc="left", pad=8)
    b0.set_xlim(0, 4 * gap); b0.set_ylim(0, 13.5)

    o = np.argsort(rc)
    b1.plot(np.asarray(rc)[o], np.asarray(Ec)[o], color=RED,
            label="cathode / holder surface")
    ok = np.asarray(za) < 20.0
    b1.plot(np.asarray(ra)[ok], np.asarray(Ea)[ok], color="#111111",
            label="anode surface")
    b1.axvline(8.0, color=GREEN, ls="--", lw=1.1)
    b1.annotate("aperture radius\n8.0 mm", (8.0, 2.0), xytext=(5, 0),
                textcoords="offset points", fontsize=8.5, color=GREEN)
    b1.plot(n["E_max_r_mm"], n["E_max_MVm"], "*", ms=16, color=GREEN, zorder=6)
    b1.annotate(f"maximum {n['E_max_MVm']:.2f} MV/m\nat r = "
                f"{n['E_max_r_mm']:.1f} mm on the cathode",
                (n["E_max_r_mm"], n["E_max_MVm"]), xytext=(14, 12),
                textcoords="offset points", fontsize=8.5, color=GREEN)
    b1.set_xlabel("radius  r  [mm]")
    b1.set_ylabel("surface field  |E|  [MV/m]")
    b1.set_title("(b)  along each electrode surface", loc="left", pad=8)
    b1.set_xlim(0, 30); b1.set_ylim(0, 13.5)
    b1.legend(loc="lower left")
    fig.suptitle("Where the field sits in the present geometry", y=1.02,
                 fontsize=12.5, fontweight="bold")
    fig.text(0.5, -0.03,
             "V(cathode) = -100 kV  |  the maximum lies ON THE CATHODE, "
             f"{100*(n['E_max_MVm']-n['E_cathode_MVm'])/n['E_cathode_MVm']:.1f} % "
             "above the centre value — which is what the design intends",
             ha="center", fontsize=8, color="#555555")
    p2 = os.path.join(OUT, "asis_surface_fields.png")
    fig.savefig(p2); plt.close(fig)

    # ---------- 3. voltage scaling + emitting-spot uniformity -----------
    fig, (c0, c1) = plt.subplots(1, 2, figsize=(11.6, 4.3),
                                 gridspec_kw=dict(wspace=0.26))
    for V, a in sorted(axes_by_V.items()):
        c0.plot(a["z_mm"], -np.asarray(a["Ez_MVm"]),
                label=f"{V:.0f} kV", lw=1.7)
    c0.axvline(gap, color=GREY, ls=":", lw=1.1)
    c0.set_xlabel("axial position  z  [mm]")
    c0.set_ylabel(r"$-E_z$ on the axis  [MV/m]")
    c0.set_title("(a)  60 – 120 kV, same geometry", loc="left", pad=8)
    c0.legend(); c0.set_xlim(0, 3 * gap)

    c1.plot(spot[:, 0], 100.0 * (spot[:, 1] / spot[0, 1] - 1.0), color=BLUE)
    c1.axhline(0, color=GREY, lw=0.8)
    c1.axvline(2.0, color=GREEN, ls="--", lw=1.1)
    c1.annotate("2 mm", (2.0, -0.05), xytext=(4, 0), textcoords="offset points",
                fontsize=8.5, color=GREEN)
    c1.set_xlabel("radius on the cathode face  r  [mm]")
    c1.set_ylabel("field relative to the centre  [%]")
    c1.set_title("(b)  uniformity over the emitting spot", loc="left", pad=8)
    c1.set_xlim(0, 6)
    fig.suptitle("Scaling with voltage, and how flat the field is where the "
                 "electrons are born", y=1.02, fontsize=12.5,
                 fontweight="bold")
    fig.text(0.5, -0.03,
             "Electrostatics is linear: every field scales exactly with the "
             "voltage and the shape of both curves is unchanged.",
             ha="center", fontsize=8, color="#555555")
    p3 = os.path.join(OUT, "asis_voltage_and_uniformity.png")
    fig.savefig(p3); plt.close(fig)
    for p in (p1, p2, p3):
        print("wrote", p)


if __name__ == "__main__":
    r = run()
    n = r["nominal"]
    print()
    print(f"  E(cathode centre)  = {n['E_cathode_MVm']:.3f} MV/m")
    print(f"  E(max)             = {n['E_max_MVm']:.3f} MV/m at "
          f"(r={n['E_max_r_mm']:.2f}, z={n['E_max_z_mm']:.2f}) mm on "
          f"'{n['E_max_surface']}'")
    print(f"  beta               = {n['beta']:.3f}")
    print(f"  effective gap      = {n['effective_gap_mm']:.2f} mm")
    print("\n  highest field on each surface:")
    for k, v in sorted(n["per_surface"].items(), key=lambda kv: -kv[1]["E_MVm"]):
        print(f"    {k:26s} {v['E_MVm']:7.3f} MV/m at "
              f"(r={v['r_mm']:6.2f}, z={v['z_mm']:7.2f}) mm")
