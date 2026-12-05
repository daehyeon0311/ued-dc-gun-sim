"""
summary_figures.py
==================
The publication-quality composite figures used in the final report.  Each one
answers one question and is meant to be readable on its own: title, axis labels
with units, the model and the calculation conditions.

    python -m uedgun.summary_figures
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
from matplotlib.patches import Rectangle

from uedgun import extract_results as ex
from uedgun import solve_model as sm
from uedgun.femm_interface import FemmSession

RES = sm.RESDIR
FIGDIR = os.path.join(sm.PROJECT, "results", "summary")
os.makedirs(FIGDIR, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 220, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "axes.grid": True, "grid.alpha": 0.22, "grid.linewidth": 0.5,
    "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 1.8,
    "axes.axisbelow": True, "figure.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
})

BLUE, RED, GREY, GREEN, ORANGE = ("#1f6fb4", "#c0392b", "#7f8c8d", "#1e8449",
                                  "#d68910")
NL = chr(10)          # newline, kept as a name so long labels stay readable


def _summary(job):
    d = sm.JOBS[job]["out"]
    hits = sorted(glob.glob(os.path.join(RES, d, f"summary_{job}.json")))
    if not hits:
        return None
    with open(hits[-1], encoding="utf-8") as fh:
        return json.load(fh)


def _outline(ax, model, cathode_col=RED, gnd_col="#111111", lw=1.6):
    kv = {c.name: c.voltage_kV for c in model.conductors}
    for e in model.edges:
        if e.loop != 0:
            continue
        p = np.array(e.sample(60))
        if e.bc and kv.get(e.bc, 0) < -1:
            ax.plot(p[:, 0], p[:, 1], color=cathode_col, lw=lw, zorder=4)
        elif e.bc:
            ax.plot(p[:, 0], p[:, 1], color=gnd_col, lw=lw, zorder=4)


# ==========================================================================
def fig_design_lever(session):
    """Flat vs shaped cathode: the single most important result."""
    panels = []
    for job, label in (("actual_gun", "(a)  flat holder face + 2 mm rim fillet"),
                       ("actual_gun_shaped",
                        "(b)  shaped cathode, R = 30 mm spherical nose")):
        model, cfg, _ = sm.build_model(job)
        sm.solve(session, model, mesh_mm=0.3)
        gap = model.meta["gap_mm"]
        g = ex.sample_grid(model, 0.0, 26.0, -8.0, 20.0, nr=230, nz=250)
        s = _summary(job)
        panels.append((job, label, model, g, s, gap))

    vmax = max(np.nanpercentile(p[3]["Emag_MVm"], 99.9) for p in panels)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.0),
                             gridspec_kw=dict(wspace=0.16))
    for ax, (job, label, model, g, s, gap) in zip(axes, panels):
        R, Z = np.meshgrid(g["r"], g["z"], indexing="ij")
        ax.set_facecolor("#eceae7")
        cmap = matplotlib.colormaps["magma"].with_extremes(bad="#eceae7")
        pc = ax.pcolormesh(R, Z, np.clip(g["Emag_MVm"], 0, vmax), cmap=cmap,
                           vmin=0, vmax=vmax, shading="auto", rasterized=True)
        lv = np.linspace(-100, 0, 21)[1:-1]
        ax.contour(R, Z, g["V_kV"], levels=lv, colors="white", linewidths=0.5,
                   alpha=0.55)
        _outline(ax, model, cathode_col="#ff5b4a", gnd_col="#ffffff", lw=1.7)
        ax.plot(s["E_max_r_mm"], s["E_max_z_mm"], "o", ms=9, mfc="none",
                mec="#39ff14", mew=2.0, zorder=6)
        ax.annotate(f"$E_{{max}}$ = {s['E_max_MVm']:.1f} MV/m",
                    (s["E_max_r_mm"], s["E_max_z_mm"]),
                    xytext=(16, -26), textcoords="offset points",
                    color="#39ff14", fontsize=9.5, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color="#39ff14", lw=1.2))
        ax.plot(0, 0, "o", ms=6, color="#39ff14", zorder=6)
        ax.annotate(f"$E_c$ = {s['E_cathode_MVm']:.2f} MV/m",
                    (0, 0), xytext=(12, 16), textcoords="offset points",
                    color="white", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("radius  r  [mm]")
        ax.set_title(label, pad=8, loc="left")
        ax.set_aspect("equal"); ax.grid(False)
        ax.set_xlim(0, 26); ax.set_ylim(-8, 20)
    axes[0].set_ylabel("axial position  z  [mm]   (beam travels towards +z)")
    axes[1].set_yticklabels([])
    cb = fig.colorbar(pc, ax=axes, pad=0.015, fraction=0.035)
    cb.set_label("electric field magnitude  |E|  [MV/m]")
    fig.suptitle("Shaping the cathode electrode is the dominant design lever",
                 y=1.005, fontsize=12.5, fontweight="bold")
    fig.text(0.5, 0.008,
             "FEMM 4.2 axisymmetric electrostatics  |  V(cathode) = -100 kV  |  "
             "cathode-anode gap 11.4 mm  |  anode aperture radius 8.0 mm  |  "
             "white lines: equipotentials every 5 kV",
             ha="center", fontsize=8, color="#555555")
    p = os.path.join(FIGDIR, "fig1_design_lever.png")
    fig.savefig(p); plt.close(fig)
    return p


# ==========================================================================
def fig_validation_chain():
    """Three independent methods on the benchmark, then the literature."""
    bm = _summary("benchmark")
    poi = pd.read_csv(os.path.join(sm.PROJECT, "superfish", "results",
                                   "femm_vs_poisson_summary.csv"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.2),
                                 gridspec_kw=dict(wspace=0.28,
                                                  width_ratios=[1, 1.25]))

    # ---- panel a: benchmark, three methods -------------------------------
    names = ["analytic\n$V/d$", "FEMM 4.2\n(FEM)", "LANL POISSON\n(FD)"]
    vals = [8.771930,
            float(bm["E_cathode_MVm"]),
            float(poi[poi.model == "benchmark"]["poisson_E_cathode_MVm"].iloc[0])]
    cols = [GREY, BLUE, RED]
    b = a1.bar(names, np.array(vals) - 8.7715, bottom=8.7715, color=cols,
               width=0.6)
    a1.set_ylim(8.7715, 8.7725)
    a1.set_ylabel("cathode field  $E_c$  [MV/m]")
    a1.set_title("(a)  parallel-plate benchmark:\nthree independent methods",
                 loc="left", pad=8)
    for rect, v in zip(b, vals):
        a1.annotate(f"{v:.6f}", (rect.get_x() + rect.get_width() / 2, v),
                    xytext=(0, 5), textcoords="offset points", ha="center",
                    fontsize=9, fontweight="bold")
    a1.axhline(8.771930, color=GREY, ls="--", lw=1.0)
    a1.grid(axis="x", alpha=0)

    # ---- panel b: FEMM vs POISSON on every model -------------------------
    lbl = {"benchmark": "benchmark", "pasmans_published": "Pasmans\npublished",
           "pasmans_reconstructed": "Pasmans\nreconstructed",
           "pac2013": "PAC2013", "actual_gun": "our gun\nflat",
           "actual_gun_shaped": "our gun\nshaped"}
    x = np.arange(len(poi))
    w = 0.38
    a2.bar(x - w / 2, poi["femm_E_cathode_MVm"], w, color=BLUE, label="FEMM 4.2")
    a2.bar(x + w / 2, poi["poisson_E_cathode_MVm"], w, color=RED,
           label="LANL POISSON")
    for i, (f, p_) in enumerate(zip(poi["femm_E_cathode_MVm"],
                                    poi["poisson_E_cathode_MVm"])):
        a2.annotate(f"{100*(p_-f)/f:+.2f} %", (i, max(f, p_)),
                    xytext=(0, 4), textcoords="offset points", ha="center",
                    fontsize=7.6, color="#444444")
    a2.set_xticks(x)
    a2.set_xticklabels([lbl.get(m, m) for m in poi["model"]], fontsize=8)
    a2.set_ylabel("cathode centre field  $E_c$  [MV/m]")
    a2.set_title("(b)  every model solved twice, by two independent codes",
                 loc="left", pad=8)
    a2.legend(loc="upper left")
    a2.grid(axis="x", alpha=0)
    a2.set_ylim(0, 15)
    fig.suptitle("Validation chain: analytic → FEMM → POISSON",
                 y=1.02, fontsize=12.5, fontweight="bold")
    fig.text(0.5, -0.02, "all models at V(cathode) = -100 kV; "
             "POISSON mesh interval dx = 0.25 mm", ha="center", fontsize=8,
             color="#555555")
    p = os.path.join(FIGDIR, "fig2_validation_chain.png")
    fig.savefig(p); plt.close(fig)
    return p


# ==========================================================================
def fig_axis_fields():
    """On-axis accelerating field of every model, on one set of axes."""
    series = [
        ("benchmark", "results/benchmark", "A  parallel plate (8.77 MV/m)", GREY, "-"),
        ("pasmans_published", None, None, None, None),
        ("pasmans_reconstructed", "results/pasmans",
         "B  Pasmans reconstructed", BLUE, "-"),
        ("pac2013", "results/pac2013", "C  PAC2013 reconstruction", GREEN, "-"),
        ("actual_gun", "results/actual_gun", "D  our gun, flat holder", ORANGE, "--"),
        ("actual_gun_shaped", "results/actual_gun_shaped",
         "D  our gun, shaped cathode", RED, "-"),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for job, sub, label, col, ls in series:
        if sub is None:
            continue
        f = os.path.join(sm.PROJECT, sub, "axis_field.csv")
        if not os.path.isfile(f):
            continue
        df = pd.read_csv(f, comment="#")
        ax.plot(df["z_mm"], -df["Ez_MVm"], color=col, ls=ls, label=label)
    ax.axhline(10.0, color="#111111", lw=1.1, ls=":")
    ax.annotate("design requirement  10 MV/m", (26, 10.0), xytext=(0, 5),
                textcoords="offset points", fontsize=8.5)
    ax.axhline(12.3, color=GREY, lw=1.0, ls="-.")
    ax.annotate("Pasmans et al. 2016:  12.3 MV/m", (26, 12.3), xytext=(0, 5),
                textcoords="offset points", fontsize=8.5, color=GREY)
    ax.axvline(11.4, color="#111111", lw=1.0, ls=":", alpha=0.6)
    ax.annotate("anode aperture plane\n(11.4 mm)", (11.4, 2.0), xytext=(6, 0),
                textcoords="offset points", fontsize=8.5, color="#333333")
    ax.set_xlim(0, 34); ax.set_ylim(0, 14)
    ax.set_xlabel("axial position  z  [mm]      (z = 0 at the cathode surface)")
    ax.set_ylabel(r"accelerating field on the axis   $-E_z$   [MV/m]")
    ax.set_title("On-axis accelerating field of every model", pad=10,
                 loc="left")
    ax.legend(loc="upper right")
    fig.text(0.5, -0.01, "all models at V(cathode) = -100 kV; "
             "FEMM 4.2 axisymmetric electrostatics",
             ha="center", fontsize=8, color="#555555")
    p = os.path.join(FIGDIR, "fig3_axis_fields.png")
    fig.savefig(p); plt.close(fig)
    return p


# ==========================================================================
def fig_fillet_law():
    f = os.path.join(RES, "actual_gun",
                     "fillet_study_cathode_edge_radius_mm.csv")
    df = pd.read_csv(f)
    ok = df[df.fillet_radius_mm <= 8.0]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.axvspan(0, 0.6, color="#f2d7d5", alpha=0.7, zorder=0)
    ax.annotate("mesh-limited region:\na sharp corner has NO finite field",
                (0.31, 36), fontsize=8.5, color=RED, ha="center")
    ax.plot(df.fillet_radius_mm, df.E_max_MVm, "o-", color=RED,
            label=r"global maximum field  $E_{max}$")
    ax.plot(df.fillet_radius_mm, df.E_cathode_MVm, "s-", color=BLUE,
            label=r"cathode centre field  $E_c$")
    p_ = np.polyfit(np.log(ok.fillet_radius_mm), np.log(ok.E_max_MVm), 1)
    rr = np.linspace(0.3, 8.0, 60)
    ax.plot(rr, np.exp(np.polyval(p_, np.log(rr))), color=GREY, ls="--",
            lw=1.2, label=fr"power law  $E_{{max}} \propto R^{{{p_[0]:.2f}}}$")
    ax.axhline(10.0, color="#111111", lw=1.0, ls=":")
    ax.annotate("10 MV/m requirement", (11, 10.0), xytext=(0, 4),
                textcoords="offset points", ha="right", fontsize=8.5)
    best = df[df.fillet_radius_mm == 8.0]
    if len(best):
        ax.plot(8.0, float(best.E_max_MVm.iloc[0]), "*", ms=17,
                color=GREEN, zorder=6)
        ax.annotate("best of those tried:\nR = 8 mm  ->  "
                    f"$E_{{max}}$ = {float(best.E_max_MVm.iloc[0]):.1f},  "
                    f"$E_c$ = {float(best.E_cathode_MVm.iloc[0]):.2f} MV/m",
                    (8.0, float(best.E_max_MVm.iloc[0])), xytext=(-10, 26),
                    textcoords="offset points", ha="right", fontsize=8.5,
                    color=GREEN,
                    arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.0))
    ax.annotate("fillet now as large as the holder:\ngeometry degenerates",
                (11.0, float(df[df.fillet_radius_mm == 11.0].E_max_MVm.iloc[0])),
                xytext=(-8, 22), textcoords="offset points", ha="right",
                fontsize=8.2, color="#884400",
                arrowprops=dict(arrowstyle="->", color="#884400", lw=1.0))
    ax.set_xlabel("cathode holder rim fillet radius  R  [mm]")
    ax.set_ylabel("electric field  [MV/m]")
    ax.set_title("Rounding the cathode rim: how far it gets you", pad=10,
                 loc="left")
    ax.legend(loc="upper center")
    ax.set_xlim(0, 11.8); ax.set_ylim(0, 44)
    fig.text(0.5, -0.01, "model: our gun (flat holder, holder radius 11 mm)  |  "
             "V(cathode) = -100 kV  |  gap 11.4 mm  |  each point re-meshed at "
             "h = min(0.5, R/4) mm", ha="center", fontsize=8, color="#555555")
    p = os.path.join(FIGDIR, "fig4_fillet_law.png")
    fig.savefig(p); plt.close(fig)
    return p


# ==========================================================================
def fig_sweeps():
    df = pd.read_csv(os.path.join(RES, "parameter_sweep",
                                  "parameter_sweep_actual_gun.csv"))
    spec = [("voltage", "cathode potential  |V|  [kV]", "(a)"),
            ("gap", "cathode-anode gap  [mm]", "(b)"),
            ("anode_aperture", "anode aperture radius  [mm]", "(c)"),
            ("cathode_edge", "cathode rim fillet radius  [mm]", "(d)")]
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.0),
                             gridspec_kw=dict(hspace=0.34, wspace=0.24))
    for ax, (name, xl, tag) in zip(axes.ravel(), spec):
        d = df[df["sweep"] == name].sort_values("value")
        ax.plot(d["value"], d["E_max_MVm"], "o-", color=RED,
                label=r"$E_{max}$")
        ax.plot(d["value"], d["E_cathode_MVm"], "s-", color=BLUE,
                label=r"$E_c$ (cathode centre)")
        ax.plot(d["value"], d["V_over_d_MVm"], ":", color=GREY,
                label=r"$|V|/d$")
        ax.axhline(10.0, color="#111111", lw=0.9, ls=":")
        ax.set_xlabel(xl)
        ax.set_ylabel("electric field  [MV/m]")
        ax.set_title(f"{tag}  {name.replace('_', ' ')} sweep", loc="left",
                     pad=6)
        if name == "voltage":
            ax.annotate("HV supply maximum", (120, d["E_max_MVm"].max()),
                        xytext=(-6, -16), textcoords="offset points",
                        ha="right", fontsize=8, color="#444444")
        if name == "anode_aperture":
            ax.axvline(8.0, color=GREEN, lw=1.0, ls="--")
            ax.annotate("known: 8 mm", (8.0, 4), xytext=(4, 0),
                        textcoords="offset points", fontsize=8, color=GREEN)
    axes[0, 0].legend(loc="upper left")
    fig.suptitle("Parameter sweeps on the parameterised model of our gun",
                 y=0.98, fontsize=12.5, fontweight="bold")
    fig.text(0.5, 0.02,
             "model: our gun, flat holder  |  baseline: V = -100 kV, gap 11.4 mm, "
             "aperture radius 8.0 mm, rim fillet 2 mm  |  dotted line: 10 MV/m "
             "design requirement", ha="center", fontsize=8, color="#555555")
    p = os.path.join(FIGDIR, "fig5_sweeps.png")
    fig.savefig(p); plt.close(fig)
    return p


# ==========================================================================
def fig_tracking():
    d = os.path.join(RES, "actual_gun_shaped", "tracking")
    files = sorted(glob.glob(os.path.join(d, "trajectory_r0_*.csv")))
    summ = pd.read_csv(os.path.join(d, "tracking_summary.csv"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.4),
                                 gridspec_kw=dict(wspace=0.26))
    cmap = plt.get_cmap("viridis")
    order = sorted(files, key=lambda f: float(
        os.path.basename(f).split("_")[2].replace("mm.csv", "")))
    for k, f in enumerate(order):
        r0 = float(os.path.basename(f).split("_")[2].replace("mm.csv", ""))
        df = pd.read_csv(f)
        c = cmap(k / max(len(order) - 1, 1))
        a1.plot(df["z_mm"], df["r_mm"], color=c, label=f"$r_0$ = {r0:g} mm")
        a2.plot(df["z_mm"], df["KE_keV"], color=c)
    a1.axhline(8.0, color=RED, ls="--", lw=1.2)
    a1.annotate("anode aperture radius 8 mm", (2, 8.0), xytext=(0, 4),
                textcoords="offset points", fontsize=8.5, color=RED)
    a1.axvline(11.4, color="#111111", ls=":", lw=1.0)
    a1.set_xlabel("axial position  z  [mm]")
    a1.set_ylabel("radius  r  [mm]")
    a1.set_title("(a)  single-electron trajectories", loc="left", pad=7)
    a1.legend(ncol=2, loc="upper left")
    a1.set_xlim(0, 52); a1.set_ylim(0, 16)
    a2.axhline(100.0, color=GREY, ls="--", lw=1.0)
    a2.annotate("100 keV", (50, 100), xytext=(-4, -12),
                textcoords="offset points", ha="right", fontsize=8.5,
                color=GREY)
    a2.axvline(11.4, color="#111111", ls=":", lw=1.0)
    a2.annotate("anode plane", (11.4, 20), xytext=(5, 0),
                textcoords="offset points", fontsize=8.5)
    a2.set_xlabel("axial position  z  [mm]")
    a2.set_ylabel("kinetic energy  [keV]")
    a2.set_title(r"(b)  relativistic energy gain    "
                 r"($\gamma$ = 1.195,  v = 0.548 c)", loc="left", pad=7)
    a2.set_xlim(0, 52)
    fig.suptitle("Where the electrons go — single test particle, "
                 "NO space charge", y=1.02, fontsize=12.5, fontweight="bold")
    fig.text(0.5, -0.02,
             "model: our gun with a shaped cathode  |  V(cathode) = -100 kV  |  "
             "cold start (KE = 0) 20 um off the cathode surface  |  "
             "this is NOT a bunch simulation",
             ha="center", fontsize=8, color="#555555")
    p = os.path.join(FIGDIR, "fig6_tracking.png")
    fig.savefig(p); plt.close(fig)
    return p


# ==========================================================================
def fig_pasmans_reproduction(session):
    """The published-only model next to the reconstructed one."""
    out = []
    for job in ("pasmans_published", "pasmans_reconstructed"):
        model, cfg, _ = sm.build_model(job)
        sm.solve(session, model, mesh_mm=0.3)
        g = ex.sample_grid(model, 0.0, 34.0, -12.0, 22.0, nr=230, nz=240)
        out.append((job, model, g, _summary(job)))

    fig = plt.figure(figsize=(14.2, 4.8))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.0, 0.055, 0.95],
                          wspace=0.30, left=0.05, right=0.985)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])
    axb = fig.add_subplot(gs[0, 3])
    vmax = 13.5
    titles = ["(a)  built from the PUBLISHED numbers only" + NL +
              "      flat cathode, flat apertured anode, gap 11.4 mm",
              "(b)  + shaped electrodes (sphere-cone cathode, profile-file anode)"]
    for ax, (job, model, g, s), ttl in zip((ax0, ax1), out, titles):
        R, Z = np.meshgrid(g["r"], g["z"], indexing="ij")
        ax.set_facecolor("#eceae7")
        cmap = matplotlib.colormaps["magma"].with_extremes(bad="#eceae7")
        pc = ax.pcolormesh(R, Z, np.clip(g["Emag_MVm"], 0, vmax), cmap=cmap,
                           vmin=0, vmax=vmax, shading="auto", rasterized=True)
        ax.contour(R, Z, g["V_kV"], levels=np.linspace(-100, 0, 21)[1:-1],
                   colors="white", linewidths=0.5, alpha=0.55)
        _outline(ax, model, cathode_col="#ff5b4a", gnd_col="#ffffff", lw=1.6)
        ax.plot(0, 0, "o", ms=6, color="#39ff14")
        ax.annotate(f"$E_c$ = {s['E_cathode_MVm']:.2f} MV/m", (0, 0),
                    xytext=(12, 12), textcoords="offset points", color="white",
                    fontsize=10.5, fontweight="bold")
        ax.set_xlabel("radius  r  [mm]")
        ax.set_title(ttl, loc="left", pad=8, fontsize=9.5)
        ax.set_aspect("equal"); ax.grid(False)
        ax.set_xlim(0, 34); ax.set_ylim(-12, 22)
    ax0.set_ylabel("axial position  z  [mm]")
    ax1.set_yticklabels([])
    cb = fig.colorbar(pc, cax=cax)
    cb.set_label("electric field magnitude  |E|  [MV/m]")

    labels = ["published" + NL + "numbers only",
              "reconstructed" + NL + "electrodes"]
    vals = [out[0][3]["E_cathode_MVm"], out[1][3]["E_cathode_MVm"]]
    axb.bar(labels, vals, color=[GREY, BLUE], width=0.55, zorder=3)
    for i, v in enumerate(vals):
        axb.annotate(f"{v:.2f}", (i, v), xytext=(0, 5),
                     textcoords="offset points", ha="center",
                     fontweight="bold", fontsize=11)
    for y, col, ls, lab, dy in ((12.3, RED, "--", "Pasmans et al. 2016: 12.3", 4),
                                (11.8, ORANGE, "-.", "thesis 2010: 11.8", -13),
                                (8.772, "#111111", ":",
                                 "uniform field  V/d = 8.77", 4)):
        axb.axhline(y, color=col, ls=ls, lw=1.3, zorder=2)
        axb.annotate(lab, xy=(0.985, y), xycoords=("axes fraction", "data"),
                     xytext=(0, dy), textcoords="offset points", ha="right",
                     fontsize=8.5, color=col)
    axb.set_ylabel("cathode centre field  $E_c$  [MV/m]")
    axb.set_title("(c)  the published numbers alone" + NL +
                  "      do not give the published field", loc="left",
                  pad=8, fontsize=9.5)
    axb.set_ylim(0, 14.8)
    axb.grid(axis="x", alpha=0)
    fig.suptitle("Reproducing the Eindhoven 100 kV diode "
                 "(Pasmans et al., PRAB 19, 103403)", y=1.03, fontsize=13,
                 fontweight="bold")
    fig.text(0.5, -0.04,
             "V(cathode) = -100 kV  |  gap 11.4 mm and anode aperture radius "
             "8.0 mm are PUBLISHED  |  the electrode profiles in (b) are "
             "FIGURE_DIGITIZED, not stated dimensions",
             ha="center", fontsize=8.2, color="#555555")
    p = os.path.join(FIGDIR, "fig7_pasmans_reproduction.png")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p





# ==========================================================================
def main():
    made = []
    with FemmSession(hide=True) as s:
        for f, needs_femm in ((fig_design_lever, True),
                              (fig_pasmans_reproduction, True),
                              (fig_validation_chain, False),
                              (fig_axis_fields, False),
                              (fig_fillet_law, False),
                              (fig_sweeps, False),
                              (fig_tracking, False)):
            try:
                p = f(s) if needs_femm else f()
                made.append(p)
                print("wrote", p)
            except Exception as ex_:
                print(f"FAILED {f.__name__}: {type(ex_).__name__}: {ex_}")
    return made


if __name__ == "__main__":
    main()
