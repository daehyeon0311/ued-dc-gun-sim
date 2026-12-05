"""
astra_study.py
==============
The bunch, not just the field: ASTRA runs on the FEMM field map, with space
charge, for the design laser spot — 1 mm across, filling the
machined flat at the centre of the cathode.

Scans
-----
* bunch charge   0.01 - 10 pC, at both plausible cathode temperatures
* MTE            0.158 eV (Dowell-Schmerge theory for 267 nm on Cu) and
                 0.5 eV (what Pasmans et al. assume for a real cathode)
* space charge   on / off, to separate the thermal and the space-charge
                 contributions to the emittance
* laser spot     0.1 - 1.0 mm diameter, to show what the spot size costs

Every beam parameter and its source is documented in `run_astra.py`.

    python -m uedgun.astra_study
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

from uedgun import run_astra as ra
from uedgun import solve_model as sm

OUT = os.path.join(sm.RESDIR, "astra")
os.makedirs(OUT, exist_ok=True)

MTE_THEORY = 0.158      # (hv - phi_eff)/3 at 267 nm on Cu, 12.2 MV/m
MTE_PAPER = 0.5         # "we assume k_B T_b = 0.5 eV" -- Pasmans et al.
CHARGES_pC = (0.01, 0.1, 1.0, 10.0)
SPOTS_mm = (0.1, 0.25, 0.5, 0.75, 1.0)      # spot DIAMETER
C_LIGHT = 2.99792458e8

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


def summarise(res):
    xe, ze = res["xemit"], res["zemit"]
    v_over_c = np.sqrt(1.0 - 1.0 / (1.0 + ze["Ekin_MeV"].iloc[-1] / 0.51099895) ** 2)
    sig_t_fs = ze["z_rms_mm"].iloc[-1] * 1e-3 / (v_over_c * C_LIGHT) * 1e15
    return dict(
        q_pC=res["q_pC"], mte_eV=res["mte_eV"], spot_mm=res.get("spot_mm"),
        lspch=res.get("lspch", True),
        Ekin_keV=ze["Ekin_MeV"].iloc[-1] * 1000.0,
        x_rms_mm=xe["x_rms_mm"].iloc[-1],
        xp_rms_mrad=xe["xp_rms_mrad"].iloc[-1],
        emit_n_nm=xe["emit_n_x_mm_mrad"].iloc[-1] * 1000.0,
        sig_z_um=ze["z_rms_mm"].iloc[-1] * 1000.0,
        sig_t_fs=sig_t_fs,
        dE_rms_eV=ze["dE_rms_keV"].iloc[-1] * 1000.0,
        transit_ps=ze["t_ns"].iloc[-1] * 1000.0,
        v_over_c=v_over_c)


def run_all():
    rows, curves, n = [], {}, 10
    # ---- charge x MTE, space charge on -----------------------------------
    for mte in (MTE_THEORY, MTE_PAPER):
        for q in CHARGES_pC:
            n += 1
            tag = f"q{str(q).replace('.','p')}m{str(mte).replace('.','p')}"
            res, err = ra.one_case(tag, q, mte, n)
            if err:
                print(f"  FAILED  Q={q} pC  MTE={mte} eV : {err[:160]}")
                continue
            res["spot_mm"] = 2 * ra.SPOT_RADIUS_MM
            s = summarise(res); rows.append(s)
            curves[(q, mte)] = res
            print(f"  Q={q:6.2f} pC  MTE={mte:.3f} eV -> "
                  f"E={s['Ekin_keV']:7.2f} keV  eps_n={s['emit_n_nm']:7.1f} nm  "
                  f"sig_t={s['sig_t_fs']:7.1f} fs  dE={s['dE_rms_eV']:6.1f} eV")
    # ---- space charge OFF, for the same points ---------------------------
    for q in CHARGES_pC:
        n += 1
        tag = f"nosc{str(q).replace('.','p')}"
        res, err = ra.one_case(tag, q, MTE_PAPER, n, lspch=False)
        if err:
            continue
        res["spot_mm"] = 2 * ra.SPOT_RADIUS_MM
        s = summarise(res); s["lspch"] = False; rows.append(s)
        print(f"  Q={q:6.2f} pC  no space charge   -> "
              f"eps_n={s['emit_n_nm']:7.1f} nm  sig_t={s['sig_t_fs']:7.1f} fs")
    # ---- spot-size scan at the nominal charge ----------------------------
    spot_rows = []
    for d in SPOTS_mm:
        n += 1
        tag = f"s{str(d).replace('.','p')}"
        res, err = ra.one_case(tag, 0.1, MTE_PAPER, n, spot_r_mm=d / 2.0)
        if err:
            continue
        res["spot_mm"] = d
        s = summarise(res); spot_rows.append(s)
        print(f"  spot {d:4.2f} mm  Q=0.1 pC        -> "
              f"eps_n={s['emit_n_nm']:7.1f} nm  x_rms={s['x_rms_mm']:.3f} mm")
    df = pd.DataFrame(rows)
    ds = pd.DataFrame(spot_rows)
    df.to_csv(os.path.join(OUT, "astra_charge_scan.csv"), index=False)
    ds.to_csv(os.path.join(OUT, "astra_spot_scan.csv"), index=False)
    return df, ds, curves


def figures(df, ds, curves):
    on = df[df.lspch]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3),
                             gridspec_kw=dict(wspace=0.30))
    a0, a1, a2 = axes

    for mte, col, lab in ((MTE_THEORY, BLUE, "MTE = 0.158 eV  (Dowell-Schmerge)"),
                          (MTE_PAPER, RED, "MTE = 0.5 eV  (assumed in the paper)")):
        d = on[np.isclose(on.mte_eV, mte)].sort_values("q_pC")
        a0.plot(d.q_pC, d.emit_n_nm, "o-", color=col, label=lab)
        a1.plot(d.q_pC, d.sig_t_fs, "o-", color=col, label=lab)
    off = df[~df.lspch].sort_values("q_pC")
    if len(off):
        a0.plot(off.q_pC, off.emit_n_nm, "s--", color=GREY,
                label="MTE = 0.5 eV, no space charge")
        a1.plot(off.q_pC, off.sig_t_fs, "s--", color=GREY,
                label="no space charge")
    for a in (a0, a1):
        a.set_xscale("log"); a.set_xlabel("bunch charge  [pC]")
        a.axvline(0.1, color=GREEN, ls=":", lw=1.1)
    a0.set_ylabel("normalised emittance  $\\epsilon_{n,x}$  [nm rad]")
    a0.set_title("(a)  emittance vs. charge", loc="left", pad=8)
    a0.legend(fontsize=7.6)
    a0.annotate("design point\n0.1 pC", (0.1, a0.get_ylim()[0]), xytext=(5, 12),
                textcoords="offset points", fontsize=8, color=GREEN)
    a1.set_ylabel("bunch length at the anode  $\\sigma_t$  [fs]")
    a1.set_title("(b)  bunch lengthening", loc="left", pad=8)
    a1.legend(fontsize=7.6)

    ds2 = ds.sort_values("spot_mm")
    a2.plot(ds2.spot_mm, ds2.emit_n_nm, "o-", color=RED,
            label="ASTRA, 0.1 pC, MTE 0.5 eV")
    th = ds2.spot_mm / 2.0 / 2.0 * np.sqrt(MTE_PAPER / 510998.95) * 1e6
    a2.plot(ds2.spot_mm, th, "--", color=GREY,
            label=r"theory  $\epsilon_n=\sigma_x\sqrt{MTE/mc^2}$")
    a2.axvline(1.0, color=GREEN, ls=":", lw=1.1)
    a2.annotate("the 1 mm flat", (1.0, a2.get_ylim()[0]), xytext=(-5, 14),
                textcoords="offset points", ha="right", fontsize=8, color=GREEN)
    a2.set_xlabel("laser spot diameter on the cathode  [mm]")
    a2.set_ylabel("normalised emittance  [nm rad]")
    a2.set_title("(c)  what the spot size costs", loc="left", pad=8)
    a2.legend(fontsize=7.6)

    fig.suptitle("ASTRA on the FEMM field map — the real bunch, with space "
                 "charge", y=1.03, fontsize=12.5, fontweight="bold")
    fig.text(0.5, -0.04,
             "V(cathode) = -100 kV, cathode field 12.18 MV/m from FEMM  |  "
             "267 nm, 100 fs rms laser pulse  |  flat-top spot on the 1 mm "
             "machined flat  |  10,000 macroparticles\n"
             "values quoted at the anode aperture plane region, z = 45.6 mm",
             ha="center", fontsize=8, color="#555555")
    p = os.path.join(OUT, "astra_scans.png")
    fig.savefig(p); plt.close(fig)

    # ---------- evolution along the gun --------------------------------
    fig, (b0, b1, b2) = plt.subplots(1, 3, figsize=(13.6, 4.1),
                                     gridspec_kw=dict(wspace=0.30))
    for q, col in zip(CHARGES_pC, (BLUE, GREEN, ORANGE, RED)):
        r = curves.get((q, MTE_PAPER))
        if r is None:
            continue
        xe, ze = r["xemit"], r["zemit"]
        b0.plot(xe.z_m * 1000, xe.emit_n_x_mm_mrad * 1000, color=col,
                label=f"{q:g} pC")
        b1.plot(ze.z_m * 1000, ze.Ekin_MeV * 1000, color=col)
        b2.plot(ze.z_m * 1000, ze.z_rms_mm * 1000, color=col)
    for b in (b0, b1, b2):
        b.axvline(11.4, color=GREY, ls=":", lw=1.1)
        b.set_xlabel("axial position  z  [mm]")
    b0.set_ylabel("$\\epsilon_{n,x}$  [nm rad]")
    b0.set_title("(a)  emittance along the gun", loc="left", pad=8)
    b0.legend(title="bunch charge", fontsize=7.8, title_fontsize=7.8)
    b1.set_ylabel("kinetic energy  [keV]")
    b1.set_title("(b)  energy gain", loc="left", pad=8)
    b2.set_ylabel("rms bunch length  $\\sigma_z$  [µm]")
    b2.set_title("(c)  longitudinal expansion", loc="left", pad=8)
    b2.set_yscale("log")
    fig.suptitle("Along the gun, at MTE = 0.5 eV", y=1.03, fontsize=12.5,
                 fontweight="bold")
    fig.text(0.5, -0.04, "dotted line: the anode aperture plane at 11.4 mm  |  "
             "space charge included", ha="center", fontsize=8, color="#555555")
    p2 = os.path.join(OUT, "astra_evolution.png")
    fig.savefig(p2); plt.close(fig)
    print("\nwrote", p, "\nwrote", p2)


if __name__ == "__main__":
    df, ds, curves = run_all()
    figures(df, ds, curves)
    with open(os.path.join(OUT, "astra_summary.json"), "w",
              encoding="utf-8") as fh:
        json.dump(dict(charge_scan=df.to_dict("records"),
                       spot_scan=ds.to_dict("records")), fh, indent=2,
                  default=str)
    print("\n" + df.to_string(index=False))
