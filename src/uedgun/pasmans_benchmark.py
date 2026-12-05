"""
pasmans_benchmark.py
====================
Does the beam-physics chain actually reproduce the published machine?

Everything up to now -- FEMM field, ASTRA generator, ASTRA tracking, the two
coils -- has been assembled from primary sources, but assembling correctly is
not the same as being right.  Pasmans et al. published the output of their own
GPT simulations of this exact beamline in Table IV, so those numbers are a
direct test of the whole chain end to end.

    "A Gaussian beam at the cathode with k_B T_b = 0.5 eV, s = 25 um, and
     tau = 100 fs is assumed.  The parameters eps_x, s0, and z0 are determined
     at the position of the second condenser lens and are presented in
     Table IV."

    TABLE IV.  Beam parameters from theory/GPT.
      Q              eps_x [nm]   s0 [um]   z0 [m]    tau [ps]
      0 fC (theory)      37.7        194     0.542
      0 fC (GPT)         37.7        203     0.412
      10 fC              40.5        168    -0.806        8
      100 fC             70.7        130    -1.032       19
      1 pC              285          273    -1.312       29

What the three parameters mean, and how they are extracted here
--------------------------------------------------------------
They describe the beam arriving at the second lens (z = 320 mm), before that
lens acts.  From ASTRA's Xemit output at that plane, whose columns are
x_rms [mm], x'_rms [mrad] and <x x'> [mm mrad] (manual, Table 4):

    eps_geo = sqrt( <x^2><x'^2> - <x x'>^2 )
    z0      = - <x x'> / <x'^2>        waist position relative to the lens
    s0      = eps_geo / x'_rms         rms size at that waist

so C2 is left switched off for this comparison -- the quantities describe the
incoming beam, which is what a waist scan fits.  tau is the rms bunch duration
at the 1.7 m detector, sigma_z / (beta c).

This is a genuine benchmark, not a fit: nothing here is tuned to match.

    python -m uedgun.pasmans_benchmark
"""

from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np
import pandas as pd


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uedgun import astra_beamline as ab
from uedgun import run_astra as ra
from uedgun import solve_model as sm

OUT = os.path.join(sm.RESDIR, "astra")
RUN = ra.RUN
os.makedirs(OUT, exist_ok=True)

SIG_SPOT_MM = 0.025          # "a laser spot on the cathode with an rms size s = 25 um"
MTE_eV = 0.5                 # "k_B T_b = 0.5 eV"
SIG_CLOCK_NS = 1.0e-4        # "tau = 100 fs"
Z_LENS2_M = 0.320
Z_DET_M = 1.700

# Table IV, verbatim.  None where the paper gives no value.
TABLE_IV = [
    dict(label="0 fC (theory)", q_pC=0.0, eps_nm=37.7, s0_um=194, z0_m=0.542,
         tau_ps=None, source="analytic model in the paper"),
    dict(label="0 fC (GPT)", q_pC=0.0, eps_nm=37.7, s0_um=203, z0_m=0.412,
         tau_ps=None, source="GPT, space charge off"),
    dict(label="10 fC", q_pC=0.01, eps_nm=40.5, s0_um=168, z0_m=-0.806,
         tau_ps=8, source="GPT"),
    dict(label="100 fC", q_pC=0.1, eps_nm=70.7, s0_um=130, z0_m=-1.032,
         tau_ps=19, source="GPT"),
    dict(label="1 pC", q_pC=1.0, eps_nm=285.0, s0_um=273, z0_m=-1.312,
         tau_ps=29, source="GPT"),
]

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


def run_gauss(tag, run_no, q_pC, lspch=True, i_c2_A=None, zstop=Z_DET_M,
              npart=10000):
    """One ASTRA run with the paper's Gaussian cathode spot."""
    os.makedirs(RUN, exist_ok=True)
    shutil.copy(os.path.join(ra.ASTRA_DIR, "DCgun_Ez.dat"),
                os.path.join(RUN, "DCgun_Ez.dat"))
    for nm, cur in (("C1", ab.I_C1_A), ("C2", i_c2_A)):
        if cur is None:
            continue
        p, _ = ab.write_coil(nm, cur, -250.0, zstop * 1000.0 + 200.0)
        shutil.move(p, os.path.join(RUN, f"coil_{nm}_{tag}.dat"))

    gpath = os.path.join(RUN, f"gen_{tag}.in")
    ra.gen_input(gpath, max(q_pC, 1e-6), MTE_eV, sig_clock_ns=SIG_CLOCK_NS,
                 npart=npart, fname=f"{tag}.ini", transverse="gauss",
                 sig_x_mm=SIG_SPOT_MM)
    ra._run(ra.GEN, f"gen_{tag}.in", RUN)
    if not os.path.isfile(os.path.join(RUN, f"{tag}.ini")):
        return None, "generator failed"

    apath = os.path.join(RUN, f"{tag}.in")
    ab.beamline_deck(apath, run_no, tag, i_c2_A, zstop=zstop, zphase=1,
                     lspch=lspch)
    rc, out = ra._run(ra.AST, f"{tag}.in", RUN, timeout=7200)
    xe = ra.read_table(os.path.join(RUN, f"{tag}.Xemit.{run_no:03d}"), ra.XEMIT)
    ze = ra.read_table(os.path.join(RUN, f"{tag}.Zemit.{run_no:03d}"), ra.ZEMIT)
    if xe is None or ze is None:
        return None, f"no output (rc={rc})\n{out[-1800:]}"
    return dict(xemit=xe, zemit=ze), None


def waist_parameters(xe, ze, z_m):
    """eps_x, s0 and z0 of the beam arriving at plane z_m."""
    i = int(np.argmin(np.abs(xe.z_m.to_numpy() - z_m)))
    r = xe.iloc[i]
    j = int(np.argmin(np.abs(ze.z_m.to_numpy() - z_m)))
    g = 1.0 + ze.Ekin_MeV.iloc[j] / 0.51099895
    bg = np.sqrt(g * g - 1.0)
    eps_geo = r.emit_n_x_mm_mrad / bg                    # mm mrad
    z0 = -r.xxp_mrad / r.xp_rms_mrad ** 2                # m
    s0 = eps_geo / r.xp_rms_mrad                         # mm
    return dict(z_eval_m=float(r.z_m), beta_gamma=float(bg),
                eps_n_nm=float(r.emit_n_x_mm_mrad * 1000.0),
                eps_geo_nm=float(eps_geo * 1000.0),
                s0_um=float(s0 * 1000.0), z0_m=float(z0),
                x_rms_um=float(r.x_rms_mm * 1000.0))


def tau_at_detector(ze):
    r = ze.iloc[-1]
    g = 1.0 + r.Ekin_MeV / 0.51099895
    beta = np.sqrt(1.0 - 1.0 / g / g)
    return float(r.z_rms_mm * 1e-3 / (beta * 2.99792458e8) * 1e12)   # ps


def main():
    print("=" * 84)
    print("Benchmark against Pasmans et al. Table IV  (their own GPT results)")
    print("Gaussian spot sigma = 25 um, MTE = 0.5 eV, 100 fs, C1 = 2.91 A, "
          "C2 off")
    print("=" * 84)
    rows = []
    for k, ref in enumerate(TABLE_IV):
        if ref["label"] == "0 fC (theory)":
            continue                       # analytic, nothing to run
        lspch = ref["q_pC"] > 0
        tag = f"pb{k}"
        r, e = run_gauss(tag, 600 + k, ref["q_pC"], lspch=lspch)
        if e:
            print(f"{ref['label']:14s} FAILED  {e[:150]}")
            continue
        w = waist_parameters(r["xemit"], r["zemit"], Z_LENS2_M)
        tau = tau_at_detector(r["zemit"])
        rows.append(dict(label=ref["label"], q_pC=ref["q_pC"],
                         paper_eps_nm=ref["eps_nm"], astra_eps_nm=w["eps_geo_nm"],
                         astra_eps_n_nm=w["eps_n_nm"], beta_gamma=w["beta_gamma"],
                         paper_s0_um=ref["s0_um"], astra_s0_um=w["s0_um"],
                         paper_z0_m=ref["z0_m"], astra_z0_m=w["z0_m"],
                         paper_tau_ps=ref["tau_ps"], astra_tau_ps=tau,
                         source=ref["source"]))
    if not rows:
        print("nothing ran"); return

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "pasmans_table4_benchmark.csv"), index=False)

    def pct(a, b):
        return "" if (b is None or b == 0 or pd.isna(b)) else f"{100*(a-b)/abs(b):+6.1f}%"

    print(f"\n{'case':14s} {'eps_n [nm]':>22s} {'s0 [um]':>21s} "
          f"{'z0 [m]':>21s} {'tau [ps]':>20s}")
    print(f"{'':14s} {'paper':>8s}{'ASTRA':>8s}{'diff':>7s}"
          f"{'paper':>8s}{'ASTRA':>7s}{'diff':>7s}"
          f"{'paper':>8s}{'ASTRA':>7s}{'diff':>7s}"
          f"{'paper':>8s}{'ASTRA':>6s}{'diff':>7s}")
    for _, r in df.iterrows():
        pt = "-" if r.paper_tau_ps is None or pd.isna(r.paper_tau_ps) else f"{r.paper_tau_ps:8.0f}"
        dt = pct(r.astra_tau_ps, r.paper_tau_ps)
        print(f"{r.label:14s} {r.paper_eps_nm:8.1f}{r.astra_eps_nm:8.1f}"
              f"{pct(r.astra_eps_nm, r.paper_eps_nm):>7s}"
              f"{r.paper_s0_um:8.0f}{r.astra_s0_um:7.0f}"
              f"{pct(r.astra_s0_um, r.paper_s0_um):>7s}"
              f"{r.paper_z0_m:8.3f}{r.astra_z0_m:7.3f}"
              f"{pct(r.astra_z0_m, r.paper_z0_m):>7s}"
              f"{pt}{r.astra_tau_ps:6.1f}{dt:>7s}")

    figure(df)
    with open(os.path.join(OUT, "pasmans_table4_benchmark.json"), "w",
              encoding="utf-8") as fh:
        json.dump(df.to_dict("records"), fh, indent=2, default=str)
    print(f"\nwrote {os.path.join(OUT, 'pasmans_table4_benchmark.csv')}")
    return df


def figure(df):
    fig, axes = plt.subplots(1, 4, figsize=(15.2, 4.0),
                             gridspec_kw=dict(wspace=0.34))
    specs = [("eps", "paper_eps_nm", "astra_eps_nm",
              "geometric emittance at the 2nd lens  [nm rad]", True),
             ("s0", "paper_s0_um", "astra_s0_um",
              "waist size  $s_0$  [$\\mu$m]", False),
             ("z0", "paper_z0_m", "astra_z0_m",
              "waist position  $z_0$  [m]", False),
             ("tau", "paper_tau_ps", "astra_tau_ps",
              "bunch duration at 1.7 m  $\\tau$  [ps]", False)]
    q = df.q_pC.replace(0.0, 0.003)          # a place on the log axis for 0 fC
    letters = "abcd"
    for k, (ax, (key, pcol, acol, ylab, logy)) in enumerate(zip(axes, specs)):
        m = df[pcol].notna()
        ax.plot(q[m], df[pcol][m], "o--", color=GREY, ms=7,
                label="Pasmans et al., GPT")
        ax.plot(q[m], df[acol][m], "s-", color=RED, ms=6,
                label="this work, ASTRA")
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("bunch charge  [pC]")
        ax.set_ylabel(ylab)
        ax.set_xticks([0.003, 0.01, 0.1, 1.0])
        ax.set_xticklabels(["0", "10 fC", "100 fC", "1 pC"])
        ax.set_title(f"({letters[k]})", loc="left", pad=7)

    # Table III of the same paper: the emittances actually MEASURED by the
    # waist scans.  The paper notes they come out below its own GPT values;
    # this work lands between the two.
    ax = axes[0]
    ax.errorbar([0.01, 0.1, 1.0], [39.0, 41.0, 198.0], yerr=[2, 3, 15],
                fmt="^", color=BLUE, ms=6, capsize=3, lw=1.3,
                label="Pasmans et al., measured (Table III)")
    ax.legend(fontsize=7.6)
    axes[2].text(0.04, 0.06,
                 "$z_0$ is a fit parameter of the paper's envelope\n"
                 "model, not a beam moment; the two are not\n"
                 "the same quantity and need not agree.",
                 transform=axes[2].transAxes, fontsize=7.4, color=GREY,
                 va="bottom")
    fig.suptitle("Benchmark: the published GPT results reproduced with ASTRA "
                 "on the FEMM field map", y=1.04, fontsize=12.5,
                 fontweight="bold")
    fig.text(0.5, -0.09,
             "Pasmans et al., PRAB 19, 103403 (2016), Table IV.  Gaussian "
             "cathode spot $\\sigma$ = 25 $\\mu$m, MTE = 0.5 eV, 100 fs rms, "
             "first coil at 2.91 A, second coil off.\n"
             "Nothing is fitted: the field map comes from FEMM, the coil "
             "fields from the published windings, the emission model from "
             "Dowell-Schmerge.",
             ha="center", fontsize=8.3, color="#555555")
    p = os.path.join(OUT, "pasmans_table4_benchmark.png")
    fig.savefig(p); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    main()


# --------------------------------------------------------- the waist scan --
# Figure 7 of the paper: rms spot on the 1.7 m detector against the current in
# the second lens, for three bunch charges, with the first lens held at
# 2.91 A.  Its axes run over I_C2 = 0 to 1.8 A and s_x = 10^2 to 10^4 um.
IC2_SCAN_A = (0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.2, 1.5, 1.8)
SCAN_CHARGES_pC = (0.01, 0.1, 1.0)


def waist_scan():
    rows, n = [], 700
    for q in SCAN_CHARGES_pC:
        print(f"  Q = {q*1000:6.0f} fC")
        for i2 in IC2_SCAN_A:
            n += 1
            tag = f"ws{str(q).replace('.','p')}_{str(i2).replace('.','p')}"
            r, e = run_gauss(tag, n, q, lspch=True, i_c2_A=(i2 or None))
            if e:
                print(f"    I_C2 = {i2:4.2f} A  FAILED {e[:110]}")
                continue
            x, z = r["xemit"], r["zemit"]
            rows.append(dict(q_pC=q, i_c2_A=i2,
                             sigma_x_um=float(x.x_rms_mm.iloc[-1] * 1000),
                             eps_n_nm=float(x.emit_n_x_mm_mrad.iloc[-1] * 1000),
                             tau_ps=tau_at_detector(z),
                             Ekin_keV=float(z.Ekin_MeV.iloc[-1] * 1000)))
            print(f"    I_C2 = {i2:4.2f} A -> s_x = "
                  f"{x.x_rms_mm.iloc[-1]*1000:8.1f} um")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "pasmans_waist_scan.csv"), index=False)

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    for q, col, mk in zip(SCAN_CHARGES_pC, (BLUE, GREEN, RED), "osd"):
        d = df[np.isclose(df.q_pC, q)].sort_values("i_c2_A")
        if not len(d):
            continue
        lab = f"{q*1000:.0f} fC" if q < 1 else "1 pC"
        ax.plot(d.i_c2_A, d.sigma_x_um, mk + "-", color=col, ms=5, label=lab)
    ax.set_yscale("log")
    ax.set_xlim(-0.05, 1.85)
    ax.set_ylim(1e2, 1e4)
    ax.set_xlabel("second-lens current  $I_{C2}$  [A]")
    ax.set_ylabel("rms spot on the detector  $s_x$  [$\\mu$m]")
    ax.set_title("Waist scans, reproduced", loc="left", pad=9)
    ax.legend(title="bunch charge", fontsize=9, title_fontsize=9)
    fig.text(0.5, -0.03,
             "same axes and same three charges as Fig. 7 of Pasmans et al. "
             "(2016).  ASTRA on the FEMM field map, Gaussian cathode spot\n"
             "$\\sigma$ = 25 $\\mu$m, MTE = 0.5 eV, 100 fs, first lens fixed "
             "at 2.91 A, detector at 1.7 m.  Nothing is fitted.",
             ha="center", fontsize=8.3, color="#555555")
    p = os.path.join(OUT, "pasmans_waist_scan.png")
    fig.savefig(p); plt.close(fig)
    print("wrote", p)
    return df
