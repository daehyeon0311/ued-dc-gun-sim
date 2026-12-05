"""
solenoid_field.py
=================
On-axis field of the two focusing coils of the Eindhoven beamline, written in
the form ASTRA reads.

Coil geometry, quoted verbatim from Pasmans *et al.*, PRAB 19, 103403 (2016),
Sec. III D:

    "A first coil (as used for charge collection onto a Faraday cup) at 58 mm
     and a second coil at 320 mm behind the cathode.  The first coil has an
     inner radius of 30.0 mm, an outer radius of 51.0 mm, a length 51.7 mm and
     1055 windings.  The second coil has an inner radius of 30.0 mm, an outer
     radius of 45.9 mm, a length 38.3 mm and 859 windings.  The second coil is
     used to change the focusing strength, with the first condenser lens at a
     constant current of I_C1 = 2.91 A.  The electron bunches are recorded as
     function of the current I_C2 through the second coil on a detector at a
     distance of 1.7 m from the cathode."

Method
------
For an air-cored coil of uniform current density the on-axis field is exact in
closed form, so it is computed analytically rather than sampled from a mesh:

    Bz(z) = mu0*N*I / (2*L*(b-a)) *
            [ u+ * ln( (b + sqrt(b^2+u+^2)) / (a + sqrt(a^2+u+^2)) )
            - u- * ln( (b + sqrt(b^2+u-^2)) / (a + sqrt(a^2+u-^2)) ) ]

with a, b the inner and outer radius, L the length and u± = z ± L/2.  ASTRA
derives the off-axis and radial components by differentiating the on-axis
table, so a smooth analytic curve is strictly better here than a numerically
sampled one: differentiating mesh noise is exactly what one wants to avoid.

The formula is nevertheless cross-checked against a FEMM magnetostatic
solution of the same coil (`--check`), because a typo in it would be silent.

    python -m uedgun.solenoid_field
    python -m uedgun.solenoid_field --check   # also run the FEMM cross-check
"""

from __future__ import annotations

import os
import sys

import numpy as np


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uedgun import paths

MU0 = 4.0e-7 * np.pi
OUT = paths.ASTRA_DIR
FIGDIR = os.path.join(paths.RESULTS_DIR, "astra")

# ---- the two coils, all lengths in mm -------------------------------------
COILS = {
    "C1": dict(z_centre=58.0, r_in=30.0, r_out=51.0, length=51.7, turns=1055,
               current_A=2.91,
               note="first condenser lens, held at I = 2.91 A"),
    "C2": dict(z_centre=320.0, r_in=30.0, r_out=45.9, length=38.3, turns=859,
               current_A=1.00,
               note="second lens, current scanned in the waist scan"),
}
Z_DETECTOR_MM = 1700.0


def bz_on_axis(z_mm, coil, current_A=None):
    """Exact on-axis Bz [T] of a thick air-cored solenoid."""
    a = coil["r_in"] * 1e-3
    b = coil["r_out"] * 1e-3
    L = coil["length"] * 1e-3
    N = coil["turns"]
    I = coil["current_A"] if current_A is None else current_A
    z = (np.asarray(z_mm, float) - coil["z_centre"]) * 1e-3
    pref = MU0 * N * I / (2.0 * L * (b - a))
    out = np.zeros_like(z)
    for sgn in (+1.0, -1.0):
        u = z + sgn * L / 2.0
        out += sgn * u * np.log((b + np.sqrt(b * b + u * u)) /
                                (a + np.sqrt(a * a + u * u)))
    return pref * out


def bz_biot_savart(z_mm, coil, n_r=400, n_z=400):
    """Independent check: Biot-Savart quadrature over the winding cross-section.

    The on-axis field of one circular loop of radius a carrying dI at z' is
    mu0*dI*a^2 / (2*(a^2+(z-z')^2)^{3/2}); the thick coil is the double
    integral of that over the annulus at uniform current density
    J = N*I/(L*(b-a)).  This shares no algebra with `bz_on_axis`, so agreement
    between the two means the closed form was transcribed correctly.
    """
    a = coil["r_in"] * 1e-3
    b = coil["r_out"] * 1e-3
    L = coil["length"] * 1e-3
    J = coil["turns"] * coil["current_A"] / (L * (b - a))
    z = (np.asarray(z_mm, float) - coil["z_centre"]) * 1e-3
    rq = a + (b - a) * (np.arange(n_r) + 0.5) / n_r
    zq = -L / 2 + L * (np.arange(n_z) + 0.5) / n_z
    dA = (b - a) / n_r * L / n_z
    R = rq[:, None, None]
    dz = z[None, None, :] - zq[None, :, None]
    integ = R ** 2 / (R ** 2 + dz ** 2) ** 1.5
    return MU0 * J * dA / 2.0 * integ.sum(axis=(0, 1))


def femm_check(coil, z_probe_mm=(0.0, 20.0, 40.0)):
    """Solve the same coil magnetostatically in FEMM and compare on axis."""
    from uedgun.femm_interface import require_femm
    femm = require_femm()
    a, b = coil["r_in"], coil["r_out"]
    L, N, I = coil["length"], coil["turns"], coil["current_A"]
    femm.openfemm(1)
    femm.newdocument(0)                       # 0 = magnetics
    # mi_probdef(freq, units, type, precision, depth, minangle) -- the
    # frequency comes FIRST for magnetics, unlike ei_probdef.
    femm.mi_probdef(0, "millimeters", "axi", 1e-8, 0, 30)
    femm.mi_getmaterial("Air")
    # a coil block: mi_addmaterial(name, mu_x, mu_y, H_c, J, Cduct, Lam_d,
    #                              Phi_hmax, lam_fill, LamType, Phi_hx, Phi_hy,
    #                              NStrands, WireD)
    femm.mi_addmaterial("Winding", 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0)
    femm.mi_addcircprop("coil", I, 1)         # 1 = series
    R = 8.0 * max(b, L)
    for (r1, z1, r2, z2) in [(a, -L / 2, b, L / 2)]:
        femm.mi_drawrectangle(r1, z1, r2, z2)
    femm.mi_drawline(0, -R, 0, R)
    femm.mi_addnode(0, -R); femm.mi_addnode(0, R)
    femm.mi_addarc(0, -R, 0, R, 180, 3)
    femm.mi_clearselected()
    femm.mi_addblocklabel(0.5 * (a + b), 0.0)
    femm.mi_selectlabel(0.5 * (a + b), 0.0)
    femm.mi_setblockprop("Winding", 0, 1.0, "coil", 0, 1, N)
    femm.mi_clearselected()
    femm.mi_addblocklabel(0.6 * R, 0.6 * R)
    femm.mi_selectlabel(0.6 * R, 0.6 * R)
    femm.mi_setblockprop("Air", 0, max(b, L) / 6.0, "<None>", 0, 2, 0)
    femm.mi_clearselected()
    femm.mi_selectarcsegment(R, 0)
    femm.mi_setarcsegmentprop(2, "<None>", 0, 3)
    femm.mi_clearselected()
    femm.mi_makeABC(7, R, 0, 0, 0)
    path = os.path.join(paths.FEMM_DIR, "solenoid_check.fem")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    femm.mi_saveas(path)
    femm.mi_analyze(1)
    femm.mi_loadsolution()
    rows = []
    for zp in z_probe_mm:
        b_femm = femm.mo_getb(1e-4, zp)[1]
        b_ana = float(bz_on_axis(coil["z_centre"] + zp, coil))
        b_bs = float(bz_biot_savart(np.array([coil["z_centre"] + zp]), coil)[0])
        rows.append((zp, b_femm, b_ana, b_bs,
                     100.0 * (b_femm - b_ana) / b_ana,
                     100.0 * (b_bs - b_ana) / b_ana))
    femm.closefemm()
    return rows


def write_astra(name, coil, z_mm, path):
    b = bz_on_axis(z_mm, coil)
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        for z, v in zip(z_mm * 1e-3, b):
            fh.write(f"{z: .8E} {v: .8E}\n")
    return float(np.max(np.abs(b)))


def main(check=False):
    paths.ensure(OUT)
    paths.ensure(FIGDIR)
    peaks = {}
    for name, coil in COILS.items():
        zz = np.arange(coil["z_centre"] - 300.0, coil["z_centre"] + 300.0, 0.5)
        p = os.path.join(OUT, f"solenoid_{name}.dat")
        peaks[name] = write_astra(name, coil, zz, p)
        print(f"{name}: centre z = {coil['z_centre']:.0f} mm, "
              f"N = {coil['turns']}, I = {coil['current_A']} A  ->  "
              f"peak Bz = {peaks[name]*1e3:.3f} mT   [{coil['note']}]")
        print(f"     wrote {p}")

    if check:
        print("\nFEMM magnetostatic cross-check of the analytic formula:")
        for name, coil in COILS.items():
            print(f"  {name}:  z-z0[mm]  analytic[mT]  Biot-Savart[mT]"
                  f"  (diff)     FEMM[mT]  (diff)")
            for zp, bf, ba, bbs, dfemm, dbs in femm_check(coil):
                print(f"       {zp:8.1f} {ba*1e3:13.5f} {bbs*1e3:15.5f}"
                      f" {dbs:+8.4f}% {bf*1e3:11.4f} {dfemm:+7.3f}%")

    # ---------------- figure -------------------------------------------
    zz = np.arange(-50.0, 500.0, 0.5)
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    tot = np.zeros_like(zz)
    for name, coil, col in (("C1", COILS["C1"], "#1f6fb4"),
                            ("C2", COILS["C2"], "#c0392b")):
        b = bz_on_axis(zz, coil) * 1e3
        tot += b
        ax.plot(zz, b, color=col,
                label=f"{name}: z = {coil['z_centre']:.0f} mm, "
                      f"N = {coil['turns']}, I = {coil['current_A']:.2f} A")
    ax.plot(zz, tot, color="#7f8c8d", ls="--", lw=1.2, label="sum")
    ax.axvline(11.4, color="#111111", ls=":", lw=1.0)
    ax.annotate("anode\n11.4 mm", (11.4, ax.get_ylim()[1] * 0.75),
                xytext=(6, 0), textcoords="offset points", fontsize=8.5)
    ax.set_xlabel("axial position  z  [mm]   (z = 0 at the cathode)")
    ax.set_ylabel("on-axis magnetic field  $B_z$  [mT]")
    ax.set_title("Focusing coils of the Eindhoven beamline", loc="left", pad=9)
    ax.legend(fontsize=8)
    fig.text(0.5, -0.02,
             "exact thick-solenoid formula for an air core; geometry quoted "
             "verbatim in Pasmans et al. (2016) Sec. III D\n"
             "detector (MCP) at 1.7 m from the cathode",
             ha="center", fontsize=8, color="#555555")
    p = os.path.join(FIGDIR, "solenoid_fields.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {p}")
    return peaks


if __name__ == "__main__":
    main(check="--check" in sys.argv)
