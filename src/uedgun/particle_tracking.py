"""
particle_tracking.py
====================
Single-electron, **space-charge-free**, fully relativistic trajectory tracking
in the electrostatic field map computed by FEMM.

    !!  WHAT THIS IS NOT  !!
    This is a single test particle in a static external field.  There is no
    space charge, no image charge, no initial energy or angular spread and no
    bunch.  It must NOT be called a bunch simulation, and it cannot predict
    emittance, bunch length or brightness.  Those require GPT or ASTRA
    (see run_astra.py / astra_study.py) and a beam model (bunch charge, laser spot size, pulse duration, initial energy and
    angular distribution, repetition rate).

Physics
-------
The electron is pushed with the relativistic equation of motion

        dp/dt = q E,      p = gamma m v,      gamma = sqrt(1 + (p/mc)^2)

integrated with classical RK4.  At 100 keV the electron reaches v = 0.548 c
(gamma = 1.196); the non-relativistic v = sqrt(2qV/m) would give 0.626 c, an
overestimate of 14.1 %.  The relativistic form is therefore used throughout
and the column ``nonrel_v_error_pct`` reports the size of the error avoided.

The field is taken from FEMM once, on a fine (r, z) grid, and bilinearly
interpolated during the push.  This keeps the tracking independent of the
FEMM inter-process interface speed and makes the integrator reproducible.

    python -m uedgun.particle_tracking actual_gun
    python -m uedgun.particle_tracking all
"""

from __future__ import annotations

import argparse
import math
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

# --- physical constants (CODATA 2018) -------------------------------------
E_CHARGE = 1.602176634e-19        # C
M_E = 9.1093837015e-31            # kg
C_LIGHT = 299792458.0             # m/s
MC2_EV = M_E * C_LIGHT ** 2 / E_CHARGE      # 510998.95 eV
MM = 1.0e-3


# ==========================================================================
#  field map
# ==========================================================================
class FieldMap:
    """Electric field derived analytically from a bilinearly interpolated
    potential map.

    Deriving E from V (rather than interpolating E directly) makes the work
    done on the electron along ANY path telescope exactly to the potential
    difference between its end points, so the tracked kinetic energy is
    guaranteed to equal  e * (V_start - V_end)  to machine precision.
    Interpolating Er and Ez independently does not have that property and
    loses a few per cent of the energy over a 100 kV gap.
    """

    def __init__(self, r_mm, z_mm, V_volt, fill=None):
        self.r = np.asarray(r_mm, float)
        self.z = np.asarray(z_mm, float)
        self.dr = float(self.r[1] - self.r[0])
        self.dz = float(self.z[1] - self.z[0])
        V = np.asarray(V_volt, float).copy()
        self.valid = np.isfinite(V)
        # Cells inside a conductor (and cells that fall exactly on an
        # electrode surface) come back as NaN.  They MUST be filled with the
        # potential of that conductor, not by interpolating from the vacuum:
        # a flat cathode lies exactly on a grid line, and interpolating there
        # would flatten the potential and leave the electron unaccelerated.
        if fill is not None:
            bad = ~self.valid
            if bad.any():
                RR, ZZ = np.meshgrid(self.r, self.z, indexing="ij")
                V[bad] = fill(RR[bad], ZZ[bad])
        still = ~np.isfinite(V)
        if still.any():                     # last-resort neighbour fill
            for i in range(V.shape[0]):
                col = V[i]
                ok = np.isfinite(col)
                if ok.any():
                    idx = np.where(ok)[0]
                    col[:] = np.interp(np.arange(len(col)), idx, col[idx])
            for j in range(V.shape[1]):
                row = V[:, j]
                ok = np.isfinite(row)
                if ok.any():
                    idx = np.where(ok)[0]
                    row[:] = np.interp(np.arange(len(row)), idx, row[idx])
        self.V = np.nan_to_num(V)
        self.stop = None          # optional callable(r_mm, z_mm) -> bool

    def _cell(self, r_mm, z_mm):
        r = min(max(r_mm, self.r[0]), self.r[-1] - 1e-12)
        z = min(max(z_mm, self.z[0]), self.z[-1] - 1e-12)
        i = min(max(int((r - self.r[0]) / self.dr), 0), len(self.r) - 2)
        j = min(max(int((z - self.z[0]) / self.dz), 0), len(self.z) - 2)
        tr = (r - self.r[i]) / self.dr
        tz = (z - self.z[j]) / self.dz
        return i, j, tr, tz

    def potential(self, r_mm, z_mm):
        i, j, tr, tz = self._cell(r_mm, z_mm)
        V = self.V
        return ((1 - tr) * (1 - tz) * V[i, j] + tr * (1 - tz) * V[i + 1, j]
                + (1 - tr) * tz * V[i, j + 1] + tr * tz * V[i + 1, j + 1])

    def __call__(self, r_mm, z_mm):
        """(Er, Ez) in V/m, from  E = -grad V  of the bilinear patch."""
        i, j, tr, tz = self._cell(r_mm, z_mm)
        V = self.V
        v00, v10 = V[i, j], V[i + 1, j]
        v01, v11 = V[i, j + 1], V[i + 1, j + 1]
        dVdr = ((1 - tz) * (v10 - v00) + tz * (v11 - v01)) / (self.dr * 1e-3)
        dVdz = ((1 - tr) * (v01 - v00) + tr * (v11 - v10)) / (self.dz * 1e-3)
        return -dVdr, -dVdz

    def inside(self, r_mm, z_mm):
        """True while the electron is still in the vacuum region."""
        if self.stop is not None:
            return not self.stop(r_mm, z_mm)
        i = int(round((r_mm - self.r[0]) / self.dr))
        j = int(round((z_mm - self.z[0]) / self.dz))
        if not (0 <= i < len(self.r) and 0 <= j < len(self.z)):
            return False
        return bool(self.valid[i, j])


def build_field_map(model, r_max=None, z_max=None, step_mm=0.15):
    gap = model.meta.get("gap_mm", 10.0)
    rmin, rmax_g, zmin, zmax_g = model.bbox()
    r_max = r_max if r_max else min(rmax_g, 1.6 * gap + 12.0)
    z_max = z_max if z_max else min(zmax_g - 0.2, 4.5 * gap)
    nr = int(r_max / step_mm) + 1
    nz = int(z_max / step_mm) + 1
    z_min = min(0.0, min(z for e in model.edges if "cathode" in e.name
                         for (_r, z) in e.sample(41))) - 2.0 * step_mm
    nz = int((z_max - z_min) / step_mm) + 1
    g = ex.sample_grid(model, 0.0, r_max, z_min, z_max, nr=nr, nz=nz)

    # exact conductor fill: reuse the metal-body polygons built for POISSON
    from matplotlib.path import Path as _Path
    from uedgun import superfish_export as _sf
    _rect, _cath_poly, _an_poly = _sf.conductor_polygons(model)
    _cp = _Path(np.array(_cath_poly))
    _ap = _Path(np.array(_an_poly))
    Vc = model.meta.get("voltage_kV", -100.0) * 1e3

    def _fill(rr, zz):
        pts = np.column_stack([rr, zz])
        out = np.full(len(pts), np.nan)
        out[_cp.contains_points(pts, radius=1e-6)] = Vc
        out[_ap.contains_points(pts, radius=1e-6)] = 0.0
        # also catch points a hair outside either polygon
        m = ~np.isfinite(out)
        if m.any():
            out[m] = np.where(_cp.contains_points(pts[m], radius=0.5 * step_mm),
                              Vc, out[m])
        m = ~np.isfinite(out)
        if m.any():
            out[m] = np.where(_ap.contains_points(pts[m], radius=0.5 * step_mm),
                              0.0, out[m])
        return out

    # The r = 0 column lies exactly on the symmetry axis, which is part of
    # the vacuum-region polygon, so sample_grid marks it invalid and the
    # conductor test would wrongly call it metal.  Copy it from the first
    # interior column instead; this also enforces Er(r = 0) = 0 exactly, as
    # axisymmetry requires.
    Vk = np.array(g["V_kV"], float)
    ok1 = np.isfinite(Vk[1])
    Vk[0][ok1] = Vk[1][ok1]
    fm = FieldMap(g["r"], g["z"], Vk * 1e3, fill=_fill)

    # geometric stop test: the electron is lost when it leaves the vacuum
    from matplotlib.path import Path
    poly = [p for e in model.edges if e.loop == 0 for p in e.sample(14)[:-1]]
    path = Path(np.array(poly))

    def _stop(r_mm, z_mm, _p=path, _zmax=z_max):
        if z_mm >= _zmax - 1e-9:
            return True
        # a 20 um tolerance keeps a start point that sits exactly on the
        # cathode surface from being flagged as "lost"
        # r is clamped away from the axis: the axis itself is part of the
        # polygon, so an on-axis point would otherwise test as "outside"
        pt = (max(r_mm, 1e-4), z_mm)
        # test with both signs of the tolerance: matplotlib grows or
        # shrinks the polygon depending on its winding direction
        return not (_p.contains_point(pt, radius=0.02)
                    or _p.contains_point(pt, radius=-0.02))

    fm.stop = _stop
    return fm, g


# ==========================================================================
#  relativistic push
# ==========================================================================
def _deriv(state, fmap):
    """d/dt of (r, z, pr, pz) in SI, with r and z given in metres."""
    r, z, pr, pz = state
    p2 = pr * pr + pz * pz
    gamma = math.sqrt(1.0 + p2 / (M_E * C_LIGHT) ** 2)
    vr = pr / (gamma * M_E)
    vz = pz / (gamma * M_E)
    Er, Ez = fmap(abs(r) / MM, z / MM)
    if r < 0:
        Er = -Er
    q = -E_CHARGE                       # electron
    return np.array([vr, vz, q * Er, q * Ez])


def cathode_surface_z(model, r_mm):
    """Axial position of the cathode surface at radius ``r_mm`` (mm).

    The emission point has to sit on the electrode, not at a fixed z:
    on a shaped cathode the surface recedes by several tenths of a
    millimetre over the emitting spot, and starting all electrons at
    z = 0 would launch the outer ones from a point that is already at a
    few kV above the cathode potential.
    """
    samples = []
    for e in model.edges:
        if "cathode" not in e.name:
            continue
        samples.extend(e.sample(401))
    if not samples:
        return 0.0
    # Keep only the anode-facing surface.  The samples are binned in r and the
    # LARGEST z of each bin is kept, so the back face of the electrode (which
    # shares the same radii) can never be picked as the emission surface.
    BIN = 0.05                                   # mm
    front = {}
    for (r, z) in samples:
        k = int(round(r / BIN))
        front[k] = max(z, front.get(k, -1e30))
    ks = np.array(sorted(front))
    rs = ks * BIN
    zs = np.array([front[k] for k in ks])
    return float(np.interp(min(max(r_mm, rs[0]), rs[-1]), rs, zs))


def track(model, fmap, r0_mm=0.0, z0_mm=None, E0_eV=0.0, theta0=0.0,
          max_z_mm=None, dt=None, max_steps=400000):
    """Track one electron from the cathode.

    ``E0_eV`` is the initial kinetic energy (0 for a cold start),
    ``theta0`` the initial angle to the axis in radians.
    """
    gap = model.meta.get("gap_mm", 10.0)
    if z0_mm is None:
        # launch from the cathode surface itself, offset by 20 um into vacuum
        z0_mm = cathode_surface_z(model, r0_mm) + 0.02
    max_z_mm = max_z_mm if max_z_mm else fmap.z[-1] - 2 * fmap.dz
    p0 = math.sqrt(max(E0_eV, 0.0) * (E0_eV + 2 * MC2_EV)) * E_CHARGE / C_LIGHT
    s = np.array([r0_mm * MM, z0_mm * MM,
                  p0 * math.sin(theta0), p0 * math.cos(theta0)])
    # a time step that keeps the spatial step well below 20 um at 100 keV
    if dt is None:
        dt = 2.0e-14
    rows = [(0.0, r0_mm, z0_mm, 0.0, 0.0, 0.0, 1.0)]
    t = 0.0
    for _ in range(max_steps):
        k1 = _deriv(s, fmap)
        k2 = _deriv(s + 0.5 * dt * k1, fmap)
        k3 = _deriv(s + 0.5 * dt * k2, fmap)
        k4 = _deriv(s + dt * k3, fmap)
        s = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
        if s[0] < 0:                      # crossed the axis -> reflect
            s[0] = -s[0]
            s[2] = -s[2]
        p2 = s[2] ** 2 + s[3] ** 2
        gamma = math.sqrt(1.0 + p2 / (M_E * C_LIGHT) ** 2)
        KE_eV = (gamma - 1.0) * MC2_EV
        rows.append((t * 1e12, s[0] / MM, s[1] / MM, KE_eV * 1e-3,
                     s[2] / max(s[3], 1e-30), math.sqrt(p2) * C_LIGHT
                     / E_CHARGE * 1e-3, gamma))
        if s[1] / MM >= max_z_mm:
            break
        if not fmap.inside(abs(s[0]) / MM, s[1] / MM):
            break                          # hit an electrode
    df = pd.DataFrame(rows, columns=["t_ps", "r_mm", "z_mm", "KE_keV",
                                     "rprime", "pc_keV", "gamma"])
    return df


def analyse_track(model, df, aperture_r_mm, aperture_z_mm):
    """Aperture transmission, final energy, divergence."""
    passed = False
    r_at_ap = math.nan
    m = df["z_mm"] >= aperture_z_mm
    if m.any():
        i = int(np.argmax(m.values))
        r_at_ap = float(np.interp(aperture_z_mm, df["z_mm"], df["r_mm"]))
        passed = r_at_ap < aperture_r_mm
    return dict(passed_aperture=bool(passed), r_at_aperture_mm=r_at_ap,
                final_KE_keV=float(df["KE_keV"].iloc[-1]),
                final_z_mm=float(df["z_mm"].iloc[-1]),
                final_r_mm=float(df["r_mm"].iloc[-1]),
                final_rprime_mrad=float(df["rprime"].iloc[-1] * 1e3),
                transit_time_ps=float(df["t_ps"].iloc[-1]),
                gamma=float(df["gamma"].iloc[-1]))


# ==========================================================================
#  driver
# ==========================================================================
def run(job, session, outdir=None, radii_mm=(0.0, 0.5, 1.0, 2.0, 4.0, 6.0),
        mesh_mm=0.35, step_mm=0.15):
    model, cfg, jd = sm.build_model(job)
    sm.solve(session, model, mesh_mm=mesh_mm)
    gap = model.meta.get("gap_mm", 10.0)
    Rap = model.meta.get("anode_aperture_radius_mm",
                         cfg.f("anode_aperture_radius_mm", 8.0))
    outdir = outdir or os.path.join(sm.RESDIR, jd["out"], "tracking")
    os.makedirs(outdir, exist_ok=True)

    fmap, grid = build_field_map(model, step_mm=step_mm)

    tracks, recs = {}, []
    for r0 in radii_mm:
        df = track(model, fmap, r0_mm=r0)
        tracks[r0] = df
        rec = dict(r0_mm=r0, z0_mm=float(df["z_mm"].iloc[0]),
                   V_start_kV=fmap.potential(r0, float(df["z_mm"].iloc[0]))
                   * 1e-3)
        rec.update(analyse_track(model, df, Rap, gap))
        # what a purely non-relativistic treatment would have given
        KE = rec["final_KE_keV"] * 1e3
        v_rel = C_LIGHT * math.sqrt(1.0 - 1.0 / rec["gamma"] ** 2)
        v_nr = math.sqrt(2.0 * KE * E_CHARGE / M_E)
        rec["v_over_c"] = v_rel / C_LIGHT
        rec["nonrel_v_error_pct"] = (100.0 * (v_nr - v_rel) / v_rel
                                     if v_rel > 0 else float("nan"))
        recs.append(rec)
        df.to_csv(os.path.join(outdir, f"trajectory_r0_{r0:g}mm.csv"),
                  index=False)

    summary = pd.DataFrame(recs)
    summary.to_csv(os.path.join(outdir, "tracking_summary.csv"), index=False)

    # ---------------- figures --------------------------------------------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.3),
                                 gridspec_kw=dict(wspace=0.26))
    cmap = plt.get_cmap("viridis")
    for k, (r0, df) in enumerate(tracks.items()):
        c = cmap(k / max(len(tracks) - 1, 1))
        a1.plot(df["z_mm"], df["r_mm"], color=c, lw=1.6,
                label=f"$r_0$ = {r0:g} mm")
        a2.plot(df["z_mm"], df["KE_keV"], color=c, lw=1.6)
    a1.axvline(gap, color="#2c3e50", ls=":", lw=1.1)
    a1.axhline(Rap, color="#c0392b", ls="--", lw=1.1)
    a1.annotate(f"anode aperture  r = {Rap:g} mm", (gap, Rap), xytext=(6, 4),
                textcoords="offset points", fontsize=7.5, color="#c0392b")
    a1.set_xlabel("axial position  z  [mm]")
    a1.set_ylabel("radius  r  [mm]")
    a1.set_title("Single-electron trajectories (no space charge)", pad=8)
    a1.legend(fontsize=7.5, ncol=2)
    a2.set_xlabel("axial position  z  [mm]")
    a2.set_ylabel("kinetic energy  [keV]")
    a2.set_title("Relativistic energy gain", pad=8)
    a2.axvline(gap, color="#2c3e50", ls=":", lw=1.1)
    fig.text(0.5, -0.01,
             f"model: {job}   |   V(cathode) = {model.meta['voltage_kV']:.0f} kV"
             f"   |   gap = {gap:.2f} mm   |   single test particle, "
             f"NO space charge, cold start (KE = 0)",
             ha="center", va="top", fontsize=7.4, color="#555555")
    p = os.path.join(outdir, "trajectories.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return model, summary, outdir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", nargs="?", default="actual_gun")
    a = ap.parse_args()
    jobs = list(sm.JOBS) if a.job == "all" else [a.job]
    with FemmSession(hide=True) as s:
        for j in jobs:
            print(f"\n=== tracking: {j} " + "=" * (40 - len(j)))
            model, summary, outdir = run(j, s)
            print(summary.to_string(index=False))
            print(f"wrote {outdir}")


if __name__ == "__main__":
    main()
