"""
plot_results.py
===============
Publication-quality matplotlib figures for the FEMM axisymmetric electrostatic
models.  Every figure carries a title, axis labels **with units**, the model
name and the calculation conditions.

Axes are always labelled  r [mm]  and  z [mm]  -- never x and y.
"""

from __future__ import annotations

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.tri import Triangulation

# --------------------------------------------------------------------------
#  house style
# --------------------------------------------------------------------------
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "lines.linewidth": 1.6,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
})

C_CATHODE = "#c0392b"
C_GROUND = "#2c3e50"
C_CERAMIC = "#e0a03c"
C_AXIS = "#7f8c8d"
C_FIELD = "#1f77b4"
C_REF = "#7f7f7f"


def _condition_string(model) -> str:
    m = model.meta
    bits = [f"V(cathode) = {m.get('voltage_kV', float('nan')):.1f} kV"]
    if "gap_mm" in m:
        bits.append(f"gap = {m['gap_mm']:.2f} mm")
    if "anode_aperture_radius_mm" in m:
        bits.append(f"aperture r = {m['anode_aperture_radius_mm']:.1f} mm")
    if "n_elements" in m:
        bits.append(f"{m['n_elements']:,} elements")
    return "   |   ".join(bits)


def _finish(fig, ax, model, title, subtitle=None, path=None):
    ax.set_title(title, pad=10)
    txt = subtitle or _condition_string(model)
    fig.text(0.5, -0.02, f"model: {model.name}   |   {txt}",
             ha="center", va="top", fontsize=7.2, color="#555555")
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path


# ==========================================================================
#  geometry
# ==========================================================================
def _edge_xy(e, n=60):
    return np.array(e.sample(n))


def plot_geometry(model, path, zoom=None, title=None, annotate=True):
    """Draw the modelled boundary, colour-coded by boundary condition."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    kv = {c.name: c.voltage_kV for c in model.conductors}
    for e in model.edges:
        p = _edge_xy(e)
        if e.bc and kv.get(e.bc, 0.0) < -1.0:
            col, lw, lab = C_CATHODE, 2.4, "cathode / HV electrode"
        elif e.bc:
            col, lw, lab = C_GROUND, 2.0, "grounded (anode, chamber, pipe)"
        elif "ceramic" in e.name:
            col, lw, lab = C_CERAMIC, 1.8, "ceramic interface"
        elif "axis" in e.name:
            col, lw, lab = C_AXIS, 1.0, "symmetry axis r = 0"
        else:
            col, lw, lab = C_CERAMIC, 1.4, "model truncation / interface"
        ax.plot(p[:, 0], p[:, 1], color=col, lw=lw, label=lab, solid_capstyle="round")
    for lb in model.labels:
        ax.plot(lb.r, lb.z, "s", ms=5, mfc="none",
                mec="#16a085" if lb.material == "Vacuum" else C_CERAMIC,
                label=f"block label: {lb.material} (eps_r = "
                      f"{model.materials[lb.material]:g})")
    h, l = ax.get_legend_handles_labels()
    seen, hh, ll = set(), [], []
    for a, b in zip(h, l):
        if b not in seen:
            seen.add(b); hh.append(a); ll.append(b)
    ax.legend(hh, ll, loc="upper right", fontsize=7.5)
    ax.axvline(0, color=C_AXIS, lw=0.8, ls=(0, (6, 4)))
    ax.set_xlabel("radius  r  [mm]")
    ax.set_ylabel("axial position  z  [mm]      (electrons travel towards +z)")
    ax.set_aspect("equal")
    if zoom:
        ax.set_xlim(zoom[0], zoom[1]); ax.set_ylim(zoom[2], zoom[3])
    if annotate:
        ax.plot(0, 0, "o", ms=5, color=C_CATHODE, zorder=5)
        ax.annotate("cathode centre\n(r=0, z=0)", (0, 0),
                    textcoords="offset points", xytext=(14, -20), fontsize=7.5,
                    color=C_CATHODE,
                    arrowprops=dict(arrowstyle="-", lw=0.7, color=C_CATHODE))
    return _finish(fig, ax, model,
                   title or f"Axisymmetric geometry and boundary conditions",
                   path=path)


def plot_mesh(model, nodes, tris, path, zoom=None):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    if nodes is not None and tris:
        pts = np.array(nodes, dtype=float)
        tri = Triangulation(pts[:, 0], pts[:, 1], np.array(tris))
        ax.triplot(tri, color="#3b7dd8", lw=0.22, alpha=0.85)
    for e in model.edges:
        p = _edge_xy(e)
        kv = {c.name: c.voltage_kV for c in model.conductors}
        col = C_CATHODE if (e.bc and kv.get(e.bc, 0) < -1) else (
            C_GROUND if e.bc else C_AXIS)
        ax.plot(p[:, 0], p[:, 1], color=col, lw=1.4)
    ax.set_xlabel("radius  r  [mm]")
    ax.set_ylabel("axial position  z  [mm]")
    ax.set_aspect("equal")
    ax.grid(False)
    if zoom:
        ax.set_xlim(zoom[0], zoom[1]); ax.set_ylim(zoom[2], zoom[3])
    return _finish(fig, ax, model, "Finite-element mesh (FEMM triangulation)",
                   path=path)


# ==========================================================================
#  field maps
# ==========================================================================
def plot_field_map(model, grid, path, kind="E", zoom=None, levels=None,
                   contour_V=True, vector=False):
    """``grid`` = dict with r, z (1-D) and V_kV, Emag_MVm, Er, Ez (2-D)."""
    R, Z = np.meshgrid(grid["r"], grid["z"], indexing="ij")
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.set_facecolor("#e8e6e3")               # bare metal / outside the mesh
    if kind == "E":
        data = grid["Emag_MVm"]
        cmap = matplotlib.colormaps["inferno"].with_extremes(bad="#e8e6e3")
        label = "electric field magnitude  |E|  [MV/m]"
        vmax = levels if levels else np.nanpercentile(data, 99.5)
        pc = ax.pcolormesh(R, Z, np.clip(data, 0, vmax), cmap=cmap,
                           shading="auto", vmin=0, vmax=vmax, rasterized=True)
    else:
        data = grid["V_kV"]
        cmap = matplotlib.colormaps["viridis"].with_extremes(bad="#e8e6e3")
        label = "electric potential  V  [kV]"
        pc = ax.pcolormesh(R, Z, data, cmap=cmap, shading="auto",
                           rasterized=True)
    cb = fig.colorbar(pc, ax=ax, pad=0.02, fraction=0.045)
    cb.set_label(label)
    if contour_V:
        vv = grid["V_kV"]
        lv = np.linspace(np.nanmin(vv), np.nanmax(vv), 21)[1:-1]
        cs = ax.contour(R, Z, vv, levels=lv, colors="white",
                        linewidths=0.55, alpha=0.75)
    if vector:
        st = max(1, len(grid["r"]) // 26)
        ax.quiver(R[::st, ::st], Z[::st, ::st],
                  grid["Er"][::st, ::st], grid["Ez"][::st, ::st],
                  color="white", alpha=0.7, width=0.0022, scale_units="width",
                  scale=None)
    kv = {c.name: c.voltage_kV for c in model.conductors}
    for e in model.edges:
        p = _edge_xy(e)
        col = C_CATHODE if (e.bc and kv.get(e.bc, 0) < -1) else (
            "#ffffff" if e.bc else "none")
        if col != "none":
            ax.plot(p[:, 0], p[:, 1], color=col, lw=1.5)
    ax.set_xlabel("radius  r  [mm]")
    ax.set_ylabel("axial position  z  [mm]")
    ax.set_aspect("equal"); ax.grid(False)
    if zoom:
        ax.set_xlim(zoom[0], zoom[1]); ax.set_ylim(zoom[2], zoom[3])
    ttl = ("Electric-field magnitude with equipotential lines" if kind == "E"
           else "Electric potential with equipotential lines")
    return _finish(fig, ax, model, ttl, path=path)


# ==========================================================================
#  1-D line plots
# ==========================================================================
def plot_axis_profiles(model, axis, path, reference=None):
    """``axis`` = dict with z_mm, V_kV, Ez_MVm, Emag_MVm."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.0, 5.4), sharex=True,
                                 gridspec_kw=dict(hspace=0.12))
    a1.plot(axis["z_mm"], axis["V_kV"], color=C_FIELD)
    a1.set_ylabel("potential  V  [kV]")
    a1.set_title("On-axis (r = 0) potential and axial electric field", pad=8)
    a2.plot(axis["z_mm"], -np.asarray(axis["Ez_MVm"]), color=C_FIELD,
            label=r"$-E_z$  (accelerating)")
    a2.set_ylabel(r"axial field  $-E_z$  [MV/m]")
    a2.set_xlabel("axial position  z  [mm]      (z = 0 at the cathode surface)")
    g = model.meta.get("gap_mm")
    for ax in (a1, a2):
        ax.axvline(0, color=C_CATHODE, lw=1.0, ls=":")
        if g:
            ax.axvline(g, color=C_GROUND, lw=1.0, ls=":")
    a1.annotate("cathode", (0, a1.get_ylim()[0]), xytext=(3, 6),
                textcoords="offset points", fontsize=7.5, color=C_CATHODE)
    if g:
        a1.annotate("anode aperture plane", (g, a1.get_ylim()[0]),
                    xytext=(4, 6), textcoords="offset points", fontsize=7.5,
                    color=C_GROUND)
    if reference:
        for lab, val in reference.items():
            a2.axhline(val, color=C_REF, lw=1.0, ls="--")
            a2.annotate(f"{lab} = {val:.2f} MV/m",
                        (axis["z_mm"][-1], val), xytext=(-6, 4),
                        textcoords="offset points", ha="right", fontsize=7.5,
                        color=C_REF)
    a2.legend(loc="upper right")
    return _finish(fig, a2, model, "", subtitle=_condition_string(model),
                   path=path)


def plot_surface_field(model, surfaces, path, title=None):
    """``surfaces`` = {label: (s_mm, E_MVm)} along electrode surfaces."""
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for lab, (s, E) in surfaces.items():
        ax.plot(s, E, label=lab)
    ax.set_xlabel("radius  r  [mm]   (along the electrode surface)")
    ax.set_ylabel("surface electric field  |E|  [MV/m]")
    ax.legend()
    return _finish(fig, ax, model,
                   title or "Electric field on the electrode surfaces",
                   path=path)


def plot_mesh_convergence(rows, path, model=None):
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    n = [r["n_elements"] for r in rows]
    for key, lab, mk in [("E_cathode_MVm", "cathode centre field", "o"),
                         ("E_max_MVm", "global maximum field", "s")]:
        if key in rows[0]:
            ax.plot(n, [r[key] for r in rows], mk + "-", label=lab)
    if model is not None and "analytic_E_MVm" in model.meta:
        ax.axhline(model.meta["analytic_E_MVm"], color=C_REF, ls="--",
                   label=f"analytic V/d = {model.meta['analytic_E_MVm']:.4f} MV/m")
    ax.set_xscale("log")
    ax.set_xlabel("number of finite elements")
    ax.set_ylabel("electric field  [MV/m]")
    ax.legend()
    ttl = "Mesh convergence"
    if model is not None:
        return _finish(fig, ax, model, ttl, path=path)
    ax.set_title(ttl)
    fig.savefig(path); plt.close(fig)
    return path


def plot_sweep(df, xkey, ykeys, path, xlabel, ylabel, title, subtitle="",
               refs=None, logx=False):
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    for k, lab in ykeys:
        ax.plot(df[xkey], df[k], "o-", label=lab)
    if refs:
        for lab, v in refs.items():
            ax.axhline(v, ls="--", color=C_REF, lw=1.1)
            ax.annotate(lab, (df[xkey].iloc[-1], v), xytext=(-4, 4),
                        textcoords="offset points", ha="right", fontsize=7.5,
                        color=C_REF)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(title, pad=9); ax.legend()
    if subtitle:
        fig.text(0.5, -0.02, subtitle, ha="center", va="top", fontsize=7.2,
                 color="#555555")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path); plt.close(fig)
    return path
