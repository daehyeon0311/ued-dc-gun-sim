"""
profiles.py
===========
User-supplied electrode profiles.

Some models are not described by a handful of dimensions but by a measured or
digitised electrode outline (for example a curve traced from a mechanical
drawing).  Such outlines are read from small CSV files so that the geometry
code never has to embed them.

File format
-----------
* plain text / CSV, ASCII or UTF-8;
* lines starting with ``#`` are comments; an optional header line
  (e.g. ``z_mm,r_mm``) is skipped automatically;
* two comma-separated columns: **z [mm], r [mm]** -- in that order -- in the
  model frame: ``z = 0`` at the cathode apex, electrons travel towards ``+z``,
  ``r >= 0`` is the distance from the symmetry axis.

Three kinds of profile are used:

``cathode``  the anode-facing surface of the HV electrode.  Starts on the axis
             (first point is forced to ``(0, 0)``), ``r`` increases
             monotonically outwards.  The model clips it at
             ``cad_cathode_rmax_mm`` and continues it as a straight cylinder.

``anode``    the vacuum surface of the grounded anode as ONE polyline:
             upstream (cathode-facing) face from large ``r`` inwards, through
             the aperture tip (the point of minimum ``r``), and back outwards
             along the downstream face.

``anode_upstream`` / ``anode_downstream``
             the same surface split into its two faces (used by the
             ``pasmans_reconstructed`` model).  Point order is free; the
             builder sorts by radius.

Relative file names are resolved against ``<root>/profiles/``.

The repository ships only **synthetic example profiles** produced by
:func:`write_examples` -- a generic spherical-dome cathode and a re-entrant
anode nose of roughly the size of a 100 kV, 11.4 mm-gap diode.  They are not
traced from any drawing.  To model a real gun, put its digitised outline in
``profiles/`` and point the config keys at it.
"""

from __future__ import annotations

import math
import os

import numpy as np

from uedgun import paths

HEADER = "z_mm,r_mm"


# --------------------------------------------------------------------------
#  I/O
# --------------------------------------------------------------------------
def resolve(name: str) -> str:
    """Absolute path of a profile file (relative names -> ``profiles/``)."""
    name = str(name).strip()
    if os.path.isabs(name):
        return name
    return os.path.join(paths.PROFILE_DIR, name)


def load_profile(path: str) -> np.ndarray:
    """Read a profile file and return an ``(N, 2)`` array of ``[z_mm, r_mm]``."""
    path = resolve(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"electrode profile '{path}' not found. Profiles are user-supplied "
            f"CSV files (columns z_mm, r_mm); see docs/profiles.md, or run "
            f"'python -m uedgun.profiles' to regenerate the synthetic examples.")
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.split("#", 1)[0].strip()
            if not s:
                continue
            parts = [p.strip() for p in s.replace(";", ",").split(",")]
            if len(parts) < 2:
                raise ValueError(f"{path}: expected two columns, got '{s}'")
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                if rows:          # a non-numeric line after data is an error
                    raise ValueError(f"{path}: cannot parse '{s}'") from None
                continue          # header line
    a = np.array(rows, dtype=float)
    if a.ndim != 2 or len(a) < 3:
        raise ValueError(f"{path}: a profile needs at least 3 points")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{path}: non-finite values")
    if np.any(a[:, 1] < -1e-9):
        raise ValueError(f"{path}: negative radius -- the profile crosses the "
                         f"symmetry axis")
    return a


def save_profile(path: str, zr, comment: str = "") -> str:
    zr = np.asarray(zr, dtype=float)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        for line in comment.splitlines():
            fh.write(f"# {line}\n")
        fh.write(HEADER + "\n")
        for z, r in zr:
            fh.write(f"{z:.6f},{r:.6f}\n")
    return path


# --------------------------------------------------------------------------
#  validation
# --------------------------------------------------------------------------
def validate_cathode(zr) -> list[str]:
    """Problems with a cathode profile (empty list = OK)."""
    zr = np.asarray(zr, dtype=float)
    out = []
    if abs(zr[0, 1]) > 1e-6:
        out.append("cathode profile must start on the axis (r = 0)")
    if np.any(np.diff(zr[:, 1]) <= 0):
        out.append("cathode profile radius must increase monotonically")
    if zr[:, 0].max() > 1e-6:
        out.append("cathode profile rises above its apex plane z = 0")
    return out


def validate_anode(zr, gap_mm: float | None = None,
                   aperture_mm: float | None = None,
                   tol_mm: float = 0.05) -> list[str]:
    """Problems with a single-polyline anode profile (empty list = OK)."""
    zr = np.asarray(zr, dtype=float)
    out = []
    i = int(np.argmin(zr[:, 1]))
    if i == 0 or i == len(zr) - 1:
        out.append("anode profile: the aperture tip (minimum r) must lie "
                   "between the upstream and the downstream face")
        return out
    if np.any(np.diff(zr[:i + 1, 1]) > 1e-9):
        out.append("anode profile: radius must decrease along the upstream face")
    if np.any(np.diff(zr[i:, 1]) < -1e-9):
        out.append("anode profile: radius must increase along the downstream "
                   "face")
    if aperture_mm is not None and abs(zr[i, 1] - aperture_mm) > tol_mm:
        out.append(f"anode profile: tip radius {zr[i, 1]:.3f} mm differs from "
                   f"anode_aperture_radius_mm = {aperture_mm} mm")
    if gap_mm is not None and abs(zr[i, 0] - gap_mm) > tol_mm:
        out.append(f"anode profile: tip at z = {zr[i, 0]:.3f} mm differs from "
                   f"gap_mm = {gap_mm} mm")
    return out


# --------------------------------------------------------------------------
#  synthetic examples (generic shapes, not traced from any drawing)
# --------------------------------------------------------------------------
def example_cathode(nose_R=23.9, cone_slope=0.35, r_max=37.0,
                    shoulder_R=8.0, n=160):
    """Spherical dome -> tangent shallow cone -> round shoulder that ends
    with a vertical tangent at ``r_max`` (so the electrode has no rim)."""
    s = cone_slope
    q = math.sqrt(1.0 + s * s)
    r_t = nose_R * s / q                                  # dome/cone tangency
    z_t = math.sqrt(nose_R ** 2 - r_t ** 2) - nose_R
    r_c = r_max - shoulder_R + shoulder_R * s / q         # cone/shoulder
    z_c = z_t - s * (r_c - r_t)
    n_arc = max(20, n // 4)
    r = np.linspace(0.0, r_c, n - n_arc)
    z = np.where(r <= r_t,
                 np.sqrt(np.maximum(nose_R ** 2 - r ** 2, 0.0)) - nose_R,
                 z_t - s * (r - r_t))
    cr, cz = r_max - shoulder_R, z_c - shoulder_R / q     # shoulder centre
    phi = np.linspace(math.atan2(1.0, s), 0.0, n_arc + 1)[1:]
    r = np.concatenate([r, cr + shoulder_R * np.cos(phi)])
    z = np.concatenate([z, cz + shoulder_R * np.sin(phi)])
    r[-1] = r_max
    return np.column_stack([z, r])


def _tangent_angle(E, C, rho, quadrant):
    """Angle (rad, in the (r, z) plane) of the tangent point on circle (C, rho)
    seen from the external point E, choosing the solution in ``quadrant``
    = (lo, hi) radians."""
    dr, dz = E[0] - C[0], E[1] - C[1]
    d = math.hypot(dr, dz)
    phi = math.atan2(dz, dr)
    a = math.acos(rho / d)
    for t in (phi + a, phi - a):
        t = t % (2 * math.pi)
        if quadrant[0] <= t <= quadrant[1]:
            return t
    raise ValueError("no tangent point in the requested quadrant")


def example_anode_parts(gap=11.4, aperture=8.0, z_front=7.1, z_back=18.5,
                        r_outer=49.0, r_cone=20.0, r_bore_exit=14.0,
                        r_back_max=40.0, tip_R=1.5, n_arc=40):
    """Re-entrant anode nose: flat upstream face -> cone -> rounded tip whose
    innermost point is exactly (r = aperture, z = gap) -> conical bore ->
    flat downstream face.  Returns ``(upstream, downstream)`` arrays of
    ``[z, r]``; the tip point belongs to both."""
    C = (aperture + tip_R, gap)                       # (r, z) of the tip arc
    t_up = _tangent_angle((r_cone, z_front), C, tip_R,
                          (math.pi, 1.5 * math.pi))
    t_dn = _tangent_angle((r_bore_exit, z_back), C, tip_R,
                          (0.5 * math.pi, math.pi))
    up = [(z_front, r) for r in np.linspace(r_outer, r_cone, 30)]
    T_up = (C[0] + tip_R * math.cos(t_up), C[1] + tip_R * math.sin(t_up))
    for s in np.linspace(0.0, 1.0, 12)[1:]:
        up.append((z_front + s * (T_up[1] - z_front),
                   r_cone + s * (T_up[0] - r_cone)))
    for t in np.linspace(t_up, math.pi, n_arc // 2)[1:]:
        up.append((C[1] + tip_R * math.sin(t), C[0] + tip_R * math.cos(t)))
    up[-1] = (gap, aperture)                           # exact tip
    dn = [(gap, aperture)]
    for t in np.linspace(math.pi, t_dn, n_arc // 2)[1:]:
        dn.append((C[1] + tip_R * math.sin(t), C[0] + tip_R * math.cos(t)))
    T_dn = (dn[-1][1], dn[-1][0])
    for s in np.linspace(0.0, 1.0, 12)[1:]:
        dn.append((T_dn[1] + s * (z_back - T_dn[1]),
                   T_dn[0] + s * (r_bore_exit - T_dn[0])))
    for r in np.linspace(r_bore_exit, r_back_max, 30)[1:]:
        dn.append((z_back, r))
    return np.array(up), np.array(dn)


def example_anode(**kw):
    up, dn = example_anode_parts(**kw)
    return np.vstack([up, dn[1:]])


EXAMPLES = {
    "example_cathode_profile.csv": (
        lambda: example_cathode(),
        "SYNTHETIC example cathode profile (generic geometry, not traced from\n"
        "any drawing): spherical dome R = 23.9 mm blending into a 0.35 cone."),
    "example_anode_profile.csv": (
        lambda: example_anode(),
        "SYNTHETIC example anode profile (generic geometry): flat face ->\n"
        "cone -> 1.5 mm round tip at (r = 8.0, z = 11.4) -> conical bore."),
    "example_anode_upstream.csv": (
        lambda: example_anode_parts(z_back=18.2, r_back_max=21.0)[0],
        "SYNTHETIC example: upstream (cathode-facing) anode face."),
    "example_anode_downstream.csv": (
        lambda: example_anode_parts(z_back=18.2, r_back_max=21.0)[1],
        "SYNTHETIC example: downstream anode face, ending inside the beam\n"
        "pipe radius."),
}


def write_examples(directory: str | None = None) -> list[str]:
    directory = directory or paths.PROFILE_DIR
    out = []
    for name, (fn, comment) in EXAMPLES.items():
        out.append(save_profile(os.path.join(directory, name), fn(), comment))
    return out


if __name__ == "__main__":
    for p in write_examples():
        print("wrote", p)
