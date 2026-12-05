"""
extend_field_table.py
=====================
The on-axis field table handed to ASTRA originally stopped at z = 45.6 mm,
which is where `asis_field.py` stops sampling (four gap widths).  The field
there is still 7.6 kV/m -- 0.06% of the peak, but not zero, so the table ended
on a step.  ASTRA takes outside-the-table as zero and derives the radial field
from the derivative of this table, so a step is exactly the wrong way to end
it.

This re-samples the same FEMM solution all the way to the downstream end of
the beam pipe and writes `astra/DCgun_Ez_extended.dat`, so that the size of the
error can be stated rather than guessed.  The answer: the truncated tail was
worth 61 V out of 100 kV, i.e. 0.06%.  Every ASTRA result in this project
therefore stays on the original 45.6 mm table -- one consistent table is worth
more than a 0.06% correction applied to half the runs -- and this script is
the check that quantified it, not a replacement.

    python -m uedgun.extend_field_table
"""

from __future__ import annotations

import os
import sys

import numpy as np

_trapz = getattr(np, "trapezoid", None) or np.trapz


from uedgun import extract_results as ex
from uedgun import solve_model as sm
from uedgun.femm_interface import FemmSession

JOB = "pasmans_cad"
MESH = 0.10
OUT = os.path.join(sm.PROJECT, "astra", "DCgun_Ez_extended.dat")


def main():
    with FemmSession(hide=True) as s:
        model, cfg, _ = sm.build_model(JOB)
        sm.solve(s, model, mesh_mm=MESH)
        gap = model.meta["gap_mm"]
        z_end = max(e.z1 for e in model.edges)      # downstream end of the pipe
        z_stop = float(z_end) - 0.5                 # stay inside the mesh
        axis = ex.axis_profile(model, 0.0, z_stop, n=2001)

    z = np.asarray(axis["z_mm"], float)
    ez = -np.asarray(axis["Ez_MVm"], float)   # sign flip: see export_astra.py
    peak = float(np.max(np.abs(ez)))

    old_end = 4.0 * gap
    i = int(np.argmin(np.abs(z - old_end)))
    tail_V = float(_trapz(np.abs(ez[i:]), z[i:] * 1e-3) * 1e6)
    print(f"gap = {gap:.2f} mm, pipe ends at z = {z_end:.1f} mm")
    print(f"table now runs 0 .. {z.max():.1f} mm  ({len(z)} points), "
          f"|Ez|max = {peak:.4f} MV/m")
    print(f"field at the old cut ({old_end:.1f} mm): "
          f"{abs(ez[i]):.6f} MV/m = {100*abs(ez[i])/peak:.4f}% of peak")
    print(f"field at the new end  ({z.max():.1f} mm): "
          f"{abs(ez[-1]):.6f} MV/m = {100*abs(ez[-1])/peak:.4f}% of peak")
    print(f"acceleration the truncated tail was throwing away: {tail_V:.1f} V "
          f"= {tail_V/1.0e5*100:.3f}% of 100 kV")

    # ASTRA will not read a field table that carries '!' comment lines, so the
    # provenance goes in a sidecar, the same convention the rest of astra/ uses.
    hdr = ("! on-axis longitudinal electric field of the 100 kV DC photogun\n"
           "! computed with FEMM 4.2, axisymmetric electrostatics\n"
           "! geometry: model pasmans_cad (electrode profile files)\n"
           "! column 1: z [m], z = 0 at the cathode apex, beam travels to +z\n"
           "! column 2: Ez [MV/m] at V(cathode) = -100 kV\n"
           "! ASTRA normalises this table by its ABSOLUTE maximum and takes the\n"
           "! direction from the sign of MaxE, which must be NEGATIVE for a gun.\n"
           f"! sampled to z = {z.max():.1f} mm, the downstream end of the beam\n"
           f"! pipe, where the tail is down to {100*abs(ez[-1])/peak:.4f}% of peak;\n"
           "! ending the table on a step would inject a spurious radial kick,\n"
           "! because ASTRA gets Er from the derivative of this column.\n")
    with open(OUT + ".README", "w", encoding="ascii", newline="\n") as fh:
        fh.write(hdr)
    with open(OUT, "w", encoding="ascii", newline="\n") as fh:
        for zz, ee in zip(z * 1e-3, ez):
            fh.write(f"{zz: .8E} {ee: .8E}\n")
    print(f"wrote {OUT}\nwrote {OUT}.README")


if __name__ == "__main__":
    main()
