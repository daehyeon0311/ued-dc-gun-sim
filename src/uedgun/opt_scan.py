"""Driver for the focusing-coil design study."""
import sys, os, json
import pandas as pd
from uedgun import ued_beamline as ub

OUT = ub.OUT
print("=" * 92)
print("Where should the focusing coil go?  Detector at 1.0 m, sample 0.30 m "
      "upstream, 0.1 pC.")
print("=" * 92)
print("\n### 1/3  coil position scan, 1 mm flat-top laser spot (the machined flat)")
d1 = ub.scan_positions(z_det_m=1.0, spot_mm=1.0, tag="pa", run_no=200)
d1.to_csv(os.path.join(OUT, "coil_position_scan.csv"), index=False)

if len(d1):
    best = d1.loc[d1.sigma_det_um.idxmin()]
    zb = float(best.z_lens_mm)
    print(f"\n  best position for the 1 mm spot: z = {zb:.0f} mm, "
          f"I = {best.current_A:.2f} A, spot on the detector "
          f"{best.sigma_det_um:.0f} um")

    print(f"\n### 2/3  what the laser spot costs, coil re-optimised at each size")
    rows = []
    for k, s in enumerate(ub.SPOT_DIAMETERS_MM):
        r = ub.scan_positions(z_det_m=1.0, spot_mm=s, positions=(zb,),
                              tag=f"sp{k}", run_no=400 + 20 * k, verbose=False)
        if len(r):
            rows.append(r.iloc[0])
            x = r.iloc[0]
            print(f"  spot {s:4.2f} mm: I = {x.current_A:5.2f} A -> detector "
                  f"{x.sigma_det_um:7.1f} um, sample {x.sigma_sample_um:7.1f} um, "
                  f"eps_n {x.eps_n_nm:6.1f} nm, L_perp {x.L_perp_sample_nm:5.2f} nm, "
                  f"sigma_t {x.sigma_t_sample_ps:5.2f} ps")
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "spot_scan.csv"), index=False)

    print(f"\n### 3/3  how the answer moves with the detector distance")
    rows = []
    for k, L in enumerate(ub.DETECTOR_M):
        r = ub.scan_positions(z_det_m=L, spot_mm=1.0, positions=(zb,),
                              tag=f"dd{k}", run_no=600 + 20 * k, verbose=False)
        if len(r):
            rows.append(r.iloc[0])
            x = r.iloc[0]
            print(f"  detector at {L:4.2f} m: I = {x.current_A:5.2f} A -> "
                  f"detector {x.sigma_det_um:7.1f} um, sample "
                  f"{x.sigma_sample_um:7.1f} um, L_perp {x.L_perp_sample_nm:5.2f} nm")
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "detector_scan.csv"), index=False)
print("\ndone")
