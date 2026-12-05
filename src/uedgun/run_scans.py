"""Driver: the two long scans, run back to back so they do not fight for CPU."""
import sys, os
from uedgun import pasmans_benchmark as pb
from uedgun import astra_beamline as ab

print("### 1/2  waist scans with the paper's Gaussian spot (reproducing Fig. 7)")
pb.waist_scan()
print("\n### 2/2  I_C2 scan for THIS machine's 1 mm flat-top spot")
ab.main()
