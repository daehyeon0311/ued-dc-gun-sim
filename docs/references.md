# References

Published sources the models and benchmarks are built from. No copies of
these documents are included in the repository.

1. **P. L. E. M. Pasmans, D. C. van Vugt, J. P. van Lieshout, G. J. H.
   Brussaard, O. J. Luiten**, "Extreme regimes of femtosecond photoemission
   from a copper cathode in a dc electron gun", *Phys. Rev. Accel. Beams*
   **19**, 103403 (2016). <https://doi.org/10.1103/PhysRevAccelBeams.19.103403>
   — 100 kV dc gun: gap 11.4 mm, aperture radius 8.0 mm, published cathode
   field 12.3 MV/m (computed with POISSON/SUPERFISH); focusing-coil geometry
   (Sec. III D); GPT beam parameters (Table IV) used as the ASTRA benchmark;
   the 1 mm central flat on the cathode.

2. **T. van Oudheusden**, *Electron source for sub-relativistic single-shot
   femtosecond diffraction*, PhD thesis, Eindhoven University of Technology
   (2010). <https://research.tue.nl/en/publications/electron-source-for-sub-relativistic-single-shot-femtosecond-diff>
   — Sec. 4.2 (diode design, 118 kV/cm on the cathode); Figs. 4.6/4.7 (diode
   outline — source of the digitised profiles of the original study, not
   redistributed); Table 4.1 and Hall-probe values for the solenoids; the
   reference UED layout of Sec. 3.3–3.4.

3. **E. Threlkeld, L. Faillace, S. Boucher, P. Musumeci**, "Innovative
   low-energy ultra-fast electron diffraction (UED) system", *Proc. PAC2013*,
   TUPSM28, p. 697. <https://proceedings.jacow.org/PAC2013/papers/tupsm28.pdf>
   — 10 mm cathode, ~1 cm gap, 9.8 MV/m on the cathode, 11.8 MV/m on the
   holder edge (Model C targets).

4. **D. Meeker**, FEMM 4.2 — <https://www.femm.info/>; pyFEMM —
   <https://pypi.org/project/pyfemm/>.

5. **Los Alamos Accelerator Code Group**, Poisson Superfish 7.17 —
   <https://laacg.lanl.gov/>.

6. **K. Flöttmann**, ASTRA — A Space Charge Tracking Algorithm, DESY —
   <https://www.desy.de/~mpyflo/>.

7. Material data used as defaults: alumina ε_r ≈ 9.4, Macor ε_r = 6.03
   (manufacturer data sheet), PEEK ε_r ≈ 3.2 — all flagged
   `TO_BE_CONFIRMED_` in the configs.

## Provenance tags used in `config/*.yaml`

| tag | meaning |
|---|---|
| *(plain number)* | design input — a requirement or a deliberate choice |
| `PUBLISHED_` | printed in the cited paper |
| `REFERENCE_VALUE_` | a literature result, used for comparison only |
| `FIGURE_DIGITIZED_` | measured from a published figure, not a stated dimension |
| `FITTED_` | tuned so the model reproduces a published field value |
| `ASSUMED_` | engineering assumption |
| `TO_BE_MEASURED_` / `TO_BE_CONFIRMED_` | placeholder — replace with the real drawing |
