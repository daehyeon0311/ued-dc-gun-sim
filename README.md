# ued-dc-gun-sim

Scripted electrostatic design and verification of a **100 kV DC photocathode
electron gun** for keV ultrafast electron diffraction (UED), from field map
to beam:

1. **FEMM 4.2** (axisymmetric electrostatics), driven entirely from Python
   through pyFEMM — geometry, mesh, solve and post-processing, no GUI steps;
2. **LANL POISSON** (Poisson Superfish) as an independent cross-check, fed
   from the *same* geometry object;
3. **ASTRA** space-charge tracking of the bunch on the FEMM field map, from
   the cathode through two solenoids to a detector 1.7 m away.

Every dimension in `config/*.yaml` carries a provenance tag (`PUBLISHED_`,
`FIGURE_DIGITIZED_`, `ASSUMED_`, `TO_BE_MEASURED_`, ...) so an assumed value
can never be mistaken for a measured one.

## Method

| step | what is done | code |
|---|---|---|
| geometry | four model families built from YAML: parallel-plate benchmark, Eindhoven-type diode (3 variants), PAC2013 gun reconstruction, parameterised gun (flat or shaped cathode); exact tangent fillets; automatic topology / BC / unit checks before every solve | `geometry_builder`, `femm_interface` |
| FEMM solve | boundary-graded mesh, potential applied as conductor properties, surface fields extrapolated along the outward normal | `solve_model`, `extract_results` |
| verification | analytic V/d benchmark, 5-level mesh ladders, fillet-radius studies (sharp-edge singularity), plate-radius convergence | `mesh_convergence`, `parameter_sweep` |
| cross-check | same `Model` exported to a POISSON `.am` deck, AUTOMESH → POISSON → SF7, parsed and compared point by point on axis | `superfish_export`, `compare_femm_poisson` |
| single particle | relativistic RK4 push in E = −∇V of a bilinear potential map (energy conserved by construction) | `particle_tracking` |
| beam | on-axis Ez exported for ASTRA; exact thick-solenoid fields (checked against Biot–Savart); charge / MTE / spot scans; full 1.7 m beamline; benchmark against published GPT results | `export_astra`, `run_astra`, `solenoid_field`, `astra_*`, `pasmans_benchmark` |
| design | parameter sweeps (voltage, gap, aperture, edge radii); focusing-coil position/current scan | `parameter_sweep`, `ued_beamline` |

## Key results (from the study's own output files)

**Toolchain verification**

| check | result |
|---|---|
| parallel plate, FEMM vs analytic V/d | 8.77194 vs 8.77193 MV/m |
| FEMM vs POISSON, cathode-centre field | 0.06 – 1.1 % across all seven models |
| FEMM vs POISSON, on-axis profile | 0.19 – 2.9 % rms |
| thick-solenoid formula vs Biot–Savart quadrature | agree to 7 digits; vs published Hall-probe value 14.3 mT/A: +0.3 % (with the 3 % correction stated in the source) |
| tracker energy conservation over the 100 kV gap | better than 0.05 % |

![FEMM vs POISSON on axis](docs/femm_vs_poisson_axis.png)

**Gun field at −100 kV, 11.4 mm gap**

| model | E at cathode centre [MV/m] | peak surface field [MV/m] | where |
|---|---|---|---|
| Eindhoven-type diode, flat plates from published numbers only | 7.91 | 16.9 | cathode rim |
| Eindhoven-type diode, digitised electrode outline\* | **12.22** | 12.31 | on the cathode, 0.7 % above centre |
| published value for that gun | 12.3 (paper) / 11.8 (thesis) | | |
| PAC2013 gun reconstruction (fit) | 9.44 (published 9.8) | 12.18; holder edge 11.79 (published 11.8) | anode lip |
| parameterised gun, flat holder, 2 mm rim fillet | 8.99 | 21.3 | holder rim (β = 2.42) |
| parameterised gun, shaped cathode | **10.16** | 12.37 | anode lip (β = 1.41) |

\* digitised outline not redistributed (see *Geometry provenance*). Fields
scale linearly: 14.66 MV/m at the cathode at 120 kV.

Shaping the cathode (sphere + cone, no rim) meets the 10 MV/m target at
100 kV *and* lowers the peak surface field by 42 % compared with a flat
holder of the same gap — the main design lever found by the sweeps.

![Cathode surface field](docs/cathode_surface_field.png)

**Beam (ASTRA, 0.1 pC, 1 mm flat-top laser spot, MTE 0.5 eV, 100 fs rms)**

| quantity | value |
|---|---|
| at the gun exit (z = 45.6 mm) | 99.99 keV, ε_n = 248 nm rad, σ_t = 162 fs (123 fs without space charge), ΔE = 52 eV rms |
| check: ε_n = σ_x √(MTE/mc²) | 0.247 mm mrad expected vs 0.248 from ASTRA |
| at the detector (1.7 m), unshielded / shielded first coil | σ_x 1.44 / 0.86 mm, ε_n 305 / 239 nm rad, ΔE 412 / 354 eV |
| fringe field of the first coil on the cathode | 10.2 mT → ≈188 nm rad magnetic emittance at σ_x = 0.25 mm |
| benchmark vs published GPT (Table IV), 0 fC | ε 37.8 vs 37.7 nm (+0.2 %), waist 201 vs 203 µm |
| same, 10 fC / 100 fC / 1 pC | ε 39.6 / 60.8 / 140 vs 40.5 / 70.7 / 285 nm |

The agreement at zero charge validates field map, gun optics, coil model and
emission model together; the growing gap at high charge is where the two
codes' space-charge models and the assumed emission profile differ.

![ASTRA beam envelope](docs/astra_beam_envelope.png)

Figures are regenerated from local result files with
`python scripts/make_readme_figures.py` (needs a completed run of the tools).

## Repository layout

```
config/            model definitions (YAML, provenance-tagged)
profiles/          electrode profile CSVs (only synthetic examples are tracked)
src/uedgun/        the package; tool drivers run as  python -m uedgun.<module>
scripts/           run_all.ps1 (full pipeline), FEMM / Python installers,
                   make_readme_figures.py
tests/             pytest suite for the tool-free parts (+ a synthetic SF7 fixture)
docs/              figures, profile format, POISSON notes, references
```

Generated output (`results/`, `femm_models/`, `superfish/`, `astra/`) is
git-ignored.

## Requirements

* Python ≥ 3.10 with `numpy`, `pandas`, `matplotlib`, `PyYAML`
  (`pip install -r requirements.txt`).
* To solve fields: Windows, [FEMM 4.2](https://www.femm.info/) and `pyfemm`
  (`scripts/install_femm.ps1` downloads and verifies it).
* Optional cross-check: Poisson Superfish 7.x; set `SFDIR` to its folder.
* Optional beam dynamics: ASTRA (`Astra.exe`, `generator.exe` from DESY; free
  for non-commercial use, not redistributable) in `astra/bin` or
  `UEDGUN_ASTRA_BIN`.

## How to run

```powershell
pip install -r requirements.txt
python -m pytest                                  # tool-free tests, any OS

# with FEMM installed (Windows); put src on the path or `pip install -e .`
$env:PYTHONPATH = "src"
python -m uedgun.solve_model benchmark --mesh-mm 0.5
python -m uedgun.solve_model actual_gun_shaped --mesh-mm 0.35
python -m uedgun.parameter_sweep actual_gun
python -m uedgun.compare_femm_poisson all         # needs Poisson Superfish

# everything, ~20-30 min plus the ASTRA scans
powershell -ExecutionPolicy Bypass -File .\scripts\run_all.ps1 [-Quick] [-SkipPoisson] [-SkipBeam]
```

To model a different gun, edit `config/actual_gun.yaml` (every
`TO_BE_MEASURED_` entry is a placeholder) or supply electrode outlines as
described in [docs/profiles.md](docs/profiles.md).

## What is verified by the test suite

`pytest` (67 tests, no external tools) covers: provenance-tagged config
parsing; that every model builds and passes the topology / boundary /
unit checks; fillet geometry; detection of open boundaries, negative radii and
kV-entered-as-V errors; profile-file loading and validation; POISSON `.am`
generation (closed polygons, no duplicate points, x = r ≥ 0, CRLF) and SF7
parsing with unit conversion; the FEMM-vs-POISSON comparison metrics; the
tracker's energy gain and relativistic velocity in a synthetic uniform field;
the solenoid closed form against Biot–Savart and the long-solenoid limit;
ASTRA deck writers (sign of `MaxE`, MTE via photon energy), table parsers and
the phase-space reader; and that the package imports with pyFEMM absent.
The FEMM, POISSON and ASTRA runs themselves are not exercised in CI.

## Geometry provenance

* Benchmark, PAC2013 and the parameterised gun are built from a handful of
  published or explicitly assumed dimensions in `config/`.
* The Eindhoven-type diode uses dimensions printed in Pasmans *et al.* (2016)
  and, for two variants, electrode outlines. In the original study those
  outlines were digitised from figures of van Oudheusden's PhD thesis
  (2010); **the digitised curves are not included**. The `pasmans_cad` and
  `pasmans_reconstructed` models therefore run on synthetic example profiles
  of similar size (a generic sphere-cone cathode with a rounded shoulder and a
  re-entrant anode nose), and do *not* reproduce the 12.2 MV/m figure above;
  with the examples the cathode-centre field is about 11.9 MV/m. Supply your
  own outline to reproduce or extend the study.
* No vendor drawings or CAD files are used or included.

## Limitations

* Electrostatics only: the model cannot predict breakdown (surface finish,
  field emission, conditioning, triple junctions are not modelled).
* The parameterised gun's absolute numbers rest on placeholder dimensions.
* The PAC2013 model is a fit (three free parameters, two targets), not a
  verification.
* Single-particle tracking has no space charge; ASTRA covers the bunch but
  with an assumed laser profile, uniform QE and linear photoemission.
* The ASTRA field table ends at z = 45.6 mm; extending it to the beam-pipe
  end changes the energy by 61 V of 100 kV (0.06 %).
* Magnetic shielding of the cathode is unknown, so both limits are reported.

See [docs/references.md](docs/references.md) for sources and
[docs/superfish.md](docs/superfish.md) for the POISSON conventions.

## License

No license has been chosen yet; all rights reserved by the author until one
is added.
