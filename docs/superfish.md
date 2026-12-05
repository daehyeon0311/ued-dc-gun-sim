# POISSON / Superfish cross-validation

## Which solver, and why

The LANL **Poisson Superfish** package contains several solvers. For a
*static* electric field the right one is **POISSON**, not the SUPERFISH RF
solver:

| program | role |
|---|---|
| `AUTOMESH.EXE` | builds the logical mesh from a `.am` input file |
| **`POISSON.EXE`** | **Poisson / Laplace: magnetostatics and electrostatics** (used here) |
| `SF7.EXE` | interpolates the solved field along a line |
| `FISH.EXE` / `AUTOFISH.EXE` | RF eigenmodes (not used) |

An electrostatic problem is selected with `kprob=0` **and** `xjfact=0.0`.
POISSON is also the code the reference papers used for their published
cathode fields, so agreement with it tests our reading of their numbers too.

## Nothing is hand-written

Every `.am` file is **generated** by `uedgun.superfish_export.write_am()` from
the same `Model` object that FEMM solves, so geometry, voltages and materials
are identical in both codes by construction. The generator guarantees, and
AUTOMESH independently enforces:

* no duplicate consecutive points (AUTOMESH error 342);
* closed conductor polygons (errors 360 / 363);
* units stated in the file (`conv=0.1` = millimetres);
* one `&reg mat=0,ibound=-1,voltage=...&` block per electrode.

## Conventions (verified against the official examples)

```
&reg kprob=0,      ! Poisson problem
xjfact=0.0,        ! electrostatic
icylin=1,          ! cylindrical symmetry
conv=0.1,          ! coordinates in millimetres
dx=0.25,           ! mesh interval, mm
nbslf=1,           ! Neumann on the symmetry axis r = 0   <- LEFT edge
nbslo=1,           ! upstream truncation plane            <- LOWER edge
nbsup=0,           ! Dirichlet 0 V downstream             <- UPPER edge
nbsrt=0 &          ! Dirichlet 0 V grounded chamber wall  <- RIGHT edge
```

**POISSON uses x = r (radial) and y = z (axial)** — the same way round as
FEMM. AUTOMESH refuses negative x for cylindrical problems (error 389).

Arcs are written as 8 chords and points closer than 2.5 × `dx` are decimated;
SF7 reports lengths in problem units and fields in V/cm, and
`parse_outsf7()` reads the unit labels from the header rather than assuming
them.

## Problems met and fixed

| symptom | cause | fix |
|---|---|---|
| Error 389, negative radial coordinate | assumed the RF convention (x = z) | x = r, y = z; boundary flags re-mapped |
| Error 342, duplicate consecutive points | polygon closure repeated a point | closure de-duplicated |
| Error 360, logical path finding failed | anode polygon ran along the downstream edge twice | beam-pipe cap left to the `nbsup=0` edge |
| Error 363, zero-length segment | arc chords finer than the mesh | 8 chords, decimated at 2.5 × `dx` |
| 6.3 instead of ~12 MV/m on a domed cathode | structured mesh at dx = 0.25 mm flattens a dome running almost tangent to the axis | dx = 0.15 mm for that model (`DX_OVERRIDE`) |

## Running it

```powershell
$env:SFDIR = "<Poisson Superfish folder>"
python -m uedgun.superfish_export all --dx 0.25     # generate + mesh + solve + extract
python -m uedgun.compare_femm_poisson all --dx 0.25 # both codes, comparison table + plots
```

Outputs go to `superfish/inputs/` and `superfish/results/<model>/`
(generated, not tracked in git).
