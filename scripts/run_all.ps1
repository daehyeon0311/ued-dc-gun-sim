<#
.SYNOPSIS
    Runs the complete 100 kV DC photogun study, end to end (Windows).

.DESCRIPTION
    From the repository root:

        powershell -ExecutionPolicy Bypass -File .\scripts\run_all.ps1

    Stages
        0  environment check           (Python, pyFEMM, FEMM, POISSON, ASTRA)
        1  Python dependency check
        2  FEMM smoke test
        3  Model A  parallel-plate benchmark        + mesh convergence
        4  Model B  Eindhoven-type diode            (published / reconstructed / profile)
        5  Model C  PAC2013 gun reconstruction
        6  Model D  parameterised gun, flat and shaped cathode
        7  parameter sweeps  (voltage, gap, aperture, cathode edge, anode edge)
        8  fillet studies    (sharp-edge singularity check)
        9  POISSON cross-validation of every model
       10  single-electron relativistic tracking
       11  summary figures
       12  as-is field of the profile-file geometry, and the 1 mm central flat
       13  beam dynamics: ASTRA on the FEMM map, the full 1.7 m beamline,
           and the benchmark against published GPT results
       14  UED beamline design: where a focusing coil should sit

    Everything is idempotent: re-running overwrites the results in place.

    External tools are located through environment variables:
        UEDGUN_FEMM_EXE   FEMM executable  (default <SystemDrive>\femm42\bin\femm.exe)
        SFDIR             Poisson Superfish folder (default <SystemDrive>\LANL)
        UEDGUN_ASTRA_BIN  folder with Astra.exe and generator.exe (default astra\bin)

.PARAMETER Quick
    Skip the slowest stages (fine mesh ladders, the full sweep set, and the
    long ASTRA scans).
.PARAMETER SkipPoisson
    Do not attempt the POISSON/SUPERFISH cross-check.
.PARAMETER SkipTracking
    Skip single-electron tracking.
.PARAMETER SkipBeam
    Skip the ASTRA stages (ASTRA is not redistributable; get it from DESY).
#>
param(
    [switch]$Quick,
    [switch]$SkipPoisson,
    [switch]$SkipTracking,
    [switch]$SkipBeam
)

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = (Join-Path $root "src") + [IO.Path]::PathSeparator + $env:PYTHONPATH
$started = Get-Date
$failures = @()

function Section($n, $title) {
    Write-Host ""
    Write-Host ("=" * 78) -ForegroundColor DarkGray
    Write-Host (" [{0}] {1}" -f $n, $title) -ForegroundColor Cyan
    Write-Host ("=" * 78) -ForegroundColor DarkGray
}

function Step($label, [scriptblock]$body) {
    Write-Host ("--- {0}" -f $label) -ForegroundColor Yellow
    $t0 = Get-Date
    & $body
    if ($LASTEXITCODE -ne 0 -and $null -ne $LASTEXITCODE) {
        Write-Host ("    FAILED ({0})" -f $label) -ForegroundColor Red
        $script:failures += $label
    } else {
        Write-Host ("    done in {0:N1} s" -f ((Get-Date) - $t0).TotalSeconds) -ForegroundColor DarkGray
    }
}

function M($module) { & $PY -m ("uedgun." + $module) @args }

# ---------------------------------------------------------------- 0. environment
Section 0 "Environment check"
$py = (Get-Command py -ErrorAction SilentlyContinue)
if ($null -eq $py) { $py = (Get-Command python -ErrorAction SilentlyContinue) }
if ($null -eq $py) { Write-Host "No Python found on PATH." -ForegroundColor Red; exit 1 }
$PY = $py.Source
Write-Host ("Python      : {0}" -f $PY)
& $PY --version
Write-Host ("Project root: {0}" -f $root)

$femmExe = $env:UEDGUN_FEMM_EXE
if (-not $femmExe) { $femmExe = Join-Path $env:SystemDrive "femm42\bin\femm.exe" }
if (Test-Path $femmExe) {
    Write-Host ("FEMM        : {0}  OK" -f $femmExe) -ForegroundColor Green
} else {
    Write-Host "FEMM not found at $femmExe (set UEDGUN_FEMM_EXE)" -ForegroundColor Red
    Write-Host "Run:  powershell -ExecutionPolicy Bypass -File .\scripts\install_femm.ps1"
    exit 1
}

$sfdir = $env:SFDIR
if (-not $sfdir) { $sfdir = Join-Path $env:SystemDrive "LANL"; $env:SFDIR = $sfdir }
$havePoisson = Test-Path (Join-Path $sfdir "POISSON.EXE")
if ($havePoisson) {
    Write-Host ("POISSON     : {0}  OK" -f $sfdir) -ForegroundColor Green
} else {
    Write-Host "Poisson Superfish not found in $sfdir (set SFDIR) - the cross-check will be skipped." -ForegroundColor Yellow
}

# ---------------------------------------------------------------- 1. dependencies
Section 1 "Python dependencies"
& $PY -c "import femm, numpy, matplotlib, pandas, yaml; print('imports OK')"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing requirements ..." -ForegroundColor Yellow
    & $PY -m pip install -r (Join-Path $root "requirements.txt")
}

# ---------------------------------------------------------------- 2. FEMM smoke test
Section 2 "FEMM smoke test (electrostatics, axisymmetric, millimetres)"
$smoke = @'
import femm
femm.openfemm(1); femm.newdocument(1)
femm.ei_probdef("millimeters", "axi", 1e-8, 0, 30)
femm.ei_addmaterial("Vacuum", 1, 1, 0)
femm.ei_addconductorprop("Cathode", -100e3, 0, 1)
femm.closefemm()
print("FEMM OK")
'@
& $PY -c $smoke

Push-Location $root

# ---------------------------------------------------------------- 3. benchmark
Section 3 "Model A - parallel-plate benchmark (analytic reference)"
Step "solve benchmark" { M solve_model benchmark --mesh-mm 0.5 }
Step "mesh convergence" { M mesh_convergence benchmark }
Step "plate radius study" { & $PY -c "from uedgun import parameter_sweep as ps; ps.plate_radius_study()" }

# ---------------------------------------------------------------- 4. Eindhoven-type diode
Section 4 "Model B - Eindhoven-type 100 kV diode"
Step "published-dimensions model" { M solve_model pasmans_published --mesh-mm 0.35 }
Step "reconstructed model (sphere-cone cathode)" { M solve_model pasmans_reconstructed --mesh-mm 0.35 }
Step "profile-file model" { M solve_model pasmans_cad --mesh-mm 0.22 }
if (-not $Quick) {
    Step "mesh convergence (published)" { M mesh_convergence pasmans_published }
    Step "mesh convergence (reconstructed)" { M mesh_convergence pasmans_reconstructed }
}

# ---------------------------------------------------------------- 5. PAC2013
Section 5 "Model C - PAC2013 100 kV gun reconstruction"
Step "solve pac2013" { M solve_model pac2013 --mesh-mm 0.35 }
if (-not $Quick) { Step "mesh convergence" { M mesh_convergence pac2013 } }

# ---------------------------------------------------------------- 6. parameterised gun
Section 6 "Model D - parameterised photogun"
Step "solve actual_gun (flat cathode)" { M solve_model actual_gun --mesh-mm 0.35 }
Step "solve actual_gun (shaped cathode)" { M solve_model actual_gun_shaped --mesh-mm 0.35 }
if (-not $Quick) {
    Step "mesh convergence" { M mesh_convergence actual_gun }
    Step "mesh convergence (shaped)" { M mesh_convergence actual_gun_shaped }
}

# ---------------------------------------------------------------- 7. sweeps
Section 7 "Parameter sweeps"
Step "sweeps on actual_gun" { M parameter_sweep actual_gun --mesh-mm 0.35 }
if (-not $Quick) {
    Step "sweeps on actual_gun_shaped" { M parameter_sweep actual_gun_shaped --mesh-mm 0.35 }
}

# ---------------------------------------------------------------- 8. fillets
Section 8 "Fillet-radius studies (sharp-edge singularity check)"
Step "cathode edge fillet" {
    & $PY -c "from uedgun import mesh_convergence as mc; mc.fillet_study('actual_gun', [0.3,0.5,1,2,3,5,8,11], 'cathode_edge_radius_mm')"
}
Step "anode aperture lip" {
    & $PY -c "from uedgun import mesh_convergence as mc; mc.fillet_study('actual_gun', [0.2,0.5,1,2,4], 'anode_edge_radius_mm')"
}

# ---------------------------------------------------------------- 9. POISSON
Section 9 "POISSON / SUPERFISH cross-validation"
if ($SkipPoisson -or -not $havePoisson) {
    Write-Host "skipped" -ForegroundColor Yellow
} else {
    Step "FEMM vs POISSON, all models" { M compare_femm_poisson all --dx 0.25 }
}

# ---------------------------------------------------------------- 10. tracking
Section 10 "Single-electron relativistic tracking (no space charge)"
if ($SkipTracking) { Write-Host "skipped" -ForegroundColor Yellow }
else { Step "track all models" { M particle_tracking all } }

# ---------------------------------------------------------------- 11. figures
Section 11 "Summary figures"
Step "summary figures" { M summary_figures }
if ($havePoisson -and -not $SkipPoisson) {
    Step "README figures" { & $PY (Join-Path $root "scripts\make_readme_figures.py") }
}

# ------------------------------------------------- 12. profile-file geometry
Section 12 "As-is field of the profile-file geometry, and the 1 mm central flat"
Step "as-is field maps and voltage scan" { M asis_field }
Step "central flat: none / flush / proud" { M cathode_flat_study }

# ---------------------------------------------------------------- 13. beam
Section 13 "Beam dynamics (ASTRA)"
$astraBin = $env:UEDGUN_ASTRA_BIN
if (-not $astraBin) { $astraBin = Join-Path $root "astra\bin" }
if ($SkipBeam) {
    Write-Host "skipped on request" -ForegroundColor Yellow
} elseif (-not (Test-Path (Join-Path $astraBin "Astra.exe"))) {
    Write-Host "Astra.exe not found in $astraBin (set UEDGUN_ASTRA_BIN)." -ForegroundColor Yellow
    Write-Host "ASTRA is free for non-commercial use but may not be redistributed;" -ForegroundColor Yellow
    Write-Host "download it from DESY: https://www.desy.de/~mpyflo/" -ForegroundColor Yellow
} else {
    Step "export the FEMM field map for ASTRA" { M export_astra }
    Step "solenoid fields (analytic, checked against Biot-Savart)" { M solenoid_field }
    Step "gun-only charge / MTE / spot scans" { M astra_study }
    Step "benchmark against published GPT results (Table IV)" { M pasmans_benchmark }
    if (-not $Quick) {
        Step "waist scans and the I_C2 scan" { M run_scans }
    } else {
        Step "full beamline, nominal case only" { M astra_beamline --quick }
    }
    Step "beam-shape figures" { M beam_shape }

    # ------------------------------------------------- 14. beamline design
    Section 14 "UED beamline: reference layouts and the coil design study"
    Step "lens library vs Hall-probe measurements" { M ued_beamline --check }
    Step "reference layout figure" {
        & $PY -c "from uedgun import ued_beamline as u; u.figure_layout_and_fringe()"
    }
    if (-not $Quick) {
        Step "coil position / current / spot / detector scans" { M opt_scan }
    }
    Step "the machine drawn, with the beam in it" { M machine_figure }
}

Pop-Location

# ---------------------------------------------------------------- summary
Section "*" "Summary"
$elapsed = (Get-Date) - $started
Write-Host ("total wall clock : {0:N1} min" -f $elapsed.TotalMinutes)
if ($failures.Count -eq 0) {
    Write-Host "all stages completed" -ForegroundColor Green
} else {
    Write-Host ("{0} stage(s) failed:" -f $failures.Count) -ForegroundColor Red
    $failures | ForEach-Object { Write-Host ("  - {0}" -f $_) -ForegroundColor Red }
}
Write-Host ""
Write-Host ("results  : {0}" -f (Join-Path $root "results"))
Write-Host ("superfish: {0}" -f (Join-Path $root "superfish\results"))
