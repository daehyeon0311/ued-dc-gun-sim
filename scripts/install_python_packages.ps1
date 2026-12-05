<#
.SYNOPSIS
    Installs the Python packages required by ued-dc-gun-sim.
.NOTES
    Run from the project root:
        powershell -ExecutionPolicy Bypass -File .\scripts\install_python_packages.ps1
#>
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

Write-Host "=== Python ===" -ForegroundColor Cyan
$py = (Get-Command py -ErrorAction SilentlyContinue)
if ($null -eq $py) { $py = (Get-Command python -ErrorAction SilentlyContinue) }
if ($null -eq $py) { throw "No Python interpreter found on PATH. Install Python 3.10+ from https://www.python.org/downloads/windows/" }
& $py.Source --version

Write-Host "=== installing requirements ===" -ForegroundColor Cyan
& $py.Source -m pip install --upgrade pip
& $py.Source -m pip install -r (Join-Path $root "requirements.txt")

Write-Host "=== verifying pyFEMM ===" -ForegroundColor Cyan
& $py.Source -c "import femm, numpy, matplotlib, pandas, yaml; print('all imports OK'); print('pyfemm at', femm.__file__)"
