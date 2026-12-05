<#
.SYNOPSIS
    Downloads and installs FEMM 4.2 (64-bit) from the official site, then
    verifies that the electrostatics solver can be driven from Python.

.DESCRIPTION
    FEMM is free software by David Meeker (https://www.femm.info/).
    The installer is Inno Setup based, so it accepts /VERYSILENT.

    Run from the project root:
        powershell -ExecutionPolicy Bypass -File .\scripts\install_femm.ps1
#>
param(
    [string]$InstallDir = (Join-Path $env:SystemDrive "femm42"),
    [string]$Url = "https://www.femm.info/doku/lib/exe/fetch.php?media=upload:files:femm42bin_x64_21apr2019.exe"
)
$ErrorActionPreference = "Stop"

if (Test-Path (Join-Path $InstallDir "bin\femm.exe")) {
    Write-Host "FEMM already installed at $InstallDir" -ForegroundColor Green
} else {
    $tmp = Join-Path $env:TEMP "femm42bin_x64.exe"
    Write-Host "Downloading FEMM 4.2 (x64) ..." -ForegroundColor Cyan
    # NOTE: femm.info returns HTTP 406 to the default PowerShell user agent,
    # so a browser user agent and a referer must be supplied.
    $wc = New-Object System.Net.WebClient
    $wc.Headers.Add("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36")
    $wc.Headers.Add("Referer", "https://www.femm.info/wiki/Download")
    $wc.DownloadFile($Url, $tmp)
    Write-Host ("  downloaded {0:N1} MB" -f ((Get-Item $tmp).Length / 1MB))

    Write-Host "Installing silently to $InstallDir ..." -ForegroundColor Cyan
    $p = Start-Process -FilePath $tmp -ArgumentList "/VERYSILENT","/SUPPRESSMSGBOXES","/NORESTART","/SP-","/DIR=$InstallDir" -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "FEMM installer returned exit code $($p.ExitCode)" }
}

Write-Host "=== FEMM files ===" -ForegroundColor Cyan
Get-ChildItem (Join-Path $InstallDir "bin") -Filter *.exe | Select-Object Name, Length | Format-Table -AutoSize

Write-Host "=== verifying that pyFEMM can drive the electrostatics solver ===" -ForegroundColor Cyan
$py = (Get-Command py -ErrorAction SilentlyContinue); if ($null -eq $py) { $py = (Get-Command python) }
$code = @'
import femm
femm.openfemm(1)                    # 1 = hide the main window
femm.newdocument(1)                 # 1 = electrostatics
femm.ei_probdef("millimeters", "axi", 1e-8, 0, 30)
femm.ei_addmaterial("Vacuum", 1, 1, 0)
femm.ei_addconductorprop("Cathode", -100e3, 0, 1)
femm.closefemm()
print("FEMM electrostatics / axisymmetric / millimetres: OK")
'@
& $py.Source -c $code
