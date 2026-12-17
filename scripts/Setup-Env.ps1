<#
.SYNOPSIS
  Creates (or updates) the 'twin-ampere' conda environment from environment.yml using Miniconda.

.DESCRIPTION
  1. Finds conda: on PATH, or in the usual Miniconda / Anaconda install folders.
  2. If none is found and -InstallMiniconda is given, installs Miniconda for the current user
     (silent installer from repo.anaconda.com, into %USERPROFILE%\miniconda3, not added to PATH).
  3. Accepts the Anaconda channel terms if the conda version asks for it (only the default
     channels need it; this environment pulls from conda-forge).
  4. Creates the environment, or updates it if it already exists (--prune removes extras).
  5. Runs a smoke test: imports pandas and matplotlib and the harness modules, and lists the
     benchmark configurations.

.EXAMPLE
  .\scripts\Setup-Env.ps1
  .\scripts\Setup-Env.ps1 -InstallMiniconda
  conda activate twin-ampere      # afterwards, in a shell where conda is initialised
#>
param(
    [switch]$InstallMiniconda,
    [string]$EnvName = 'twin-ampere'
)
$ErrorActionPreference = 'Stop'
$Repo = Split-Path $PSScriptRoot -Parent

function Find-Conda {
    $c = Get-Command conda.exe -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    foreach ($base in "$env:USERPROFILE\miniconda3", "$env:USERPROFILE\anaconda3", "$env:LOCALAPPDATA\miniconda3",
                      "$env:ProgramData\miniconda3", "$env:ProgramData\anaconda3", 'C:\miniconda3') {
        $p = Join-Path $base 'Scripts\conda.exe'
        if (Test-Path $p) { return $p }
    }
    return $null
}

$conda = Find-Conda
if (-not $conda) {
    if (-not $InstallMiniconda) {
        throw 'conda not found. Install Miniconda (https://docs.conda.io/en/latest/miniconda.html) or run this script with -InstallMiniconda.'
    }
    $inst = Join-Path $env:TEMP 'Miniconda3-latest-Windows-x86_64.exe'
    Write-Host 'Downloading the Miniconda installer...' -ForegroundColor Cyan
    & curl.exe -L --fail -o $inst 'https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe'
    Write-Host "Installing Miniconda into $env:USERPROFILE\miniconda3 (current user only)..." -ForegroundColor Cyan
    Start-Process -FilePath $inst -Wait -ArgumentList '/InstallationType=JustMe', '/RegisterPython=0',
        '/AddToPath=0', '/S', "/D=$env:USERPROFILE\miniconda3"
    $conda = Find-Conda
    if (-not $conda) { throw 'Miniconda installation failed.' }
}
Write-Host "conda: $conda" -ForegroundColor DarkGray
& $conda --version

# Newer conda releases refuse the default channels until their terms are accepted; this
# environment does not use them, but conda may still check. Ignore errors on older versions.
try { & $conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main 2>$null | Out-Null } catch {}
try { & $conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r 2>$null | Out-Null } catch {}

$yml = Join-Path $Repo 'environment.yml'
$exists = (& $conda env list) -match "^\s*$EnvName\s"
if ($exists) {
    Write-Host "Updating environment '$EnvName'..." -ForegroundColor Cyan
    & $conda env update -n $EnvName -f $yml --prune
} else {
    Write-Host "Creating environment '$EnvName'..." -ForegroundColor Cyan
    & $conda env create -n $EnvName -f $yml
}
if ($LASTEXITCODE -ne 0) { throw 'conda failed' }

Write-Host 'Smoke test...' -ForegroundColor Cyan
& $conda run -n $EnvName --cwd (Join-Path $Repo 'bench') python -c "import sys, pandas, matplotlib, checks, longctx, configs; from suites import suite_v2; print('python', sys.version.split()[0], 'pandas', pandas.__version__, 'matplotlib', matplotlib.__version__); print(len(suite_v2.tasks(lambda a, b: 'x')), 'tasks in suite v2')"
if ($LASTEXITCODE -ne 0) { throw 'smoke test failed' }
& $conda run -n $EnvName --cwd $Repo python bench/sweep.py --list | Select-Object -Last 8

Write-Host ''
Write-Host "Done. Use it with:  conda activate $EnvName   (or: conda run -n $EnvName python bench/sweep.py ...)" -ForegroundColor Green
