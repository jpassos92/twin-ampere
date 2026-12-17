<#
.SYNOPSIS
  Downloads the exact llamAmpere release and model files used in this study, checks their SHA-256
  hashes, and writes config.json at the repository root.

.DESCRIPTION
  Files (about 43.6 GB in total, plus 1.3 GB for the server):
    llamampere-v0.9.0.5-windows-x86_64-cuda12-server.zip   1.27 GB  github.com/JakeATX/llamAmpere
    Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf                      20.5 GB  huggingface.co/jakeatx
    qwen4_ple_q8_0.gguf                                     21.8 GB  huggingface.co/jakeatx (required PLE table)
    Qwen4-35B-A3B-Dflash2-Q5_K_M.gguf                       0.35 GB  optional, only for configs D1/D2
    mmproj-Qwen4-35B-A3B-BF16.gguf                          0.90 GB  optional vision projector (-WithVision)

  Downloads resume if interrupted (curl -C -). A file already present with the right hash is not
  downloaded again. The DFlash 2 drafter is saved in a separate 'companions' folder: llama-server
  loads companion files it finds next to the model automatically, which would change the results.

  Point -Existing at folders you already have to skip downloads and only check hashes.

.EXAMPLE
  .\scripts\Get-Models.ps1 -Dest D:\llm                # download everything into D:\llm
  .\scripts\Get-Models.ps1 -Dest D:\llm -SkipDFlash    # without the optional drafter
  .\scripts\Get-Models.ps1 -Dest D:\llm -WithVision    # also the vision projector (Start-Server -Vision)
  .\scripts\Get-Models.ps1 -Dest D:\llm -VerifyOnly    # only check hashes and write config.json
#>
param(
    # Where models and the server go (about 45 GB free space needed).
    [string]$Dest = (Join-Path (Split-Path $PSScriptRoot -Parent) 'external'),
    [switch]$SkipDFlash,
    [switch]$WithVision,
    [switch]$VerifyOnly
)
$ErrorActionPreference = 'Stop'
$Repo = Split-Path $PSScriptRoot -Parent

$Release = 'v0.9.0.5'
$Files = @(
    @{ Name = "llamampere-$Release-windows-x86_64-cuda12-server.zip"; Dir = 'downloads'
       Url  = "https://github.com/JakeATX/llamAmpere/releases/download/$Release/llamampere-$Release-windows-x86_64-cuda12-server.zip"
       Size = 1269863287; Sha = '9ab7e8aed6e350a062cd08d3c053d93af97b3ae055fca74d35f9967e15922c1e' },
    @{ Name = 'Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf'; Dir = 'models'
       Url  = 'https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF/resolve/main/Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf'
       Size = 20468150688; Sha = '00aaab969887234d43d7029bc32aa5a8c6d13c93d2f4edab12309a1b495185aa' },
    @{ Name = 'qwen4_ple_q8_0.gguf'; Dir = 'models'
       Url  = 'https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-Companions-GGUF/resolve/main/qwen4_ple_q8_0.gguf'
       Size = 21760490304; Sha = '02ee2551dd0e7f93f01be55c39e1dbec06799ab22430d68838fcdad0d439567c' }
)
if (-not $SkipDFlash) {
    $Files += @{ Name = 'Qwen4-35B-A3B-Dflash2-Q5_K_M.gguf'; Dir = 'companions'
                 Url  = 'https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-Companions-GGUF/resolve/main/Qwen4-35B-A3B-Dflash2-Q5_K_M.gguf'
                 Size = 346120864; Sha = 'bbdcdd62218482022d58815521accdf676bd1126cc529b0fd67f78f5e63862d3' }
}
if ($WithVision) {
    $Files += @{ Name = 'mmproj-Qwen4-35B-A3B-BF16.gguf'; Dir = 'companions'
                 Url  = 'https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-Companions-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf'
                 Size = 902822368; Sha = '1beaf1fe78ba5a6adfbcf3dd58e40997562f015bb1c126253d55fd11f4d186ab' }
}

function Test-FileHash($path, $sha, $size) {
    if (-not (Test-Path $path)) { return $false }
    if ((Get-Item $path).Length -ne $size) { return $false }
    Write-Host "  hashing $(Split-Path $path -Leaf) ..." -ForegroundColor DarkGray
    return ((Get-FileHash $path -Algorithm SHA256).Hash.ToLower() -eq $sha)
}

New-Item -ItemType Directory -Force -Path $Dest | Out-Null
$paths = @{}
foreach ($f in $Files) {
    $dir = Join-Path $Dest $f.Dir
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $p = Join-Path $dir $f.Name
    $paths[$f.Name] = $p
    if (Test-FileHash $p $f.Sha $f.Size) { Write-Host "OK      $($f.Name)" -ForegroundColor Green; continue }
    if ($VerifyOnly) { throw "missing or wrong hash: $p" }
    Write-Host "GET     $($f.Name)  ($([math]::Round($f.Size / 1GB, 2)) GB)" -ForegroundColor Cyan
    & curl.exe -L --fail --retry 5 -C - -o $p $f.Url
    if ($LASTEXITCODE -ne 0) { throw "download failed: $($f.Url)" }
    if (-not (Test-FileHash $p $f.Sha $f.Size)) { throw "hash mismatch after download: $p (delete it and run again)" }
    Write-Host "OK      $($f.Name)" -ForegroundColor Green
}

# Unpack the server next to the downloads.
$zip    = $paths["llamampere-$Release-windows-x86_64-cuda12-server.zip"]
$binDir = Join-Path $Dest "llamampere-$Release"
$exe    = Get-ChildItem $binDir -Recurse -Filter llama-server.exe -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $exe) {
    Write-Host "UNZIP   server into $binDir" -ForegroundColor Cyan
    Expand-Archive -Path $zip -DestinationPath $binDir -Force
    $exe = Get-ChildItem $binDir -Recurse -Filter llama-server.exe | Select-Object -First 1
}

$config = [ordered]@{
    llama_server = $exe.FullName
    model        = $paths['Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf']
    ple          = $paths['qwen4_ple_q8_0.gguf']
    dflash       = $(if ($SkipDFlash) { '' } else { $paths['Qwen4-35B-A3B-Dflash2-Q5_K_M.gguf'] })
    mmproj       = $(if ($WithVision) { $paths['mmproj-Qwen4-35B-A3B-BF16.gguf'] } else { '' })
    results_dir  = 'results'
    port         = 8090
}
$config | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $Repo 'config.json')
Write-Host ''
Write-Host "Wrote $(Join-Path $Repo 'config.json')" -ForegroundColor Green
& $exe.FullName --version
