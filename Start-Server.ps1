<#
.SYNOPSIS
  Starts llamAmpere's llama-server with Qwen4-35B-A3B-ATX-24GB-4.6bpw on two RTX 3090 cards,
  using the settings this study found fastest.

.DESCRIPTION
  Pick a context preset (50k / 150k / 250k / 320k / 500k) and a mode:

    Single  1 user, fastest output per request. llamAmpere keeps the whole model and its KV
            cache on ONE 3090 (no PCIe traffic between cards) and drafts tokens with the
            model's built-in MTP head (adaptive speculative decoding).
            Measured: ~238 tok/s mean over 7 task types (math/code ~300, prose ~180).
            Splitting one user over both cards is slower (tensor split ~115, layer split ~60).
    Dual    2 users at once. One full copy (replica) of model + KV per 3090, one slot each,
            behind one endpoint and one shared queue. Each user gets the full context.
            Measured: ~400 tok/s in total, the same speed per user as Single. Extra requests
            wait in the queue and start as soon as a card is free.
    Quad    4 users at once, 2 per card. Each user is slower (~117 tok/s) and the total is
            LOWER than Dual (~350 tok/s). Only worth it when more than 2 clients must be
            served without waiting. Context is capped at 200K per slot. Load takes ~3 minutes.

  Tuning applied on top of the build defaults (measured, see docs/FINDINGS.md):
    --spec-chain 6           chained MTP drafting: +4-5% output for 1 and 2 users
    --spec-draft-window 0    the MTP drafter attends to the whole context. The build caps
                             its window at 249,856 tokens (1 slot per GPU); beyond that depth
                             output collapses to ~39 tok/s. With 0 it stays ~130 tok/s at 320K.
    LLAMA_PLE_RESIDENT=1     the 21.7 GB per-layer-embedding table is kept in RAM, so no
                             per-token disk reads (the build streams it from disk by default)

  Optional, also measured:
    -DraftPolicy cdepth      about +10% for code, tool calls and JSON; slower on free prose
    -Gpu 0|1                 Single mode on one chosen card; the other card (and its monitor) stays idle
    -Background              2 threads, no busy polling, below-normal priority (-1% output)
    -Vision                  load the vision projector: requests may include images

  Paths (llama-server.exe, model, PLE table) come from config.json at the repository root.
  Create it with scripts\Get-Models.ps1, or copy config.example.json and edit it.

  Run with no arguments for an interactive menu.

.EXAMPLE
  .\Start-Server.ps1                                 # menu
  .\Start-Server.ps1 -Context 250k                   # 1 user, 250K context
  .\Start-Server.ps1 -Context 500k -Mode Dual        # 2 users x 500K, one per GPU
  .\Start-Server.ps1 -Context 150k -Mode Dual -ListenHost 0.0.0.0 -ApiKey change-me
  .\Start-Server.ps1 -Context 150k -Mode Dual -Background  # lowest CPU priority while serving
  .\Start-Server.ps1 -Context 150k -Gpu 1 -Background      # 1 user on GPU 1; GPU 0 and its monitor stay free
  .\Start-Server.ps1 -Context 150k -DraftPolicy cdepth     # coding / agents / JSON: ~10% faster
#>
[CmdletBinding()]
param(
    [ValidateSet('50k', '150k', '250k', '320k', '500k')]
    [string]$Context,

    [ValidateSet('Single', 'Dual', 'Quad')]
    [string]$Mode,

    [string]$ListenHost = '127.0.0.1',
    [int]$Port = 8080,
    [string]$ApiKey,

    # Override the PLE table path from config.json.
    [string]$Ple,

    # Use a 500 MiB VRAM margin instead of ~1 GiB (only when no monitor is attached to the cards).
    [switch]$Headless,

    # Speculative decoding: 'auto' = built-in MTP adaptive drafter (recommended), 'off' = disabled.
    [ValidateSet('auto', 'off')]
    [string]$Spec = 'auto',

    # How the MTP drafter picks how many tokens to draft. 'streak' (build default) suits free
    # prose; 'cdepth' (per-token confidence) was +10% overall on suite v2 (+30-57% on JSON, tool
    # calls, extraction and code edits, 12-25% slower on stories and e-mails). Pick cdepth for
    # coding / agent / structured-output work (configs G7, I10).
    [ValidateSet('streak', 'cdepth')]
    [string]$DraftPolicy = 'streak',

    # Override the maximum draft depth of the MTP drafter (0 = server default).
    [int]$DraftMax = 0,

    # Stream the PLE table from disk instead of keeping it in RAM (saves ~22 GB RAM;
    # same speed once Windows has the file cached, slower while it is cold).
    [switch]$PleOnDisk,

    # Low CPU impact: 2 threads per model copy, no busy polling, below-normal priority, no
    # keep-warm, so desktop programs always win the CPU. Group J measured -1% output for 1 and 2
    # users. In those modes the server uses only ~1 core per copy anyway; the desktop lag felt
    # while serving comes mostly from the GPU that drives the monitor (see -Gpu).
    [switch]$Background,

    # Single mode only: which card runs the model (-1 = let the build pick, which is GPU 0).
    # The other card, and any monitor plugged into it, is left idle. Both cards measured the
    # same speed (config F23).
    [ValidateRange(-1, 1)]
    [int]$Gpu = -1,

    # Load the vision projector (mmproj, 0.9 GB, path "mmproj" in config.json) so requests can
    # include images. Costs about 0.9 GB of VRAM per model copy (group K of the study).
    [switch]$Vision,

    # Open the web UI in the browser once the server is up.
    [switch]$OpenBrowser,

    # Print the command line and exit without starting.
    [switch]$DryRun,

    # Extra raw arguments passed through to llama-server (they override earlier ones).
    [string[]]$Extra = @()
)

$ErrorActionPreference = 'Stop'
$Root   = $PSScriptRoot
$LogDir = Join-Path $Root 'logs'

# ---- paths from config.json -------------------------------------------------------------------
$cfgPath = Join-Path $Root 'config.json'
if (-not (Test-Path $cfgPath)) {
    throw "config.json not found. Run scripts\Get-Models.ps1 first, or copy config.example.json to config.json and edit the paths."
}
$cfg   = Get-Content $cfgPath -Raw | ConvertFrom-Json
$Exe   = $cfg.llama_server
$Model = $cfg.model
if (-not $Ple) { $Ple = $cfg.ple }
$BinDir = Split-Path $Exe -Parent

# Quad mode also gets --spec-draft-window 0. The build caps the drafter window at 149,504 tokens
# with 2 slots per GPU; config E7 showed full attention still fits 4 x 200K (114 tok/s at 180K).
$QuadFullWindow = $true

# ---- context presets ----------------------------------------------------------------------------
# Token counts are multiples of 256. 500k is the largest context that fits one 3090 with this
# model file and 4-bit KV (500,224 tokens, found by the server's own fit search).
#   Ctx     : context per user/slot in Single and Dual mode
#   QuadCtx : context per slot in Quad mode (4 slots, 2 per card)
$Presets = [ordered]@{
    '50k'  = @{ Ctx = 51200;  QuadCtx = 51200;  Note = 'short prompts only: ~20% faster prompt reading, same output speed' }
    '150k' = @{ Ctx = 153600; QuadCtx = 153600; Note = 'everyday use (~4,100 tok/s prompt reading)' }
    '250k' = @{ Ctx = 256000; QuadCtx = 204800; Note = 'long documents / repositories' }
    '320k' = @{ Ctx = 327680; QuadCtx = 204800; Note = 'very long sessions' }
    '500k' = @{ Ctx = 500224; QuadCtx = 204800; Note = 'maximum that fits one 3090 with 4-bit KV' }
}

function Show-Menu {
    param([string]$Title, [string[]]$Options, [int]$Default = 0)
    Write-Host ''
    Write-Host $Title -ForegroundColor Cyan
    for ($i = 0; $i -lt $Options.Count; $i++) {
        $mark = ''
        if ($i -eq $Default) { $mark = '  (default)' }
        Write-Host ("  [{0}] {1}{2}" -f ($i + 1), $Options[$i], $mark)
    }
    $ans = Read-Host 'Choice'
    if ([string]::IsNullOrWhiteSpace($ans)) { return $Default }
    $n = 0
    if ([int]::TryParse($ans, [ref]$n) -and $n -ge 1 -and $n -le $Options.Count) { return ($n - 1) }
    return $Default
}

Write-Host ''
Write-Host '  twin-ampere launcher  -  llamAmpere + Qwen4-35B-A3B 24GB 4.6bpw  -  2x RTX 3090' -ForegroundColor Green

# ---- interactive selection --------------------------------------------------------------------
if (-not $Context) {
    $keys = @($Presets.Keys)
    $labels = $keys | ForEach-Object { '{0,-5} context  - {1}' -f $_, $Presets[$_].Note }
    $Context = $keys[(Show-Menu 'Context size:' $labels 1)]   # default 150k
}
if (-not $Mode -and $Gpu -ge 0) { $Mode = 'Single' }   # one card means one model copy
if (-not $Mode) {
    $modes = @('Single', 'Dual', 'Quad')
    $labels = @(
        'Single - 1 user, fastest per-request output (one GPU, MTP drafting)',
        'Dual   - 2 users, one full replica per GPU (~400 tok/s total, best throughput)',
        'Quad   - 4 users, 2 per GPU (slower per user, context capped at 200K/slot)'
    )
    $Mode = $modes[(Show-Menu 'Mode:' $labels 0)]
}

# ---- sanity checks ----------------------------------------------------------------------------
if (-not (Test-Path $Exe))   { throw "llama-server.exe not found: $Exe (check config.json)" }
if (-not (Test-Path $Model)) { throw "Model not found: $Model (check config.json)" }
if (-not $Ple -or -not (Test-Path $Ple)) {
    throw "PLE table not found: $Ple. Qwen4 cannot run without it; scripts\Get-Models.ps1 downloads it."
}

$others = Get-Process llama-server, 'LM Studio', lms -ErrorAction SilentlyContinue
if ($others) {
    Write-Host ''
    Write-Host 'WARNING: other LLM processes are running and may be holding VRAM:' -ForegroundColor Yellow
    $others | ForEach-Object { Write-Host ("  PID {0,-6} {1}" -f $_.Id, $_.ProcessName) }
}

$inUse = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($inUse) { throw "Port $Port is already in use (PID $($inUse[0].OwningProcess)). Use -Port." }

# ---- build the argument list --------------------------------------------------------------------
$preset = $Presets[$Context]
$cores  = (Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum

$a = New-Object System.Collections.Generic.List[string]
$a.AddRange([string[]]@(
    '-m', $Model,
    '--ple', $Ple,                            # per-layer-embedding table, required by Qwen4
    '-fa', 'on',                              # flash attention
    '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4',   # 4-bit SJ-KVaRN KV cache: smallest KV, fastest decode at depth
    '--host', $ListenHost, '--port', "$Port",
    '--alias', 'qwen4-35b-a3b',
    '--temp', '1.0', '--top-p', '0.95', '--top-k', '20',   # model-card sampling defaults (clients may override)
    '--metrics',
    '--cache-disk-path', (Join-Path $Root 'prompt-cache'),
    '--log-file', (Join-Path $LogDir ("server-{0}-{1}-{2}.log" -f $Context, $Mode, (Get-Date -Format 'yyyyMMdd-HHmmss'))),
    '--log-timestamps'
))

if ($Background) {
    $a.AddRange([string[]]@(
        '-t', '2',                            # 2 CPU threads per model copy
        '--poll', '0',                        # threads sleep while the GPU works instead of spinning
        '--prio', '-1'                        # below-normal priority: the desktop always comes first
    ))
} else {
    $a.AddRange([string[]]@(
        '-t', "$cores",                       # physical cores (hyperthreads measured the same)
        '--prio', '2'                         # high process priority for the decode loop
    ))
}

switch ($Mode) {
    'Single' {
        $a.AddRange([string[]]@('-c', "$($preset.Ctx)", '-np', '1'))
        # keep the GPU clocks up between requests: lower time to first token
        if (-not $Background) { $a.AddRange([string[]]@('--keep-warm', '120')) }
        $slotInfo = "1 slot x $($preset.Ctx) tokens"
    }
    'Dual' {
        $c = $preset.Ctx
        # -c 0 + --slot-ctx: each slot gets its own context size; --replicas 2: one model copy per GPU
        $a.AddRange([string[]]@('-c', '0', '-np', '2', '--slot-ctx', "$c,$c", '--replicas', '2'))
        $slotInfo = "2 slots x $c tokens (one replica per GPU)"
    }
    'Quad' {
        $c = $preset.QuadCtx
        $a.AddRange([string[]]@('-c', '0', '-np', '4', '--slot-ctx', "$c,$c,$c,$c", '--replicas', '2'))
        $slotInfo = "4 slots x $c tokens (2 per GPU)"
    }
}

if ($Headless) { $a.AddRange([string[]]@('--fit-target', '500')) }
if ($Spec -eq 'off') {
    $a.AddRange([string[]]@('--spec-type', 'none'))
} else {
    $a.AddRange([string[]]@('--spec-chain', '6'))                 # +4-5% measured
    if ($Mode -ne 'Quad' -or $QuadFullWindow) {
        $a.AddRange([string[]]@('--spec-draft-window', '0'))      # no output collapse past 250K
    }
    if ($DraftPolicy -eq 'cdepth') {
        # cdepth is refused unless the adaptive MTP drafter is named explicitly
        $a.AddRange([string[]]@('--spec-type', 'draft-mtp-adaptive', '--spec-depth-policy', 'cdepth'))
    }
}
if ($Vision) {
    $mm = $cfg.mmproj
    if (-not $mm -or -not (Test-Path $mm)) {
        throw "Vision projector not found: '$mm'. Run scripts\Get-Models.ps1 -WithVision, or set ""mmproj"" in config.json."
    }
    $a.AddRange([string[]]@('--mmproj', $mm))
} else {
    $a.Add('--no-mmproj')                  # never fetch or auto-load a projector unasked
}
if ($DraftMax -gt 0) { $a.AddRange([string[]]@('--spec-draft-n-max', "$DraftMax")) }
if ($ApiKey)         { $a.AddRange([string[]]@('--api-key', $ApiKey)) }
foreach ($x in $Extra) { $a.Add($x) }

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

if ($Gpu -ge 0) {
    if ($Mode -ne 'Single') { throw "-Gpu only applies to Single mode (Dual and Quad use both cards)." }
    $env:CUDA_VISIBLE_DEVICES = "$Gpu"
}

# Keep the PLE table resident in RAM when there is room: no per-token disk reads.
if ($PleOnDisk) {
    $env:LLAMA_PLE_RESIDENT = '0'
} else {
    $freeGB = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
    $pleGB  = (Get-Item $Ple).Length / 1GB
    if ($freeGB -gt ($pleGB + 12)) {
        $env:LLAMA_PLE_RESIDENT = '1'
    } else {
        Write-Host ("  Only {0:N0} GB RAM free - streaming the PLE table from disk." -f $freeGB) -ForegroundColor Yellow
        $env:LLAMA_PLE_RESIDENT = '0'
    }
}

# ---- summary ----------------------------------------------------------------------------------
Write-Host ''
Write-Host ("  Context : {0}  ({1})" -f $Context, $preset.Note)
Write-Host ("  Mode    : {0}  -> {1}" -f $Mode, $slotInfo)
if ($Vision) { Write-Host ("  Vision  : on ({0})" -f (Split-Path $cfg.mmproj -Leaf)) }
if ($Gpu -ge 0) { Write-Host ("  GPU     : {0} only (CUDA_VISIBLE_DEVICES={0})" -f $Gpu) }
if ($Background) { Write-Host '  CPU     : background (2 threads per copy, no busy polling, below-normal priority)' }
$pleWhere = 'RAM-resident'
if ($env:LLAMA_PLE_RESIDENT -eq '0') { $pleWhere = 'streamed from disk' }
Write-Host ("  PLE     : {0} ({1})" -f (Split-Path $Ple -Leaf), $pleWhere)
Write-Host ("  URL     : http://{0}:{1}   (OpenAI API: /v1/chat/completions, web UI: /)" -f $ListenHost, $Port)
Write-Host ''
$quoted = $a | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
Write-Host ('  "{0}" {1}' -f $Exe, ($quoted -join ' ')) -ForegroundColor DarkGray
Write-Host ''

if ($DryRun) { exit 0 }

if ($OpenBrowser) {
    $url = "http://127.0.0.1:$Port"
    Start-Job -ScriptBlock {
        param($u)
        for ($i = 0; $i -lt 180; $i++) {
            try { $r = Invoke-WebRequest "$u/health" -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { Start-Process $u; break } } catch {}
            Start-Sleep 2
        }
    } -ArgumentList $url | Out-Null
}

Write-Host '  Starting server... (Ctrl+C to stop)' -ForegroundColor Green
Push-Location $BinDir
try {
    & $Exe @a
} finally {
    Pop-Location
    if ($Gpu -ge 0) { Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue }
}
