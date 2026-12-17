<#
.SYNOPSIS
  Quick output-speed check against a running server (started with Start-Server.ps1).
  For the full study use bench/sweep.py; this is a 1-minute sanity check.
.EXAMPLE
  .\scripts\Quick-Bench.ps1                 # 3 runs, 1 request at a time
  .\scripts\Quick-Bench.ps1 -Parallel 2     # 2 concurrent requests (Dual mode)
  .\scripts\Quick-Bench.ps1 -PromptTokens 100000   # long-context test (filler prompt)
#>
param(
    [int]$Port = 8080,
    [int]$Runs = 3,
    [int]$Parallel = 1,
    [int]$MaxTokens = 1024,
    [int]$PromptTokens = 0,
    [string]$ApiKey
)
$ErrorActionPreference = 'Stop'
$url = "http://127.0.0.1:$Port/v1/chat/completions"

$filler = ''
if ($PromptTokens -gt 0) {
    $para = 'The quick brown fox jumps over the lazy dog while the archivist catalogues ledgers, maps, and letters from the harbour office. '
    $reps = [math]::Ceiling($PromptTokens / 25)
    $filler = ($para * $reps) + "`n`nIgnore the text above. "
}
$prompt = $filler + 'Write a detailed, well-structured Python module implementing an LRU cache with TTL support, type hints, docstrings and unit tests.'

$body = @{
    model = 'qwen4-35b-a3b'
    messages = @(@{ role = 'user'; content = $prompt })
    max_tokens = $MaxTokens
    temperature = 1.0; top_p = 0.95; top_k = 20
    stream = $false
    chat_template_kwargs = @{ enable_thinking = $false }
} | ConvertTo-Json -Depth 6 -Compress

$headers = @{ 'Content-Type' = 'application/json' }
if ($ApiKey) { $headers['Authorization'] = "Bearer $ApiKey" }

$job = {
    param($url, $body, $headers)
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $t0 = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
    $r = Invoke-RestMethod -Uri $url -Method Post -Body ([Text.Encoding]::UTF8.GetBytes($body)) -Headers $headers -TimeoutSec 3600
    $t1 = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
    $sw.Stop()
    [pscustomobject]@{
        t0         = $t0
        t1         = $t1
        prompt_tok = $r.timings.prompt_n
        prompt_tps = [math]::Round($r.timings.prompt_per_second, 1)
        gen_tok    = $r.timings.predicted_n
        gen_tps    = [math]::Round($r.timings.predicted_per_second, 1)
        draft_acc  = if ($r.timings.draft_n) { [math]::Round($r.timings.draft_n_accepted / $r.timings.draft_n * 100, 1) } else { $null }
        wall_s     = [math]::Round($sw.Elapsed.TotalSeconds, 1)
    }
}

Write-Host "Benchmark: $Runs run(s), $Parallel concurrent, max_tokens $MaxTokens, prompt ~$PromptTokens filler tokens"
$all = @()
for ($i = 1; $i -le $Runs; $i++) {
    $jobs = 1..$Parallel | ForEach-Object { Start-Job -ScriptBlock $job -ArgumentList $url, $body, $headers }
    $res = $jobs | Wait-Job | Receive-Job
    $jobs | Remove-Job
    # aggregate = all tokens out / wall clock from the first request sent to the last answer
    # (summing per-request speeds would overcount when requests wait in the server's queue)
    $span = (($res | Measure-Object t1 -Maximum).Maximum - ($res | Measure-Object t0 -Minimum).Minimum) / 1000
    $agg = ($res | Measure-Object gen_tok -Sum).Sum / [math]::Max($span, 0.001)
    $res | ForEach-Object { $_ | Add-Member run $i -PassThru } | Format-Table run, prompt_tok, prompt_tps, gen_tok, gen_tps, draft_acc, wall_s -AutoSize | Out-Host
    Write-Host ("  run {0}: aggregate output {1} tok/s" -f $i, [math]::Round($agg, 1)) -ForegroundColor Green
    $all += $res
}
Write-Host ("Average per-request output: {0} tok/s" -f [math]::Round(($all | Measure-Object gen_tps -Average).Average, 1)) -ForegroundColor Cyan

