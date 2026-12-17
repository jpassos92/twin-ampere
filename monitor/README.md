# llama-server monitor

A small web dashboard for a running `llama-server` (llama.cpp or the llamAmpere fork). It shows:

- **Server status**: health (up, loading, down), model, build, slot count, context size, replicas.
- **Queue**: requests waiting for a slot (`llamacpp:requests_deferred`) and requests running.
- **Slots**: per slot, grouped by model replica: idle or processing, task id, tokens generated so far,
  tokens remaining, context size.
- **Throughput now**: generation and prompt tokens per second, plus lifetime per-request averages and
  the speculative-decoding acceptance rate.
- **GPUs**: utilization, memory, power, temperature and clock per card, from `nvidia-smi`.
- **History**: charts of the last hour (kept in memory) for queue, throughput and the GPUs.
- **Finished requests**: the most recent requests, with prompt and generated tokens, speed and duration.
- **Benchmark results** (`/results`): the runs of `bench/sweep.py` from `results/runs.jsonl` and
  `results/requests.csv`, with per-run medians and a drill-down to single requests.
- **JSON API** (`/api/status` and others) so scripts can read the same data.

The page works offline: no CDN, no external fonts, charts are drawn on a plain `<canvas>`.

The monitor only sends `GET` requests to `/health`, `/slots`, `/metrics` and `/props`. It never sends
prompts, and it starts no GPU work.

## Requirements

Python 3.10 or newer with the packages in [`requirements.txt`](requirements.txt): `fastapi`, `uvicorn`,
`jinja2`, `httpx`, and `pytest` for the tests. With the repository's conda environment:

```powershell
conda activate twin-ampere
conda install -c conda-forge fastapi uvicorn jinja2 httpx pytest
```

Or with pip, in any environment: `pip install -r monitor/requirements.txt`.

Start llama-server with `--metrics` (Start-Server.ps1 does). Without it the queue length and token
counters are missing, but the slot table and GPU panel still work. `/slots` must not be disabled
(`--no-slots`).

## Run

From the repository root:

```powershell
python -m monitor
```

Then open http://127.0.0.1:8095. By default the monitor watches `http://127.0.0.1:8080`, the port
Start-Server.ps1 uses.

In the Dual and Quad modes of Start-Server.ps1 (`--replicas 2`), the slots are grouped by replica,
that is by GPU. llamAmpere reports this itself: each `/slots` entry has `replica` (the model copy) and
`local_id` (the slot number inside that copy), and `/props` has `replicas`. The monitor uses those
fields when they are present.

Upstream llama.cpp sends neither. For such a server, `--replicas N` makes the monitor assume that
the slots are split evenly and in order: slots 0..k-1 on replica 0, and so on. The slot table marks
these groups "assumed". The replica count from `/props` takes precedence over `--replicas`.

`uvicorn monitor.app:app --host 127.0.0.1 --port 8095` also works. Then settings come only from
the environment variables below.

### Settings

Every option has an environment variable. A command-line argument overrides the variable.

| Argument | Environment variable | Default | Meaning |
|---|---|---|---|
| `--server` | `MONITOR_SERVER_URL` | `http://127.0.0.1:8080` | llama-server base URL |
| `--api-key` | `MONITOR_API_KEY` or `LLAMA_API_KEY` | none | sent as `Authorization: Bearer <key>` |
| `--poll` | `MONITOR_POLL_S` | `3` | seconds between polls (minimum 0.5) |
| `--host` | `MONITOR_HOST` | `127.0.0.1` | address the UI listens on |
| `--port` | `MONITOR_PORT` | `8095` | UI port |
| `--results-dir` | `MONITOR_RESULTS_DIR` | `<repo>/results` | folder with `runs.jsonl` and `requests.csv` |
| `--history` | `MONITOR_HISTORY_S` | `3600` | seconds of history kept in memory |
| `--replicas` | `MONITOR_REPLICAS` | `0` (unknown) | replica count, only for servers whose `/slots` has no `replica` field |
| `--nvidia-smi` | `MONITOR_NVIDIA_SMI` | `nvidia-smi` | path to nvidia-smi, or `off` |
| `--ui-token` | `MONITOR_UI_TOKEN` | none | require this token to open the UI (see below) |
| | `MONITOR_TIMEOUT_S` | `4` | HTTP timeout per request to llama-server |
| | `MONITOR_MAX_FINISHED` | `500` | finished requests kept in memory |

Pass secrets (`--api-key`, `--ui-token`) as environment variables, not arguments. Other users of the
machine can read the command line of a process.

## How the numbers are derived

| Shown | Source |
|---|---|
| Queued | `llamacpp:requests_deferred`: requests waiting because every slot is busy |
| Active | `llamacpp:requests_processing`, else the number of slots with `is_processing` |
| Generation tok/s now | rate of `tokens_predicted_total` + the `n_decoded` of the running requests. The counter alone moves only when a request ends. Adding the in-flight tokens gives a smooth rate that adds up correctly over time. |
| Prompt tok/s | rate of `prompt_tokens_total` over the last 30 s. The counter moves only when a whole prompt is processed, so a rate per poll would be spiky. It counts only evaluated tokens, not tokens reused from the prompt cache. |
| Prompt size, evaluated, cached | `n_prompt_tokens`, `n_prompt_tokens_processed` and `n_prompt_tokens_cache` of the slot (llamAmpere). The evaluated count can be much smaller than the prompt size: the rest came from the prompt cache, or is still being processed. Prompt tok/s per request uses the evaluated count. |
| Per request | `tokens_predicted_total / tokens_predicted_seconds_total`: average decode speed of one request, since the server started |
| Draft accept | `spec_decode_num_accepted_tokens_total / spec_decode_num_draft_tokens_total`, if the build exposes them |
| Finished requests | slot changes between two polls. A slot that was processing task T and is now idle, or on another task, has finished T. |

The rows in the finished-requests table are either **exact** or **approx**:

- **exact**: only one request finished between two polls, so the change in the server counters belongs
  to that request alone. The counters give its exact generated-token count and generation time. The
  evaluated prompt tokens and the prompt time are exact the same way, if only one prompt completed in
  that poll interval.
- **approx**: two or more requests ended between the same two polls. The table shows the last
  `n_decoded` seen, which is a lower bound (marked `>=`).
- **Seen for** is the time from the first poll that saw the request to the poll that saw it end. It is
  accurate to one poll interval. A request that started and ended between two polls is not seen at all.
  The server totals still include it.

Queue wait per request is not available from the server API. `/slots` lists only requests that already
have a slot. Deferred requests are only counted.

Two things to know about llama-server itself:

- `llamacpp:prompt_tokens_seconds` and `llamacpp:predicted_tokens_seconds` are averages since the
  **last** `/metrics` call, by any client. If another tool also scrapes `/metrics`, these two gauges
  cover shorter intervals. The monitor's own rates use only counters, so scrapers do not affect them.
  The gauges are listed under "All metrics".
- A server restart resets the counters. The monitor detects counters that went down. It writes an
  event and starts the rates again.

## JSON API

| Endpoint | Content |
|---|---|
| `GET /api/status` | the latest snapshot: server, queue, rates, totals, slots, GPUs, last 50 finished requests, events, all metrics |
| `GET /api/history?since=<unix time>` | the in-memory history samples, optionally only newer than `since` |
| `GET /api/finished?limit=200` | finished requests, newest first |
| `GET /api/results` and `GET /api/results?run=<run_id or config>` | benchmark run summary, or the requests of one run |
| `GET /api/raw/slots`, `/api/raw/props`, `/api/raw/metrics` | the last raw server responses, to check fields a fork adds |
| `GET /healthz` | liveness of the monitor itself (needs no token) |
| `GET /api/docs` | OpenAPI page |

Example from PowerShell:

```powershell
(Invoke-RestMethod http://127.0.0.1:8095/api/status).queue
```

## Running in production

### Network access and the API key

By default the UI listens on `127.0.0.1` only. To open it from other machines:

```powershell
$env:MONITOR_UI_TOKEN = "<long random string>"
python -m monitor --host 0.0.0.0
```

- With `MONITOR_UI_TOKEN` set, every page and API call needs the token. A browser asks for a user name
  and password: type any user name and the token as the password. Scripts send
  `Authorization: Bearer <token>`. Without a token, anyone who can reach the port sees the server
  status, the slot activity and the benchmark results.
- The token travels in plain HTTP. On an untrusted network, put the monitor behind a reverse proxy
  with HTTPS (IIS, Caddy, nginx), or reach it through an SSH tunnel or a VPN.
- The llama-server API key (`MONITOR_API_KEY` or `LLAMA_API_KEY`) stays on the server side. The monitor
  uses it for its own requests to llama-server and never sends it to the browser or the JSON API.
  Without `--api-key` on llama-server, no key is needed. When llama-server has `--api-key`, `/health`
  stays public, but `/slots`, `/metrics` and `/props` answer 401 until the monitor has the key. The
  Endpoints panel shows the 401.
- Open the port in Windows Firewall only for the networks that need it, for example:

  ```powershell
  New-NetFirewallRule -DisplayName "llama-server monitor" -Direction Inbound -Protocol TCP -LocalPort 8095 -Action Allow -Profile Private
  ```

### As a scheduled task (simplest on Windows)

A scheduled task can start the monitor at boot and restart it if it fails. Run in an elevated
PowerShell. Replace the paths with your own.

```powershell
$repo  = "D:\path\to\twin-ampere"
$conda = "$env:USERPROFILE\miniconda3\Scripts\conda.exe"
$action = New-ScheduledTaskAction -Execute $conda `
    -Argument "run --no-capture-output -n twin-ampere python -m monitor" `
    -WorkingDirectory $repo
$trigger  = New-ScheduledTaskTrigger -AtStartup
$settings = New-ScheduledTaskSettingsSet -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable
Register-ScheduledTask -TaskName "llama-server monitor" -Action $action -Trigger $trigger `
    -Settings $settings -User "SYSTEM" -RunLevel Highest
Start-ScheduledTask -TaskName "llama-server monitor"
```

- Settings go in machine-wide environment variables, for example
  `[Environment]::SetEnvironmentVariable("MONITOR_UI_TOKEN", "...", "Machine")`. You can also add the
  arguments to `-Argument`.
- `-User "SYSTEM"` runs the task without a logged-in user. To run it as your own account only while
  you are signed in, use `New-ScheduledTaskTrigger -AtLogOn` and leave out `-User`.
- `ExecutionTimeLimit` zero means "no time limit". Without it, Windows stops the task after 3 days.
- Stop it with `Stop-ScheduledTask -TaskName "llama-server monitor"`. Remove it with
  `Unregister-ScheduledTask -TaskName "llama-server monitor"`.

### As a Windows service

To run it as a real service (restart on failure, start and stop with `sc`), wrap it with
[NSSM](https://nssm.cc) or [WinSW](https://github.com/winsw/winsw). Use the Python of the
environment through `conda run`, as above. With NSSM:

```powershell
nssm install llama-monitor "$env:USERPROFILE\miniconda3\Scripts\conda.exe" "run --no-capture-output -n twin-ampere python -m monitor"
nssm set llama-monitor AppDirectory "D:\path\to\twin-ampere"
nssm set llama-monitor AppEnvironmentExtra MONITOR_UI_TOKEN=<token> MONITOR_HOST=0.0.0.0
nssm set llama-monitor AppStdout "D:\path\to\twin-ampere\logs\monitor.log"
nssm set llama-monitor AppStderr "D:\path\to\twin-ampere\logs\monitor.log"
nssm start llama-monitor
```

On Linux, a systemd unit with `ExecStart=/path/to/env/bin/python -m monitor` and
`WorkingDirectory=` set to the repository root does the same.

### Resource use

One poll is four small HTTP requests plus one `nvidia-smi` call. At the default 3 s poll, the history
for one hour is about 1,200 samples, a few hundred KB of memory. `/props` is read every 30 s and
after the server comes back up.

## Development and tests

A fake llama-server serves realistic `/health`, `/slots`, `/metrics` and `/props` responses. It
simulates 2 slots on 2 replicas, a FIFO queue of deferred requests, prompt processing and generation:

```powershell
python -m monitor.tests.fake_server --port 8089
python -m monitor --server http://127.0.0.1:8089
```

Options of the fake: `--slots`, `--replicas`, `--rate` (requests per second), `--api-key`,
`--flavor` (`llamampere`, the default, sends the `replica`, `local_id` and prompt-cache fields of
llamAmpere; `llamacpp` sends the upstream format without them), and `--loading N` (answers 503
"Loading model" for N seconds).

Tests (from the repository root):

```powershell
python -m pytest monitor/tests -q
```

They cover the Prometheus parser, the rate and finished-request logic against the fake server
(queue, replica grouping from the slot field, from `/props` and by even split, prompt-cache hits,
restart, server down, loading, API key), and the pages and JSON API.

## Files

```
monitor/
  __main__.py      command line entry point (python -m monitor)
  app.py           FastAPI app: pages and JSON API
  collector.py     polling, rates, finished-request tracking, history
  config.py        settings from env vars and arguments
  prom.py          Prometheus text parser
  results.py       reader for results/runs.jsonl and results/requests.csv
  templates/       Jinja2 pages
  static/          CSS and the dashboard script (no external dependencies)
  tests/           fake llama-server and pytest tests
```
