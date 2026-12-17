# twin-ampere

**A reproducible tuning study of a 35B mixture-of-experts model on two RTX 3090 cards.**

twin-ampere measures how fast [llamAmpere](https://github.com/JakeATX/llamAmpere), a CUDA fork of
llama.cpp tuned for Ampere GPUs, can serve
[Qwen4-35B-A3B-ATX-24GB-4.6bpw](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF)
on a pair of 24 GB RTX 3090 cards, and which settings matter. It contains:

* a **launcher** (`Start-Server.ps1`) with the fastest settings found, for 150K, 250K, 320K and 500K
  token contexts and 1, 2 or 4 simultaneous users;
* a **benchmark harness** (`bench/`) that starts the server under each configuration, sends a fixed
  set of tasks, logs every request with GPU telemetry, and checks the answers;
* a **shareable 23-task suite** with automatic answer checks and long-context tests up to 490K tokens,
  all written for this project and free of personal data;
* a **monitor** (`monitor/`), a small FastAPI web page that shows a running server's queue, slots,
  speeds and GPUs;
* the **raw results** of 95 server configurations and 5,059 measured requests, the plots, and a
  written analysis.

Everything can be repeated on another machine: `scripts/Get-Models.ps1` downloads the exact files
by SHA-256, `scripts/Setup-Env.ps1` builds the Python environment with Miniconda, and one command
reruns any part of the sweep.

---

## Results at a glance

Output tokens per second, mean over a mixed task suite, with the launcher's settings:

| Setup | Users at once | Per request | Total |
|---|---|---|---|
| Build defaults, one card, 150K context | 1 | 228 | 228 |
| Launcher Single 150K | 1 | 240 | 240 |
| Launcher Single 150K + `-DraftPolicy cdepth` (suite v2) | 1 | 237 vs 215 | +10 % |
| Launcher Dual 2 x 150K | 2 | 240 | 403 |
| Launcher Quad 4 x 200K | 4 | 117 | 353 |
| One user split over both cards (tensor / layer) | 1 | 115 / 62 | |
| No speculative decoding | 1 | 130 | |
| Single 500K, prompt of 490K tokens | 1 | 88 (default build: 38) | prompt read at 1,400 tok/s |
| Dual 2 x 500K, two 450K-token prompts at once | 2 | 86 / 122 | both read in ~5 min |

Suite v1 (7 tasks) unless noted; suite v2 (23 tasks with checks) has more short answers and runs
about 10 % lower.

![Output speed by configuration](results/report/01_decode_by_config.png)

## What we learned

* **One user belongs on one card.** The model fits a 24 GB card with its KV cache; splitting a user
  over two cards over PCIe 3.0 halves the speed or worse.
* **The second card serves a second user.** One full copy per card (Dual) gives about 400 tok/s in
  total. More than one slot per card lowers both per-user speed and the total; four per card
  collapses.
* **The built-in MTP drafter is worth 1.75x**, and `--spec-chain 6` adds 4 to 5 %.
* **The build has a long-context cliff:** past 249,856 tokens output falls to ~39 tok/s.
  `--spec-draft-window 0` removes it (130+ tok/s at 320K).
* **`cdepth` draft policy: +10 % for code, tool calls and JSON**, slower on free prose.
* **About 40 other options**, each tested one at a time, were within noise or slower. A smaller
  (50K) context only speeds up prompt reading.
* **The server needs about one CPU core per model copy.** Lag on the desktop while it works comes
  from the GPU that drives the monitor, not from the CPU.
* **Images work at no cost to text:** with the 0.9 GB vision projector loaded, text speed is unchanged
  and all 30 image answers were right; each image takes about 1.5 s to read.
* **Accuracy does not fall with depth:** 7 to 10 of 10 ledger totals were right from 100K to
  490K tokens, 10/10 at 490K.

The full analysis is in [docs/FINDINGS.md](docs/FINDINGS.md). How every number was measured is in
[docs/METHODOLOGY.md](docs/METHODOLOGY.md). Which of llamAmpere's ~400 options were tested, and why
the others were not, is in [docs/TUNING-COVERAGE.md](docs/TUNING-COVERAGE.md).

---

## Hardware and software

| | |
|---|---|
| GPUs | 2 x RTX 3090 24 GB, PCIe 3.0, no NVLink, stock clocks and 350 W limit |
| CPU / RAM | Xeon E5-2667 v3 (8 cores), 96 GB DDR4 |
| OS / driver | Windows 11 Pro, NVIDIA 617.14 |
| Server | llamAmpere v0.9.0.5, Windows CUDA 12 build |
| Model | Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf (20.5 GB, 35B total / ~3B active parameters per token) |
| Side file | qwen4_ple_q8_0.gguf (21.8 GB per-layer embedding table, required by Qwen4) |

The model file is sized to fit one 24 GB card together with its KV cache, so each 3090 can hold a
complete copy. That is why the second card is best used for a second user rather than to split one.

---

## Use the tuned server

Requirements: Windows 10/11, two (or one) 24 GB NVIDIA Ampere GPUs, about 45 GB of disk, 32 GB RAM
or more (the PLE table is kept in RAM when there is room).

```powershell
git clone https://github.com/<you>/twin-ampere.git
cd twin-ampere
.\scripts\Get-Models.ps1 -Dest D:\llm        # downloads ~44 GB, checks SHA-256, writes config.json
.\Start-Server.ps1                           # interactive menu
```

Or choose directly:

```powershell
.\Start-Server.ps1 -Context 150k -Mode Dual  # 2 users, ~400 tok/s total, the everyday choice
.\Start-Server.ps1 -Context 500k -Mode Single
.\Start-Server.ps1 -Context 150k -Mode Dual -ListenHost 0.0.0.0 -ApiKey change-me
.\Start-Server.ps1 -Context 150k -Mode Dual -DraftPolicy cdepth   # coding / agents / JSON
.\Start-Server.ps1 -Context 150k -Gpu 1 -Background               # keep working on the PC
.\Start-Server.ps1 -Context 150k -Mode Dual -Vision               # accept images too
```

| Mode | Users at once | How the GPUs are used | When to use |
|---|---|---|---|
| Single | 1 | model + KV cache on one card | one client, fastest answers |
| Dual | 2 | one complete copy per card, shared queue | default: two clients, or a queue of jobs |
| Quad | 4 | two slots per card | more than two clients that must not wait |

| Context preset | Tokens per slot | Note |
|---|---|---|
| 50k | 51,200 | short prompts only: ~20 % faster prompt reading, same output speed |
| 150k | 153,600 | everyday use |
| 250k / 320k | 256,000 / 327,680 | long documents (Quad caps at 204,800) |
| 500k | 500,224 | the most that fits one 3090 with 4-bit KV |

| Option | Effect |
|---|---|
| `-DraftPolicy cdepth` | about +10 % on code, tool calls and JSON; up to 25 % slower on stories and e-mails |
| `-Gpu 0` or `-Gpu 1` | Single mode on that card only; the other card and its monitor stay idle |
| `-Background` | 2 CPU threads, no busy polling, below-normal priority; about -1 % output |
| `-Vision` | load the vision projector so requests can include images (needs `Get-Models.ps1 -WithVision`); no cost on text, about 1.5 s per image |
| `-Spec off`, `-DraftMax N`, `-PleOnDisk`, `-Headless` | see `Get-Help .\Start-Server.ps1 -Detailed` |

The server speaks the OpenAI API at `http://127.0.0.1:8080/v1` and has a web chat at
`http://127.0.0.1:8080/`. Any OpenAI client works:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(model="qwen4-35b-a3b",
                                   messages=[{"role": "user", "content": "Hello"}])
print(r.choices[0].message.content)
```

In Dual mode extra requests wait in one queue and start as soon as either card is free, so a batch
job can simply send all its requests at once (see "Queue" below).

`scripts\Quick-Bench.ps1` gives a one-minute speed check of a running server.

### Monitor

```powershell
conda run -n twin-ampere python -m monitor   # then open http://127.0.0.1:8095
```

A web page that polls the server every few seconds (`/health`, `/slots`, `/metrics`, `/props`) and
nvidia-smi: requests running and waiting, each slot's progress and model copy, output and prompt
speed, recent finished requests, GPU load, memory, power and temperature, and the benchmark results
in `results/`. It only reads; it never sends a prompt. It listens on 127.0.0.1 by default; see
[monitor/README.md](monitor/README.md) for options, the JSON API and an access token for use on a
network.

### Using the PC while the server works

With 1 or 2 users the server uses about one CPU core per model copy (group J), so the CPU is not
what slows the desktop. A GPU at full load renders the monitor plugged into it late. If both cards
drive monitors, run one user with `-Gpu 1` and work on the monitor of GPU 0; `-Background` also
puts the desktop first for the CPU at a cost of about 1 %. Never run more than two slots per card.

---

## Replicating the study

### 1. Python environment (Miniconda)

The harness itself needs only the Python standard library; the report needs pandas and matplotlib,
the monitor FastAPI, uvicorn, Jinja2 and httpx. The environment is pinned in `environment.yml`.

```powershell
.\scripts\Setup-Env.ps1                      # finds conda, creates env 'twin-ampere', runs a smoke test
.\scripts\Setup-Env.ps1 -InstallMiniconda    # same, installing Miniconda for the current user first
```

What the script does, if you prefer to do it by hand:

```powershell
conda env create -f environment.yml          # or: conda env update -n twin-ampere -f environment.yml --prune
conda activate twin-ampere
python -m pytest tests monitor\tests -q      # 41 offline tests, no GPU needed
```

On Windows, run the environment's Python through `conda activate` or `conda run -n twin-ampere`;
calling `envs\twin-ampere\python.exe` directly skips the DLL search path and can crash numpy.

### 2. Models and server

```powershell
.\scripts\Get-Models.ps1 -Dest D:\llm        # -SkipDFlash leaves out the drafter (group D), -WithVision adds the image projector
```

It downloads the llamAmpere v0.9.0.5 release and the model files, verifies their SHA-256 hashes,
unpacks the server and writes `config.json`. To use files you already have, copy
`config.example.json` to `config.json` and edit the paths. Keep the DFlash file out of the model
folder: llama-server loads companion files it finds next to the model automatically.

### 3. Run the sweep

```powershell
conda activate twin-ampere
python bench\sweep.py --list                 # every configuration with its group and description
python bench\sweep.py --group A              # one group
python bench\sweep.py --only G3_single_500k  # one configuration
python bench\sweep.py --group G --reps 2     # fewer repetitions for a quicker pass
```

Time per configuration: about 3 minutes for a suite v1 run at 150K, 7 to 10 minutes for a suite v2
run, up to 25 minutes for the 400K+ ledger tests. The whole study is about 10 hours of server time
(H4, the 8-user run, is best left out: `--group H` then stop it, or run H1-H3 with `--only`).
The sweep is resumable: finished configurations are skipped unless `--force` is given.

Keep the machine otherwise idle. Before each configuration the harness waits (up to an hour, set
with `--quiet-wait`) until CPU load is below 35 % and the GPUs below 10 %, and stores those
readings in `runs.jsonl`; a background job running during a configuration still distorts it. The
benchmark server uses port 8090, so a server started by the launcher on 8080 is not disturbed, but
both cannot hold the GPUs at the same time: stop the launcher's server first.

The queue test runs against the launcher's server:

```powershell
.\Start-Server.ps1 -Context 150k -Mode Dual  # in one terminal
python bench\queue_test.py --port 8080       # in another
```

### 4. Build the report

```powershell
python bench\report.py                       # plots, results/report/summary.md, results/report/data/*.json
```

### 5. Compare with these results

Your numbers will differ with other hardware, especially PCIe generation (split modes) and CPU
(prompt processing of short prompts). Compare ratios between configurations rather than absolute
values; `results/report/summary.md` has every table.

---

## Test suites

**Suite v1** (7 tasks, groups A to F and J) is the original overnight suite and is kept unchanged so those
results stay comparable.

**Suite v2** (23 tasks, groups G, H and I) covers what people actually send a local model, and checks every
answer automatically:

| Category | Tasks |
|---|---|
| Code | thread-safe LRU cache module with tests; four SQL queries; find and fix bugs in a function; callbacks to async/await; rename + type hints across a whole module (copy-heavy) |
| Writing | 700-word story; business email; summary of a 6K-token document; rewrite for a 12-year-old |
| Math and reasoning | pipe-and-tank problem; induction proof with two sums; logic puzzle with a unique solution (thinking mode); Chinese remainder problem (thinking mode) |
| Structured output | JSON extraction from a long document; invoice to JSON under a strict JSON schema; tool call; classify 20 reviews as CSV |
| Languages | technical text to Portuguese; essay to Simplified Chinese; answer in Spanish |
| Chat | three-sentence answer; five-turn conversation; markdown comparison table |
| Long context | ledger aggregation at 120K, 250K, 450K and 490K tokens (one GPU), and two 450K requests at once (two GPUs) |

All inputs were written for this project; names, companies and numbers are fictional. The only
external text is the llama-server help output (MIT licensed), used as a long technical document and
as the vocabulary for the long-context filler. The checks
(`bench/checks.py`) verify objective properties: code compiles, JSON parses and matches the schema,
the tool call is made with the right arguments, the final number is right, the answer is in the
requested language, every ledger total is correct.

To benchmark a different model or server with the same suite, point `config.json` at it and run
`python bench\sweep.py --only G1_single_150k`, or import `bench/suites/suite_v2.py` and
`bench/checks.py` into your own harness.

---

## Repository layout

```
Start-Server.ps1 / .cmd     launcher with the tuned settings (menu or parameters)
config.example.json         paths template; scripts/Get-Models.ps1 writes config.json
environment.yml             conda environment (Python 3.12, pandas, matplotlib, FastAPI)
scripts/
  Get-Models.ps1            download + SHA-256 check of server and models, writes config.json
  Setup-Env.ps1             Miniconda environment creation and smoke test
  Quick-Bench.ps1           one-minute speed check of a running server
bench/
  sweep.py                  the harness: start server, run tests, log, stop
  configs.py                every configuration of the study (groups A to K)
  suites/suite_v1.py        7-task suite (groups A to F, J)
  suites/suite_v2.py        23-task shareable suite with checks (groups G to I)
  longctx.py                seeded long-context prompts (needle and ledger)
  vision.py                 five generated images with known answers (group K)
  checks.py                 automatic answer checks
  queue_test.py             queue behaviour of a running server
  report.py                 plots, summary tables, JSON datasets
  settings.py               reads config.json
  corpus_help.txt           llama-server --help text (MIT), long-document input
monitor/                    FastAPI + Jinja web monitor for a running server (own README and tests)
tests/test_offline.py       checks, generators and the puzzle's unique solution, no GPU needed
docs/
  FINDINGS.md               full analysis
  METHODOLOGY.md            how everything was measured
  TUNING-COVERAGE.md        every llamAmpere option: tested, not applicable, or lossy
results/
  requests.csv              one row per request (5,491 rows, 5,059 without error)
  runs.jsonl                one record per server run (arguments, load time, VRAM, CPU, preflight)
  telemetry/                nvidia-smi every 500 ms, and CPU use every second (*_cpu.csv), per run
  server_logs/              full server output of every run (local paths replaced)
  samples/                  every generated answer
  console/                  the sweep's console output
  queue.csv                 queue test
  report/                   plots, summary.md, data/*.json
```

---

## Credits and license

* [llamAmpere](https://github.com/JakeATX/llamAmpere) and the Qwen4 ATX model files are by their
  respective authors and are downloaded from their pages, not redistributed here.
* llamAmpere builds on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).
* This repository's code, data and documentation: MIT License, see [LICENSE](LICENSE).
