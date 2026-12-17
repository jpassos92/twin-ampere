# Methodology

This document explains how every number in the study was produced, so that it can be checked and
repeated. The code it refers to is in `bench/`.

## 1. System under test

| Part | Value |
|---|---|
| GPUs | 2 x NVIDIA GeForce RTX 3090, 24 GB each, power limit 350 W (stock), driver 617.14 |
| GPU link | PCIe 3.0 (no NVLink) |
| CPU | Intel Xeon E5-2667 v3, 8 cores / 16 threads, 3.2 GHz |
| RAM | 96 GB DDR4 |
| OS | Windows 11 Pro |
| Inference server | llamAmpere v0.9.0.5, Windows CUDA 12 build (`llama-server.exe`), commit `0529f0c8` |
| Model | `Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf` (20.5 GB): mixture-of-experts, 35B total / ~3B active parameters per token, architecture `qwen4exp`, with a built-in multi-token-prediction (MTP) head |
| Required side file | `qwen4_ple_q8_0.gguf` (21.8 GB): the per-layer embedding (PLE) table Qwen4 needs at every token |
| Optional drafter | `Qwen4-35B-A3B-Dflash2-Q5_K_M.gguf` (0.35 GB): DFlash 2 companion drafter, group D only |

Exact download URLs and SHA-256 hashes are in `scripts/Get-Models.ps1`.

No other GPU workload ran during measurements (the desktop itself was idle). GPU clocks and power limits were left at their defaults; overclocking and undervolting are out of
scope.

## 2. How a configuration is measured

`bench/sweep.py` runs each configuration listed in `bench/configs.py` the same way:

1. Start `llama-server` with the shared base arguments plus the configuration's own. Base:
   `-fa on -ctk sjkvarn4 -ctv sjkvarn4 -t <physical cores> --prio 2 --metrics --no-cache-disk --cache-ram 0`
   and the environment variable `LLAMA_PLE_RESIDENT=1`. A flag in a configuration overrides the
   same flag in the base (llama.cpp keeps the last value given).
2. Wait for `/health` to answer `ok`. Record load time and the VRAM each GPU gained (nvidia-smi
   before and after).
3. Sample `nvidia-smi` every 500 ms in the background until the server stops: utilisation, memory,
   power, clocks, temperature, P-state. Each sample is labelled with the test running at the time.
   Once a second, also sample CPU use (Windows only, `telemetry/<run>_cpu.csv`): the server
   process's CPU time as cores in use, the whole machine's CPU load, and a responsiveness probe,
   the time a fixed piece of Python work (about 5 ms on an idle machine, calibrated at the start of
   each run) takes in the harness's normal-priority process, as a factor of its idle time.
4. Send two warm-up requests that are not recorded (first-request CUDA graph capture and kernel
   loading would otherwise distort the first task).
5. Run the task suite at each requested concurrency level (section 3).
6. Run the long-context tests (section 4).
7. Stop the server, wait until both GPUs are back at their idle memory, and append the run record
   to `results/runs.jsonl`.

Before step 1 the harness waits until the machine is idle: three readings 2 s apart with CPU load
at most 35 % and GPU (and video encoder) use at most 10 %, retried every 30 s for up to an hour
(`--quiet-wait`). The readings and the wait go into the run record as `preflight`. This was added
after a video-rendering job on the same machine slowed several runs by up to half; those runs were
repeated. It cannot catch a job that starts during a configuration.

Configurations run one after another, never overlapping. A configuration that already finished
successfully is skipped when the sweep is started again, so an interrupted sweep can resume.

### Request settings

* OpenAI-compatible `/v1/chat/completions`, non-streaming.
* Sampling: temperature 1.0, top_p 0.95, top_k 20 (the model card's recommended values).
* A fixed seed per request: `1000 x (rep + 1) + i` for request `i` of a concurrent batch.
* `cache_prompt: false` plus `--no-cache-disk --cache-ram 0` on the server: every prompt is
  processed from scratch, so prefill is measured every time and no request benefits from an
  earlier one.
* Thinking mode is off (`chat_template_kwargs.enable_thinking=false`) except in the tasks marked
  `think=True`.

### What is measured per request

Every request appends a row to `results/requests.csv`. The speed columns come from the server's own
`timings` object in the response:

| Column | Meaning |
|---|---|
| `prompt_n`, `prompt_ms`, `prompt_tps` | prompt tokens processed, time, and rate (prefill) |
| `predicted_n`, `predicted_ms`, `predicted_tps` | generated tokens, generation time, and rate (decode). **This is the "output tok/s" used throughout.** It excludes prefill and any time spent queued |
| `draft_n`, `draft_accepted`, `draft_accept_pct` | speculative decoding: tokens drafted and the share the main model accepted |
| `wall_s` | client-side time from sending the request to receiving the answer |
| `finish_reason`, `content_chars`, `reasoning_chars` | did the answer end or hit `max_tokens`, and its length |
| `check_ok`, `check_detail` | suite v2 only: did the automatic answer check pass (section 5) |
| `needle_hits`, `needle_total` | needle tests only |
| `server_cores`, `probe_slowdown` | CPU time the server used during the request divided by its duration (with several requests at once: the whole server's use), and the median probe factor in that time |

### Derived numbers

* **Single-user speed** of a configuration = mean `predicted_tps` over every suite request at
  concurrency 1 (suite v1: 7 tasks x 3 reps = 21 requests; suite v2: 23 x 3 = 69).
* **Total (aggregate) speed** at concurrency N = for each batch of N simultaneous requests, all
  generated tokens divided by the wall-clock time from the first request sent to the last answer
  received; then the mean over batches. Summing per-request speeds would overstate it when
  requests wait in the server queue.
* **Energy efficiency** = single-user speed / mean power of both GPUs during the suite (tokens per
  joule).

## 3. Task suites

### Suite v1 (groups A to F and J, 7 tasks)

The original overnight suite: code (LRU cache module), prose (short story), math (pipes and tank),
a logic puzzle with thinking mode, JSON extraction from a 6K-token document, translation to
Portuguese, and a three-sentence chat answer. It has no automatic checks; all answers are saved under
`results/samples/`. It is kept unchanged so groups A to F stay comparable.

### Suite v2 (groups G, H and I, 23 tasks with checks)

`bench/suites/suite_v2.py`. Every prompt and input was written for this benchmark; names,
companies and figures are fictional and there is no personal data. The only external text is the
llama-server help output (MIT), used where a long technical document is needed.

| Category | Tasks | What it exercises in the server |
|---|---|---|
| code | `code_lru_ttl`, `code_sql`, `code_bugfix`, `code_refactor_js`, `code_copy_edit` | long structured output, code that copies its input (prompt-lookup / copy drafting) |
| writing | `prose_story`, `prose_email`, `summarize_doc`, `rewrite_simple` | free prose (hardest case for drafting), a 6K-token input |
| math / reasoning | `math_tank`, `math_induction`, `reasoning_think_puzzle`, `reasoning_think_crt` | numeric answers that can be checked; thinking mode |
| structured | `extract_json_docs`, `json_schema_invoice`, `tool_call`, `classify_csv` | JSON output, grammar-constrained decoding (`response_format: json_schema`), function calling, many short lines |
| language | `translate_pt`, `translate_zh`, `answer_es` | non-English output; Chinese also tests the MTP drafter's 65K-token vocabulary shortlist |
| chat | `chat_short`, `chat_multiturn`, `chat_table` | short answers, multi-turn history, markdown tables |

The logic puzzle has exactly one solution; `tests/test_offline.py` proves it by checking all
14,400 assignments.

## 4. Long-context tests

All long prompts are generated locally from a seed by `bench/longctx.py`, so they are identical on
every machine. The filler is sentences of random words from the llama-server help text: real
words, no meaning, no repetition. This defeats shortcuts (the model cannot recall the text, and
prompt-lookup drafting finds nothing to copy). The prompt length is set in tokens using a
tokens-per-character ratio measured once with the server's `/tokenize` endpoint
(`results/calib.json`).

* **Needle test** (suite v1): five sentences "the secret code for <city> is <6 digits>" at 10, 30,
  50, 70 and 90 % of the prompt. The model lists the codes, then writes a 300-word essay so that
  output speed at that depth is measured over a real answer.
* **Ledger test** (suite v2): twenty sentences "warehouse <name> received <n> crates" for ten
  warehouses, two per warehouse, spread from 5 % to 95 % of the prompt. The model must give the
  **total** per warehouse. It passes only if it finds every record anywhere in the context and adds
  the right pairs, so it checks that the whole window is really used. Run at 120K, 250K, 450K and
  490K tokens on one GPU, and as two 450K requests at the same time on two GPUs.

### Image tasks (group K)

`bench/vision.py` draws five images with matplotlib from fixed values, so no picture is downloaded
and the answer is known: two coloured shapes with a large label, a labelled bar chart, a receipt,
seven green dots among four orange ones, and a small table. Each is sent as a base64 PNG in an
OpenAI-style `image_url` message part, 3 repetitions, one at a time, after the text suite. Regular
expressions check the colours and shapes, the tallest bar and its value, the three items and the
total, the count, and the table cell.

## 5. Answer checks

`bench/checks.py`. The checks catch a broken feature, not subtle quality differences: code that
does not compile, invalid JSON, a missing tool call, an answer in the wrong language, a wrong
final number, a wrong ledger total. Speculative decoding in llamAmpere's default mode (mb-MTP) is
not strictly lossless, so the checks also guard against a speed setting that quietly damages
answers.

A failed check counts an answer cut off at `max_tokens` as a failure. One task, `code_lru_ttl`
(module plus test suite, limit 2,048 tokens), is usually longer than its limit and accounts for
almost all failures in suite v2; FINDINGS.md reports pass rates with and without it. The limit was
kept unchanged so runs stay comparable.

## 6. Queue test

`bench/queue_test.py` runs against a server started by the launcher (Dual mode, port 8080). It
sends 2, 4, 6 and 8 identical-size requests at the same moment and records, for every request,
when it was sent, when it was answered, and how long the server says it worked on it. The
difference is time spent waiting in the queue.

## 7. Limits of this study

* One machine. A PCIe 4.0 board would change the split-mode results (layer and tensor split move
  data between cards); it would not change one-GPU results much.
* Sampling at temperature 1.0 makes outputs differ between configurations even with fixed seeds,
  because speculative decoding consumes random numbers differently. Speeds are therefore averages
  over many tasks and repetitions; differences under about 2 % are within the noise
  (the standard deviation across tasks is large because tasks differ; repeats of the same long
  task vary by 1 to 3 %, very short answers such as `chat_short` vary more).
* The checks are pass/fail on objective properties; they do not grade writing quality.
* Two runs of the same configuration hours apart differed by 1 % (F0 and F0r) and, with suite v2
  at 2 repetitions, by 7 % (I0); the group-I candidates were therefore rerun with 3 repetitions.
* The responsiveness probe measures CPU scheduling only. It cannot see a monitor stuttering
  because its GPU is busy, which is the larger effect on this machine.
* Time to first token is not optimised separately: the launcher's `--keep-warm 120` helps it, but
  the sweep measures throughput.
