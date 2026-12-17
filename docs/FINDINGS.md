# Findings

Everything below comes from `results/` and can be regenerated with `python bench/report.py`
(tables: `results/report/summary.md`). Speeds are output tokens per second per request, as
reported by the server, unless "total" is stated. The setup is described in
[METHODOLOGY.md](METHODOLOGY.md).

## Summary

With the launcher's settings, one RTX 3090 serves this 35B model at about 215 to 240 tok/s per
request, depending on the task mix; two cards serve two users at about 400 tok/s in total. One
request can use up to 500K tokens of context on one card, and answers stay correct at that depth.

1. **Keep one user on one card.** The model and its KV cache fit one 24 GB card, and llamAmpere
   places a single user on one GPU automatically. Splitting one user over two cards over PCIe 3.0 is
   much slower: tensor split 115 tok/s, layer split 62, against 228 on one card.
2. **Use the second card for a second user (Dual mode).** One complete copy per card gives about
   400 tok/s in total with no loss per user. Four slots (two per card) lower both the per-user speed
   and the total.
3. **The MTP drafter is worth 1.75x.** The model's built-in multi-token-prediction head drafts
   tokens that the main model verifies in one pass: 228 tok/s with it, 130 without. About 71 % of
   drafted tokens are accepted on average; code and math gain most, free prose least.
4. **The build has a long-context cliff, and one flag removes it.** By default the drafter only
   attends to the last 249,856 tokens (149,504 with two slots per card). Beyond that depth output
   falls to about 39 tok/s. `--spec-draft-window 0` gives the drafter the full context; it still
   fits in VRAM and keeps 122 to 137 tok/s from 200K to 320K tokens.
5. **`--spec-chain 6` adds 4 to 5 %.** Of the remaining speed options, 23 tested one at a time in
   groups F and I, one helps: the `cdepth` draft-depth policy, about +10 % on the 23-task suite.
   It speeds up structured output and slows down free prose, so the launcher offers it as
   `-DraftPolicy cdepth` instead of making it the default.
6. **A smaller context does not make output faster.** 50K instead of 150K gives the same output
   speed and about 20 % faster prompt reading. It also does not let more users share a card
   usefully: 8 users on two cards collapsed to 2 tok/s each.
7. **The server needs little CPU, and the desktop lag comes from the GPU.** With 1 or 2 users it
   uses about one CPU core per model copy whatever the thread, polling or priority settings. Both
   cards in this machine drive a monitor; a card under full load makes its monitor stutter.
   `-Gpu 1` keeps a single user off the other card.
8. **A hot card is not a slow card here.** GPU0 runs at 86 to 95 C and 1,460 to 1,680 MHz under
   load, GPU1 at 75 to 83 C and about 1,850 MHz. Yet one user on the cooler GPU1 (F23) was only
   2 % faster than on GPU0 (F0r), within noise: a single stream does not saturate the card, so the
   lower clock barely matters.

## 1. One user: where the speed comes from (group A)

| Configuration | tok/s | vs baseline |
|---|---|---|
| A1 baseline: build defaults, one GPU, 150K context | 228 | |
| A12 `--spec-chain 6` | 239 | +5 % |
| A7 draft depth max 6 | 237 | +4 % |
| A9 16 threads instead of 8 | 234 | +3 % (within noise; not confirmed in E4) |
| A2 PLE table streamed from disk | 226 | -1 % (same speed once Windows caches the file) |
| A8 exact (lossless) draft acceptance | 227 | 0 % |
| A10 q8_0 KV cache | 232 | +2 %, but prefill about 40 % slower |
| A11 busy-poll 100 | 229 | 0 % |
| A6 no speculative decoding | 130 | -43 % |
| A4 tensor split over 2 GPUs | 115 | -50 % |
| A3 layer split over 2 GPUs | 62 | -73 % |
| A5 row split | | does not load in this build |

Speed varies far more between tasks than between settings: with the launcher settings, math and
code run at about 300 tok/s, JSON extraction 280, translation 250, the thinking-mode puzzle 220,
prose 185, and three-sentence chat answers 150 to 160. The drafter is the reason: structured text is
easy to predict, so more drafted tokens are accepted.

![Per task](../results/report/02_decode_by_task.png)

![Draft acceptance](../results/report/03_draft_acceptance.png)

### Why splitting is slow here

At about 3B active parameters per token, the model reads only a few GB of weights per token, so one
3090 is far from saturated by a single stream. Splitting adds a PCIe round trip per layer (layer
split) or per matrix (tensor split) on every token, and PCIe 3.0 latency dominates. A split only
makes sense when the model does not fit one card, which is not the case here.

## 2. Context size (group B) and the drafter window (group E)

A larger context preset does not slow output at the same prompt length, but it slows prompt
processing, even for prompts far shorter than the preset. At a 32K-token
prompt: 150K preset about 4,100 tok/s prefill, 250K 3,200, 320K 3,000, 500K 3,100. Choose the
smallest preset that fits your work.

The decisive finding is the drafter window:

| Prompt length | Build default | `--spec-draft-window 0` | 32K window | No drafting |
|---|---|---|---|---|
| 200K | 108 | 122 | 106 | 128 |
| 250K | 39 to 41 | 137 | 112 | 128 |
| 320K | 39 | 132 | 111 | 125 |
| 491K | 38 | | | |

(B250, B320, B500 for the default; E1, E2, E3 for the others. One sample per point above 200K.)

Past the default window the drafter attends to a truncated context, its predictions stop matching,
and almost every draft is rejected: the server then does the drafting work for nothing. With the
window removed, drafting stays useful at any depth. Every needle test, from 32K to 491K tokens,
found all five codes under every configuration.

![Depth](../results/report/04_depth.png)

## 3. Several users (group C)

| Mode | Requests at once | Total tok/s | Per request tok/s |
|---|---|---|---|
| Dual 2 x 150K + chain 6 (E5) | 2 | 403 | 240 |
| Dual 2 x 150K (C) | 2 | 382 | 228 |
| Dual 2 x 500K, launcher settings (E6) | 2 | 379 | 233 |
| Quad 4 x 200K, launcher settings (E7) | 4 | 353 | 117 |
| Quad 4 x 200K, no drafting (F19) | 4 | 310 | 95 |
| Quad 500K + 3 x 300K (C) | 4 | 300 | 149 |

In Dual mode each card serves one request at full speed, so the total is about twice the single
speed (a little less: the two requests rarely finish at the same moment). Quad mode puts two
requests on each card; they share it, each gets about half, and the overhead of switching makes the
total lower than Dual.

![Multi-user](../results/report/05_multiuser.png)

### A queue of jobs in Dual mode

With requests sent all at once to the launcher's Dual 150K server (`bench/queue_test.py`):

| Requests at once | Total tok/s | Per request tok/s | Longest wait (s) | Last answer (s) |
|---|---|---|---|---|
| 2 | 509 | 302 | 0.1 | 4.0 |
| 4 | 551 | 301 | 3.9 | 7.4 |
| 6 | 532 | 292 | 7.9 | 11.6 |
| 8 | 515 | 288 | 12.3 | 15.9 |

(This test uses a code prompt, hence higher speeds than the mixed suite.) Two requests run at once,
the rest wait in one queue and start the moment a card is free; the total rate holds steady however
many are queued. A batch client can simply send everything at once.

## 4. The DFlash 2 companion drafter (group D)

DFlash 2 is a separate 0.35 GB drafter model. With it loaded, llamAmpere spread the work over both
GPUs, and output dropped to about 52 tok/s at 150K and 320K. The built-in MTP head is much faster on
this hardware. Note that the build loads a DFlash file automatically when it sits next to the
model, so keep it in another folder.

## 5. Every remaining option (group F)

Group F starts from the launcher's one-user settings (F0, 240 tok/s at 150K) and changes one thing
at a time. Differences within about 2 % are noise: F0r, the same settings run again hours later,
came out 1.2 % lower. F1 and F21 to F23 ran later than the rest and are compared with F0r.

| Config | Change | tok/s | vs reference |
|---|---|---|---|
| F0 | launcher settings (reference) | 240.2 | |
| F0r | the same, run again later (control) | 237.3 | -1.2 % |
| F1 | draft depth policy `cdepth` | 235.2 | -0.9 % (see section 9) |
| F2 | adaptive depth floor 2 | 239.0 | -0.5 % |
| F3 | adaptive depth floor 4 | 233.7 | -2.7 % |
| F4 | `--spec-chain 8` | 218.9 | -8.9 % |
| F5 | `--spec-chain 4` | 240.5 | +0.1 % |
| F6 | hybrid n-gram relay off | 238.6 | -0.7 % |
| F7 | copy tail 8 | 231.6 | -3.6 % |
| F8 | drafter over the full vocabulary | 223.8 | -6.8 % |
| F9 | probabilistic draft sampling | 234.6 | -2.3 % |
| F10 | MTP + ngram-mod drafters | 238.6 | -0.7 % |
| F11 | `LLAMA_MTP_PIPELINE=1` | 241.2 | +0.4 % |
| F12 | `GGML_CUDA_AI4_ID_TOKEN_FIRST=1` | 238.7 | -0.6 % |
| F13 | turbo4 KV cache | 242.1 | +0.8 % |
| F14 | f16 KV cache | 67.1 | -72 % (does not fit one card) |
| F15 | SJ-KVaRN flush chunk 4 | 234.3 | -2.5 % |
| F16 | `--no-ub-auto` | 236.1 | -1.7 % |
| F17 | realtime priority | 233.7 | -2.7 % |
| F18 | `--poll 0` | 232.4 | -3.3 % |
| F19 | Quad, no drafting | 95.1 per request, 310 total | against 117 / 353 with drafting (E7) |
| F20 | Dual, draft window 32K growing on demand | 229.4 | -4.5 % against E5 |
| F21 | SJ-KVaRN tail 8192 | 235.1 | -0.9 % |
| F22 | `GGML_CUDA_Q4_QKNR_QWHT=1` | 236.3 | -0.4 % |
| F23 | one user on GPU1 instead of GPU0 | 241.4 | +1.7 % |

The first runs of F21 to F23 overlapped a video-rendering job on the same machine and came out 6
to 22 % slower; the table shows the reruns on a quiet machine. Since then the harness waits for an
idle CPU and GPU before each configuration and stores what it saw (`preflight` in `runs.jsonl`).

None beats the launcher's settings by more than the noise, so the launcher stays as it is. The
build's defaults for draft depth, vocabulary shortlist, n-gram relay, ubatch sizing, polling and
KV cache type are already the best choices for this model. A deeper chain (8) and the full
vocabulary for the drafter cost 7 to 9 %. An f16 KV cache does not fit one card at 150K, so the
server splits the model over both and output falls by 72 %.

## 6. Suite v2 and contexts above 400K tokens (group G)

Group G measures the launcher's final setups with suite v2: 23 tasks with automatic checks, 3
repetitions each (see METHODOLOGY.md). Suite v2 has more short answers than v1, so its mean speed is
lower; compare configurations within one suite only.

| Config | Users at once | Per request tok/s | Total tok/s | Checks passed |
|---|---|---|---|---|
| G0 build defaults, Single 150K | 1 | 203.5 | 168 | 68/69 |
| G1 launcher Single 150K | 1 | 214.6 | 175 | 66/69 |
| G7 launcher Single 150K + `cdepth` | 1 | 237.4 | 182 | 65/69 |
| G6 launcher Single 150K + `--spec-grammar-forced` | 1 | 209.7 | 171 | 66/69 |
| G2 launcher Dual 2 x 150K | 2 | 214.0 | 326 | 131/138 |
| G5 launcher Quad 4 x 200K | 4 | 100.8 | 258 | 262/276 |

Total = output tokens of each batch of simultaneous requests divided by the batch's wall time,
including prompt reading and the wait for the slowest request; with short answers that wait is a
large share, hence the gap to per-request speed.

**Checks.** Almost every failure is one task: `code_lru_ttl` asks for a full module plus a pytest
suite, and the model usually writes more than the 2,048-token limit, so the cut-off code fails the
syntax check (all of its failures end with `finish_reason = length`). This is a limit of the test,
kept so all runs stay comparable. Without it, Single and Dual pass 66 of 66 and 197 of 198 checks.
Quad mode loses a little: 258 of 264, with three wrong answers to the tank problem and two to the
puzzle, where the other modes miss at most one puzzle. The mode-biased MTP acceptance used by
default is not bit-exact, and with two requests per card the batches differ; this deserves a
larger test before drawing conclusions.

**Long context.** The ledger test hides 20 transactions in up to 490K tokens of filler and asks for
the total of each of 10 accounts (METHODOLOGY.md, section 4).

| Config | Prompt tokens | Prompt reading tok/s | Output tok/s | Totals correct |
|---|---|---|---|---|
| G0 defaults, 150K | 100,407 | 4,292 | 116 | 9/10 |
| G1 launcher, 150K | 100,407 | 4,297 | 157 | 9/10 |
| G3 Single 500K | 120,458 | 2,943 | 105 | 7/10 |
| G3 Single 500K | 250,816 | 1,938 | 88 | 10/10 |
| G3 Single 500K | 450,780 | 1,457 | 170 | 8/10 |
| G3 Single 500K | 491,509 | 1,401 | 88 | 10/10 |
| G4 Dual 2 x 500K, two requests at once | 451,364 / 450,780 | 1,418 / 1,413 | 86 / 122 | 10/10, 8/10 |

A 450K-token prompt takes about 5 minutes to read on one card; two of them on two cards take the
same time as one, so Dual mode doubles long-document throughput too. Accuracy does not fall with
depth: the misses (7 to 10 of 10) come from adding up the right transactions wrongly, at any depth,
not from losing them. Output speed at depth varies with how long the answer is (the 450K answer
was short and mostly copied numbers, which the drafter predicts well).

## 7. A 50K context for small tasks (group H)

Every suite v2 prompt is under 8K tokens, so a 150K context is mostly unused. Group H repeats the
launcher's setups with 51,200 tokens per slot.

| Setup | 150K (group G) | 50K (group H) |
|---|---|---|
| Single, per request | 214.6 | 213.9 |
| Single, prompt reading at 32K tokens | 4,136 (F0r) | 4,936 |
| Dual, 2 users: per request / total | 214.0 / 326 | 207.9 / 317 |
| Quad, 4 users: per request / total | 100.8 / 258 (200K) | 102.4 / 272 |
| 8 users (4 per card): per request / total | | 1.7 / 12 |

Output speed does not depend on the context size: decoding reads the same weights and the
attention over a few thousand tokens is cheap either way. Prompt reading is about 20 % faster
because the attention buffers are sized for the context. Four users at 50K are 5 % faster in total
than at 200K, still below Dual.

Eight users collapsed. With four model slots on each card only 5.6 GB of VRAM was left for working
buffers, the build shrank its batch sizes, and the server's CPU threads used 15 of the 16 logical
cores. After 2 hours and 20 minutes it had finished 5 of 23 tasks at 1.3 to 2.7 tok/s per request,
and the run was stopped; the unfinished requests are recorded as errors. Do not run more than two
slots per card with this model.

**Verdict:** use 50K only if prompt reading speed matters (many short prompts, as in a batch job).
It does not raise output speed, and it does not make room for more useful slots.

## 8. Parameter tuning at 50K (group I)

Group I changes one setting at a time on top of Single 50K, with suite v2 and 2 repetitions. The
reference and the four best candidates were then run again with 3 repetitions; the table shows the
3-repetition runs where they exist. The two runs of the reference differ by 7 % (205 and 220), so
only large differences count.

| Config | Change | tok/s | vs I0 | Checks |
|---|---|---|---|---|
| I0 | reference (3 reps) | 219.6 | | 66/69 |
| I10 | draft depth policy `cdepth` (3 reps) | 238.3 | +8.5 % | 65/69 |
| I7 | draft depth max 4 (3 reps) | 222.2 | +1.2 % | 67/69 |
| I1 | f16 KV cache, fits one card at 50K (3 reps) | 219.6 | 0 %, prompt reading -11 % | 67/69 |
| I4 | `--spec-chain 4` (3 reps) | 218.0 | -0.7 % | 67/69 |
| I2 | q8_0 KV cache | 222.1 | +1.1 % | 44/46 |
| I3 | turbo4 KV cache | 221.4 | +0.8 % | 45/46 |
| I13 | `LLAMA_MTP_PIPELINE=1` | 221.3 | +0.8 % | 44/46 |
| I9 | adaptive depth floor 2 | 217.5 | -1.0 % | 44/46 |
| I15 | `--spec-grammar-forced` | 215.4 | -1.9 % | 44/46 |
| I12 | `--no-ub-auto` | 215.0 | -2.1 % | 44/46 |
| I6 | `--spec-chain 0` (build default) | 213.7 | -2.7 % | 44/46 |
| I5 | `--spec-chain 8` | 200.7 | -8.6 % | 44/46 |
| I14 | drafter over the full vocabulary | 198.1 | -9.8 % | 44/46 |
| I8 | draft depth max 10 | 191.6 | -12.8 % | 44/46 |
| I11 | no speculative decoding | 132.5 | -40 % | 43/46 |

## 9. The `cdepth` draft policy

The adaptive MTP drafter chooses how many tokens to draft (between 3 and 6 here) before each
verification pass. The default policy (`streak`) sets the depth from the recent run of accepted
drafts; `cdepth` decides token by token from the drafter's confidence, with a built-in table of
stop thresholds (help text: "per-token confidence rule ... (lossless)"). Its acceptance rate is
lower (52 % against 72 %), yet on predictable text it produces more tokens per second.

Confirmed at 150K (G7 against a fresh G1 run): **237.4 against 214.6 tok/s, +10.6 %**, with the same
checks passed. Per task (50K, I10 against I0) it depends on how predictable the text is:

| Faster with cdepth | | Slower with cdepth | |
|---|---|---|---|
| tool call | +57 % | story | -25 % |
| classify reviews as CSV | +36 % | answer in Spanish | -21 % |
| JSON extraction | +32 % | business email | -12 % |
| invoice to JSON schema | +31 % | translation to Chinese | -5 % |
| code copy-edit | +24 % | multi-turn chat | -4 % |
| refactor to async/await | +20 % | | |

Suite v1 (group F, F1) has more prose and showed no gain (-0.9 %). Use `-DraftPolicy cdepth` for
coding, agents, tool use and structured output; keep the default for writing and chat.

## 10. CPU use and a usable desktop (group J)

While the server works, can the machine still be used? Group J measures each configuration's CPU
use next to its speed. Once a second the harness records the CPU time of the server process, the
whole machine's CPU load, and how long a fixed 5 ms piece of Python work takes in a
normal-priority process, as a stand-in for desktop responsiveness (1.00 = as fast as on an idle
machine). Suite v1, 3 repetitions, Single 150K unless noted.

| Config | Change | tok/s | Server CPU, cores | Machine CPU | Probe slowdown, median / p95 |
|---|---|---|---|---|---|
| J0 | launcher: 8 threads, poll 50, high priority | 240.6 | 1.01 | 10.5 % | 1.04 / 1.39 |
| J1 | normal priority | 232.8 | 1.00 | 8.7 % | 1.00 / 2.16 |
| J2 | no busy polling | 238.1 | 1.00 | 9.2 % | 1.06 / 1.53 |
| J3 | no polling, normal priority | 229.3 | 1.00 | 9.0 % | 1.01 / 2.14 |
| J4 | 4 threads, no polling, normal priority | 235.7 | 1.00 | 8.7 % | 1.01 / 1.15 |
| J5 | 2 threads, no polling, normal priority | 235.5 | 1.01 | 8.9 % | 1.01 / 1.15 |
| J6 | 2 threads, no polling, low priority | 237.3 | 1.00 | 8.5 % | 1.01 / 1.25 |
| J7 | 1 thread, no polling, low priority | 233.1 | 1.01 | 8.9 % | 1.03 / 1.67 |
| J8 | J6 pinned to logical CPUs 12-15 | 235.9 | 1.01 | 8.7 % | 1.00 / 1.63 |
| J9 | launcher Dual, 2 users | 236.0 (395 total) | 1.93 | 15.2 % | 1.01 / 1.15 |
| J10 | Dual, 2 threads, no polling, low priority | 233.7 (387 total) | 1.93 | 14.9 % | 1.12 / 2.17 |

With every layer on the GPU, one model copy keeps about one CPU core busy, whatever the thread
count, polling or priority. The machine stays at
about 10 % CPU and the probe is not slowed down. The thread and priority settings change the speed
by 1 to 4 %, within noise. The launcher's `-Background` switch (J6 settings: 2 threads, no polling,
below-normal priority) costs about 1 % and guarantees that desktop programs win the CPU, but it
cannot make a difference the measurement does not show.

The lag felt while the server works comes from elsewhere:

* **The GPU.** In this machine both cards drive a monitor. A card running at full load renders
  its desktop late. In Single mode `-Gpu 1` (or `-Gpu 0`) puts the model on one card and leaves the
  other card, and the monitor on it, free. Both cards measured the same speed (F23).
* **Too many slots.** The 100 % CPU seen during this study came from the 8-slot run (H4), which used
  15 cores. Do not run more than two slots per card.
* **Other programs.** A video-rendering job on the same machine slowed the benchmark by up to 50 %
  while it ran (section 5); the reverse holds too.

## 11. Image input (group K)

The model can read images with its vision projector, a separate 0.9 GB file
(`mmproj-Qwen4-35B-A3B-BF16.gguf`, `scripts/Get-Models.ps1 -WithVision`, launcher `-Vision`). Group K
loads it next to the `cdepth` settings and runs suite v2 plus five generated images with known
answers (`bench/vision.py`: shapes and a label, a bar chart, a receipt, counting dots, a table
lookup), 3 repetitions each.

| Config | Users at once | Per request tok/s | Total tok/s | Text checks | Image checks |
|---|---|---|---|---|---|
| G7 Single 150K + cdepth, no vision | 1 | 237.4 | | 65/69 | |
| K1 Single 150K + cdepth + vision | 1 | 246.3 | | 65/69 | 15/15 |
| K3 Dual 2 x 150K + cdepth, no vision | 2 | 229.2 | 458 | 133/138 | |
| K2 Dual 2 x 150K + cdepth + vision | 2 | 241.2 | 482 | 133/138 | 15/15 |

Loading the projector costs nothing on text: the differences are within noise, and two
140K-token ledger requests at once still fit and got 10/10 totals right with it loaded. The build
keeps the projector out of VRAM between images (`--mmproj-dynamic`, on by default, log:
"0 MiB idle vision VRAM on text turns") and borrows about 1.1 GB only while it encodes an image.
The price is latency: each image is about 340 prompt tokens and takes 1.3 to 1.9 s to read, of which
about 0.9 s is moving the projector onto the GPU. `--no-mmproj-dynamic` would keep it resident and
save that time at the cost of about 1.1 GB per card; it was not measured.

The image checks are strict on content but not on form: two answers first counted as wrong read
the label correctly as "twin, then the number 42" and "TWIN42"; the check was loosened and the saved
answers scored again. With that, all 30 image answers were right in both modes, and five more sent
to the launcher's server afterwards were right as well.

## 12. Power and efficiency

![Efficiency](../results/report/07_efficiency.png)

With one user (F0) the active card averages about 300 W and the idle one 28 W, and the active card
reports only 60 to 70 % utilisation: a single stream of a 3B-active model does not saturate a 3090.
Speculative decoding raises efficiency along with speed: 0.73 tokens per joule with the drafter
(A1) against 0.46 without (A6), because power barely changes (314 W against 283 W for both cards)
while output nearly doubles. Splitting one user over both cards is the least efficient choice:
0.26 tokens per joule (A4, tensor split), with both cards drawing power for half the speed.

## Recommended settings

| Need | Command |
|---|---|
| Everyday, one or two clients, or a batch queue | `.\Start-Server.ps1 -Context 150k -Mode Dual` |
| Fastest single answers | `.\Start-Server.ps1 -Context 150k -Mode Single` |
| Long documents | `.\Start-Server.ps1 -Context 320k -Mode Single` or `-Context 500k -Mode Dual` |
| More than two clients that must not wait | `.\Start-Server.ps1 -Context 150k -Mode Quad` |
| Coding, agents, tool calls, JSON | add `-DraftPolicy cdepth` (about +10 %) |
| Requests with images | add `-Vision` (no cost on text, about 1.5 s per image) |
| Keep working on the machine (one user) | `.\Start-Server.ps1 -Context 150k -Gpu 1 -Background` |
| Many short prompts, prompt reading matters | `.\Start-Server.ps1 -Context 50k -Mode Dual` (prompts up to 50K tokens) |
