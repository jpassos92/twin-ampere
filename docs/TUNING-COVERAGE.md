# Tuning coverage: every llamAmpere option, and what happened to it

llamAmpere v0.9.0.5's `llama-server --help` lists about 400 options (`bench/corpus_help.txt`), and
its startup log reports 83 internal switches set through environment variables. This document goes
through all of them by area and says, for each one that could affect speed on this setup, whether
it was **measured** (with the configuration name in `bench/configs.py`), is **not applicable** to
this model and hardware, is **lossy** (changes answers, so excluded from a speed comparison), or
does **not affect throughput** (it changes features, logging, latency only, or memory placement that
is already optimal).

Speeds are single-user output tok/s, mean over the suite, unless noted. Reference values:
A1 (build defaults at 150K) = 228 tok/s; F0 (launcher settings at 150K) = 240.2 tok/s. Group I
repeats the drafting options at 50K with suite v2 (reference I0 = 219.6 tok/s). Differences within
about 2 % are noise. Full tables: [FINDINGS.md](FINDINGS.md).

## Measured

| Area | Option | Config | Result |
|---|---|---|---|
| GPU placement | one GPU (build's automatic choice) | A1 | 228, the best |
| | `-sm layer` / `-sm tensor` / `-sm row` | A3 / A4 / A5 | 62 / 115 / does not load |
| | `CUDA_VISIBLE_DEVICES=1` (the other card) | F23 | +1.7 %, noise; offered as `-Gpu` |
| | `--replicas 2`, `-np`, `--slot-ctx` (Dual, Quad, asymmetric) | C, E5-E7, G2, G4, G5, H2-H4 | Dual best total (~400); Quad lower; 8 slots collapse |
| Drafting | `--spec-type none` | A6, E3, F19, I11 | -40 to -43 % |
| | `--spec-type draft-dflash` with `-md` (DFlash 2) | D1, D2 | ~52 tok/s, much slower |
| | `--spec-type draft-mtp-adaptive,ngram-mod` | F10 | -0.7 % |
| | `--spec-chain` 0 / 4 / 6 / 8 | A12, F5, F4, I4-I6 | 6 best (+4 to 5 %); 8 -9 % |
| | `--spec-draft-n-max` 4 / 6 / 10 | I7, A7, I8 | 4: +1 %, 6: +4 % (A), 10: -13 % |
| | `--spec-draft-n-min-adaptive` 2 / 4 | F2, I9, F3 | -0.5 to -2.7 % |
| | `--spec-depth-policy cdepth` | F1, I10, G7 | +8.5 to +10.6 % on suite v2, -0.9 % on v1; offered as `-DraftPolicy cdepth` |
| | `--spec-draft-window` 0 / 32768 / growing | E1, E2, F20 | 0 removes the collapse past 250K; in the launcher |
| | `--no-spec-mb-mtp` (exact acceptance) | A8 | 0 % |
| | `--no-spec-hybrid-ngram` | F6 | -0.7 % |
| | `--spec-copy-tail 8` | F7 | -3.6 % |
| | `--spec-draft-vocab-map none` | F8, I14 | -7 to -10 % |
| | `--spec-draft-sampling probabilistic` | F9 | -2.3 % |
| | `--spec-grammar-forced` | G6, I15 | -2 %; same checks passed |
| | `LLAMA_MTP_PIPELINE=1` | F11, I13 | +0.4 to +0.8 % |
| KV cache | `-ctk/-ctv` sjkvarn4 / q8_0 / turbo4 / f16 | A1, A10, I2, F13, I3, F14, I1 | sjkvarn4 kept: q8_0 slows prompt reading 40 % at 150K; f16 does not fit one card at 150K (-72 %), at 50K same speed |
| | `--sjkvarn-flush-chunk 4` | F15 | -2.5 % |
| | `--sjkvarn-tail 8192` | F21 | -0.9 % |
| Context | `-c` 50K / 150K / 250K / 320K / 500K | H1, A1, B250, B320, B500 | same output speed; prompt reading falls with size |
| Batching | `--no-ub-auto` | F16, I12 | -1.7 to -2.1 % |
| CUDA kernels | `GGML_CUDA_AI4_ID_TOKEN_FIRST=1` | F12 | -0.6 % |
| | `GGML_CUDA_Q4_QKNR_QWHT=1` | F22 | -0.4 % |
| PLE table | `LLAMA_PLE_RESIDENT` 0 / 1 | A2, A1 | same once cached; 1 in the launcher |
| Vision | `--mmproj` (dynamic projector, the default) | K1, K2 | no effect on text speed; images 15/15 right; ~1.5 s per image |
| CPU | `-t` 1 / 2 / 4 / 8 / 16 | J7, J5, J4, J0, A9 | within noise; ~1 core used whatever the count |
| | `--poll` 0 / 50 / 100 | F18, J2, A1, A11 | within noise |
| | `--prio` -1 / 0 / 2 / 3 | J6, J1, F0, F17 | within noise |
| | `-C` mask + `--cpu-strict 1` | J8 | within noise |

## Not applicable to this setup

| Option(s) | Why |
|---|---|
| `-cmoe`, `-ncmoe`, `--moe-prefetch`, `--moe-arena`, `--moe-profile`, `--moe-cpu-split`, `--moe-cpu-share`, `--moe-cache*` (10 options), `--moe-keep-map`, `--spec-moe-keep`, `-ncffn`, `LLAMA_MOE_COPY_DENSE` | Keep some experts in system RAM and stream them. Here every expert fits in VRAM (`-ngl` all), so there is nothing to offload, cache or prefetch. |
| `--preset` (`16qwen4`, `12qwen4`, `10qwen4`, `8qwen4`, `*dense`, `*ink`), `--card-drafter` | Card profiles for 8 to 16 GB GPUs or other models. The Qwen4 presets exist only for smaller cards; on a 24 GB card the defaults already place everything on the GPU. |
| `--spec-type draft-eagle3`, `draft-dspark`, `--spec-dspark-window*`, `--spec-copy-first`, `--spec-copy-json`, `--dflash-defer-injection` | Need an EAGLE3 or DSpark drafter, or a DFlash/DSpark drafter for copy-first. None exists for Qwen4 except DFlash 2 (tested in group D). |
| `--spec-draft-*` CPU, thread, priority, device and `-ngld` options, `-cd`, `-ubd`, `-ctkd`, `-ctvd`, `--spec-draft-sjkvarn` | Settings of a separate draft model. The MTP drafter is part of the main model and inherits its settings automatically (log: "inherit the trunk's SJ-KVaRN body"). |
| `--mmproj-host-weights`, `--mmproj-vram-swap`, `--no-mmproj-offload`, `--image-*`, `--video-*`, `--mtmd-batch-max-tokens` | Vision tuning. Only `--mmproj` with its defaults was measured (group K, below); these change image handling, not text speed. |
| `--rope-*`, `--yarn-*` | Context extension. 500K is within the model's trained window; no scaling needed. |
| `--lora*`, `--control-vector*` | Adapters; none used. |
| `--rpc`, `--numa` | Multi-machine and multi-socket CPU inference. |
| `--kv-tier`, `--kv-gpu-tokens`, `--kv-stream-*` | Spill KV cells to host RAM when they do not fit. The log confirms every KV cell stays on the GPU at every tested context ("QSA KV keeps every cell on the GPU"). |
| `-sm row` | Measured (A5) but does not load: "device CUDA0 does not support split buffers" in this build. |
| `--heat-gate` | Pauses prompt processing between chunks above a temperature. It protects the card but cannot raise speed: the GPU already lowers its own clock when hot (see F23 and the thermal note in FINDINGS). |
| `--embedding`, `--rerank`, `--pooling`, TTS and FIM presets | Other server modes. |

## Lossy: changes answers, not used

| Option(s) | What it does |
|---|---|
| `--moe-skip`, `--moe-skip-budget`, `--moe-skip-rank-floor` | Skips light experts (help text: "LOSSY, changes answers"). Also only for experts outside VRAM. |
| `--spec-mb-kappa`, `--spec-mb-alpha`, `--spec-mb-pos-weight`, `--spec-mb-no-consec` | Loosen the mb-MTP acceptance rule further. The default mb-MTP mode was compared with exact acceptance (A8: 227 vs 228 tok/s, no gain to trade quality for). |
| `--attn-sparse` | "EXPERIMENTAL, lossy" sparse-attention quality probe. |
| `GGML_CUDA_AI5_VERIFY_W2` | The build log says "about -10% vs baseline and not output-identical". |
| `--spec-synth-len`, `--spec-synth-rates` | "benchmarking only": fake acceptance rates. |

## No effect on throughput (features, latency, logging)

| Option(s) | Note |
|---|---|
| Sampling (`--temp`, `--top-*`, `--min-p`, `--dry-*`, `--mirostat*`, penalties, `--samplers`) | Set per request; the study uses the model card's values for every run. |
| Prompt cache (`--cache-ram`, `--cache-disk*`, `--cache-reuse`, `--cache-prompt`, `--ctx-checkpoints`, `--cache-idle-slots`, `--slot-*` cache keys) | Speeds up repeated prompts. Deliberately off in the sweep so every request is measured cold; the launcher keeps it on (it can only help). |
| `--warm-prefill`, `--keep-warm`, `--sleep-idle-seconds` | Lower time to first token between chat turns; do not change tok/s. The launcher sets `--keep-warm 120` in Single mode. |
| Logging, metrics, HTTP, CORS, SSL, API key, web UI, MCP/tools, reasoning format and budget options | Interface features. |
| `-b`, `-ub` (fixed) | Prompt batch sizes. The build sizes them with a dynamic ladder (`--ub-auto`); turning that off is F16. |
| `-tb`, `--prio-batch`, `--poll-batch`, `-Cb` | Batch (prompt) variants of the CPU options measured in group J; prompt reading at 32K was the same with 1 to 8 threads (J0, J4-J8). |

## Environment switches reported by the server

The startup log lists 83 internal switches. 79 are on by default (the author's validated fast
paths). The other 4 are gated off:

| Switch | Result |
|---|---|
| `GGML_CUDA_AI4_ID_TOKEN_FIRST` | measured, F12 |
| `GGML_CUDA_Q4_QKNR_QWHT` | measured, F22 |
| `GGML_CUDA_AI5_VERIFY_W2` | lossy, see above |
| `LLAMA_MOE_COPY_DENSE` | not applicable (experts on CPU only) |

Two more opt-in variables are documented in the help text: `LLAMA_MTP_PIPELINE` (measured, F11)
and `LLAMA_PLE_RESIDENT` (measured, A2; on in the launcher).
