"""
Every server configuration of the study, grouped as in the README.

A config is a dict:
  name        unique id; results are keyed on it (latest run wins in the report)
  group       A..G (see GROUPS)
  desc        one line shown in logs and the report
  args        llama-server arguments appended to the base arguments of bench/sweep.py; a flag given
              here overrides the same flag in the base (llama.cpp keeps the last value)
  env         extra environment variables for the server process
  suite       'v1' (7 tasks, groups A-F) or 'v2' (23 tasks with checks, group G)
  suite_conc  concurrency levels at which the whole suite runs (default [1]); [] skips the suite
  depths      v1 needle tests: approximate prompt sizes in tokens (1 user)
  long        v2 long-context tests: list of dicts {kind: 'ledger', tokens: N, conc: 1 or 2}

Base arguments (bench/sweep.py, applied to every config):
  -m MODEL --ple PLE -fa on -ctk sjkvarn4 -ctv sjkvarn4 -t <threads> --prio 2 --metrics
  --no-cache-disk --cache-ram 0         (no prompt cache: every request is measured cold)
  LLAMA_PLE_RESIDENT=1                  (N-gram table pinned in RAM)
"""

GROUPS = {
    'A': 'Parameters (1 user, 150K)',
    'B': 'Context size (1 user)',
    'C': 'Multi-user',
    'D': 'DFlash 2 drafter',
    'E': 'Follow-ups',
    'F': 'Remaining llamAmpere options',
    'G': 'Final setups, suite v2 and 400K+ context',
    'H': '50K context for small tasks',
    'I': 'Parameter tuning at 50K',
    'J': 'Low CPU impact (keep the PC usable while serving)',
    'K': 'Vision projector (image input)',
}


def configs(cfg):
    dflash = cfg.get('dflash') or ''
    C = []

    def add(name, group, desc, args, **kw):
        C.append(dict(name=name, group=group, desc=desc, args=list(args), env=kw.pop('env', {}),
                      suite=kw.pop('suite', 'v1'), **kw))

    one150 = ['-c', '153600', '-np', '1']

    # ---- A: one user at 150K. One variable changed at a time against A1. -------------------------
    add('A1_baseline', 'A', '1 GPU (auto), PLE in RAM, MTP adaptive, sjkvarn4 KV', one150, depths=[32000, 100000, 145000])
    add('A2_ple_disk', 'A', 'PLE table streamed from disk (default of the build)', one150,
        env={'LLAMA_PLE_RESIDENT': '0'}, depths=[32000])
    add('A3_split_layer', 'A', 'layer split across both 3090s (LLAMA_ONEGPU_AUTO=0)', one150 + ['-sm', 'layer'],
        env={'LLAMA_ONEGPU_AUTO': '0'}, depths=[32000, 100000])
    add('A4_split_tensor', 'A', 'tensor parallel across both 3090s (-sm tensor)', one150 + ['-sm', 'tensor'],
        depths=[32000, 100000])
    add('A5_split_row', 'A', 'row split across both 3090s (-sm row)', one150 + ['-sm', 'row'], depths=[32000])
    add('A6_spec_off', 'A', 'no speculative decoding (--spec-type none)', one150 + ['--spec-type', 'none'], depths=[32000])
    add('A7_spec_nmax6', 'A', 'MTP adaptive, draft depth max 6', one150 + ['--spec-draft-n-max', '6'], depths=[32000])
    add('A8_spec_exact', 'A', 'MTP with exact (lossless) acceptance (--no-spec-mb-mtp)', one150 + ['--no-spec-mb-mtp'],
        depths=[32000])
    add('A9_threads16', 'A', '16 threads (with hyperthreads)', one150 + ['-t', '16'], depths=[])
    add('A10_kv_q8', 'A', 'q8_0 KV cache (higher KV precision)', one150 + ['-ctk', 'q8_0', '-ctv', 'q8_0'],
        depths=[32000, 100000])
    add('A11_poll100', 'A', 'busy-poll 100 (lower wake-up latency)', one150 + ['--poll', '100'], depths=[])
    add('A12_spec_chain', 'A', 'chained MTP drafting (--spec-chain 6)', one150 + ['--spec-chain', '6'], depths=[])

    # ---- B: context presets, one user, build defaults. -----------------------------------------
    add('B250_single', 'B', '250K context, 1 user', ['-c', '256000', '-np', '1'], depths=[32000, 100000, 200000, 250000])
    add('B320_single', 'B', '320K context, 1 user', ['-c', '327680', '-np', '1'], depths=[32000, 100000, 200000, 320000])
    add('B500_single', 'B', '500K context, 1 user (one-card max)', ['-c', '500224', '-np', '1'],
        depths=[32000, 100000, 250000, 490000])
    add('B500_split_layer', 'B', '500K context, layer split over 2 GPUs', ['-c', '500224', '-np', '1', '-sm', 'layer'],
        env={'LLAMA_ONEGPU_AUTO': '0'}, depths=[32000, 250000, 490000])

    # ---- D: DFlash 2 companion drafter. ---------------------------------------------------------
    add('D1_dflash2_150k', 'D', 'DFlash 2 companion drafter (exact sampling), 150K',
        one150 + ['-md', dflash, '--spec-type', 'draft-dflash'], depths=[32000, 100000])
    add('D2_dflash2_320k', 'D', 'DFlash 2 companion drafter, 320K (above MTP ctx max 163840)',
        ['-c', '327680', '-np', '1', '-md', dflash, '--spec-type', 'draft-dflash'], depths=[32000, 200000])

    # ---- C: several users. Replica mode = one full model + KV per GPU. --------------------------
    add('C_dual_150k', 'C', '2 replicas (1 per GPU), 2 x 150K',
        ['-c', '0', '-np', '2', '--slot-ctx', '153600,153600', '--replicas', '2'], suite_conc=[1, 2], depths=[32000])
    add('C_dual_500k', 'C', '2 replicas (1 per GPU), 2 x 500K',
        ['-c', '0', '-np', '2', '--slot-ctx', '500224,500224', '--replicas', '2'], suite_conc=[2], depths=[100000])
    add('C_quad_200k', 'C', '4 slots, 2 per GPU, 4 x 200K',
        ['-c', '0', '-np', '4', '--slot-ctx', '204800,204800,204800,204800', '--replicas', '2'], suite_conc=[2, 4], depths=[])
    add('C_quad_1p3', 'C', 'asymmetric 1x1M-class + 3x300K (README recipe, scaled to 500K)',
        ['-c', '0', '-np', '4', '--slot-ctx', '500224,307200,307200,307200', '--replicas', '2'], suite_conc=[4], depths=[])

    # ---- E: follow-ups on what A-D found. -------------------------------------------------------
    w500 = ['-c', '500224', '-np', '1']
    add('E1_500k_win_full', 'E', '500K, MTP draft window 0 (full attention)', w500 + ['--spec-draft-window', '0'],
        suite_conc=[], depths=[200000, 250000, 320000])
    add('E2_500k_win32k', 'E', '500K, MTP draft window 32768', w500 + ['--spec-draft-window', '32768'],
        suite_conc=[], depths=[200000, 250000, 320000])
    add('E3_500k_spec_off', 'E', '500K, no speculative decoding', w500 + ['--spec-type', 'none'],
        suite_conc=[], depths=[200000, 250000, 320000])
    add('E4_150k_combo', 'E', '150K, spec-chain 6 + draft n-max 6 + 16 threads',
        one150 + ['--spec-chain', '6', '--spec-draft-n-max', '6', '-t', '16'], depths=[32000])
    add('E5_dual_combo', 'E', '2 replicas x 150K + spec-chain 6 + 16 threads',
        ['-c', '0', '-np', '2', '--slot-ctx', '153600,153600', '--replicas', '2', '--spec-chain', '6', '-t', '16'],
        suite_conc=[2], depths=[])
    add('E6_dual500_final', 'E', 'launcher final: 2 x 500K, draft window 0, spec-chain 6',
        ['-c', '0', '-np', '2', '--slot-ctx', '500224,500224', '--replicas', '2', '--spec-draft-window', '0',
         '--spec-chain', '6'], suite_conc=[2], depths=[250000])
    add('E7_quad200_win0', 'E', '4 x 200K, draft window 0, spec-chain 6',
        ['-c', '0', '-np', '4', '--slot-ctx', '204800,204800,204800,204800', '--replicas', '2',
         '--spec-draft-window', '0', '--spec-chain', '6'], suite_conc=[4], depths=[180000])

    # ---- F: every remaining speed-related option, one at a time on top of the launcher setup. ----
    F_BASE = one150 + ['--spec-chain', '6', '--spec-draft-window', '0']
    FD = [32000]

    def f(name, desc, extra=(), base=F_BASE, **kw):
        kw.setdefault('depths', [])
        add(name, 'F', desc, list(base) + list(extra), **kw)

    f('F0_launcher_ref', 'reference: launcher 1-user setup (spec-chain 6, full draft window)', depths=FD)
    # cdepth is refused unless the adaptive MTP drafter is named explicitly (the build picks it
    # automatically otherwise, but the option check runs before that).
    f('F1_depth_cdepth', 'draft depth policy cdepth (per-token confidence) instead of streak',
      ['--spec-type', 'draft-mtp-adaptive', '--spec-depth-policy', 'cdepth'])
    f('F2_nmin_adapt2', 'adaptive draft depth floor 2 (default 3)', ['--spec-draft-n-min-adaptive', '2'])
    f('F3_nmin_adapt4', 'adaptive draft depth floor 4 (default 3)', ['--spec-draft-n-min-adaptive', '4'])
    f('F4_chain8', 'chained MTP drafting depth 8', ['--spec-chain', '8'])
    f('F5_chain4', 'chained MTP drafting depth 4', ['--spec-chain', '4'])
    f('F6_no_hybrid_ngram', 'hybrid 4-gram prompt-lookup relay off (default on)', ['--no-spec-hybrid-ngram'])
    f('F7_copy_tail8', 'copy mode: append up to 8 prompt-lookup tokens after the MTP block', ['--spec-copy-tail', '8'])
    f('F8_vocab_full', 'MTP drafter scores the full vocabulary (no shortlist)', ['--spec-draft-vocab-map', 'none'])
    f('F9_draft_probabilistic', 'probabilistic draft sampling + rejection verify (default greedy)',
      ['--spec-draft-sampling', 'probabilistic'])
    f('F10_mtp_plus_ngram', 'MTP adaptive drafter combined with ngram-mod drafter', ['--spec-type', 'draft-mtp-adaptive,ngram-mod'])
    f('F11_mtp_pipeline', 'LLAMA_MTP_PIPELINE=1 (opt-in pipelined MTP device feedback)', env={'LLAMA_MTP_PIPELINE': '1'})
    f('F12_ai4_token_first', 'GGML_CUDA_AI4_ID_TOKEN_FIRST=1 (opt-in shared expert activation quantize)',
      env={'GGML_CUDA_AI4_ID_TOKEN_FIRST': '1'})
    f('F13_kv_turbo4', 'KV cache turbo4 (tq4_0) instead of sjkvarn4', ['-ctk', 'turbo4', '-ctv', 'turbo4'], depths=FD)
    f('F14_kv_f16', 'KV cache f16 (unquantized)', ['-ctk', 'f16', '-ctv', 'f16'], depths=FD)
    f('F15_sjkvarn_flush4', 'SJ-KVaRN: seal at most 4 groups per decode step (smoother tail flush)',
      ['--sjkvarn-flush-chunk', '4'], depths=FD)
    f('F16_no_ub_auto', 'fixed preset ubatch instead of the dynamic ub ladder (--no-ub-auto)', ['--no-ub-auto'], depths=FD)
    f('F17_prio_realtime', 'process priority realtime (--prio 3)', ['--prio', '3'])
    f('F18_poll0', 'no busy polling (--poll 0)', ['--poll', '0'])
    f('F19_quad_spec_off', '4 x 200K, speculative decoding off (does drafting still pay at 2 slots/GPU?)',
      ['--spec-type', 'none'], base=['-c', '0', '-np', '4', '--slot-ctx', '204800,204800,204800,204800', '--replicas', '2'],
      suite_conc=[4])
    f('F20_dual_window_loan', '2 x 150K, draft window 32K that may grow to the whole context while VRAM is free',
      ['--spec-draft-window', '32768', '--spec-draft-window-max', '-1'],
      base=['-c', '0', '-np', '2', '--slot-ctx', '153600,153600', '--replicas', '2', '--spec-chain', '6'], suite_conc=[2])
    f('F21_sjkvarn_tail8k', 'SJ-KVaRN: keep the newest 8192 positions unsealed (default 4096)',
      ['--sjkvarn-tail', '8192', '--sjkvarn-tail-max', '8192'], depths=FD)
    f('F22_qknr_qwht', 'GGML_CUDA_Q4_QKNR_QWHT=1 (opt-in fused WHT in the QK-norm + RoPE kernel)',
      env={'GGML_CUDA_Q4_QKNR_QWHT': '1'})
    # Telemetry showed GPU0 running at 85-96 C with clocks ~1600 MHz while GPU1 stays at 70-80 C
    # and ~1850 MHz under the same load (Dual runs). One-GPU mode always picks GPU0; this puts the
    # single user on the cooler card instead. Machine-specific: it depends on case airflow.
    f('F23_single_gpu1', 'launcher 1-user setup on the cooler GPU1 (CUDA_VISIBLE_DEVICES=1)',
      env={'CUDA_VISIBLE_DEVICES': '1'}, depths=FD)
    # Control: F0 again, run later and with this repository's harness (F0-F20 ran with the first
    # version of the harness). F1 and F21-F23 are compared against it.
    f('F0r_reference_rerun', 'control: same settings as F0, run again after F20', depths=FD)

    # ---- G: the launcher's final setups, measured with suite v2 (23 tasks + checks) and with
    #         long-context ledger tasks above 400K tokens. G0 is the untuned build default for contrast.
    tuned = ['--spec-chain', '6', '--spec-draft-window', '0']
    add('G0_default_150k', 'G', 'build defaults, 1 user, 150K (no tuning), suite v2', one150,
        suite='v2', long=[dict(kind='ledger', tokens=100000)])
    add('G1_single_150k', 'G', 'launcher Single 150K (tuned), suite v2', one150 + tuned,
        suite='v2', long=[dict(kind='ledger', tokens=100000)])
    add('G2_dual_150k', 'G', 'launcher Dual 2 x 150K (tuned), suite v2 at 1 and 2 users',
        ['-c', '0', '-np', '2', '--slot-ctx', '153600,153600', '--replicas', '2'] + tuned, suite='v2', suite_conc=[1, 2])
    add('G3_single_500k', 'G', 'launcher Single 500K (tuned): ledger at 120K, 250K, 450K and 490K tokens',
        w500 + tuned, suite='v2', suite_conc=[],
        long=[dict(kind='ledger', tokens=t) for t in (120000, 250000, 450000, 490000)])
    add('G4_dual_500k', 'G', 'launcher Dual 2 x 500K (tuned): two 450K ledger requests at once, one per GPU',
        ['-c', '0', '-np', '2', '--slot-ctx', '500224,500224', '--replicas', '2'] + tuned, suite='v2', suite_conc=[],
        long=[dict(kind='ledger', tokens=450000, conc=2)])
    add('G5_quad_200k', 'G', 'launcher Quad 4 x 200K (tuned), suite v2 at 4 users',
        ['-c', '0', '-np', '4', '--slot-ctx', '204800,204800,204800,204800', '--replicas', '2'] + tuned,
        suite='v2', suite_conc=[4])
    add('G6_single_150k_grammar', 'G', 'launcher Single 150K + --spec-grammar-forced (JSON schema / tool calls)',
        one150 + tuned + ['--spec-grammar-forced'], suite='v2')
    # Added after I10: the cdepth draft-depth policy was +8.5% on suite v2 at 50K (structured
    # output much faster, prose slower). Does it hold at 150K?
    add('G7_single_150k_cdepth', 'G', 'launcher Single 150K + draft depth policy cdepth, suite v2',
        one150 + tuned + ['--spec-type', 'draft-mtp-adaptive', '--spec-depth-policy', 'cdepth'], suite='v2')

    # ---- H: a 50K context for small tasks. Suite v2 prompts are all under 8K tokens. A small
    #         context makes the KV cache and attention buffers smaller: does it speed up prefill and
    #         output, and does the freed VRAM let more users share each card?
    #         Compare H1 with G1 (same settings at 150K), H2 with G2, H3 with G5.
    c50 = 51200
    add('H1_single_50k', 'H', 'Single 50K (tuned), suite v2 + 32K needle for prefill',
        ['-c', str(c50), '-np', '1'] + tuned, suite='v2', depths=[32000])
    add('H2_dual_50k', 'H', 'Dual 2 x 50K (tuned), suite v2 at 1 and 2 users',
        ['-c', '0', '-np', '2', '--slot-ctx', f'{c50},{c50}', '--replicas', '2'] + tuned, suite='v2', suite_conc=[1, 2])
    add('H3_quad_50k', 'H', 'Quad 4 x 50K (2 per GPU, tuned), suite v2 at 4 users',
        ['-c', '0', '-np', '4', '--slot-ctx', ','.join([str(c50)] * 4), '--replicas', '2'] + tuned,
        suite='v2', suite_conc=[4])
    add('H4_octo_50k', 'H', '8 x 50K (4 per GPU, tuned), suite v2 at 8 users',
        ['-c', '0', '-np', '8', '--slot-ctx', ','.join([str(c50)] * 8), '--replicas', '2'] + tuned,
        suite='v2', suite_conc=[8])

    # ---- I: parameter tuning at 50K, one change at a time on top of H1's settings, suite v2 with
    #         2 reps (run with --reps 2). At 50K some trade-offs differ from 150K: an f16 KV cache fits
    #         on one card, and the KV cache is a smaller share of each token's memory traffic.
    i_base = ['-c', str(c50), '-np', '1'] + tuned
    PD = [32000]  # prefill check for options that change the KV cache or batching

    def i(name, desc, extra=(), **kw):
        add(name, 'I', desc, i_base + list(extra), suite='v2', **kw)

    i('I0_50k_reference', 'reference: Single 50K, launcher settings', depths=PD)
    i('I1_50k_kv_f16', 'f16 KV cache (fits one card at 50K)', ['-ctk', 'f16', '-ctv', 'f16'], depths=PD)
    i('I2_50k_kv_q8', 'q8_0 KV cache', ['-ctk', 'q8_0', '-ctv', 'q8_0'], depths=PD)
    i('I3_50k_kv_turbo4', 'turbo4 KV cache', ['-ctk', 'turbo4', '-ctv', 'turbo4'], depths=PD)
    i('I4_50k_chain4', 'spec-chain 4', ['--spec-chain', '4'])
    i('I5_50k_chain8', 'spec-chain 8', ['--spec-chain', '8'])
    i('I6_50k_chain_off', 'spec-chain 0 (build default)', ['--spec-chain', '0'])
    i('I7_50k_nmax4', 'draft depth max 4', ['--spec-draft-n-max', '4'])
    i('I8_50k_nmax10', 'draft depth max 10', ['--spec-draft-n-max', '10'])
    i('I9_50k_nmin2', 'adaptive draft depth floor 2 (default 3)', ['--spec-draft-n-min-adaptive', '2'])
    i('I10_50k_cdepth', 'draft depth policy cdepth',
      ['--spec-type', 'draft-mtp-adaptive', '--spec-depth-policy', 'cdepth'])
    i('I11_50k_spec_off', 'no speculative decoding', ['--spec-type', 'none'])
    i('I12_50k_no_ub_auto', 'fixed ubatch (--no-ub-auto)', ['--no-ub-auto'], depths=PD)
    i('I13_50k_mtp_pipeline', 'LLAMA_MTP_PIPELINE=1', env={'LLAMA_MTP_PIPELINE': '1'})
    i('I14_50k_vocab_full', 'MTP drafter over the full vocabulary', ['--spec-draft-vocab-map', 'none'])
    i('I15_50k_grammar', '--spec-grammar-forced (JSON schema / tool calls)', ['--spec-grammar-forced'])

    # ---- J: low CPU impact. With every layer on the GPU the CPU threads mostly wait for the GPU,
    #         but by default they busy-poll (--poll 50) at high priority (--prio 2): one model copy
    #         keeps ~8 logical cores busy, two copies keep the whole CPU at 100% and the desktop
    #         crawls. Each config trades a little speed for CPU time; the harness records the cores
    #         the server uses and a desktop-responsiveness probe (see CpuMeter in sweep.py).
    #         Suite v1 with 3 reps, so J0 compares with F0/F0r.
    def j(name, desc, extra=(), base=F_BASE, **kw):
        kw.setdefault('depths', [])
        add(name, 'J', desc, list(base) + list(extra), **kw)

    eco = ['--poll', '0', '--prio', '0']
    dual150 = ['-c', '0', '-np', '2', '--slot-ctx', '153600,153600', '--replicas', '2'] + tuned
    j('J0_cpu_reference', 'reference: launcher Single 150K (8 threads, poll 50, high priority)', depths=FD)
    j('J1_prio_normal', 'normal priority (--prio 0)', ['--prio', '0'])
    j('J2_poll0', 'no busy polling (--poll 0), high priority', ['--poll', '0'])
    j('J3_poll0_prio0', 'no busy polling, normal priority', eco, depths=FD)
    j('J4_t4_eco', '4 threads, no busy polling, normal priority', ['-t', '4'] + eco, depths=FD)
    j('J5_t2_eco', '2 threads, no busy polling, normal priority', ['-t', '2'] + eco, depths=FD)
    j('J6_t2_eco_low', '2 threads, no busy polling, low priority', ['-t', '2', '--poll', '0', '--prio', '-1'], depths=FD)
    j('J7_t1_eco_low', '1 thread, no busy polling, low priority', ['-t', '1', '--poll', '0', '--prio', '-1'], depths=FD)
    # Pinned to the last 4 logical CPUs (2 physical cores on this 8-core / 16-thread Xeon).
    j('J8_t2_eco_low_pinned', '2 threads pinned to logical CPUs 12-15, no busy polling, low priority',
      ['-t', '2', '--poll', '0', '--prio', '-1', '-C', 'F000', '--cpu-strict', '1'], depths=FD)
    j('J9_dual_reference', 'reference: launcher Dual 2 x 150K at 2 users', base=dual150, suite_conc=[2])
    j('J10_dual_eco_low', 'Dual 2 x 150K, 2 threads per copy, no busy polling, low priority',
      ['-t', '2', '--poll', '0', '--prio', '-1'], base=dual150, suite_conc=[2])

    # ---- K: the vision projector (mmproj, 0.9 GB BF16). Does loading it cost text speed or context,
    #         and does it work with the launcher's drafting settings? 5 generated images with known
    #         answers (bench/vision.py) plus suite v2. Compare K1 with G7, K2 with G2.
    mmproj = cfg.get('mmproj') or ''
    cd = ['--spec-type', 'draft-mtp-adaptive', '--spec-depth-policy', 'cdepth']
    add('K1_single_150k_cdepth_vision', 'K', 'Single 150K + cdepth + vision projector, suite v2 + image tasks',
        one150 + tuned + cd + ['--mmproj', mmproj], suite='v2', vision=True)
    add('K2_dual_150k_cdepth_vision', 'K', 'Dual 2 x 150K + cdepth + vision projector, suite v2 at 2 users + image tasks',
        ['-c', '0', '-np', '2', '--slot-ctx', '153600,153600', '--replicas', '2'] + tuned + cd + ['--mmproj', mmproj],
        suite='v2', suite_conc=[2], vision=True, long=[dict(kind='ledger', tokens=140000, conc=2)])
    add('K3_dual_150k_cdepth', 'K', 'Dual 2 x 150K + cdepth, no vision (reference for K2)',
        ['-c', '0', '-np', '2', '--slot-ctx', '153600,153600', '--replicas', '2'] + tuned + cd,
        suite='v2', suite_conc=[2], long=[dict(kind='ledger', tokens=140000, conc=2)])
    return C
