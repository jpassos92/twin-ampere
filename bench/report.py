"""
Builds the report from the raw results: plots, a markdown summary, and JSON datasets.

Input  (results_dir from config.json, default results/):
  requests.csv        one row per request (bench/sweep.py)
  runs.jsonl          one record per server configuration run
  telemetry/*.csv     nvidia-smi samples per run
  queue.csv           optional, from bench/queue_test.py
Output (results/report/):
  01..10_*.png        plots used in the README
  summary.md          every table behind the plots
  data/*.json         the same tables as {rows, meta} for the interactive report page

Rules
  * Only the latest run of each config counts (a config re-run replaces the earlier one).
  * Requests that returned an HTTP error are excluded from speeds and listed under "Errors".
  * single-user speed = mean of the server's predicted_per_second over all suite requests at
    concurrency 1. It excludes prompt processing and queueing.
  * aggregate speed = all generated tokens of a batch / wall-clock time from the first request
    sent to the last answer, averaged over batches.

  python bench/report.py
"""
import json
import math
import os

import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import settings  # noqa: E402
from configs import GROUPS  # noqa: E402

RES = settings.load()['results_dir']
OUT = os.path.join(RES, 'report')
DATA = os.path.join(OUT, 'data')
os.makedirs(DATA, exist_ok=True)

LABELS = {
    'A1_baseline': 'Baseline: 1 GPU, 150K', 'A2_ple_disk': 'PLE table on disk', 'A3_split_layer': 'Layer split, 2 GPUs',
    'A4_split_tensor': 'Tensor split, 2 GPUs', 'A5_split_row': 'Row split, 2 GPUs', 'A6_spec_off': 'No speculative decoding',
    'A7_spec_nmax6': 'Draft depth max 6', 'A8_spec_exact': 'Exact draft acceptance', 'A9_threads16': '16 CPU threads',
    'A10_kv_q8': 'q8_0 KV cache', 'A11_poll100': 'Busy-poll 100', 'A12_spec_chain': 'Spec-chain 6',
    'B250_single': '250K context', 'B320_single': '320K context', 'B500_single': '500K context',
    'B500_split_layer': '500K, layer split', 'D1_dflash2_150k': 'DFlash 2 drafter, 150K',
    'D2_dflash2_320k': 'DFlash 2 drafter, 320K', 'C_dual_150k': 'Dual 2 x 150K', 'C_dual_500k': 'Dual 2 x 500K',
    'C_quad_200k': 'Quad 4 x 200K', 'C_quad_1p3': 'Quad 500K + 3 x 300K', 'E1_500k_win_full': '500K, draft window full',
    'E2_500k_win32k': '500K, draft window 32K', 'E3_500k_spec_off': '500K, no speculation',
    'E4_150k_combo': 'Chain 6 + depth 6 + 16 threads', 'E5_dual_combo': 'Dual 2 x 150K + chain 6',
    'E6_dual500_final': 'Dual 2 x 500K, launcher', 'E7_quad200_win0': 'Quad 4 x 200K, full window + chain 6',
    'F0_launcher_ref': 'F reference (launcher Single)', 'F1_depth_cdepth': 'Depth policy cdepth',
    'F2_nmin_adapt2': 'Adaptive depth floor 2', 'F3_nmin_adapt4': 'Adaptive depth floor 4', 'F4_chain8': 'Spec-chain 8',
    'F5_chain4': 'Spec-chain 4', 'F6_no_hybrid_ngram': 'No hybrid n-gram relay', 'F7_copy_tail8': 'Copy tail 8',
    'F8_vocab_full': 'Full draft vocabulary', 'F9_draft_probabilistic': 'Probabilistic drafting',
    'F10_mtp_plus_ngram': 'MTP + ngram-mod drafters', 'F11_mtp_pipeline': 'MTP pipeline (env)',
    'F12_ai4_token_first': 'AI4 token-first (env)', 'F13_kv_turbo4': 'turbo4 KV cache', 'F14_kv_f16': 'f16 KV cache',
    'F15_sjkvarn_flush4': 'SJ-KVaRN flush chunk 4', 'F16_no_ub_auto': 'No ubatch ladder', 'F17_prio_realtime': 'Realtime priority',
    'F18_poll0': 'No busy polling', 'F19_quad_spec_off': 'Quad 4 x 200K, no speculation',
    'F20_dual_window_loan': 'Dual, 32K window + loan',
    'G0_default_150k': 'Build defaults, 150K', 'G1_single_150k': 'Launcher Single 150K',
    'G2_dual_150k': 'Launcher Dual 2 x 150K', 'G3_single_500k': 'Launcher Single 500K',
    'G4_dual_500k': 'Launcher Dual 2 x 500K', 'G5_quad_200k': 'Launcher Quad 4 x 200K',
    'F21_sjkvarn_tail8k': 'SJ-KVaRN tail 8192', 'F22_qknr_qwht': 'QKNR QWHT kernel (env)',
    'F23_single_gpu1': 'Single on the cooler GPU1', 'F0r_reference_rerun': 'F reference, rerun (control)',
    'H1_single_50k': 'Single 50K', 'H2_dual_50k': 'Dual 2 x 50K', 'H3_quad_50k': 'Quad 4 x 50K',
    'H4_octo_50k': '8 x 50K (4 per GPU)',
    'I0_50k_reference': '50K reference', 'I1_50k_kv_f16': '50K f16 KV', 'I2_50k_kv_q8': '50K q8_0 KV',
    'I3_50k_kv_turbo4': '50K turbo4 KV', 'I4_50k_chain4': '50K chain 4', 'I5_50k_chain8': '50K chain 8',
    'I6_50k_chain_off': '50K chain off', 'I7_50k_nmax4': '50K draft max 4', 'I8_50k_nmax10': '50K draft max 10',
    'I9_50k_nmin2': '50K depth floor 2', 'I10_50k_cdepth': '50K cdepth', 'I11_50k_spec_off': '50K no speculation',
    'I12_50k_no_ub_auto': '50K fixed ubatch', 'I13_50k_mtp_pipeline': '50K MTP pipeline',
    'I14_50k_vocab_full': '50K full draft vocabulary', 'I15_50k_grammar': '50K grammar-forced drafts', 'G6_single_150k_grammar': 'Single 150K + grammar-forced drafts',
    'G7_single_150k_cdepth': 'Single 150K + cdepth',
    'J0_cpu_reference': 'CPU ref: 8 thr, poll 50, high prio', 'J1_prio_normal': 'Normal priority',
    'J2_poll0': 'No polling, high prio', 'J3_poll0_prio0': 'No polling, normal prio', 'J4_t4_eco': '4 thr, no polling',
    'J5_t2_eco': '2 thr, no polling', 'J6_t2_eco_low': '2 thr, no polling, low prio (Background)',
    'J7_t1_eco_low': '1 thr, no polling, low prio', 'J8_t2_eco_low_pinned': '2 thr pinned, low prio',
    'J9_dual_reference': 'Dual 2 x 150K (CPU ref)', 'J10_dual_eco_low': 'Dual 2 x 150K, Background',
}

plt.rcParams.update({'figure.dpi': 120, 'axes.grid': True, 'grid.alpha': 0.3, 'axes.spines.top': False,
                     'axes.spines.right': False, 'font.size': 9})


def label(c):
    return LABELS.get(c, c)


def clean(v):
    if v is None:
        return None
    if hasattr(v, 'item'):
        v = v.item()
    if isinstance(v, float):
        return None if math.isnan(v) else round(v, 2)
    return v


def dump(name, rows, desc):
    rows = [{k: clean(v) for k, v in r.items()} for r in rows]
    meta = [{'label': 'Source', 'value': 'bench/report.py from results/requests.csv, runs.jsonl, telemetry/*.csv'},
            {'label': 'Rows', 'value': desc}]
    with open(os.path.join(DATA, name + '.json'), 'w', encoding='utf-8') as f:
        json.dump({'rows': rows, 'meta': meta}, f, ensure_ascii=False)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    return name


# ---------------------------------------------------------------------------------------------- load
req = pd.read_csv(os.path.join(RES, 'requests.csv'), low_memory=False)
if 'suite' not in req:
    req['suite'] = 'v1'
req['suite'] = req['suite'].fillna('v1')
for col in ('check_ok', 'check_detail'):
    if col not in req:
        req[col] = float('nan')
runs = [json.loads(l) for l in open(os.path.join(RES, 'runs.jsonl'), encoding='utf-8')]
runs_df = pd.DataFrame(runs).sort_values('start').groupby('config').tail(1)
order = list(runs_df['config'])
runs_df = runs_df.set_index('config')
req = req[req['run_id'].isin(set(runs_df['run_id']))]
ok = req[req['error'].isna()].copy()
s1 = ok[(ok.test == 'suite') & (ok.concurrency == 1)]
s1v1 = s1[s1.suite == 'v1']
s1v2 = s1[s1.suite == 'v2']
md = ['# Results summary', '', 'Generated by `bench/report.py`. Speeds are output (generation) tokens per second as '
      'reported by the server unless stated otherwise.', '']

# ---------------------------------------------------------------------------------------------- runs
md += ['## Runs', '', '| config | group | description | status | load s | VRAM GPU0 MiB | VRAM GPU1 MiB |',
       '|---|---|---|---|---|---|---|']
cfg_rows = []
for c in order:
    r = runs_df.loc[c]
    vd = r.get('vram_delta_mib')
    vd = vd if isinstance(vd, dict) else {}
    v0, v1 = vd.get('0', vd.get(0)), vd.get('1', vd.get(1))
    md.append(f"| {c} | {r['group']} | {r['desc']} | {r['status']} | {r.get('load_s', '')} | {v0} | {v1} |")
    g = s1[s1.config == c]
    pw = tpj = u0 = u1 = None
    tp = os.path.join(RES, 'telemetry', r['run_id'] + '.csv')
    if os.path.exists(tp) and len(g):
        t = pd.read_csv(tp)
        t = t[t.phase.astype(str).str.startswith('suite_') & t.phase.astype(str).str.endswith('_c1')]
        if len(t):
            pw = t.groupby('epoch')['power_w'].sum().mean()
            util = t.groupby('gpu')['util'].mean()
            u0, u1 = util.get(0, 0), util.get(1, 0)
            tpj = g['predicted_tps'].mean() / pw if pw else None
    cfg_rows.append(dict(config=c, label=label(c), group=GROUPS.get(r['group'], r['group']), description=r['desc'],
                         suite=r.get('suite', 'v1') if isinstance(r.get('suite'), str) else 'v1',
                         status=r['status'], load_s=r.get('load_s'), vram_gpu0_mib=v0, vram_gpu1_mib=v1,
                         single_user_tps=g['predicted_tps'].mean() if len(g) else None,
                         single_user_tps_std=g['predicted_tps'].std() if len(g) else None,
                         draft_accept_pct=g['draft_accept_pct'].mean() if len(g) else None,
                         check_pass_pct=100 * g['check_ok'].mean() if len(g) and g['check_ok'].notna().any() else None,
                         power_w=pw, tok_per_joule=tpj, gpu0_util_pct=u0, gpu1_util_pct=u1))
md.append('')
cfg = pd.DataFrame(cfg_rows)
dump('configs', cfg_rows, 'One row per server configuration (latest run). single_user_tps = mean output tok/s over '
     'the task suite at 1 request at a time (suite v1: 7 tasks, suite v2: 23 tasks).')

# ---------------------------------------------------------------------------------------------- 1 speed by config (v1)
if len(s1v1):
    g = s1v1.groupby('config')['predicted_tps'].agg(['mean', 'std', 'count']).reindex(
        [c for c in order if c in set(s1v1.config)])
    fig, ax = plt.subplots(figsize=(13, 5))
    colors = ['#3b6ea8' if c[0] != 'F' else '#7a5aa6' for c in g.index]
    ax.bar([label(c) for c in g.index], g['mean'], yerr=g['std'], capsize=2, color=colors)
    for i, v in enumerate(g['mean']):
        ax.text(i, v + 4, f'{v:.0f}', ha='center', fontsize=7)
    ax.set_ylabel('output tok/s (mean of 7 tasks x 3 reps)')
    ax.set_title('One request at a time: output speed by configuration (suite v1; purple = group F options)')
    plt.setp(ax.get_xticklabels(), rotation=50, ha='right', fontsize=7)
    md += ['## Output speed by configuration (suite v1, 1 request at a time)', '',
           f'![]({save(fig, "01_decode_by_config.png")})', '',
           '| config | label | mean tok/s | std | n | draft accept % |', '|---|---|---|---|---|---|']
    acc = s1v1.groupby('config')['draft_accept_pct'].mean()
    for c, r in g.iterrows():
        md.append(f"| {c} | {label(c)} | {r['mean']:.1f} | {r['std']:.1f} | {int(r['count'])} | {acc.get(c, float('nan')):.1f} |")
    md.append('')

    # 2 per task, selected configs
    sel = [c for c in ['A1_baseline', 'A12_spec_chain', 'A6_spec_off', 'A4_split_tensor', 'A3_split_layer',
                       'D1_dflash2_150k', 'F0_launcher_ref'] if c in g.index]
    pv = s1v1.pivot_table(index='task', columns='config', values='predicted_tps', aggfunc='mean')
    if sel:
        fig, ax = plt.subplots(figsize=(11, 4.8))
        pv[sel].rename(columns=label).plot(kind='bar', ax=ax, width=0.85, colormap='tab10')
        ax.set_ylabel('output tok/s')
        ax.set_title('Output speed per task type (selected configurations)')
        ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc='upper left')
        plt.setp(ax.get_xticklabels(), rotation=0)
        md += ['## Output speed per task (suite v1)', '', f'![]({save(fig, "02_decode_by_task.png")})', '']
    md += ['| config | ' + ' | '.join(pv.index) + ' |', '|---' * (len(pv.index) + 1) + '|']
    for c in g.index:
        md.append(f'| {c} | ' + ' | '.join(f'{pv.loc[t, c]:.0f}' if pd.notna(pv.loc[t, c]) else '' for t in pv.index) + ' |')
    md.append('')
    dump('tasks', [dict(config=c, label=label(c), **{t: pv.loc[t, c] for t in pv.index}) for c in g.index],
         'Mean output tok/s per suite v1 task (3 seeded reps each), 1 request at a time.')

    # 3 draft acceptance per task
    pa = s1v1.pivot_table(index='task', columns='config', values='draft_accept_pct', aggfunc='mean')
    sel_a = [c for c in sel if c in pa.columns and pa[c].notna().any()]
    if sel_a:
        fig, ax = plt.subplots(figsize=(11, 4.2))
        pa[sel_a].rename(columns=label).plot(kind='bar', ax=ax, width=0.85, colormap='tab10')
        ax.set_ylabel('draft tokens accepted %')
        ax.set_title('Speculative decoding: share of drafted tokens accepted, per task')
        ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc='upper left')
        plt.setp(ax.get_xticklabels(), rotation=0)
        md += ['## Draft acceptance per task', '', f'![]({save(fig, "03_draft_acceptance.png")})', '']

# ---------------------------------------------------------------------------------------------- 4 depth (needle)
d = ok[ok.test == 'depth'].copy()
if len(d):
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6))
    cmap = plt.get_cmap('tab20')
    depth_rows = []
    for i, c in enumerate([c for c in order if c in set(d.config)]):
        x = d[d.config == c]
        x = x.groupby(x.prompt_n.round(-4)).agg(n=('prompt_n', 'mean'), gen=('predicted_tps', 'mean'),
                                                 pre=('prompt_tps', 'mean'), acc=('draft_accept_pct', 'mean'),
                                                 hit=('needle_hits', 'sum'), tot=('needle_total', 'sum'),
                                                 k=('prompt_n', 'size')).sort_values('n')
        for _, r in x.iterrows():
            depth_rows.append(dict(config=c, label=label(c), depth_tokens=int(r.n), samples=int(r.k), prefill_tps=r.pre,
                                   decode_tps=r.gen, draft_accept_pct=r.acc, needles_found=int(r.hit),
                                   needles_total=int(r.tot)))
        if len(x) < 2:
            continue
        sty = dict(marker='os^Dv'[i % 5], ls=['-', '--', ':'][i // 7 % 3], color=cmap(i % 20), label=label(c))
        axs[0].plot(x.n / 1000, x.gen, **sty)
        axs[1].plot(x.n / 1000, x.pre, **sty)
    axs[0].set_title('Output tok/s vs prompt length'); axs[0].set_xlabel('prompt tokens (thousands)')
    axs[1].set_title('Prefill tok/s vs prompt length'); axs[1].set_xlabel('prompt tokens (thousands)')
    axs[1].legend(fontsize=6.5, bbox_to_anchor=(1.01, 1), loc='upper left')
    md += ['## Long context: needle tests (suite v1)', '', f'![]({save(fig, "04_depth.png")})', '',
           '| config | prompt tokens | samples | prefill tok/s | output tok/s | draft accept % | needles |',
           '|---|---|---|---|---|---|---|']
    for r in depth_rows:
        md.append(f"| {r['config']} | {r['depth_tokens']} | {r['samples']} | {r['prefill_tps']:.0f} | "
                  f"{r['decode_tps']:.1f} | {r['draft_accept_pct'] if r['draft_accept_pct'] == r['draft_accept_pct'] else ''} | "
                  f"{r['needles_found']}/{r['needles_total']} |")
    md.append('')
    dump('depth', depth_rows, 'Needle tests: prompt of depth_tokens with 5 hidden codes, mean over samples.')

# ---------------------------------------------------------------------------------------------- 5 multi-user
s = ok[ok.test == 'suite']
mu = []
for (c, conc, task, rep), grp in s.groupby(['config', 'concurrency', 'task', 'rep']):
    wall = grp['end_epoch'].max() - grp['start_epoch'].min()
    mu.append(dict(config=c, concurrency=conc, agg=grp['predicted_n'].sum() / wall if wall > 0 else 0,
                   per_req=grp['predicted_tps'].mean()))
mu = pd.DataFrame(mu)
if len(mu) and mu.concurrency.max() > 1:
    m = mu.groupby(['config', 'concurrency'])[['agg', 'per_req']].mean().reset_index()
    m = m[(m.concurrency > 1) | m.config.isin(['A1_baseline', 'G1_single_150k'])]
    m['name'] = m.config.map(label) + ', ' + m.concurrency.astype(str) + ' at once'
    m = m.sort_values('agg')
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.barh(m.name, m['agg'], color='#2f8f5b', label='total (wall clock) tok/s')
    ax.barh(m.name, m['per_req'], color='#9fd3b5', height=0.4, label='mean tok/s per request')
    ax.set_xlabel('tok/s'); ax.set_title('Several users: total vs per-request output'); ax.legend()
    md += ['## Several users at once', '', f'![]({save(fig, "05_multiuser.png")})', '',
           '| config | requests at once | total tok/s | per-request tok/s |', '|---|---|---|---|']
    for _, r in m.sort_values(['config', 'concurrency']).iterrows():
        md.append(f'| {r.config} | {r.concurrency} | {r["agg"]:.0f} | {r.per_req:.0f} |')
    md.append('')
    dump('multiuser', [dict(config=r.config, label=label(r.config), concurrency=int(r.concurrency), aggregate_tps=r['agg'],
                            per_request_tps=r.per_req, key=f'{r.config}@{int(r.concurrency)}') for _, r in m.iterrows()],
         'Task suite with N simultaneous requests. aggregate_tps = tokens out / wall-clock time; per_request_tps = mean.')

# ---------------------------------------------------------------------------------------------- 6 VRAM + load
vr = cfg.dropna(subset=['vram_gpu0_mib'])
if len(vr):
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6))
    axs[0].bar(vr.label, vr.vram_gpu0_mib / 1024, label='GPU0', color='#3b6ea8')
    axs[0].bar(vr.label, vr.vram_gpu1_mib / 1024, bottom=vr.vram_gpu0_mib / 1024, label='GPU1', color='#e08a3c')
    axs[0].axhline(24, ls='--', c='gray', lw=0.8); axs[0].axhline(48, ls='--', c='gray', lw=0.8)
    axs[0].set_ylabel('GiB used by the server'); axs[0].set_title('VRAM per GPU after load'); axs[0].legend()
    axs[1].bar(vr.label, vr.load_s, color='#7a5aa6'); axs[1].set_ylabel('seconds'); axs[1].set_title('Load time')
    for a in axs:
        plt.setp(a.get_xticklabels(), rotation=60, ha='right', fontsize=6)
    md += ['## VRAM and load time', '', f'![]({save(fig, "06_vram_load.png")})', '']

# ---------------------------------------------------------------------------------------------- 7 efficiency
ef = cfg.dropna(subset=['tok_per_joule'])
if len(ef):
    fig, ax = plt.subplots(figsize=(13, 4.4))
    ax.bar(ef.label, ef.tok_per_joule, color='#b5473a')
    ax.set_ylabel('tokens per joule (both GPUs)'); ax.set_title('Energy efficiency during the task suite (1 request at a time)')
    plt.setp(ax.get_xticklabels(), rotation=60, ha='right', fontsize=6)
    md += ['## Power and efficiency', '', f'![]({save(fig, "07_efficiency.png")})', '',
           '| config | power W (2 GPUs) | tok/J | util GPU0 % | util GPU1 % |', '|---|---|---|---|---|']
    for _, r in ef.iterrows():
        md.append(f'| {r.config} | {r.power_w:.0f} | {r.tok_per_joule:.2f} | {r.gpu0_util_pct:.0f} | {r.gpu1_util_pct:.0f} |')
    md.append('')

# ---------------------------------------------------------------------------------------------- 8 suite v2 per task
if len(s1v2):
    pv = s1v2.pivot_table(index='task', columns='config', values='predicted_tps', aggfunc='mean')
    ck = s1v2.pivot_table(index='task', columns='config', values='check_ok', aggfunc='mean') * 100
    cols = [c for c in order if c in pv.columns]
    pv, ck = pv[cols], ck.reindex(columns=cols)
    tord = pv.mean(axis=1).sort_values().index
    fig, ax = plt.subplots(figsize=(10, 7.5))
    y = range(len(tord))
    for j, c in enumerate(cols):
        ax.barh([i + (j - (len(cols) - 1) / 2) * 0.8 / len(cols) for i in y], pv.loc[tord, c], height=0.8 / len(cols),
                label=label(c))
    ax.set_yticks(list(y)); ax.set_yticklabels(tord, fontsize=7.5)
    ax.set_xlabel('output tok/s (1 request at a time)')
    ax.set_title('Suite v2: output speed per task'); ax.legend(fontsize=7)
    md += ['## Suite v2: 23 tasks with answer checks (1 request at a time)', '', f'![]({save(fig, "09_suite_v2.png")})', '',
           '| task | ' + ' | '.join(f'{c} tok/s | {c} pass %' for c in cols) + ' |',
           '|---' * (2 * len(cols) + 1) + '|']
    for t in pv.index:
        md.append(f'| {t} | ' + ' | '.join(f'{pv.loc[t, c]:.0f} | {ck.loc[t, c]:.0f}' if pd.notna(pv.loc[t, c]) else ' | '
                                          for c in cols) + ' |')
    md.append('')
    rows = []
    for t in pv.index:
        for c in cols:
            if pd.notna(pv.loc[t, c]):
                x = s1v2[(s1v2.task == t) & (s1v2.config == c)]
                rows.append(dict(config=c, label=label(c), task=t, tps=pv.loc[t, c], check_pass_pct=ck.loc[t, c],
                                 draft_accept_pct=x.draft_accept_pct.mean(), prompt_tokens=x.prompt_n.mean(),
                                 output_tokens=x.predicted_n.mean(), key=f'{c}@{t}'))
    dump('suite_v2', rows, 'Suite v2 (23 tasks, 3 reps): mean output tok/s and share of answers passing the automatic check.')
    fails = s1v2[s1v2.check_ok == 0]
    if len(fails):
        md += ['### Failed checks', '', '| config | task | rep | detail |', '|---|---|---|---|']
        for _, r in fails.iterrows():
            md.append(f'| {r.config} | {r.task} | {r.rep} | {r.check_detail} |')
        md.append('')

# ---------------------------------------------------------------------------------------------- 9 ledger 400K+
lg = ok[ok.test == 'long']
if len(lg):
    rows = []
    for _, r in lg.sort_values(['config', 'prompt_n']).iterrows():
        rows.append(dict(config=r.config, label=label(r.config), concurrency=int(r.concurrency), prompt_tokens=int(r.prompt_n),
                         prefill_s=r.prompt_ms / 1000, prefill_tps=r.prompt_tps, decode_tps=r.predicted_tps,
                         draft_accept_pct=r.draft_accept_pct, totals=r.check_detail, check_ok=r.check_ok,
                         wall_s=r.wall_s))
    lr = pd.DataFrame(rows)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for (c, conc), x in lr.groupby(['config', 'concurrency']):
        name = f'{label(c)}' + (f' ({conc} at once)' if conc > 1 else '')
        axs[0].plot(x.prompt_tokens / 1000, x.decode_tps, marker='o', label=name)
        axs[1].plot(x.prompt_tokens / 1000, x.prefill_s, marker='o', label=name)
    axs[0].set_title('Ledger task: output tok/s vs prompt length'); axs[0].set_xlabel('prompt tokens (thousands)')
    axs[1].set_title('Ledger task: prompt processing time (s)'); axs[1].set_xlabel('prompt tokens (thousands)')
    axs[0].legend(fontsize=7)
    md += ['## Long context above 400K tokens: ledger task', '', f'![]({save(fig, "10_ledger.png")})', '',
           '| config | at once | prompt tokens | prefill s | prefill tok/s | output tok/s | totals correct |',
           '|---|---|---|---|---|---|---|']
    for r in rows:
        md.append(f"| {r['config']} | {r['concurrency']} | {r['prompt_tokens']} | {r['prefill_s']:.0f} | {r['prefill_tps']:.0f} | "
                  f"{r['decode_tps']:.1f} | {r['totals']} |")
    md.append('')
    dump('ledger', rows, 'Ledger task: 20 delivery records for 10 warehouses spread across the prompt; '
         'the model must add the crates per warehouse.')

# ---------------------------------------------------------------------------------------------- CPU use (group J and later)
cpu_rows = []
for c, r in runs_df.iterrows():
    cpu = r.get('cpu') if isinstance(r.get('cpu'), dict) else None
    if not cpu or c not in set(ok.config):
        continue
    x = ok[(ok.config == c) & (ok.test == 'suite')]
    if not len(x):
        continue
    cpu_rows.append(dict(config=c, label=label(c), group=r['group'], decode_tps=x.predicted_tps.mean(),
                         concurrency=int(x.concurrency.max()), **{k: cpu.get(k) for k in (
                             'server_cores_avg', 'system_busy_pct_avg', 'probe_slowdown_p50', 'probe_slowdown_p95')}))
if cpu_rows:
    cr = pd.DataFrame(cpu_rows)
    j = cr[cr.group == 'J']
    if len(j):
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
        axs[0].barh([label(c) for c in j.config], j.decode_tps, color='#4c72b0')
        axs[0].set_title('Group J: output tok/s per request'); axs[0].invert_yaxis()
        axs[1].barh([label(c) for c in j.config], j.server_cores_avg, color='#dd8452', label='server CPU (cores)')
        axs[1].set_title('Group J: CPU cores used by the server'); axs[1].invert_yaxis(); axs[1].set_yticklabels([])
        save(fig, '11_cpu.png')
        md += ['## CPU use and desktop responsiveness (group J)', '', '![](11_cpu.png)', '']
    md += ['| config | users | output tok/s | server CPU cores | machine CPU % | probe slowdown p50 | p95 |',
           '|---|---|---|---|---|---|---|']
    for _, r in cr.iterrows():
        md.append(f'| {r.config} | {r.concurrency} | {r.decode_tps:.1f} | {r.server_cores_avg} | {r.system_busy_pct_avg} | '
                  f'{r.probe_slowdown_p50} | {r.probe_slowdown_p95} |')
    md.append('')
    dump('cpu', cpu_rows, 'CPU use per configuration: cores used by llama-server, whole-machine CPU load, and the '
         'slowdown of a fixed 5 ms task in a normal-priority process (1.0 = idle machine).')

# ---------------------------------------------------------------------------------------------- 10 queue
qp = os.path.join(RES, 'queue.csv')
if os.path.exists(qp):
    q = pd.read_csv(qp)
    rows = []
    for (conc, rep), x in q.groupby(['concurrency', 'rep']):
        rows.append(dict(concurrency=conc, rep=rep, total_tps=x.gen_tokens.sum() / x.done_s.max(),
                         per_request_tps=x.gen_tps.mean(), longest_wait_s=x.queue_wait_s.max(), last_answer_s=x.done_s.max()))
    qs = pd.DataFrame(rows).groupby('concurrency').mean().reset_index()
    md += ['## Queue test (Dual 2 x 150K, requests sent at the same moment)', '',
           '| requests at once | total tok/s | per-request tok/s | longest wait s | last answer s |', '|---|---|---|---|---|']
    for _, r in qs.iterrows():
        md.append(f'| {int(r.concurrency)} | {r.total_tps:.0f} | {r.per_request_tps:.0f} | {r.longest_wait_s:.1f} | {r.last_answer_s:.1f} |')
    md.append('')
    dump('queue', q.to_dict('records'), 'Queue test: one row per request, times in seconds from the moment the batch was sent.')

# ---------------------------------------------------------------------------------------------- errors
errs = req[req['error'].notna()]
if len(errs):
    md += ['## Errors', '', '| config | requests | first error |', '|---|---|---|']
    for c, x in errs.groupby('config', sort=False):
        md.append(f'| {c} | {len(x)} | {str(x.error.iloc[0])[:120]} |')

with open(os.path.join(OUT, 'summary.md'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(md) + '\n')
print('report written to', OUT)
