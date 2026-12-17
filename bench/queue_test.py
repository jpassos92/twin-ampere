"""
Queue test against a server that is already running (normally Start-Server.ps1 -Mode Dual).

Sends N identical-size requests at the same moment, for N in --conc (default 2,4,6,8), --reps
times each, and records when each request was sent and answered together with the server's own
prompt and generation times. The difference is time spent waiting in the server's queue:

    queue_wait_s = wall time of the request - (prompt_ms + predicted_ms) reported by the server

With Dual mode (one slot per GPU) two requests run at once and the rest wait; the total output
rate should stay near the 2-request rate however long the queue gets.

Output: <results_dir>/queue.csv (one row per request) and a printed summary.

  python bench/queue_test.py --port 8080
"""
import argparse
import csv
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import settings

PROMPT = ('Write a Python module that parses an Apache access log, aggregates requests per status code and per hour, '
          'and prints a summary table. Include type hints and docstrings.')


def one(url, seed, t_batch, max_tokens, api_key):
    body = json.dumps({'messages': [{'role': 'user', 'content': PROMPT}], 'max_tokens': max_tokens,
                       'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'seed': seed, 'cache_prompt': False,
                       'chat_template_kwargs': {'enable_thinking': False}}).encode()
    headers = {'Content-Type': 'application/json'}
    if api_key:
        headers['Authorization'] = 'Bearer ' + api_key
    t0 = time.time()
    with urllib.request.urlopen(urllib.request.Request(url, body, headers), timeout=3600) as r:
        res = json.load(r)
    t1 = time.time()
    tm = res['timings']
    busy = (tm['prompt_ms'] + tm['predicted_ms']) / 1000
    return dict(sent_s=t0 - t_batch, done_s=t1 - t_batch, wall_s=t1 - t0, server_busy_s=busy,
                queue_wait_s=max(0.0, (t1 - t0) - busy), gen_tokens=tm['predicted_n'],
                gen_tps=tm['predicted_per_second'],
                draft_accept_pct=(100 * tm['draft_n_accepted'] / tm['draft_n']) if tm.get('draft_n') else '')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--conc', default='2,4,6,8', help='comma-separated batch sizes')
    ap.add_argument('--reps', type=int, default=2)
    ap.add_argument('--max-tokens', type=int, default=1024)
    ap.add_argument('--api-key', default='')
    a = ap.parse_args()
    url = f'http://127.0.0.1:{a.port}/v1/chat/completions'
    out = os.path.join(settings.load()['results_dir'], 'queue.csv')
    rows = []
    for conc in [int(x) for x in a.conc.split(',')]:
        for rep in range(a.reps):
            time.sleep(2)
            t_batch = time.time()
            with ThreadPoolExecutor(conc) as ex:
                res = list(ex.map(lambda s: one(url, s, t_batch, a.max_tokens, a.api_key),
                                  [100 * conc + 10 * rep + i for i in range(conc)]))
            res.sort(key=lambda r: r['done_s'])
            for i, r in enumerate(res):
                rows.append({'concurrency': conc, 'rep': rep + 1, 'request': i + 1,
                             **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}})
            span = max(r['done_s'] for r in res)
            print(f'{conc} at once, run {rep + 1}: {sum(r["gen_tokens"] for r in res) / span:.0f} tok/s total, '
                  f'mean {sum(r["gen_tps"] for r in res) / conc:.0f} tok/s per request, '
                  f'longest wait {max(r["queue_wait_s"] for r in res):.1f} s, last answer at {span:.1f} s', flush=True)
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('wrote', out, len(rows), 'rows')


if __name__ == '__main__':
    main()
