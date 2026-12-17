"""
twin-ampere sweep harness: benchmarks llamAmpere's llama-server under many configurations.

What one config run does
------------------------
1. Starts llama-server with the base arguments plus the config's own (bench/configs.py) and waits
   for /health. Server output goes to results/server_logs/<run_id>.log.
2. Records load time and the VRAM each GPU gained (nvidia-smi before vs after load).
3. Samples nvidia-smi every 500 ms for the whole run into results/telemetry/<run_id>.csv, each
   row labelled with the phase running at that moment (load, warmup, suite_<task>_c<N>, ...).
4. Sends two unlogged warm-up requests.
5. Runs the task suite (bench/suites/) at each concurrency level in `suite_conc`: every task,
   `--reps` times with fixed seeds; at concurrency N, N copies of the task are sent at once.
6. Runs the long-context tests: v1 needle tests (`depths`) and v2 ledger tests (`long`).
7. Stops the server, waits until VRAM is released, appends a record to results/runs.jsonl.

Every request appends one row to results/requests.csv: wall time, the server's own timings
(prompt and generation tokens, ms, tok/s), speculative-decoding statistics (drafted / accepted
tokens), finish reason, answer length, and the automatic answer check (bench/checks.py). Answers are
saved under results/samples/<run_id>/.

Measurement rules
-----------------
* No prompt cache (--no-cache-disk --cache-ram 0, cache_prompt=false): every prompt is processed in
  full, so prefill speed is measured and runs do not help each other.
* Sampling: temperature 1.0, top_p 0.95, top_k 20 (the model card's defaults), fixed seed per
  request. Output still varies between configurations because speculative decoding changes the
  random stream, so speeds are averages over several tasks and repetitions.
* Generation speed = the server's predicted_per_second, i.e. tokens / generation time, excluding
  prompt processing and queueing. Aggregate (multi-user) speed is computed in the report as all
  tokens / wall-clock time of the batch.

Resumable: a config already recorded with status ok is skipped (use --force to run it again).

Usage
-----
  python bench/sweep.py --list
  python bench/sweep.py --group A,B          run groups (see bench/configs.py)
  python bench/sweep.py --only G3_single_500k
  python bench/sweep.py --group G --reps 2
"""
import argparse
import csv
import datetime
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import checks
import longctx
import settings
from configs import configs as all_configs
from suites import suite_v1, suite_v2

CFG = settings.load()
RES = CFG['results_dir']
URL = f'http://127.0.0.1:{CFG["port"]}'
HELP_TXT = os.path.join(os.path.dirname(__file__), 'corpus_help.txt')
SUITES = {'v1': suite_v1, 'v2': suite_v2}


def base_args():
    return ['-m', CFG['model'], '--ple', CFG['ple'], '-fa', 'on', '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4',
            '-t', str(CFG['threads']), '--prio', '2', '--host', '127.0.0.1', '--port', str(CFG['port']),
            '--alias', 'qwen4', '--metrics', '--log-timestamps', '--no-cache-disk', '--cache-ram', '0']


BASE_ENV = {'LLAMA_PLE_RESIDENT': '1'}

# ----------------------------------------------------------------------------------------------
# Corpus (llama-server --help text, MIT) used for long documents and the long-context filler
# ----------------------------------------------------------------------------------------------
with open(HELP_TXT, encoding='utf-8', errors='ignore') as _f:
    CORPUS = _f.read()
WORDS = sorted(set(w.lower() for w in re.findall(r'[A-Za-z]{3,12}', CORPUS)))


def corpus(a, b):
    """Slice of the help text. a and b are character offsets or marker strings found in the text."""
    if isinstance(a, str):
        a = CORPUS.index(a)
    if isinstance(b, str):
        b = CORPUS.index(b)
    return CORPUS[a:b]


# ----------------------------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------------------------
def http_json(path, payload=None, timeout=7200):
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(URL + path, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


def health():
    try:
        return http_json('/health', timeout=2).get('status') == 'ok'
    except Exception:
        return False


def chat(messages, max_tokens, think, seed, extra=None):
    payload = dict(model='qwen4', messages=messages, max_tokens=max_tokens, temperature=1.0, top_p=0.95,
                   top_k=20, seed=seed, stream=False, cache_prompt=False,
                   chat_template_kwargs=dict(enable_thinking=think))
    payload.update(extra or {})
    t0 = time.time()
    r = http_json('/v1/chat/completions', payload)
    return r, t0, time.time()


# ----------------------------------------------------------------------------------------------
# GPU monitoring
# ----------------------------------------------------------------------------------------------
def gpu_mem():
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout
    return {int(a): int(b) for a, b in (l.split(',') for l in out.strip().splitlines())}


def cpu_load_pct():
    """Whole-machine CPU load in percent (Windows), or None if it cannot be read."""
    try:
        out = subprocess.run(['powershell', '-NoProfile', '-Command',
                              '(Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average'],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return float(out)
    except Exception:
        return None


def gpu_util_max():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,utilization.encoder', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True).stdout
        return max(max(int(x) for x in l.split(',')) for l in out.strip().splitlines())
    except Exception:
        return None


def wait_quiet(max_wait_s, cpu_max=35, gpu_max=10):
    """Wait until no other workload uses the machine before starting a configuration.

    Other programs on the CPU or GPU distort every number (llama-server needs all CPU cores for
    its decode loop). Three readings 2 s apart must all be under the limits. Returns what was
    measured, which is stored in the run record."""
    t0 = time.time()
    while True:
        cpu, gpu = [], []
        for _ in range(3):
            cpu.append(cpu_load_pct() or 0)
            gpu.append(gpu_util_max() or 0)
            time.sleep(2)
        state = dict(cpu_load_pct=max(cpu), gpu_util_pct=max(gpu), waited_s=round(time.time() - t0))
        if max(cpu) <= cpu_max and max(gpu) <= gpu_max:
            return state
        if time.time() - t0 > max_wait_s:
            print(f'    machine still busy after {max_wait_s} s (cpu {max(cpu)}%, gpu {max(gpu)}%): running anyway, '
                  'flagged in runs.jsonl', flush=True)
            state['busy'] = True
            return state
        print(f'    waiting for a quiet machine: cpu {max(cpu)}%, gpu {max(gpu)}%', flush=True)
        time.sleep(30)


class Telemetry:
    """nvidia-smi in loop mode (-lms 500) in a background process; rows tagged with self.phase."""

    def __init__(self, path):
        self.f = open(path, 'w', newline='', encoding='utf-8')
        self.w = csv.writer(self.f)
        self.w.writerow(['epoch', 'phase', 'gpu', 'util', 'mem_used_mib', 'power_w', 'sm_mhz', 'mem_mhz', 'temp_c', 'pstate'])
        self.phase = 'load'
        self.p = subprocess.Popen(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used,power.draw,clocks.sm,'
                                   'clocks.mem,temperature.gpu,pstate', '--format=csv,noheader,nounits', '-lms', '500'],
                                  stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        for line in self.p.stdout:
            v = [x.strip() for x in line.split(',')]
            if len(v) == 8:
                self.w.writerow([f'{time.time():.3f}', self.phase] + v)

    def close(self):
        self.p.terminate()
        try:
            self.p.wait(5)
        except Exception:
            pass
        self.f.close()


# ----------------------------------------------------------------------------------------------
# CPU use and desktop responsiveness (Windows; on other systems these numbers stay empty)
# ----------------------------------------------------------------------------------------------
if os.name == 'nt':
    import ctypes
    from ctypes import wintypes
    _k32 = ctypes.windll.kernel32

    def _ft_s(ft):
        return ((ft.dwHighDateTime << 32) | ft.dwLowDateTime) / 1e7

    def proc_cpu_s(handle):
        """CPU seconds (user + kernel) used so far by the process behind a Windows handle."""
        c, e, k, u = (wintypes.FILETIME() for _ in range(4))
        if not _k32.GetProcessTimes(wintypes.HANDLE(handle), ctypes.byref(c), ctypes.byref(e), ctypes.byref(k),
                                    ctypes.byref(u)):
            return None
        return _ft_s(k) + _ft_s(u)

    def system_times():
        """(idle, total) CPU seconds summed over all logical cores since boot."""
        i, k, u = (wintypes.FILETIME() for _ in range(3))
        _k32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u))
        return _ft_s(i), _ft_s(k) + _ft_s(u)   # kernel time includes idle time
else:
    def proc_cpu_s(handle):
        return None

    def system_times():
        return None


def _probe_work(n):
    x = 0
    for i in range(n):
        x += i * i
    return x


class CpuMeter:
    """Once a second: cores used by llama-server, whole-machine CPU busy %, and a responsiveness probe.

    The probe times a fixed piece of Python work (about 5 ms on an idle machine) in this
    normal-priority process. Its slowdown factor against the idle time stands in for what a user
    feels at the desktop while the server works: 1.0 = no effect, 3.0 = everything takes 3x longer.
    Rows go to telemetry/<run_id>_cpu.csv; per-request and per-run summaries come from them."""

    def __init__(self, path, handle):
        self.handle = handle
        self.phase = 'load'
        self.samples = []                 # (epoch, phase, server_cores, system_busy_pct, probe_slowdown)
        self.n = 200000
        t = time.perf_counter(); _probe_work(self.n); dt = time.perf_counter() - t
        self.n = max(10000, int(self.n * 0.005 / max(dt, 1e-4)))
        runs = []
        for _ in range(7):
            t = time.perf_counter(); _probe_work(self.n); runs.append(time.perf_counter() - t)
        self.idle_ms = 1000 * sorted(runs)[3]
        self.f = open(path, 'w', newline='', encoding='utf-8')
        self.w = csv.writer(self.f)
        self.w.writerow(['epoch', 'phase', 'server_cores', 'system_busy_pct', 'probe_ms', 'probe_slowdown'])
        self.stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def server_cpu_s(self):
        return proc_cpu_s(self.handle)

    def _run(self):
        last_t, last_p, last_s = time.time(), self.server_cpu_s(), system_times()
        while not self.stop.wait(1.0):
            t0 = time.perf_counter(); _probe_work(self.n); probe_ms = 1000 * (time.perf_counter() - t0)
            now, p, s = time.time(), self.server_cpu_s(), system_times()
            cores = (p - last_p) / (now - last_t) if p is not None and last_p is not None else None
            busy = 100 * (1 - (s[0] - last_s[0]) / (s[1] - last_s[1])) if s and last_s and s[1] > last_s[1] else None
            slow = probe_ms / self.idle_ms
            self.samples.append((now, self.phase, cores, busy, slow))
            self.w.writerow([f'{now:.3f}', self.phase, '' if cores is None else round(cores, 2),
                             '' if busy is None else round(busy, 1), round(probe_ms, 2), round(slow, 2)])
            last_t, last_p, last_s = now, p, s

    def window(self, t0, t1):
        """Median probe slowdown between two epochs (one request)."""
        v = sorted(x[4] for x in self.samples if t0 <= x[0] <= t1)
        return round(v[len(v) // 2], 2) if v else ''

    def summary(self):
        """Averages over the measured phases (load, warmup and shutdown left out)."""
        m = [x for x in self.samples if x[1] not in ('load', 'warmup', 'shutdown')]
        if not m:
            return {}
        cores = [x[2] for x in m if x[2] is not None]
        busy = [x[3] for x in m if x[3] is not None]
        slow = sorted(x[4] for x in m)
        return dict(server_cores_avg=round(sum(cores) / len(cores), 2) if cores else None,
                    system_busy_pct_avg=round(sum(busy) / len(busy), 1) if busy else None,
                    probe_slowdown_p50=round(slow[len(slow) // 2], 2),
                    probe_slowdown_p95=round(slow[int(len(slow) * 0.95)], 2),
                    probe_idle_ms=round(self.idle_ms, 2), samples=len(m))

    def close(self):
        self.stop.set()
        time.sleep(0.1)
        self.f.close()


METER = None   # the CpuMeter of the configuration being measured


# ----------------------------------------------------------------------------------------------
# Result files
# ----------------------------------------------------------------------------------------------
REQ_FIELDS = ['run_id', 'config', 'group', 'test', 'task', 'rep', 'concurrency', 'seed', 'start_epoch', 'end_epoch',
              'wall_s', 'prompt_n', 'prompt_ms', 'prompt_tps', 'predicted_n', 'predicted_ms', 'predicted_tps',
              'draft_n', 'draft_accepted', 'draft_accept_pct', 'finish_reason', 'content_chars', 'reasoning_chars',
              'needle_hits', 'needle_total', 'error', 'suite', 'check_ok', 'check_detail',
              'server_cores', 'probe_slowdown']


def ensure_csv_header(path):
    """Older results files lack the last columns; rewrite them once with the current header."""
    if not os.path.exists(path):
        return
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
        header = rows and list(rows[0].keys())
    if header == REQ_FIELDS or not rows:
        return
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=REQ_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in REQ_FIELDS})


_csv_lock = threading.Lock()


def append_csv(path, row):
    with _csv_lock:
        new = not os.path.exists(path)
        with open(path, 'a', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=REQ_FIELDS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, '') for k in REQ_FIELDS})


def done_runs():
    p = os.path.join(RES, 'runs.jsonl')
    s = set()
    if os.path.exists(p):
        for l in open(p, encoding='utf-8'):
            try:
                o = json.loads(l)
                if o.get('status') == 'ok':
                    s.add(o['config'])
            except Exception:
                pass
    return s


# ----------------------------------------------------------------------------------------------
# One request
# ----------------------------------------------------------------------------------------------
def one_request(run_id, cfg, test, task, rep, conc, seed, messages, max_tokens, think,
                extra=None, check=None, expected=None, needles=None):
    row = dict(run_id=run_id, config=cfg['name'], group=cfg['group'], test=test, task=task, rep=rep,
               concurrency=conc, seed=seed, suite=cfg.get('suite', 'v1'))
    try:
        cpu0 = METER.server_cpu_s() if METER else None
        r, t0, t1 = chat(messages, max_tokens, think, seed, extra)
        cpu1 = METER.server_cpu_s() if METER else None
        if cpu0 is not None and cpu1 is not None and t1 > t0:
            # with several requests at once this is the server's whole use during this request
            row.update(server_cores=round((cpu1 - cpu0) / (t1 - t0), 2), probe_slowdown=METER.window(t0, t1))
        tm = r.get('timings', {})
        msg = r['choices'][0]['message']
        content, reasoning = msg.get('content') or '', msg.get('reasoning_content') or ''
        dn, da = tm.get('draft_n') or 0, tm.get('draft_n_accepted') or 0
        row.update(start_epoch=f'{t0:.3f}', end_epoch=f'{t1:.3f}', wall_s=round(t1 - t0, 3),
                   prompt_n=tm.get('prompt_n'), prompt_ms=round(tm.get('prompt_ms', 0), 1),
                   prompt_tps=round(tm.get('prompt_per_second', 0), 1),
                   predicted_n=tm.get('predicted_n'), predicted_ms=round(tm.get('predicted_ms', 0), 1),
                   predicted_tps=round(tm.get('predicted_per_second', 0), 1),
                   draft_n=dn, draft_accepted=da, draft_accept_pct=round(100 * da / dn, 1) if dn else '',
                   finish_reason=r['choices'][0].get('finish_reason'),
                   content_chars=len(content), reasoning_chars=len(reasoning))
        if needles:
            hits = sum(1 for c, code in needles.items() if re.search(rf'{c}\W+.*?{code}', content))
            row.update(needle_hits=hits, needle_total=len(needles))
        ok, detail = checks.run_check(check, content, msg, expected)
        if ok is not None:
            row.update(check_ok=int(ok), check_detail=detail)
        d = os.path.join(RES, 'samples', run_id)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f'{test}_{task}_c{conc}_r{rep}_s{seed}.txt'), 'w', encoding='utf-8') as f:
            if reasoning:
                f.write('<think>\n' + reasoning + '\n</think>\n')
            f.write(content)
            if msg.get('tool_calls'):
                f.write('\n[tool_calls]\n' + json.dumps(msg['tool_calls'], indent=1))
    except Exception as e:
        row['error'] = repr(e)[:300]
    append_csv(os.path.join(RES, 'requests.csv'), row)
    return row


# ----------------------------------------------------------------------------------------------
# One configuration
# ----------------------------------------------------------------------------------------------
def tok_per_char():
    p = os.path.join(RES, 'calib.json')
    return json.load(open(p))['tok_per_char'] if os.path.exists(p) else None


def calibrate():
    """Measure tokens per character of the filler text once, with the server's own tokenizer."""
    if tok_per_char():
        return
    sample, _ = longctx.needle_prompt(20000, 1, 0.2, WORDS)
    ntok = len(http_json('/tokenize', dict(content=sample))['tokens'])
    json.dump({'tok_per_char': ntok / len(sample)}, open(os.path.join(RES, 'calib.json'), 'w'))
    print(f'    calibrated tok_per_char = {ntok / len(sample):.4f}', flush=True)


def run_config(cfg, reps, quiet_wait_s=3600):
    preflight = wait_quiet(quiet_wait_s) if quiet_wait_s > 0 else {}
    run_id = cfg['name'] + '_' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    for d in ('server_logs', 'telemetry'):
        os.makedirs(os.path.join(RES, d), exist_ok=True)
    args = [CFG['llama_server']] + base_args() + cfg['args']
    env = dict(os.environ, **BASE_ENV, **cfg.get('env', {}))
    rec = dict(run_id=run_id, config=cfg['name'], group=cfg['group'], desc=cfg['desc'], suite=cfg.get('suite', 'v1'),
               args=cfg['args'], env={**BASE_ENV, **cfg.get('env', {})}, start=datetime.datetime.now().isoformat(),
               preflight=preflight)
    print(f'\n=== {run_id}: {cfg["desc"]}', flush=True)

    vram0 = gpu_mem()
    tel = Telemetry(os.path.join(RES, 'telemetry', run_id + '.csv'))
    logf = open(os.path.join(RES, 'server_logs', run_id + '.log'), 'w', encoding='utf-8', errors='ignore')
    t_start = time.time()
    proc = subprocess.Popen(args, stdout=logf, stderr=subprocess.STDOUT, cwd=os.path.dirname(CFG['llama_server']), env=env)
    global METER
    METER = CpuMeter(os.path.join(RES, 'telemetry', run_id + '_cpu.csv'), int(getattr(proc, '_handle', 0) or 0))
    status = 'ok'
    try:
        while not health():
            if proc.poll() is not None:
                status = 'load_failed'
                break
            if time.time() - t_start > 1800:
                status = 'load_timeout'
                break
            time.sleep(1)
        vram1 = gpu_mem()
        rec.update(load_s=round(time.time() - t_start, 1), vram_baseline_mib=vram0, vram_loaded_mib=vram1,
                   vram_delta_mib={g: vram1[g] - vram0.get(g, 0) for g in vram1})
        print(f'    load: {status} in {rec["load_s"]} s, VRAM delta {rec["vram_delta_mib"]}', flush=True)
        if status != 'ok':
            return status
        calibrate()
        tpc = tok_per_char()

        tel.phase = METER.phase = 'warmup'
        try:
            chat(suite_v1.u('Say hello.'), 32, False, 0)
            chat(suite_v1.u('Write a Python function that reverses a linked list.'), 256, False, 0)
        except Exception as e:
            print('    warmup error', e)

        suite = SUITES[cfg.get('suite', 'v1')]
        for conc in cfg.get('suite_conc', [1]):
            for t in suite.tasks(corpus):
                tel.phase = METER.phase = f'suite_{t["id"]}_c{conc}'
                for rep in range(reps):
                    seeds = [1000 * (rep + 1) + i for i in range(conc)]
                    with ThreadPoolExecutor(conc) as ex:
                        rows = list(ex.map(lambda s: one_request(
                            run_id, cfg, 'suite', t['id'], rep, conc, s, t['messages'], t['max_tokens'], t['think'],
                            t.get('extra'), t.get('check')), seeds))
                    tps = [r.get('predicted_tps') or 0 for r in rows]
                    chk = ''.join('.' if r.get('check_ok') == 1 else ('x' if r.get('check_ok') == 0 else '') for r in rows)
                    errs = [r['error'] for r in rows if r.get('error')]
                    print(f'    suite c{conc} {t["id"]:<24} rep{rep}: tok/s {tps} {chk} {"ERR " + errs[0] if errs else ""}',
                          flush=True)

        if cfg.get('vision'):                               # image tasks (needs --mmproj)
            import vision
            for t in vision.tasks():
                METER.phase = tel.phase = f'vision_{t["id"]}'
                for rep in range(reps):
                    r = one_request(run_id, cfg, 'vision', t['id'], rep, 1, 1000 * (rep + 1), t['messages'],
                                    t['max_tokens'], False, check=t['check'])
                    print(f'    vision {t["id"]:<22} rep{rep}: prompt {r.get("prompt_n")} tok in {r.get("prompt_ms")} ms, '
                          f'gen {r.get("predicted_tps")} tok/s, {"ok" if r.get("check_ok") == 1 else r.get("check_detail")} '
                          f'{r.get("error", "")}', flush=True)

        for d in cfg.get('depths', []):                     # v1 needle tests
            for rep in range(2 if d <= 100000 else 1):
                seed = 7 + rep
                prompt, needles = longctx.needle_prompt(d, seed * 100 + d // 1000, tpc, WORDS)
                tel.phase = METER.phase = f'depth_{d}'
                r = one_request(run_id, cfg, 'depth', f'needle_{d // 1000}k', rep, 1, seed, suite_v1.u(prompt), 768,
                                False, needles=needles)
                print(f'    depth {d:>7}: prompt {r.get("prompt_n")} tok @ {r.get("prompt_tps")} tok/s, '
                      f'gen {r.get("predicted_tps")} tok/s, needles {r.get("needle_hits")}/5 {r.get("error", "")}', flush=True)

        for lt in cfg.get('long', []):                      # v2 ledger tests (may run N at once)
            conc = lt.get('conc', 1)
            tel.phase = METER.phase = f'long_{lt["tokens"]}_c{conc}'
            jobs = []
            for i in range(conc):
                seed = 42 + i
                prompt, totals = longctx.ledger_prompt(lt['tokens'], seed * 1000 + lt['tokens'] // 1000, tpc, WORDS)
                jobs.append((seed, prompt, totals))
            with ThreadPoolExecutor(conc) as ex:
                rows = list(ex.map(lambda j: one_request(
                    run_id, cfg, 'long', f'ledger_{lt["tokens"] // 1000}k', 0, conc, j[0], suite_v1.u(j[1]), 600, False,
                    check={'type': 'ledger'}, expected=j[2]), jobs))
            for r in rows:
                print(f'    ledger {lt["tokens"]:>7} c{conc}: prompt {r.get("prompt_n")} tok @ {r.get("prompt_tps")} tok/s, '
                      f'gen {r.get("predicted_tps")} tok/s, {r.get("check_detail")} {r.get("error", "")}', flush=True)
        return status
    finally:
        tel.phase = METER.phase = 'shutdown'
        rec.update(end=datetime.datetime.now().isoformat(), status=status)
        proc.terminate()
        try:
            proc.wait(30)
        except Exception:
            proc.kill()
        logf.close()
        for _ in range(60):  # wait until the GPUs are back to their idle memory use
            m = gpu_mem()
            if all(m[g] <= vram0.get(g, 0) + 300 for g in m):
                break
            time.sleep(1)
        tel.close()
        rec['cpu'] = METER.summary()
        METER.close()
        with open(os.path.join(RES, 'runs.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--group', help='comma-separated groups, e.g. A,B')
    ap.add_argument('--only', help='comma-separated config names')
    ap.add_argument('--reps', type=int, default=3, help='repetitions of each suite task (default 3)')
    ap.add_argument('--force', action='store_true', help='run configs again even if already done')
    ap.add_argument('--list', action='store_true', help='list configs and exit')
    ap.add_argument('--quiet-wait', type=int, default=3600,
                    help='seconds to wait for an idle CPU/GPU before each config (0 = do not check; default 3600)')
    a = ap.parse_args()
    cfgs = all_configs(CFG)
    if a.list:
        for c in cfgs:
            print(f'{c["name"]:<24} {c["group"]} {c.get("suite", "v1")}  {c["desc"]}')
        return
    settings.require(CFG, 'llama_server', 'model', 'ple')
    os.makedirs(RES, exist_ok=True)
    ensure_csv_header(os.path.join(RES, 'requests.csv'))
    sel = cfgs
    if a.group:
        sel = [c for c in sel if c['group'] in a.group.split(',')]
    if a.only:
        sel = [c for c in cfgs if c['name'] in a.only.split(',')]
    skip = set() if a.force else done_runs()
    for cfg in sel:
        if cfg['name'] in skip:
            print(f'skip {cfg["name"]} (already done)')
            continue
        if cfg['group'] == 'D':
            settings.require(CFG, 'dflash')
        try:
            run_config(cfg, a.reps, a.quiet_wait)
        except Exception as e:
            print(f'    run crashed: {e!r}', flush=True)
    print('\nall done')


if __name__ == '__main__':
    main()
