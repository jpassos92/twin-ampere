"""
Paths and machine-specific settings, read from config.json at the repository root.

Nothing in the repository hard-codes a path on one machine. Copy config.example.json to config.json
(git ignores it) and point it at your llamAmpere release and model files. Every key can also be
overridden by an environment variable named TWIN_AMPERE_<KEY in upper case>, e.g.
TWIN_AMPERE_LLAMA_SERVER.

Keys
  llama_server  full path to llama-server.exe from the llamAmpere Windows release
  model         Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf
  ple           qwen4_ple_q8_0.gguf (the N-gram / per-layer-embedding table Qwen4 needs)
  dflash        Qwen4-35B-A3B-Dflash2-Q5_K_M.gguf (optional companion drafter, group D only);
                keep it OUTSIDE the model folder, or llama-server picks it up automatically
  mmproj        mmproj-Qwen4-35B-A3B-BF16.gguf (optional vision projector, group K only); same rule
  results_dir   where results are written (default: <repo>/results)
  port          port of the benchmark server (default 8090, so it never collides with a server on 8080)
  threads       CPU threads for llama-server (default: physical cores)
"""
import json
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_CFG_PATH = os.environ.get('TWIN_AMPERE_CONFIG', os.path.join(REPO, 'config.json'))


def _physical_cores():
    try:
        import subprocess
        out = subprocess.run(['powershell', '-NoProfile', '-Command',
                              '(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum'],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return int(out)
    except Exception:
        return max(1, (os.cpu_count() or 2) // 2)


def load():
    cfg = {}
    if os.path.exists(_CFG_PATH):
        with open(_CFG_PATH, encoding='utf-8') as f:
            cfg = json.load(f)
    for k in ['llama_server', 'model', 'ple', 'dflash', 'mmproj', 'results_dir', 'port', 'threads']:
        env = os.environ.get('TWIN_AMPERE_' + k.upper())
        if env:
            cfg[k] = env
    cfg.setdefault('results_dir', os.path.join(REPO, 'results'))
    cfg.setdefault('port', 8090)
    cfg['port'] = int(cfg['port'])
    cfg.setdefault('threads', _physical_cores())
    cfg['threads'] = int(cfg['threads'])
    if not os.path.isabs(cfg['results_dir']):
        cfg['results_dir'] = os.path.join(REPO, cfg['results_dir'])
    return cfg


def require(cfg, *keys):
    """Fail early, with a clear message, when a path the run needs is missing."""
    bad = [k for k in keys if not cfg.get(k) or not os.path.exists(cfg[k])]
    if bad:
        raise SystemExit(
            'Missing or wrong path(s) in config.json: ' + ', '.join(bad) +
            f'\nConfig file: {_CFG_PATH}\nCopy config.example.json to config.json and edit it '
            '(see README, "Replicating the study").')
