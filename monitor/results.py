"""Read the benchmark output of bench/sweep.py (results/runs.jsonl and results/requests.csv), if present.

Standard library only. Missing files, bad lines and missing columns are tolerated.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any

NUMERIC = ("prompt_n", "prompt_tps", "predicted_n", "predicted_tps", "draft_accept_pct", "wall_s", "concurrency")


def _f(v: Any) -> float | None:
    if v in (None, ""):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _truthy(v: Any) -> bool | None:
    if v in (None, ""):
        return None
    return str(v).strip().lower() in ("1", "true", "yes", "ok", "pass")


def read_runs(results_dir: Path) -> list[dict]:
    path = Path(results_dir) / "runs.jsonl"
    if not path.is_file():
        return []
    runs = []
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(r, dict):
                continue
            vram = r.get("vram_delta_mib") or r.get("vram_loaded_mib") or {}
            r["_vram"] = " / ".join(f"{v}" for _, v in sorted(vram.items())) if isinstance(vram, dict) else str(vram)
            r["_args"] = " ".join(str(a) for a in r.get("args", [])) if isinstance(r.get("args"), list) else ""
            runs.append(r)
    return runs


def read_requests(results_dir: Path, config: str | None = None, limit: int | None = None) -> list[dict]:
    path = Path(results_dir) / "requests.csv"
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            if config and row.get("config") != config and row.get("run_id") != config:
                continue
            for k in NUMERIC:
                if k in row:
                    row[k] = _f(row[k])
            rows.append(row)
    if limit:
        rows = rows[-limit:]
    return rows


def _mean(xs: list[float]) -> float | None:
    return round(statistics.fmean(xs), 1) if xs else None


def _median(xs: list[float]) -> float | None:
    return round(statistics.median(xs), 1) if xs else None


def summarize(results_dir: Path) -> list[dict]:
    """One row per benchmark run: runs.jsonl metadata joined with aggregates of its requests."""
    runs = read_runs(results_dir)
    reqs = read_requests(results_dir)
    by_run: dict[str, list[dict]] = {}
    for r in reqs:
        by_run.setdefault(r.get("run_id") or r.get("config") or "?", []).append(r)

    out = []
    seen = set()
    for run in runs:
        rid = run.get("run_id") or run.get("config")
        seen.add(rid)
        out.append(_summary_row(run, by_run.get(rid, [])))
    for rid, rows in by_run.items():  # requests without a runs.jsonl entry
        if rid not in seen:
            out.append(_summary_row({"run_id": rid, "config": rows[0].get("config"), "status": "?"}, rows))
    return out


def _summary_row(run: dict, rows: list[dict]) -> dict:
    ok_rows = [r for r in rows if not r.get("error")]
    checks = [_truthy(r.get("check_ok")) for r in rows]
    checks = [c for c in checks if c is not None]

    def col(name: str) -> list[float]:
        return [r[name] for r in ok_rows if isinstance(r.get(name), float)]

    return {
        "run_id": run.get("run_id"),
        "config": run.get("config"),
        "group": run.get("group"),
        "desc": run.get("desc", ""),
        "status": run.get("status"),
        "load_s": run.get("load_s"),
        "vram": run.get("_vram", ""),
        "args": run.get("_args", ""),
        "start": run.get("start"),
        "n_requests": len(rows),
        "n_errors": len(rows) - len(ok_rows),
        "prompt_tps_median": _median(col("prompt_tps")),
        "gen_tps_median": _median(col("predicted_tps")),
        "gen_tps_mean": _mean(col("predicted_tps")),
        "draft_accept_mean": _mean(col("draft_accept_pct")),
        "checks_ok": sum(1 for c in checks if c),
        "checks_total": len(checks),
    }
