"""Polls a llama-server (and nvidia-smi) and keeps the current status plus a rolling history.

Everything here tolerates missing endpoints and fields: llamAmpere is a llama.cpp fork, `/slots` can be
disabled with `--no-slots`, `/metrics` needs `--metrics`, and field names have changed between
llama.cpp versions.

Derived values
--------------
* queue length      = `llamacpp:requests_deferred` (requests waiting for a free slot)
* active requests   = `llamacpp:requests_processing`, else the number of busy slots
* generation tok/s  = rate of (`tokens_predicted_total` + tokens decoded so far by the requests still
                      running, from `/slots`). The counter alone only moves when a request ends;
                      adding the in-flight tokens makes the rate smooth and still exact over time.
* prompt tok/s      = rate of `prompt_tokens_total` over the last 30 s (the counter moves only when a
                      whole prompt finishes processing, so a per-poll rate would be spiky)
* finished requests = slot state changes between polls: a slot that was processing task T and is now
                      idle or on another task has finished T. When exactly one request finished (or
                      finished its prompt) between two polls, the counter deltas give its exact token
                      counts and timings; otherwise the last `n_decoded` seen is a lower bound.
"""

from __future__ import annotations

import asyncio
import logging
import math
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

from . import prom
from .config import Settings

log = logging.getLogger("monitor")

GPU_QUERY = "index,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm"
PROMPT_WINDOW_S = 30.0
GPU_FIELDS = ["index", "name", "util", "mem_used", "mem_total", "power", "temp", "sm_clock"]

# Prompt size. Not "n_prompt_tokens_processed": that counts only the tokens evaluated for this request
# (the rest came from the prompt cache, or is still being processed), so it can be far smaller.
PROMPT_KEYS = ("n_prompt_tokens", "prompt_n", "n_prompt", "prompt_tokens")
PROMPT_PROCESSED_KEYS = ("n_prompt_tokens_processed",)
PROMPT_CACHED_KEYS = ("n_prompt_tokens_cache", "n_prompt_tokens_cached", "n_cached_tokens")
CTX_USED_KEYS = ("n_past", "n_tokens", "n_ctx_used", "n_cache_tokens", "cache_tokens")
REPLICA_KEYS = ("replica", "replica_id", "id_replica", "rep")
DEVICE_KEYS = ("gpu", "device", "id_device")


def _first(d: dict, keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            v = d[k]
            if isinstance(v, list):  # e.g. "cache_tokens" as a token list in some versions
                return len(v)
            return v
    return None


def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
        return v
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def normalize_slot(raw: dict, index: int, n_slots: int, replicas: int) -> dict:
    """Map one `/slots` entry (any llama.cpp-era format) to a flat, stable dict."""
    sid = raw.get("id", index)
    task = raw.get("id_task", raw.get("task_id"))
    processing = raw.get("is_processing")
    if processing is None and "state" in raw:  # older llama.cpp: state 0 = idle, 1 = processing
        processing = raw.get("state") not in (0, "idle", "IDLE")
    nt = raw.get("next_token") or {}
    if isinstance(nt, list):
        nt = nt[0] if nt and isinstance(nt[0], dict) else {}
    params = raw.get("params") if isinstance(raw.get("params"), dict) else {}

    n_decoded = _num(nt.get("n_decoded", raw.get("n_decoded")))
    prompt_n = _num(_first(raw, PROMPT_KEYS))
    prompt_processed = _num(_first(raw, PROMPT_PROCESSED_KEYS))
    prompt_cached = _num(_first(raw, PROMPT_CACHED_KEYS))
    ctx_used = _num(_first(raw, CTX_USED_KEYS))

    # Replica: the slot's own field (llamAmpere sends "replica" and "local_id"), else an even,
    # in-order split of the slots over the replica count (from /props or --replicas).
    replica = _first(raw, REPLICA_KEYS)
    replica_source = "server" if replica is not None else None
    if replica is None:
        replica = _first(raw, DEVICE_KEYS)
        replica_source = "server" if replica is not None else None
    if replica is None and replicas and replicas > 0 and n_slots > 0:
        per = max(1, math.ceil(n_slots / replicas))
        try:
            replica = int(sid) // per
            replica_source = "even split"
        except (TypeError, ValueError):
            replica = None

    if isinstance(task, (int, float)) and task < 0:
        task = None
    return {
        "id": sid,
        "replica": replica,
        "replica_source": replica_source,
        "local_id": raw.get("local_id"),
        "processing": bool(processing),
        "task": task if processing else None,
        "n_ctx": _num(raw.get("n_ctx")),
        "n_decoded": n_decoded if processing else None,
        "n_remain": _num(nt.get("n_remain")) if processing else None,
        "n_predict": _num(params.get("n_predict")),
        "prompt_n": prompt_n if processing else None,
        "prompt_processed": prompt_processed if processing else None,
        "prompt_cached": prompt_cached if processing else None,
        "ctx_used": ctx_used,
        "speculative": raw.get("speculative"),
    }


def parse_gpu_csv(text: str) -> list[dict]:
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < len(GPU_FIELDS):
            continue
        g: dict[str, Any] = {}
        for key, val in zip(GPU_FIELDS, parts):
            if key == "name":
                g[key] = val
            else:
                g[key] = _num(val) if not val.startswith("[") else None
        if g.get("index") is not None:
            g["index"] = int(g["index"])
        gpus.append(g)
    return gpus


def read_gpus_nvidia_smi(exe: str, timeout: float = 5.0) -> list[dict]:
    """Run nvidia-smi once (blocking; call it from a thread). Raises on failure."""
    kw: dict[str, Any] = {}
    if sys.platform == "win32":
        kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW: no console flash under a service
    out = subprocess.run(
        [exe, f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=timeout, check=True, **kw,
    )
    return parse_gpu_csv(out.stdout)


@dataclass
class TaskTrack:
    task: Any
    slot: Any
    replica: Any
    first_seen: float  # wall clock
    first_mono: float
    partial: bool  # already running when the monitor first saw it
    prompt_n: float | None = None  # prompt size (n_prompt_tokens)
    prompt_processed: float | None = None  # evaluated for this request (n_prompt_tokens_processed)
    prompt_cached: float | None = None  # reused from the prompt cache (n_prompt_tokens_cache)
    last_decoded: float = 0.0
    last_seen_mono: float = 0.0
    decode_seen_mono: float | None = None  # first poll that saw n_decoded > 0
    # exact values attributed from counter deltas. prompt_tokens_total counts evaluated tokens only,
    # so its delta is the processed count, not the prompt size.
    processed_exact: float | None = None
    prompt_s: float | None = None


@dataclass
class EndpointResult:
    ok: bool = False
    status: int | None = None
    error: str | None = None
    latency_ms: float | None = None
    data: Any = None

    def public(self) -> dict:
        return {"ok": self.ok, "status": self.status, "error": self.error, "latency_ms": self.latency_ms}


@dataclass
class Collector:
    settings: Settings
    transport: httpx.AsyncBaseTransport | None = None
    gpu_reader: Callable[[], list[dict]] | None = None

    history: deque = field(init=False)
    finished: deque = field(init=False)
    events: deque = field(init=False)

    def __post_init__(self) -> None:
        s = self.settings
        self.history = deque(maxlen=max(10, int(s.history_s / s.poll_s) + 1))
        self.finished = deque(maxlen=s.max_finished)
        self.events = deque(maxlen=200)
        self.finished_count = 0
        self.snapshot: dict = {}
        self.raw: dict = {}
        self.started_at = time.time()
        self.polls = 0
        self._client: httpx.AsyncClient | None = None
        self._task: asyncio.Task | None = None
        self._prev: dict | None = None  # {"mono", "m" (metric values), "inflight"}
        self._baseline: dict | None = None  # counters at monitor start / last server restart
        self._tracked: dict[Any, TaskTrack] = {}
        self._props: dict = {}
        self._props_mono = -1e9
        self._last_props = EndpointResult()
        self._prompt_win: deque = deque()
        self._state: str | None = None
        self._state_since = time.time()
        self._gpus: list[dict] = []
        self._gpu_error: str | None = None
        self._gpu_retry_mono = 0.0
        if self.gpu_reader is None and s.gpu_enabled:
            self.gpu_reader = lambda: read_gpus_nvidia_smi(s.nvidia_smi)

    # ------------------------------------------------------------------ lifecycle
    def _make_client(self) -> httpx.AsyncClient:
        headers = {"Accept": "application/json, text/plain"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        return httpx.AsyncClient(
            base_url=self.settings.server_url,
            headers=headers,
            timeout=self.settings.request_timeout_s,
            transport=self.transport,
            trust_env=False,  # never route a localhost server through a system proxy
        )

    async def start(self) -> None:
        self._client = self._make_client()
        self._task = asyncio.create_task(self._loop(), name="monitor-poll")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        if self._client:
            await self._client.aclose()

    async def _loop(self) -> None:
        while True:
            t0 = time.monotonic()
            try:
                await self.poll_once()
            except asyncio.CancelledError:
                raise
            except Exception:  # never let one bad poll kill the loop
                log.exception("poll failed")
            await asyncio.sleep(max(0.1, self.settings.poll_s - (time.monotonic() - t0)))

    # ------------------------------------------------------------------ fetching
    async def _get(self, path: str, kind: str = "json") -> EndpointResult:
        if self._client is None:
            self._client = self._make_client()
        t0 = time.perf_counter()
        try:
            r = await self._client.get(path)
        except httpx.HTTPError as e:
            return EndpointResult(ok=False, error=f"{type(e).__name__}: {e}".rstrip(": "))
        res = EndpointResult(status=r.status_code, latency_ms=round((time.perf_counter() - t0) * 1000, 1))
        body: Any = None
        try:
            body = r.json() if kind == "json" else r.text
        except ValueError:
            body = None
        res.data = body
        if r.status_code == 200 and body is not None:
            res.ok = True
        else:
            msg = None
            if isinstance(body, dict):
                err = body.get("error")
                msg = err.get("message") if isinstance(err, dict) else (err if isinstance(err, str) else None)
            elif isinstance(body, str) and body.strip():
                msg = body.strip().splitlines()[0][:200]
            res.error = msg or f"HTTP {r.status_code}"
        return res

    def _event(self, text: str, level: str = "info") -> None:
        self.events.appendleft({"t": time.time(), "level": level, "text": text})
        log.log(logging.WARNING if level == "warn" else logging.INFO, text)

    async def _read_gpus(self) -> None:
        if self.gpu_reader is None:
            self._gpus, self._gpu_error = [], "GPU polling disabled"
            return
        if time.monotonic() < self._gpu_retry_mono:
            return
        try:
            self._gpus = await asyncio.to_thread(self.gpu_reader)
            self._gpu_error = None
        except FileNotFoundError:
            self._gpus, self._gpu_error = [], "nvidia-smi not found"
            self._gpu_retry_mono = time.monotonic() + 60
        except Exception as e:  # timeout, non-zero exit, parse error
            self._gpus, self._gpu_error = [], f"nvidia-smi failed: {type(e).__name__}"
            self._gpu_retry_mono = time.monotonic() + 15

    # ------------------------------------------------------------------ one poll
    async def poll_once(self, wall: float | None = None, mono: float | None = None) -> dict:
        wall = time.time() if wall is None else wall
        mono = time.monotonic() if mono is None else mono
        t_start = time.perf_counter()

        health, slots_r, metrics_r, _ = await asyncio.gather(
            self._get("/health"),
            self._get("/slots"),
            self._get("/metrics", kind="text"),
            self._read_gpus(),
        )
        state = self._health_state(health, slots_r)
        if state == "ok" and (mono - self._props_mono >= self.settings.props_every_s or self._state != "ok"):
            props_r = await self._get("/props")
            if props_r.ok and isinstance(props_r.data, dict):
                self._props = props_r.data
                self._props_mono = mono
            self.raw["props"] = props_r.data
            self._last_props = props_r
        props_r = self._last_props

        if state != self._state:
            if self._state is not None:
                lvl = "info" if state == "ok" else "warn"
                self._event(f"server state {self._state} -> {state}" + (f" ({health.error})" if health.error else ""), lvl)
            self._state, self._state_since = state, wall

        props = self._parse_props(self._props)
        # replica count: /props first (llamAmpere reports it), then --replicas
        replicas = props.get("replicas") or self.settings.replicas or 0

        raw_slots = slots_r.data if slots_r.ok and isinstance(slots_r.data, list) else None
        slots = [normalize_slot(s, i, len(raw_slots), replicas) for i, s in enumerate(raw_slots)] if raw_slots else []
        if raw_slots is not None:
            self.raw["slots"] = raw_slots

        m: dict[str, float] = {}
        if metrics_r.ok and isinstance(metrics_r.data, str):
            self.raw["metrics"] = metrics_r.data
            m = prom.values(prom.parse(metrics_r.data))

        inflight = sum((s["n_decoded"] or 0) for s in slots if s["processing"])
        rates, interval = self._rates(m, inflight, mono, have_slots=raw_slots is not None)
        new_finished = self._track(slots, m, wall, mono, interval) if raw_slots is not None else []
        totals = self._totals(m)

        busy = sum(1 for s in slots if s["processing"])
        deferred = m.get("requests_deferred")
        processing = m.get("requests_processing", busy if raw_slots is not None else None)
        queue = {
            "deferred": deferred,
            "processing": processing,
            "slots_busy": busy if raw_slots is not None else None,
            "slots_total": len(slots) if raw_slots is not None else props.get("total_slots"),
            "waiting_or_running": (deferred or 0) + (processing or 0) if (deferred is not None or processing is not None) else None,
        }

        self.polls += 1
        sample = {
            "t": round(wall, 3),
            "up": 1 if state == "ok" else 0,
            "queue": deferred,
            "active": processing,
            "gen_tps": rates.get("gen_tps"),
            "prompt_tps": rates.get("prompt_tps"),
            "gpus": [
                {k: g.get(k) for k in ("index", "util", "mem_used", "mem_total", "power", "temp")} for g in self._gpus
            ],
        }
        self.history.append(sample)

        self.snapshot = {
            "time": wall,
            "monitor": {
                "started": self.started_at,
                "polls": self.polls,
                "poll_ms": round((time.perf_counter() - t_start) * 1000, 1),
                "history_points": len(self.history),
            },
            "settings": self.settings.public(),
            "server": {
                "url": self.settings.server_url,
                "state": state,
                "state_since": self._state_since,
                "message": health.error if state != "ok" else None,
                "latency_ms": health.latency_ms,
                **props,
                "replicas": replicas or None,
            },
            "endpoints": {
                "health": health.public(),
                "slots": slots_r.public(),
                "metrics": metrics_r.public(),
                "props": props_r.public(),
            },
            "queue": queue,
            "rates": rates,
            "totals": totals,
            "metrics": m,
            "slots": slots,
            "replica_groups": self._replica_groups(slots),
            "gpus": self._gpus,
            "gpu_error": self._gpu_error,
            "finished": list(self.finished)[-50:][::-1],
            "finished_count": self.finished_count,
            "new_finished": len(new_finished),
            "events": list(self.events)[:30],
        }
        return self.snapshot

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _health_state(health: EndpointResult, slots_r: EndpointResult) -> str:
        if health.status is None:
            return "down"
        if health.status == 200:
            return "ok"
        if health.status == 503:
            return "loading"
        return "error"

    @staticmethod
    def _parse_props(p: dict) -> dict:
        if not p:
            return {}
        dgs = p.get("default_generation_settings") or {}
        model_path = p.get("model_path") or ""
        model = p.get("model_alias") or p.get("alias") or (model_path.replace("\\", "/").rsplit("/", 1)[-1] if model_path else None)
        replicas = None
        for k in ("replicas", "n_replicas", "total_replicas"):
            v = p.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                replicas = int(v)
            elif isinstance(v, (list, dict)):  # a list or map of per-replica details
                replicas = len(v)
            if replicas:
                break
        # llamAmpere with -c 0 --slot-ctx A,B: per-slot context sizes
        slot_ctx = p.get("slot_n_ctx")
        if isinstance(slot_ctx, list):
            slot_ctx = [_num(x) for x in slot_ctx]
        elif _num(slot_ctx) is not None:
            slot_ctx = [_num(slot_ctx)]
        else:
            slot_ctx = None
        n_ctx = _num(dgs.get("n_ctx", p.get("n_ctx")))
        if not n_ctx and slot_ctx:
            n_ctx = max((c for c in slot_ctx if c is not None), default=None)
        return {
            "model": model,
            "model_file": model_path.replace("\\", "/").rsplit("/", 1)[-1] if model_path else None,
            "build": p.get("build_info"),
            "total_slots": p.get("total_slots"),
            "n_ctx": n_ctx,
            "slot_n_ctx": slot_ctx,
            "is_sleeping": p.get("is_sleeping"),
            "replicas": replicas,
        }

    def _rates(self, m: dict, inflight: float, mono: float, have_slots: bool) -> tuple[dict, dict | None]:
        prev = self._prev
        cur = {"mono": mono, "m": m, "inflight": inflight, "have_slots": have_slots}
        self._prev = cur
        rates: dict[str, Any] = {
            "server_prompt_tps": m.get("prompt_tokens_seconds"),
            "server_gen_tps": m.get("predicted_tokens_seconds"),
            "busy_slots_per_decode": m.get("n_busy_slots_per_decode"),
        }
        if prev is None:
            return rates, None
        dt = mono - prev["mono"]
        pm = prev["m"]
        restarted = any(
            k in m and k in pm and m[k] < pm[k]
            for k in ("tokens_predicted_total", "prompt_tokens_total", "n_decode_total")
        )
        if restarted:
            self._event("server counters went down: server restarted", "warn")
            self._baseline = None
            self._tracked.clear()
            self._prompt_win.clear()
            return rates, None

        def gen_counter(mm: dict, infl: float) -> float | None:
            base = mm.get("tokens_predicted_total")
            if base is None:
                return infl if have_slots else None
            return base + infl

        g0, g1 = gen_counter(pm, prev["inflight"]), gen_counter(m, inflight)
        if prev["have_slots"] != have_slots:
            g0 = g1 = None
        gen = prom.counter_rate(g0, g1, dt)
        # in-flight tokens of a request cancelled mid-way leave the sum without reaching the counter
        rates["gen_tps"] = round(gen, 1) if gen is not None else None
        pr = prom.counter_rate(pm.get("prompt_tokens_total"), m.get("prompt_tokens_total"), dt)
        rates["prompt_tps_interval"] = round(pr, 1) if pr is not None else None
        # The prompt counter jumps when a whole prompt completes, so a per-poll rate is spiky;
        # report the average over the last PROMPT_WINDOW_S seconds instead.
        win = self._prompt_win
        if m.get("prompt_tokens_total") is not None:
            win.append((mono, m["prompt_tokens_total"]))
            while len(win) > 2 and mono - win[0][0] > PROMPT_WINDOW_S:
                win.popleft()
        pw = prom.counter_rate(win[0][1], win[-1][1], win[-1][0] - win[0][0]) if len(win) >= 2 else None
        rates["prompt_tps"] = round(pw, 1) if pw is not None else None
        dc = prom.counter_rate(pm.get("n_decode_total"), m.get("n_decode_total"), dt)
        rates["decode_calls_ps"] = round(dc, 2) if dc is not None else None

        interval = {
            "dt": dt,
            "d_pred": _delta(pm, m, "tokens_predicted_total"),
            "d_pred_s": _delta(pm, m, "tokens_predicted_seconds_total"),
            "d_prompt": _delta(pm, m, "prompt_tokens_total"),
            "d_prompt_s": _delta(pm, m, "prompt_seconds_total"),
        }
        return rates, interval

    def _totals(self, m: dict) -> dict:
        keys = ("prompt_tokens_total", "prompt_seconds_total", "tokens_predicted_total",
                "tokens_predicted_seconds_total", "n_decode_total")
        if m and self._baseline is None:
            self._baseline = {k: m.get(k) for k in keys}
        t: dict[str, Any] = {
            "prompt_tokens": m.get("prompt_tokens_total"),
            "prompt_s": m.get("prompt_seconds_total"),
            "gen_tokens": m.get("tokens_predicted_total"),
            "gen_s": m.get("tokens_predicted_seconds_total"),
            "n_decode": m.get("n_decode_total"),
            "n_tokens_max": m.get("n_tokens_max"),
        }
        t["avg_prompt_tps"] = _ratio(t["prompt_tokens"], t["prompt_s"])
        t["avg_gen_tps"] = _ratio(t["gen_tokens"], t["gen_s"])
        drafted = m.get("spec_decode_num_draft_tokens_total")
        accepted = m.get("spec_decode_num_accepted_tokens_total")
        t["draft_accept_pct"] = round(100 * accepted / drafted, 1) if drafted and accepted is not None else None
        if self._baseline:
            t["since_monitor"] = {
                "prompt_tokens": _delta(self._baseline, m, "prompt_tokens_total"),
                "gen_tokens": _delta(self._baseline, m, "tokens_predicted_total"),
                "finished_requests": self.finished_count,
            }
        return t

    def _track(self, slots: list[dict], m: dict, wall: float, mono: float, interval: dict | None) -> list[dict]:
        first_poll = self.polls == 0
        seen: set = set()
        ended: list[tuple[TaskTrack, float]] = []
        prompt_done: list[TaskTrack] = []

        for s in slots:
            key = s["id"]
            seen.add(key)
            tr = self._tracked.get(key)
            active = s["processing"] and s["task"] is not None
            if tr is not None and (not active or s["task"] != tr.task):
                ended.append((tr, wall))
                if tr.decode_seen_mono is None:
                    prompt_done.append(tr)  # prompt and generation both ended between polls
                del self._tracked[key]
                tr = None
            if not active:
                continue
            if tr is None:
                tr = TaskTrack(task=s["task"], slot=key, replica=s["replica"], first_seen=wall,
                               first_mono=mono, partial=first_poll)
                self._tracked[key] = tr
            tr.last_seen_mono = mono
            if s["prompt_n"] is not None:
                tr.prompt_n = s["prompt_n"]
            if s["prompt_processed"] is not None:
                tr.prompt_processed = s["prompt_processed"]
            if s["prompt_cached"] is not None:
                tr.prompt_cached = s["prompt_cached"]
            if s["n_decoded"] is not None:
                tr.last_decoded = s["n_decoded"]
                if s["n_decoded"] > 0 and tr.decode_seen_mono is None:
                    tr.decode_seen_mono = mono
                    if not first_poll:
                        prompt_done.append(tr)

        for key in list(self._tracked):  # slot vanished from the list
            if key not in seen:
                tr = self._tracked.pop(key)
                ended.append((tr, wall))

        # exact prompt numbers when exactly one prompt completed in the interval
        if interval and len(prompt_done) == 1 and (interval["d_prompt"] or 0) > 0:
            tr = prompt_done[0]
            tr.processed_exact = interval["d_prompt"]
            tr.prompt_s = interval["d_prompt_s"]

        out = []
        exact_gen = bool(interval) and len(ended) == 1 and (interval["d_pred"] or 0) > 0
        for tr, end in ended:
            gen_n: float | None = tr.last_decoded or None
            gen_s = None
            source = "slots"
            if exact_gen and interval["d_pred"] >= (tr.last_decoded or 0):
                gen_n = interval["d_pred"]
                gen_s = interval["d_pred_s"] or None
                source = "counters"
            processed = tr.processed_exact if tr.processed_exact is not None else tr.prompt_processed
            duration = end - tr.first_seen
            if gen_s is None and tr.decode_seen_mono is not None and gen_n:
                # observed decoding time: from the first poll that saw tokens to the end, plus up to one poll
                gen_s = max(1e-3, mono - tr.decode_seen_mono)
            rec = {
                "task": tr.task,
                "slot": tr.slot,
                "replica": tr.replica,
                "start": tr.first_seen,
                "end": end,
                "duration_s": round(duration, 2),
                "prompt_n": tr.prompt_n,  # prompt size
                "prompt_processed": processed,  # tokens evaluated (the rest came from the cache)
                "prompt_cached": tr.prompt_cached,
                "prompt_s": round(tr.prompt_s, 3) if tr.prompt_s else None,
                "prompt_tps": _ratio(processed, tr.prompt_s),
                "gen_n": gen_n,
                "gen_s": round(gen_s, 3) if gen_s else None,
                "gen_tps": _ratio(gen_n, gen_s),
                "source": source,
                "partial": tr.partial,
            }
            self.finished.append(rec)
            self.finished_count += 1
            out.append(rec)
        return out

    @staticmethod
    def _replica_groups(slots: list[dict]) -> list[dict]:
        groups: dict = {}
        for s in slots:
            g = groups.setdefault(s["replica"], {"replica": s["replica"], "slots": [], "busy": 0})
            g["slots"].append(s["id"])
            g["busy"] += 1 if s["processing"] else 0
        return sorted(groups.values(), key=lambda g: (g["replica"] is None, str(g["replica"])))

    def history_since(self, since: float | None = None) -> list[dict]:
        if since is None:
            return list(self.history)
        return [h for h in self.history if h["t"] > since]


def _delta(a: dict | None, b: dict, key: str) -> float | None:
    if not a or a.get(key) is None or b.get(key) is None:
        return None
    d = b[key] - a[key]
    return d if d >= 0 else None


def _ratio(n: float | None, s: float | None) -> float | None:
    if n is None or not s or s <= 0:
        return None
    return round(n / s, 1)
