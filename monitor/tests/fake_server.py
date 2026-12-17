"""A fake llama-server for developing and testing the monitor without a GPU.

Serves /health, /slots, /metrics and /props, simulating N slots spread over model replicas (default:
2 slots, 2 replicas, like Start-Server.ps1 -Mode Dual), a FIFO queue of deferred requests, prompt
processing (part of each prompt can come from the prompt cache) then token generation, and the server
counters.

Two response flavors:
- "llamampere" (default): what llamAmpere's replica mode returns. Each /slots entry has `replica`,
  `local_id`, `n_prompt_tokens`, `n_prompt_tokens_processed`, `n_prompt_tokens_cache` and
  `next_token` as a one-element list; /props has `replicas` and `slot_n_ctx`.
- "llamacpp": upstream llama.cpp, without those fields (`next_token` is an object).

Run it standalone (from the repository root):

    python -m monitor.tests.fake_server --port 8089
    python -m monitor --server http://127.0.0.1:8089

In tests, drive it deterministically: `fake = FakeLlama(auto=False)`, `fake.submit(...)`,
`fake.step(seconds)`, and point an httpx client at `fake.app` through `httpx.ASGITransport`.
"""

from __future__ import annotations

import argparse
import itertools
import random
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse


@dataclass
class Job:
    task: int
    prompt_n: int
    gen_n: int
    cached: int = 0  # prompt tokens reused from the cache (not evaluated)
    prompt_done: float = 0.0  # starts at `cached`
    n_decoded: float = 0.0
    t_prompt: float = 0.0
    t_gen: float = 0.0


@dataclass
class Slot:
    id: int
    replica: int
    local_id: int
    n_ctx: int
    job: Job | None = None


@dataclass
class FakeLlama:
    n_slots: int = 2
    replicas: int = 2
    n_ctx: int = 153600
    prompt_speed: float = 2500.0  # tok/s per slot
    gen_speed: float = 190.0  # tok/s per slot
    api_key: str | None = None
    flavor: str = "llamampere"  # or "llamacpp" (no replica / prompt-cache fields)
    replica_of: list[int] | None = None  # slot -> replica; default: even, in-order split
    loading_s: float = 0.0
    seed: int = 1
    auto: bool = True  # run a background thread with random arrivals
    rate: float = 0.5  # mean arrivals per second when auto

    slots: list[Slot] = field(init=False)
    queue: deque = field(init=False)

    def __post_init__(self) -> None:
        per = max(1, -(-self.n_slots // self.replicas))
        rep = self.replica_of or [i // per for i in range(self.n_slots)]
        self.slots = []
        for i in range(self.n_slots):
            local = sum(1 for j in range(i) if rep[j] == rep[i])
            self.slots.append(Slot(i, rep[i], local, self.n_ctx))
        self.queue = deque()
        self.lock = threading.Lock()
        self.rng = random.Random(self.seed)
        self.task_ids = itertools.count(0)
        self.started = time.monotonic()
        self.c = dict(prompt_tokens_total=0, prompt_seconds_total=0.0, tokens_predicted_total=0,
                      tokens_predicted_seconds_total=0.0, n_decode_total=0, n_tokens_max=0,
                      spec_decode_num_draft_tokens_total=0, spec_decode_num_accepted_tokens_total=0)
        self.bucket = dict(prompt_n=0, prompt_s=0.0, pred_n=0, pred_s=0.0)
        self.finished: list[Job] = []
        self.app = self._make_app()

    # ---------------------------------------------------------------- simulation
    def submit(self, prompt_n: int, gen_n: int, cached: int = 0) -> int:
        cached = max(0, min(cached, prompt_n - 1))  # at least one prompt token is always evaluated
        with self.lock:
            job = Job(task=next(self.task_ids), prompt_n=prompt_n, gen_n=gen_n, cached=cached,
                      prompt_done=float(cached))
            self.queue.append(job)
            self._assign()
            return job.task

    def _assign(self) -> None:
        for s in self.slots:
            if s.job is None and self.queue:
                s.job = self.queue.popleft()

    def step(self, dt: float) -> None:
        with self.lock:
            self._assign()
            busy = [s for s in self.slots if s.job]
            if busy:
                self.c["n_decode_total"] += max(1, int(dt * 60))
            for s in busy:
                j = s.job
                left = dt
                if j.prompt_done < j.prompt_n:
                    need = (j.prompt_n - j.prompt_done) / self.prompt_speed
                    use = min(left, need)
                    j.prompt_done += use * self.prompt_speed
                    j.t_prompt += use
                    left -= use
                    if j.prompt_done >= j.prompt_n - 1e-6:
                        j.prompt_done = j.prompt_n
                        evaluated = j.prompt_n - j.cached  # llama.cpp counts evaluated tokens only
                        self.c["prompt_tokens_total"] += evaluated
                        self.c["prompt_seconds_total"] += j.t_prompt
                        self.bucket["prompt_n"] += evaluated
                        self.bucket["prompt_s"] += j.t_prompt
                        j.n_decoded = 1  # first token sampled with the prompt
                if left > 0 and j.prompt_done >= j.prompt_n:
                    speed = self.gen_speed * (0.85 + 0.3 * self.rng.random())
                    use = min(left, (j.gen_n - j.n_decoded) / speed)
                    j.n_decoded = min(j.gen_n, j.n_decoded + use * speed)
                    j.t_gen += use
                if j.prompt_done >= j.prompt_n and j.n_decoded >= j.gen_n:
                    n = int(j.gen_n)
                    self.c["tokens_predicted_total"] += n
                    self.c["tokens_predicted_seconds_total"] += j.t_gen
                    self.c["n_tokens_max"] = max(self.c["n_tokens_max"], j.prompt_n + n)
                    drafted = int(n * 0.9)
                    self.c["spec_decode_num_draft_tokens_total"] += drafted
                    self.c["spec_decode_num_accepted_tokens_total"] += int(drafted * 0.74)
                    self.bucket["pred_n"] += n
                    self.bucket["pred_s"] += j.t_gen
                    self.finished.append(j)
                    s.job = None
            self._assign()

    def _random_traffic(self, stop: threading.Event) -> None:
        last = time.monotonic()
        while not stop.wait(0.05):
            now = time.monotonic()
            dt, last = now - last, now
            if self.rng.random() < self.rate * dt:
                burst = 1 if self.rng.random() < 0.8 else self.rng.randint(2, 4)
                for _ in range(burst):
                    prompt_n = int(self.rng.choice([60, 400, 1500, 6000, 24000]))
                    cached = int(prompt_n * self.rng.choice([0, 0, 0.5, 0.9]))  # chat turns reuse the cache
                    self.submit(prompt_n, int(self.rng.choice([128, 400, 1024, 2048])), cached)
            self.step(dt)

    # ---------------------------------------------------------------- HTTP
    def _slots_json(self) -> list[dict]:
        out = []
        for s in self.slots:
            j = s.job
            next_token = {
                "has_next_token": j is not None,
                "has_new_line": False,
                "n_remain": int(j.gen_n - j.n_decoded) if j else -1,
                "n_decoded": int(j.n_decoded) if j else 0,
            }
            params = {"n_predict": j.gen_n if j else -1, "temperature": 0.8, "seed": 4294967295,
                      "speculative.n_max": 16}
            if self.flavor == "llamampere":
                # key order as observed on a live llamAmpere Dual server
                d = {
                    "id": s.id,
                    "n_ctx": s.n_ctx,
                    "speculative": True,
                    "is_processing": j is not None,
                    "id_task": j.task if j else -1,
                    "n_prompt_tokens": j.prompt_n if j else 0,
                    "n_prompt_tokens_processed": int(j.prompt_done - j.cached) if j else 0,
                    "n_prompt_tokens_cache": j.cached if j else 0,
                    "params": params,
                    "next_token": [next_token],
                    "local_id": s.local_id,
                    "replica": s.replica,
                }
            else:
                d = {
                    "id": s.id,
                    "id_task": j.task if j else -1,
                    "n_ctx": s.n_ctx,
                    "speculative": True,
                    "is_processing": j is not None,
                    "params": params,
                    "next_token": {**next_token, "stopping_word": ""},
                }
            out.append(d)
        return out

    def _metrics_text(self) -> str:
        with self.lock:
            b = self.bucket
            gauges = {
                "prompt_tokens_seconds": (b["prompt_n"] / b["prompt_s"]) if b["prompt_s"] else 0.0,
                "predicted_tokens_seconds": (b["pred_n"] / b["pred_s"]) if b["pred_s"] else 0.0,
                "requests_processing": sum(1 for s in self.slots if s.job),
                "requests_deferred": len(self.queue),
                "n_busy_slots_per_decode": float(sum(1 for s in self.slots if s.job)),
            }
            self.bucket = dict(prompt_n=0, prompt_s=0.0, pred_n=0, pred_s=0.0)  # llama.cpp resets per /metrics call
            counters = dict(self.c)
        lines = []
        for name, v in counters.items():
            lines += [f"# HELP llamacpp:{name} {name.replace('_', ' ')}.", f"# TYPE llamacpp:{name} counter",
                      f"llamacpp:{name} {v}"]
        for name, v in gauges.items():
            lines += [f"# HELP llamacpp:{name} {name.replace('_', ' ')}.", f"# TYPE llamacpp:{name} gauge",
                      f"llamacpp:{name} {v}"]
        return "\n".join(lines) + "\n"

    def _make_app(self) -> FastAPI:
        stop = threading.Event()

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            th = None
            if self.auto:
                th = threading.Thread(target=self._random_traffic, args=(stop,), daemon=True)
                th.start()
            yield
            stop.set()

        app = FastAPI(lifespan=lifespan)

        def denied(request: Request) -> JSONResponse | None:
            if not self.api_key:
                return None
            if request.headers.get("authorization") == f"Bearer {self.api_key}":
                return None
            return JSONResponse({"error": {"code": 401, "message": "Invalid API Key", "type": "authentication_error"}},
                                status_code=401)

        @app.get("/health")
        async def health():
            if time.monotonic() - self.started < self.loading_s:
                return JSONResponse({"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}},
                                    status_code=503)
            return {"status": "ok"}

        @app.get("/slots")
        async def slots(request: Request):
            return denied(request) or JSONResponse(self._slots_json())

        @app.get("/metrics")
        async def metrics(request: Request):
            return denied(request) or PlainTextResponse(self._metrics_text(), media_type="text/plain; version=0.0.4")

        @app.get("/props")
        async def props(request: Request):
            body = {
                "default_generation_settings": {"id": 0, "id_task": -1, "n_ctx": self.n_ctx, "is_processing": False,
                                                "params": {"n_predict": -1}},
                "total_slots": self.n_slots,
                "model_alias": "qwen4",
                "model_path": "models/Qwen4-35B-A3B-fake.gguf",
                "modalities": {"vision": False},
                "build_info": "b0000-fake",
                "is_sleeping": False,
            }
            if self.flavor == "llamampere":
                body.update({
                    "model_ftype": "fake",
                    "endpoint_slots": True,
                    "endpoint_props": False,
                    "endpoint_metrics": True,
                    "slot_n_ctx": [s.n_ctx for s in self.slots],
                    "replicas": self.replicas,
                })
            return denied(request) or JSONResponse(body)

        @app.post("/fake/submit")
        async def fake_submit(prompt_n: int = 500, gen_n: int = 512, cached: int = 0):
            return {"task": self.submit(prompt_n, gen_n, cached)}

        return app


def main() -> None:
    p = argparse.ArgumentParser(description="fake llama-server for the monitor")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8089)
    p.add_argument("--slots", type=int, default=2)
    p.add_argument("--replicas", type=int, default=2)
    p.add_argument("--rate", type=float, default=0.2, help="mean request arrivals per second")
    p.add_argument("--api-key", default=None)
    p.add_argument("--flavor", choices=["llamampere", "llamacpp"], default="llamampere",
                   help="llamampere: /slots with replica, local_id and prompt-cache fields; llamacpp: upstream format")
    p.add_argument("--loading", type=float, default=0.0, help="answer 503 'Loading model' for this many seconds")
    a = p.parse_args()
    import uvicorn

    fake = FakeLlama(n_slots=a.slots, replicas=a.replicas, rate=a.rate, api_key=a.api_key,
                     flavor=a.flavor, loading_s=a.loading)
    uvicorn.run(fake.app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
