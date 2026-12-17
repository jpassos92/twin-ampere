import asyncio

import httpx
import pytest

from monitor.collector import Collector, normalize_slot, parse_gpu_csv
from monitor.config import Settings
from monitor.tests.fake_server import FakeLlama

GPUS = [
    {"index": 0, "name": "NVIDIA GeForce RTX 3090", "util": 97.0, "mem_used": 22100.0, "mem_total": 24576.0,
     "power": 310.5, "temp": 66.0, "sm_clock": 1890.0},
    {"index": 1, "name": "NVIDIA GeForce RTX 3090", "util": 3.0, "mem_used": 21900.0, "mem_total": 24576.0,
     "power": 41.0, "temp": 45.0, "sm_clock": 210.0},
]


class Harness:
    """Collector wired to a FakeLlama through an in-process ASGI transport, with a manual clock."""

    def __init__(self, fake: FakeLlama | None = None, transport=None, gpu_reader=lambda: GPUS, **kw):
        self.fake = fake or FakeLlama(auto=False)
        kw.setdefault("poll_s", 0.5)
        self.settings = Settings(server_url="http://fake", nvidia_smi="off", **kw)
        self.col = Collector(self.settings, transport=transport or httpx.ASGITransport(app=self.fake.app),
                             gpu_reader=gpu_reader)
        self.t = 1_000_000.0

    async def poll(self, advance: float = 0.0) -> dict:
        steps = int(round(advance / 0.05))
        for _ in range(steps):
            self.fake.step(0.05)
        self.t += advance
        return await self.col.poll_once(wall=self.t, mono=self.t)

    async def close(self):
        await self.col.stop()


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------- pure helpers
def test_normalize_slot_current_format():
    raw = {"id": 1, "id_task": 42, "n_ctx": 153600, "speculative": True, "is_processing": True,
           "params": {"n_predict": 1024}, "next_token": {"n_decoded": 300, "n_remain": 724}}
    s = normalize_slot(raw, 1, 2, replicas=2)
    assert s["task"] == 42 and s["processing"] and s["n_decoded"] == 300 and s["n_remain"] == 724
    assert s["n_predict"] == 1024 and s["n_ctx"] == 153600
    assert s["replica"] == 1  # inferred: 2 slots over 2 replicas


def test_normalize_slot_idle_old_format_and_missing_fields():
    s = normalize_slot({"id": 0, "task_id": -1, "state": 0, "next_token": [{"n_decoded": 77}]}, 0, 4, replicas=0)
    assert not s["processing"] and s["task"] is None and s["n_decoded"] is None and s["replica"] is None
    s = normalize_slot({}, 3, 4, replicas=2)
    assert s["id"] == 3 and s["replica"] == 1 and not s["processing"]


def test_normalize_slot_prefers_server_replica_and_fork_fields():
    raw = {"id": 0, "id_task": 5, "is_processing": True, "replica": 1, "n_prompt_tokens": 900, "n_past": 1200,
           "next_token": {"n_decoded": 10}}
    s = normalize_slot(raw, 0, 2, replicas=2)
    assert s["replica"] == 1 and s["prompt_n"] == 900 and s["ctx_used"] == 1200


def test_parse_gpu_csv():
    text = ("0, NVIDIA GeForce RTX 3090, 97, 22100, 24576, 310.52, 66, 1890\n"
            "1, NVIDIA GeForce RTX 3090, [N/A], 21900, 24576, [Not Supported], 45, 210\n"
            "garbage\n")
    g = parse_gpu_csv(text)
    assert len(g) == 2
    assert g[0]["index"] == 0 and g[0]["util"] == 97 and g[0]["power"] == pytest.approx(310.52)
    assert g[1]["util"] is None and g[1]["power"] is None and g[1]["name"] == "NVIDIA GeForce RTX 3090"


# ---------------------------------------------------------------- against the fake server
def test_queue_slots_props_and_gpus():
    async def scenario():
        h = Harness(replicas=2)
        s = await h.poll()
        assert s["server"]["state"] == "ok"
        assert s["server"]["model"] == "qwen4" and s["server"]["total_slots"] == 2 and s["server"]["n_ctx"] == 153600
        assert s["queue"]["deferred"] == 0 and s["queue"]["processing"] == 0
        for _ in range(3):
            h.fake.submit(1000, 400)
        s = await h.poll(0.1)
        assert s["queue"]["deferred"] == 1
        assert s["queue"]["processing"] == 2 and s["queue"]["slots_busy"] == 2
        assert [g["replica"] for g in s["replica_groups"]] == [0, 1]
        assert all(g["busy"] == 1 for g in s["replica_groups"])
        assert s["gpus"][0]["util"] == 97 and s["gpu_error"] is None
        assert len(h.col.history) == 2 and h.col.history[-1]["queue"] == 1
        await h.close()

    run(scenario())


def test_single_request_exact_metrics_and_rates():
    async def scenario():
        h = Harness(fake=FakeLlama(auto=False, gen_speed=200, prompt_speed=2500))
        await h.poll()
        h.fake.submit(1000, 400)
        await h.poll(0.1)
        rates_seen = []
        for _ in range(20):
            s = await h.poll(0.5)
            if s["rates"].get("gen_tps"):
                rates_seen.append(s["rates"]["gen_tps"])
            if s["finished_count"]:
                break
        assert s["finished_count"] == 1
        rec = s["finished"][0]
        assert rec["source"] == "counters"
        assert rec["prompt_n"] == 1000 and rec["prompt_processed"] == 1000 and rec["prompt_cached"] == 0
        assert rec["gen_n"] == 400
        assert 160 < rec["gen_tps"] < 240
        assert 2000 < rec["prompt_tps"] < 3000
        assert rec["replica"] == 0 and rec["partial"] is False
        # live generation rate in intervals fully spent decoding is close to the slot speed
        # (the first interval includes prompt time, the last one ends early)
        mid = rates_seen[1:-1]
        assert mid and all(160 < r < 240 for r in mid), rates_seen
        assert s["totals"]["gen_tokens"] == 400 and s["totals"]["prompt_tokens"] == 1000
        assert 0 < s["rates"]["prompt_tps"] < 1000  # 1000 tokens spread over the 30 s window so far
        assert s["totals"]["since_monitor"]["gen_tokens"] == 400
        assert s["totals"]["draft_accept_pct"] == pytest.approx(74.0, abs=1)
        await h.close()

    run(scenario())


def test_two_requests_ending_together_are_approximate():
    async def scenario():
        fake = FakeLlama(auto=False, gen_speed=200)
        h = Harness(fake=fake)
        await h.poll()
        fake.submit(100, 300)
        fake.submit(100, 300)
        await h.poll(0.5)
        s = await h.poll(5.0)  # both end inside this one interval
        assert s["finished_count"] == 2
        for rec in s["finished"]:
            assert rec["source"] == "slots"
            assert rec["gen_n"] is not None and rec["gen_n"] <= 300
        await h.close()

    run(scenario())


def test_partial_request_running_before_first_poll():
    async def scenario():
        fake = FakeLlama(auto=False)
        fake.submit(100, 2000)
        fake.step(1.0)
        h = Harness(fake=fake)
        s = await h.poll()
        assert s["slots"][0]["processing"]
        for _ in range(40):
            s = await h.poll(0.5)
            if s["finished_count"]:
                break
        assert s["finished"][0]["partial"] is True
        await h.close()

    run(scenario())


def test_server_restart_detected():
    async def scenario():
        fake = FakeLlama(auto=False)
        h = Harness(fake=fake)
        await h.poll()
        fake.submit(100, 100)
        await h.poll(2.0)
        await h.poll(0.5)
        for k in fake.c:
            fake.c[k] = 0
        s = await h.poll(0.5)
        assert any("restarted" in e["text"] for e in s["events"])
        assert s["rates"].get("gen_tps") is None
        s = await h.poll(0.5)
        assert s["rates"]["gen_tps"] == 0
        await h.close()

    run(scenario())


def test_server_down():
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    async def scenario():
        h = Harness(transport=httpx.MockTransport(refuse))
        s = await h.poll()
        assert s["server"]["state"] == "down"
        assert s["slots"] == [] and s["queue"]["deferred"] is None
        assert "ConnectError" in s["endpoints"]["health"]["error"]
        s = await h.poll(1.0)
        assert s["server"]["state"] == "down"
        await h.close()

    run(scenario())


def test_loading_state():
    async def scenario():
        h = Harness(fake=FakeLlama(auto=False, loading_s=1e9))
        s = await h.poll()
        assert s["server"]["state"] == "loading"
        assert s["server"]["message"] == "Loading model"
        await h.close()

    run(scenario())


def test_api_key_sent_and_required():
    async def scenario():
        fake = FakeLlama(auto=False, api_key="secret")
        h = Harness(fake=fake)
        s = await h.poll()
        assert s["server"]["state"] == "ok"  # /health is public
        assert s["endpoints"]["slots"]["status"] == 401
        assert s["endpoints"]["slots"]["error"] == "Invalid API Key"
        await h.close()
        h = Harness(fake=fake, api_key="secret")
        s = await h.poll()
        assert s["endpoints"]["slots"]["ok"] and s["endpoints"]["metrics"]["ok"]
        assert "api_key" not in s["settings"] and s["settings"]["api_key_set"] is True
        await h.close()

    run(scenario())


def test_replica_grouping_uses_slot_field_over_even_split():
    """llamAmpere sends `replica` per slot; it wins over --replicas and the in-order split."""
    async def scenario():
        # interleaved on purpose: an even, in-order split would say [0, 0, 1, 1]
        fake = FakeLlama(auto=False, n_slots=4, replicas=2, replica_of=[0, 1, 0, 1])
        h = Harness(fake=fake, replicas=2)
        s = await h.poll()
        assert [x["replica"] for x in s["slots"]] == [0, 1, 0, 1]
        assert [x["local_id"] for x in s["slots"]] == [0, 0, 1, 1]
        assert all(x["replica_source"] == "server" for x in s["slots"])
        assert [(g["replica"], g["slots"]) for g in s["replica_groups"]] == [(0, [0, 2]), (1, [1, 3])]
        fake.submit(100, 5000)
        fake.submit(100, 5000)  # slots 0 and 1: one per replica
        s = await h.poll(0.2)
        assert [g["busy"] for g in s["replica_groups"]] == [1, 1]
        await h.close()

    run(scenario())


def test_replica_count_from_props():
    async def scenario():
        h = Harness(fake=FakeLlama(auto=False, n_slots=2, replicas=2))  # monitor has no --replicas
        s = await h.poll()
        assert s["server"]["replicas"] == 2
        assert s["server"]["slot_n_ctx"] == [153600, 153600]
        assert [x["replica"] for x in s["slots"]] == [0, 1]
        await h.close()

    run(scenario())


def test_upstream_format_falls_back_to_even_split():
    async def scenario():
        fake = FakeLlama(auto=False, n_slots=4, replicas=2, flavor="llamacpp")
        h = Harness(fake=fake, replicas=2)
        s = await h.poll()
        assert [x["replica"] for x in s["slots"]] == [0, 0, 1, 1]
        assert all(x["replica_source"] == "even split" for x in s["slots"])
        await h.close()
        h = Harness(fake=fake)  # no replica count anywhere: no grouping
        s = await h.poll()
        assert [x["replica"] for x in s["slots"]] == [None] * 4
        assert s["server"]["replicas"] is None
        await h.close()

    run(scenario())


def test_normalize_slot_observed_llamampere_entry():
    """A /slots entry shaped like the one seen on a live llamAmpere Dual server."""
    raw = {"id": 1, "n_ctx": 153600, "speculative": True, "is_processing": True, "id_task": 57,
           "n_prompt_tokens": 734, "n_prompt_tokens_processed": 63, "n_prompt_tokens_cache": 671,
           "params": {"n_predict": -1},
           "next_token": [{"has_next_token": True, "has_new_line": False, "n_remain": -1, "n_decoded": 12}],
           "local_id": 0, "replica": 1}
    s = normalize_slot(raw, 1, 2, replicas=0)
    assert s["replica"] == 1 and s["local_id"] == 0 and s["replica_source"] == "server"
    assert s["prompt_n"] == 734  # the prompt size, not the 63 evaluated tokens
    assert s["prompt_processed"] == 63 and s["prompt_cached"] == 671
    assert s["n_decoded"] == 12 and s["task"] == 57
    # without n_prompt_tokens, the processed count is not taken as the prompt size
    s = normalize_slot({**raw, "n_prompt_tokens": None}, 1, 2, replicas=0)
    assert s["prompt_n"] is None and s["prompt_processed"] == 63


def test_prompt_cache_hit_counts_processed_tokens_only():
    async def scenario():
        h = Harness(fake=FakeLlama(auto=False, gen_speed=200, prompt_speed=2500))
        await h.poll()
        h.fake.submit(1000, 300, cached=900)
        await h.poll(0.02)
        for _ in range(20):
            s = await h.poll(0.5)
            if s["finished_count"]:
                break
        rec = s["finished"][0]
        assert rec["prompt_n"] == 1000
        assert rec["prompt_processed"] == 100 and rec["prompt_cached"] == 900
        assert 2000 < rec["prompt_tps"] < 3000  # 100 tokens / 0.04 s, not 1000 / 0.04 s
        assert s["totals"]["prompt_tokens"] == 100
        await h.close()

    run(scenario())


def test_gpu_reader_missing():
    def missing():
        raise FileNotFoundError("nvidia-smi")

    async def scenario():
        h = Harness(gpu_reader=missing)
        s = await h.poll()
        assert s["gpus"] == [] and s["gpu_error"] == "nvidia-smi not found"
        await h.close()

    run(scenario())


def test_history_is_bounded():
    async def scenario():
        h = Harness(poll_s=30, history_s=60)  # maxlen = 60/30 + 1 -> at least 10
        for _ in range(15):
            await h.poll(1.0)
        assert len(h.col.history) == h.col.history.maxlen == 10
        since = h.col.history[-3]["t"]
        assert len(h.col.history_since(since)) == 2
        await h.close()

    run(scenario())
