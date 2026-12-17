import asyncio
import base64
import json

import httpx
from fastapi.testclient import TestClient

from monitor.app import create_app
from monitor.collector import Collector
from monitor.config import Settings
from monitor.tests.fake_server import FakeLlama
from monitor.tests.test_collector import GPUS

RUNS = [
    {"run_id": "A1_baseline_x", "config": "A1_baseline", "group": "A", "desc": "baseline", "args": ["-c", "1000"],
     "status": "ok", "load_s": 34.5, "vram_delta_mib": {"0": 21245, "1": 223}, "start": "2026-12-17T02:23:58"},
    {"run_id": "A2_broken_x", "config": "A2_broken", "group": "A", "desc": "failed run", "status": "load_failed"},
]
CSV = (
    "run_id,config,test,task,rep,concurrency,prompt_n,prompt_tps,predicted_n,predicted_tps,draft_accept_pct,"
    "wall_s,finish_reason,error,check_ok,check_detail\n"
    "A1_baseline_x,A1_baseline,suite,code,0,1,59,257.4,1024,263.4,72.0,4.1,length,,1,\n"
    "A1_baseline_x,A1_baseline,suite,code,1,1,59,319.1,1024,276.9,76.3,3.9,length,,0,bad json\n"
    "A1_baseline_x,A1_baseline,suite,code,2,1,59,,,,,,,timeout,,\n"
)


def make_client(tmp_path, ui_token=None):
    (tmp_path / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in RUNS) + "\nnot json\n", encoding="utf-8")
    (tmp_path / "requests.csv").write_text(CSV, encoding="utf-8")
    fake = FakeLlama(auto=False)
    settings = Settings(server_url="http://fake", nvidia_smi="off", results_dir=tmp_path, poll_s=1, replicas=2,
                        ui_token=ui_token)
    col = Collector(settings, transport=httpx.ASGITransport(app=fake.app), gpu_reader=lambda: GPUS)

    async def warm():
        await col.poll_once(wall=1000.0, mono=1000.0)
        fake.submit(500, 600)
        fake.submit(500, 600)
        fake.submit(500, 600)
        for _ in range(10):
            fake.step(0.05)
        await col.poll_once(wall=1001.0, mono=1001.0)
        await col.stop()

    asyncio.run(warm())
    app = create_app(settings, collector=col, start_polling=False)
    return TestClient(app)


def test_dashboard_renders(tmp_path):
    with make_client(tmp_path) as c:
        r = c.get("/")
        assert r.status_code == 200
        assert "llama-server monitor" in r.text and 'id="c-queue"' in r.text
        assert "/static/app.js" in r.text
        initial = r.text.split('<script id="initial" type="application/json">')[1].split("</script>")[0]
        assert json.loads(initial)["queue"]["deferred"] == 1
        assert c.get("/static/app.js").status_code == 200
        assert c.get("/static/style.css").status_code == 200


def test_api_status_and_history(tmp_path):
    with make_client(tmp_path) as c:
        s = c.get("/api/status").json()
        assert s["server"]["state"] == "ok"
        assert s["queue"] == {"deferred": 1, "processing": 2, "slots_busy": 2, "slots_total": 2, "waiting_or_running": 3}
        assert len(s["slots"]) == 2 and s["slots"][1]["replica"] == 1
        assert "api_key" not in json.dumps(s["settings"]) or s["settings"]["api_key_set"] is False
        h = c.get("/api/history").json()
        assert len(h["samples"]) == 2 and h["poll_s"] == 1
        assert len(c.get("/api/history", params={"since": 1000.0}).json()["samples"]) == 1
        assert c.get("/api/finished").json()["count"] == 0
        assert "llamacpp:requests_deferred 1" in c.get("/api/raw/metrics").text
        assert isinstance(c.get("/api/raw/slots").json(), list)
        assert c.get("/api/raw/nope").status_code == 404
        assert c.get("/healthz").json()["ok"] is True


def test_results_page_and_api(tmp_path):
    with make_client(tmp_path) as c:
        r = c.get("/results")
        assert r.status_code == 200
        assert "A1_baseline" in r.text and "A2_broken" in r.text and "21245 / 223" in r.text
        runs = c.get("/api/results").json()["runs"]
        a1 = next(x for x in runs if x["config"] == "A1_baseline")
        assert a1["n_requests"] == 3 and a1["n_errors"] == 1
        assert a1["gen_tps_median"] == 270.1 and a1["checks_ok"] == 1 and a1["checks_total"] == 2
        r = c.get("/results", params={"run": "A1_baseline_x"})
        assert "Requests of A1_baseline_x" in r.text and "timeout" in r.text
        assert len(c.get("/api/results", params={"run": "A1_baseline"}).json()["requests"]) == 3


def test_results_missing_dir(tmp_path):
    settings = Settings(server_url="http://fake", nvidia_smi="off", results_dir=tmp_path / "nope")
    app = create_app(settings, collector=Collector(settings), start_polling=False)
    with TestClient(app) as c:
        assert "Folder not found" in c.get("/results").text
        assert c.get("/api/status").json()["server"]["state"] == "starting"


def test_ui_token(tmp_path):
    with make_client(tmp_path, ui_token="letmein") as c:
        assert c.get("/").status_code == 401
        assert c.get("/api/status").status_code == 401
        assert c.get("/healthz").status_code == 200
        assert c.get("/api/status", headers={"Authorization": "Bearer letmein"}).status_code == 200
        basic = base64.b64encode(b"any:letmein").decode()
        assert c.get("/", headers={"Authorization": f"Basic {basic}"}).status_code == 200
        wrong = base64.b64encode(b"any:nope").decode()
        assert c.get("/", headers={"Authorization": f"Basic {wrong}"}).status_code == 401
