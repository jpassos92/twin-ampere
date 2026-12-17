"""FastAPI app: dashboard pages and the JSON API.

Run with `python -m monitor` (see __main__.py) or `uvicorn monitor.app:app` (settings from env vars).
"""

from __future__ import annotations

import base64
import binascii
import secrets
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import __version__, results
from .collector import Collector
from .config import Settings

HERE = Path(__file__).resolve().parent


def _fmt_time(ts: float | str | None) -> str:
    if ts in (None, ""):
        return ""
    if isinstance(ts, str):
        return ts.replace("T", " ")[:19]
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def _fmt_num(v, digits: int = 1) -> str:
    if v is None or v == "":
        return "-"
    if isinstance(v, float):
        return f"{v:,.{digits}f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def _authorized(request: Request, token: str) -> bool:
    auth = request.headers.get("authorization", "")
    scheme, _, value = auth.partition(" ")
    scheme = scheme.lower()
    if scheme == "bearer":
        return secrets.compare_digest(value.strip().encode(), token.encode())
    if scheme == "basic":
        try:
            decoded = base64.b64decode(value.strip()).decode("utf-8", "replace")
        except (binascii.Error, ValueError):
            return False
        _, _, password = decoded.partition(":")
        return secrets.compare_digest(password.encode(), token.encode())
    return False


def create_app(settings: Settings | None = None, collector: Collector | None = None, start_polling: bool = True) -> FastAPI:
    settings = settings or Settings.from_env()
    collector = collector or Collector(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_polling:
            await collector.start()
        try:
            yield
        finally:
            if start_polling:
                await collector.stop()

    app = FastAPI(title="llama-server monitor", version=__version__, lifespan=lifespan,
                  docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json")
    app.state.settings = settings
    app.state.collector = collector

    templates = Jinja2Templates(directory=str(HERE / "templates"))
    templates.env.filters["t"] = _fmt_time
    templates.env.filters["n"] = _fmt_num
    app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")

    if settings.ui_token:
        token = settings.ui_token

        @app.middleware("http")
        async def require_token(request: Request, call_next):
            if request.url.path == "/healthz" or _authorized(request, token):
                return await call_next(request)
            return Response(status_code=401, content="authentication required",
                            headers={"WWW-Authenticate": 'Basic realm="llama-server monitor"'})

    def ctx(request: Request, **kw) -> dict:
        return {"request": request, "settings": settings.public(), "version": __version__, **kw}

    # ---------------------------------------------------------------- pages
    @app.get("/", response_class=HTMLResponse)
    async def dashboard(request: Request):
        return templates.TemplateResponse(request, "index.html", ctx(request, page="live", snap=collector.snapshot))

    @app.get("/results", response_class=HTMLResponse)
    async def results_page(request: Request, run: str | None = None):
        rdir = settings.results_dir
        summary = results.summarize(rdir)
        rows = results.read_requests(rdir, config=run, limit=1000) if run else []
        return templates.TemplateResponse(
            request, "results.html",
            ctx(request, page="results", results_dir=str(rdir), exists=rdir.is_dir(), summary=summary, run=run, rows=rows),
        )

    # ---------------------------------------------------------------- JSON API
    @app.get("/api/status")
    async def api_status():
        return JSONResponse(collector.snapshot or {"time": time.time(), "server": {"state": "starting"}})

    @app.get("/api/history")
    async def api_history(since: float | None = Query(None, description="unix time; only newer samples")):
        return {"poll_s": settings.poll_s, "history_s": settings.history_s, "samples": collector.history_since(since)}

    @app.get("/api/finished")
    async def api_finished(limit: int = Query(200, ge=1, le=10000)):
        items = list(collector.finished)[-limit:][::-1]
        return {"count": collector.finished_count, "items": items}

    @app.get("/api/results")
    async def api_results(run: str | None = None, limit: int = Query(1000, ge=1, le=100000)):
        rdir = settings.results_dir
        if run:
            return {"run": run, "requests": results.read_requests(rdir, config=run, limit=limit)}
        return {"results_dir": str(rdir), "runs": results.summarize(rdir)}

    @app.get("/api/raw/{name}")
    async def api_raw(name: str):
        """Last raw response of the server endpoint (slots, props, metrics): for checking fork-specific fields."""
        if name not in ("slots", "props", "metrics"):
            return JSONResponse({"error": "use slots, props or metrics"}, status_code=404)
        data = collector.raw.get(name)
        if name == "metrics":
            return PlainTextResponse(data or "")
        return JSONResponse(data)

    @app.get("/healthz")
    async def healthz():
        """Liveness of the monitor itself (not of llama-server); never needs the UI token."""
        return {"ok": True, "polls": collector.polls}

    return app


app = create_app()
