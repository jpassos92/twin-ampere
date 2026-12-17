"""Settings for the monitor: defaults, then environment variables, then command-line arguments."""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


@dataclass
class Settings:
    server_url: str = "http://127.0.0.1:8080"
    api_key: str | None = field(default=None, repr=False)
    poll_s: float = 3.0
    host: str = "127.0.0.1"
    port: int = 8095
    results_dir: Path = DEFAULT_RESULTS_DIR
    history_s: float = 3600.0
    max_finished: int = 500
    replicas: int = 0  # 0 = unknown / take it from the server if it reports it
    nvidia_smi: str = "nvidia-smi"  # path, or "off" to disable GPU polling
    request_timeout_s: float = 4.0
    props_every_s: float = 30.0
    ui_token: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.server_url = self.server_url.rstrip("/")
        self.poll_s = max(0.5, float(self.poll_s))
        self.history_s = max(60.0, float(self.history_s))
        self.results_dir = Path(self.results_dir)

    @property
    def gpu_enabled(self) -> bool:
        return self.nvidia_smi.lower() not in ("off", "none", "0", "false", "")

    def public(self) -> dict:
        """Settings safe to show in the UI and the JSON API (no secrets)."""
        d = asdict(self)
        d.pop("api_key")
        d.pop("ui_token")
        d["results_dir"] = str(self.results_dir)
        d["api_key_set"] = bool(self.api_key)
        d["ui_auth"] = bool(self.ui_token)
        return d

    @classmethod
    def from_env(cls) -> "Settings":
        kw: dict = {}
        mapping = {
            "MONITOR_SERVER_URL": ("server_url", str),
            "MONITOR_POLL_S": ("poll_s", float),
            "MONITOR_HOST": ("host", str),
            "MONITOR_PORT": ("port", int),
            "MONITOR_RESULTS_DIR": ("results_dir", Path),
            "MONITOR_HISTORY_S": ("history_s", float),
            "MONITOR_MAX_FINISHED": ("max_finished", int),
            "MONITOR_REPLICAS": ("replicas", int),
            "MONITOR_NVIDIA_SMI": ("nvidia_smi", str),
            "MONITOR_TIMEOUT_S": ("request_timeout_s", float),
            "MONITOR_UI_TOKEN": ("ui_token", str),
        }
        for env, (attr, conv) in mapping.items():
            raw = _env(env)
            if raw is not None:
                kw[attr] = conv(raw)
        # llama-server itself reads LLAMA_API_KEY, so the same variable works for both.
        api_key = _env("MONITOR_API_KEY") or _env("LLAMA_API_KEY")
        if api_key:
            kw["api_key"] = api_key
        return cls(**kw)


def parse_args(argv: list[str] | None = None) -> Settings:
    s = Settings.from_env()
    p = argparse.ArgumentParser(
        prog="python -m monitor",
        description="Web dashboard for a running llama-server (queue, slots, metrics, GPUs).",
    )
    p.add_argument("--server", default=s.server_url, help="llama-server base URL (env MONITOR_SERVER_URL)")
    p.add_argument("--api-key", default=None,
                   help="llama-server API key, sent as 'Authorization: Bearer' (env MONITOR_API_KEY or LLAMA_API_KEY; "
                        "prefer the env var: arguments are visible in the process list)")
    p.add_argument("--poll", type=float, default=s.poll_s, help="poll interval in seconds (env MONITOR_POLL_S)")
    p.add_argument("--host", default=s.host, help="UI bind address (env MONITOR_HOST)")
    p.add_argument("--port", type=int, default=s.port, help="UI port (env MONITOR_PORT)")
    p.add_argument("--results-dir", default=str(s.results_dir),
                   help="benchmark results folder with runs.jsonl / requests.csv (env MONITOR_RESULTS_DIR)")
    p.add_argument("--history", type=float, default=s.history_s, help="seconds of history kept in memory (env MONITOR_HISTORY_S)")
    p.add_argument("--replicas", type=int, default=s.replicas,
                   help="model replicas (--replicas of llama-server) to group slots by GPU; 0 = unknown (env MONITOR_REPLICAS)")
    p.add_argument("--nvidia-smi", default=s.nvidia_smi, help="nvidia-smi path, or 'off' (env MONITOR_NVIDIA_SMI)")
    p.add_argument("--ui-token", default=None,
                   help="require this token to open the UI (HTTP Basic password or Bearer) (env MONITOR_UI_TOKEN)")
    a = p.parse_args(argv)
    return Settings(
        server_url=a.server,
        api_key=a.api_key or s.api_key,
        poll_s=a.poll,
        host=a.host,
        port=a.port,
        results_dir=Path(a.results_dir),
        history_s=a.history,
        max_finished=s.max_finished,
        replicas=a.replicas,
        nvidia_smi=a.nvidia_smi,
        request_timeout_s=s.request_timeout_s,
        props_every_s=s.props_every_s,
        ui_token=a.ui_token or s.ui_token,
    )
