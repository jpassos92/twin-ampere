"""Entry point: `python -m monitor [--server URL] [--port 8095] ...` (run from the repository root)."""

from __future__ import annotations

import logging
import sys

import uvicorn

from .app import create_app
from .config import parse_args


def main(argv: list[str] | None = None) -> int:
    settings = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per poll request otherwise
    log = logging.getLogger("monitor")
    log.info("monitoring %s every %.1fs; UI on http://%s:%d", settings.server_url, settings.poll_s,
             settings.host, settings.port)
    if settings.host not in ("127.0.0.1", "localhost", "::1") and not settings.ui_token:
        log.warning("UI bound to %s without --ui-token: anyone who can reach this port sees the server status",
                    settings.host)
    app = create_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
