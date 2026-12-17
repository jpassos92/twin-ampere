"""Minimal parser for the Prometheus text exposition format served by llama-server /metrics.

Only what llama-server emits is needed: `# HELP` / `# TYPE` comments and sample lines of the form
`name{label="value",...} number [timestamp]`. Unknown or malformed lines are skipped, never fatal.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

_SAMPLE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)"
    r"(?:\{(?P<labels>.*)\})?"
    r"\s+(?P<value>\S+)"
    r"(?:\s+(?P<ts>-?\d+))?\s*$"
)
_LABEL_RE = re.compile(r'\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"((?:[^"\\]|\\.)*)"\s*,?')


@dataclass
class Metric:
    name: str
    type: str = "untyped"
    help: str = ""
    # label tuple (sorted (key, value) pairs) -> value
    samples: dict[tuple[tuple[str, str], ...], float] = field(default_factory=dict)

    @property
    def value(self) -> float | None:
        """Value of the unlabelled sample, or the sum over labelled samples."""
        if () in self.samples:
            return self.samples[()]
        if self.samples:
            return sum(self.samples.values())
        return None


def _parse_value(text: str) -> float | None:
    low = text.lower()
    if low in ("nan",):
        return math.nan
    if low in ("+inf", "inf"):
        return math.inf
    if low == "-inf":
        return -math.inf
    try:
        return float(text)
    except ValueError:
        return None


def _parse_labels(text: str | None) -> tuple[tuple[str, str], ...]:
    if not text:
        return ()
    pairs = []
    for m in _LABEL_RE.finditer(text):
        value = m.group(2).replace('\\"', '"').replace("\\n", "\n").replace("\\\\", "\\")
        pairs.append((m.group(1), value))
    return tuple(sorted(pairs))


def parse(text: str) -> dict[str, Metric]:
    """Parse exposition text into {metric name: Metric}."""
    metrics: dict[str, Metric] = {}

    def get(name: str) -> Metric:
        if name not in metrics:
            metrics[name] = Metric(name=name)
        return metrics[name]

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            parts = line.split(None, 3)
            if len(parts) >= 3 and parts[1] in ("HELP", "TYPE"):
                m = get(parts[2])
                rest = parts[3] if len(parts) > 3 else ""
                if parts[1] == "HELP":
                    m.help = rest
                else:
                    m.type = rest.strip() or "untyped"
            continue
        sm = _SAMPLE_RE.match(line)
        if not sm:
            continue
        value = _parse_value(sm.group("value"))
        if value is None:
            continue
        get(sm.group("name")).samples[_parse_labels(sm.group("labels"))] = value
    return metrics


def values(metrics: dict[str, Metric], prefix: str = "llamacpp:") -> dict[str, float]:
    """Flatten to {short name: value}, dropping `prefix` (unlabelled value or sum of labelled ones)."""
    out: dict[str, float] = {}
    for name, m in metrics.items():
        v = m.value
        if v is None:
            continue
        short = name[len(prefix):] if name.startswith(prefix) else name
        out[short] = v
    return out


def counter_rate(prev: float | None, cur: float | None, dt: float) -> float | None:
    """Per-second rate of a monotonically increasing counter between two polls.

    Returns None when either value is missing, the interval is not positive, or the counter went
    down (the server restarted and its counters started again from zero).
    """
    if prev is None or cur is None or dt <= 0:
        return None
    if any(math.isnan(x) or math.isinf(x) for x in (prev, cur)):
        return None
    delta = cur - prev
    if delta < 0:
        return None
    return delta / dt
