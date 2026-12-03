"""Tiny in-memory latency recorder for observability (GET /metrics).

Each component records how long it took (graph nodes, whole interview turns,
retrieval, speech-to-text, text-to-speech). LLM calls are recorded by
llm_service (with provider and token usage). Nothing personal is stored:
only a kind, a name and a duration.
"""

import statistics
import threading
from collections import defaultdict, deque

_timings: defaultdict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=2000))
_lock = threading.Lock()


def record(kind: str, name: str, milliseconds: float) -> None:
    with _lock:
        _timings[(kind, name)].append(milliseconds)


def summary() -> dict:
    """{kind: {name: {count, avg_ms, p50_ms, p95_ms, max_ms}}}"""
    result: dict = {}
    with _lock:
        items = {key: list(values) for key, values in _timings.items()}
    for (kind, name), values in sorted(items.items()):
        ordered = sorted(values)
        result.setdefault(kind, {})[name] = {
            "count": len(values),
            "avg_ms": round(statistics.mean(values)),
            "p50_ms": round(ordered[len(ordered) // 2]),
            "p95_ms": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]),
            "max_ms": round(ordered[-1]),
        }
    return result


def reset() -> None:
    with _lock:
        _timings.clear()
