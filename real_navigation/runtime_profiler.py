from __future__ import annotations

import atexit
import os
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator


_DISABLED_VALUES = {"0", "false", "no", "off"}


@dataclass
class _Metric:
    count: int = 0
    total_sec: float = 0.0
    min_sec: float | None = None
    max_sec: float = 0.0

    def add(self, elapsed_sec: float) -> None:
        self.count += 1
        self.total_sec += float(elapsed_sec)
        self.max_sec = max(self.max_sec, float(elapsed_sec))
        self.min_sec = float(elapsed_sec) if self.min_sec is None else min(self.min_sec, float(elapsed_sec))

    @property
    def avg_sec(self) -> float:
        return self.total_sec / self.count if self.count else 0.0


class RuntimeProfiler:
    """Low-overhead module latency collector for long-running robot loops."""

    def __init__(self) -> None:
        value = str(os.environ.get("REAL_NAVIGATION_PROFILER", "1")).strip().lower()
        self.enabled = value not in _DISABLED_VALUES
        self._metrics: dict[str, _Metric] = {}
        self._lock = threading.Lock()
        self._reported = False
        self._started_at = time.perf_counter()

    def record(self, name: str, elapsed_sec: float) -> None:
        if not self.enabled or elapsed_sec < 0.0:
            return
        label = str(name).strip()
        if not label:
            return
        with self._lock:
            metric = self._metrics.setdefault(label, _Metric())
            metric.add(float(elapsed_sec))

    @contextmanager
    def block(self, name: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record(name, time.perf_counter() - start)

    def report(self, reason: str = "process_exit") -> None:
        if not self.enabled:
            return
        with self._lock:
            if self._reported or not self._metrics:
                return
            self._reported = True
            elapsed_total = time.perf_counter() - self._started_at
            rows = sorted(
                self._metrics.items(),
                key=lambda item: item[1].total_sec,
                reverse=True,
            )

        print("", file=sys.stdout, flush=True)
        print(
            f"[runtime-profiler] module latency summary reason={reason} "
            f"uptime_sec={elapsed_total:.3f}",
            file=sys.stdout,
            flush=True,
        )
        print(
            "[runtime-profiler] "
            f"{'module':45s} {'count':>8s} {'avg_ms':>10s} "
            f"{'total_ms':>12s} {'min_ms':>10s} {'max_ms':>10s}",
            file=sys.stdout,
            flush=True,
        )
        for name, metric in rows:
            min_sec = metric.min_sec if metric.min_sec is not None else 0.0
            print(
                "[runtime-profiler] "
                f"{name[:45]:45s} {metric.count:8d} "
                f"{metric.avg_sec * 1000.0:10.3f} "
                f"{metric.total_sec * 1000.0:12.3f} "
                f"{min_sec * 1000.0:10.3f} "
                f"{metric.max_sec * 1000.0:10.3f}",
                file=sys.stdout,
                flush=True,
            )


_PROFILER = RuntimeProfiler()


def record_duration(name: str, elapsed_sec: float) -> None:
    _PROFILER.record(name, elapsed_sec)


@contextmanager
def profile_block(name: str) -> Iterator[None]:
    with _PROFILER.block(name):
        yield


def print_runtime_profile(reason: str = "process_exit") -> None:
    _PROFILER.report(reason)


atexit.register(print_runtime_profile)
