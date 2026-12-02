# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock


class AsymMetrics:
    """Worker-local counters shared by the scheduler and preparation threads."""

    def __init__(self) -> None:
        self._counters: dict[str, int | float] = dict.fromkeys(
            (
                "h2d_a_bytes",
                "h2d_b_bytes",
                "exact_hits",
                "cpu_merges",
                "gpu_merges",
                "direct_reqs",
                "ephemeral_bypasses",
                "evictions",
                "async_prefetched",
                "prep_blocked_ms",
                "in_flight_dedup_hits",
                "preemptions",
                "scheduler_ctrl_ms",
                "prep_exposed_wait_ms",
                "gpu_step_exec_ms",
            ),
            0,
        )
        self._counters["prep_blocked_ms"] = 0.0
        self._lock = Lock()

    def add(self, name: str, amount: int | float = 1) -> None:
        with self._lock:
            self._counters[name] += amount

    def snapshot(self) -> dict[str, int | float]:
        with self._lock:
            return self._counters.copy()

    def asym_reset_state(self) -> None:
        with self._lock:
            for name in self._counters:
                self._counters[name] = 0

    def to_json(self) -> str:
        return json.dumps(self.snapshot(), sort_keys=True)

    def write_json(self, path: str | Path) -> None:
        destination = Path(path)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False
        ) as temporary:
            source = Path(temporary.name)
            try:
                temporary.write(self.to_json() + "\n")
                temporary.close()
                os.replace(source, destination)
            finally:
                source.unlink(missing_ok=True)
