# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import Counter
from math import ceil


class EvalObserver:
    """Observe synchronous EngineCore steps without altering scheduling."""

    def __init__(self) -> None:
        self.running = Counter()
        self.waiting = Counter()
        self.running_ms = 0.0
        self.scheduler_ms = 0.0
        self.exec_ms = 0.0
        self.empty = 0
        self.empty_wait_ms = 0.0
        self.pending: dict[int, tuple[float, float, int, int]] = {}

    def record(self, tokens, running, waiting, scheduler_ms, exec_ms):
        self.scheduler_ms += scheduler_ms
        if not tokens:
            self.empty += 1
            if waiting and not running:
                self.empty_wait_ms += exec_ms
            return
        self.running[running] += 1
        self.waiting[waiting] += 1
        self.running_ms += running * exec_ms
        self.exec_ms += exec_ms

    @staticmethod
    def percentile(counts, quantile):
        target = max(1, ceil(sum(counts.values()) * quantile))
        for sample, count in sorted(counts.items()):
            target -= count
            if target <= 0:
                return sample
        return 0

    def snapshot(self):
        count = sum(self.running.values())
        return {
            "scheduler_ctrl_ms": self.scheduler_ms,
            "gpu_step_exec_ms": self.exec_ms,
            "empty_wait_ms": self.empty_wait_ms,
            "empty_schedule_steps": self.empty,
            "effective_steps": count,
            "running_seqs_mean": sum(k * v for k, v in self.running.items())
            / max(1, count),
            "running_seqs_p50": self.percentile(self.running, 0.50),
            "running_seqs_p95": self.percentile(self.running, 0.95),
            "running_seqs_time_weighted": self.running_ms / self.exec_ms
            if self.exec_ms
            else 0.0,
            "waiting_seqs_mean": sum(k * v for k, v in self.waiting.items())
            / max(1, count),
            "waiting_seqs_p95": self.percentile(self.waiting, 0.95),
        }
