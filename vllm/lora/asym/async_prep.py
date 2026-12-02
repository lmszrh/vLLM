# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Hashable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol

from vllm.lora.asym.metrics import AsymMetrics


class PrepEvent(Protocol):
    """The subset of CUDA event behavior needed by the control plane."""

    def query(self) -> bool: ...
    def synchronize(self) -> None: ...


@dataclass(frozen=True)
class PrepResult:
    event: PrepEvent | None = None
    keepalive: object = None


class AsyncPrepManager:
    """Deduplicate work and publish it only after the device event completes.

    Submit, poll and forget are called by the worker control thread. Preparation
    functions may submit work to a dedicated stream and return its event with
    any pending H2D source buffers retained through ``keepalive``.
    """

    def __init__(
        self, *, enabled: bool, workers: int, metrics: AsymMetrics | None = None
    ) -> None:
        if workers < 1:
            raise ValueError("Asym preparation worker count must be positive")
        self._executor = (
            ThreadPoolExecutor(workers, thread_name_prefix="asym-prep")
            if enabled
            else None
        )
        self._active: dict[Hashable, Future[PrepResult]] = {}
        self._ready: dict[Hashable, PrepResult] = {}
        self._closed = False
        self.metrics = metrics if metrics is not None else AsymMetrics()

    def submit(
        self,
        key: Hashable,
        prepare: Callable[[], PrepResult],
        *,
        prefetched: bool = False,
    ) -> bool:
        if self._closed:
            raise RuntimeError("Asym preparation manager is closed")
        if key in self._active:
            self.metrics.add("in_flight_dedup_hits")
            return False
        if key in self._ready:
            return False
        if self._executor is not None:
            self._active[key] = self._executor.submit(prepare)
            if prefetched:
                self.metrics.add("async_prefetched")
        else:
            result = prepare()
            if result.event is not None:
                result.event.synchronize()
            self._ready[key] = PrepResult(event=result.event)
        return True

    def poll(self, key: Hashable) -> PrepResult | None:
        """Return a completed result without waiting on host or device work."""
        if key in self._ready:
            return self._ready[key]
        future = self._active.get(key)
        if future is None or not future.done():
            return None
        try:
            result = future.result()
            if result.event is not None and not result.event.query():
                return None
        except BaseException:
            del self._active[key]
            raise
        del self._active[key]
        ready = self._ready[key] = PrepResult(event=result.event)
        return ready

    def pending(self, key: Hashable) -> bool:
        return key in self._active

    def forget(self, key: Hashable) -> None:
        if key in self._active and self.poll(key) is None:
            raise RuntimeError(f"Asym preparation is still in flight for {key!r}")
        self._ready.pop(key, None)

    def asym_reset_state(self) -> None:
        """Drain submitted writes before reusing the same physical slots."""
        for future in self._active.values():
            try:
                result = future.result()
            except Exception:
                # Preparation drains any partial writes before returning an error.
                continue
            if result.event is not None:
                result.event.synchronize()
        self._active.clear()
        self._ready.clear()

    def shutdown(self) -> None:
        self._closed = True
        if self._executor is not None:
            self._executor.shutdown(wait=True)
        self.asym_reset_state()
