# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, TypeVar

if TYPE_CHECKING:
    from vllm.lora.asym.config import AsymConfig

BRecipe: TypeAlias = tuple[tuple[int, float], ...]
Placement: TypeAlias = Literal["cpu", "gpu"]
_T = TypeVar("_T")


class HardwareCosts(Protocol):
    def cpu_ms(self, k: int) -> float: ...
    def gpu_ms(self, k: int, m: int) -> float: ...


def choose_placement(
    config: "AsymConfig",
    costs: HardwareCosts,
    k: int,
    m: int,
    gpu_feasible: bool = True,
) -> Placement:
    if not 0 <= m <= k or k < 2:
        raise ValueError("Asym materialization needs k >= 2 and 0 <= m <= k")
    if not gpu_feasible or config.mode == "cpu_full" or config.merge_placement == "cpu":
        return "cpu"
    if config.mode == "gpu_full" or config.merge_placement == "gpu":
        return "gpu"
    if costs.gpu_ms(k, m) < costs.cpu_ms(k):
        return "gpu"
    return "cpu"


class AsymSchedulerExt:
    """EngineCore view of request readiness and queue aging.

    The worker owns reservations and returns only serializable slot recipes.
    Preparation events and physical B tensors stay in the worker process.
    """

    def __init__(self, config: "AsymConfig") -> None:
        self._window = config.prefetch_window
        threshold = (
            config.lag_theta_ms
            if config.mode == "dymerge_lag"
            else (config.starvation_threshold_ms)
        )
        self._starvation_s = threshold / 1000
        self._first_seen: dict[str, float] = {}
        self._ready: dict[str, BRecipe] = {}

    def select(
        self,
        waiting: Iterable[tuple[str, _T]],
        now: float | None = None,
        *,
        include_ready: bool = False,
        bounded: bool = True,
        arrivals: Mapping[str, float] | None = None,
    ) -> list[tuple[str, _T, bool]]:
        """Look ahead at most one preparation window, oldest aged work first."""
        now = time.monotonic() if now is None else now
        aged: list[tuple[str, _T, bool]] = []
        ordinary: list[tuple[str, _T, bool]] = []
        for request_id, request in waiting:
            self._first_seen.setdefault(
                request_id, now if arrivals is None else arrivals[request_id]
            )
            if not include_ready and request_id in self._ready:
                continue
            if self.aged(request_id, now):
                aged.append((request_id, request, True))
            elif not bounded or len(ordinary) < self._window:
                ordinary.append((request_id, request, False))
        aged.sort(key=lambda candidate: self._first_seen[candidate[0]])
        return (aged + ordinary)[: self._window] if bounded else aged + ordinary

    def aged(self, request_id: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        first_seen = self._first_seen.get(request_id, now)
        return now >= first_seen + self._starvation_s

    def update_ready(self, recipes: Mapping[str, BRecipe]) -> None:
        """Apply a full snapshot, invalidating worker-revoked reservations."""
        self._ready = dict(recipes)

    def recipe(self, request_id: str) -> BRecipe | None:
        return self._ready.get(request_id)

    def prioritize(
        self, waiting_ids: Iterable[str], now: float | None = None
    ) -> list[str]:
        """Return aged ready requests first, then other ready work in queue order."""
        now = time.monotonic() if now is None else now

        def order(request_id: str) -> tuple[int, float]:
            if request_id not in self._ready:
                return 2, 0
            if self.aged(request_id, now):
                return 0, self._first_seen.get(request_id, now)
            return 1, 0

        return sorted(waiting_ids, key=order)

    def forget(self, request_ids: Iterable[str]) -> None:
        for request_id in request_ids:
            self._first_seen.pop(request_id, None)
            self._ready.pop(request_id, None)


def lag_order(
    candidates, cached: set[int], active: set[int], slots: int, available: int
):
    """LAG Algorithm 1 with a physical capacity constraint on pinned atoms.

    Input order breaks ties in FIFO order. Cached but unpinned atoms can be
    evicted, so only active and newly scheduled dependencies consume capacity.
    """
    priority = [(request, atoms) for request, atoms in candidates if request[2]]
    normal = [(request, atoms) for request, atoms in candidates if not request[2]]
    selected = []
    schedulable = cached | active
    pinned = set(active)
    for request, atoms in priority:
        if len(selected) == available:
            return selected
        if len(pinned | atoms) > slots:
            # Preserve FIFO priority when an aged request cannot fit.
            return selected
        selected.append(request)
        pinned.update(atoms)
        schedulable.update(atoms)
    while normal and len(selected) < available:
        feasible = [
            i for i, (_, atoms) in enumerate(normal) if len(pinned | atoms) <= slots
        ]
        if not feasible:
            break
        index = min(feasible, key=lambda i: len(normal[i][1] - schedulable))
        request, atoms = normal.pop(index)
        selected.append(request)
        pinned.update(atoms)
        schedulable.update(atoms)
    return selected
