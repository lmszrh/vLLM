# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypeAlias

from vllm.lora.asym.metrics import AsymMetrics

if TYPE_CHECKING:
    from vllm.lora.asym.config import AsymConfig

ComboKey: TypeAlias = tuple[tuple[int, float], ...]
ObjectKey: TypeAlias = int | ComboKey


class _History:
    """Bounded sliding histories with exponentially decaying event weights."""

    def __init__(self, window_s: float, max_keys: int) -> None:
        self._window_s = window_s
        self._max_keys = max_keys
        self._events: OrderedDict[ObjectKey, deque[float]] = OrderedDict()

    def _recent(self, key: ObjectKey, now: float) -> deque[float] | None:
        events = self._events.get(key)
        if events is None:
            return None
        cutoff = now - self._window_s
        while events and events[0] < cutoff:
            events.popleft()
        if not events:
            del self._events[key]
            return None
        return events

    def clear(self) -> None:
        self._events.clear()

    def count(self, key: ObjectKey, now: float) -> int:
        return len(self._recent(key, now) or ())

    def add(self, key: ObjectKey, now: float) -> None:
        events = self._recent(key, now)
        if events is None:
            events = self._events[key] = deque(maxlen=128)
        events.append(now)
        self._events.move_to_end(key)
        if len(self._events) > self._max_keys:
            self._events.popitem(last=False)

    def value(self, key: ObjectKey, now: float) -> float:
        half_life_s = self._window_s / 4
        events = self._recent(key, now) or ()
        return sum(2.0 ** ((event - now) / half_life_s) for event in events)


@dataclass
class CacheEntry:
    key: ObjectKey
    slot: int
    ephemeral: bool
    prep_ms: float
    last_used: int
    pins: int = 0


@dataclass(frozen=True)
class _Assignment:
    key: ObjectKey
    slot: int
    ephemeral: bool
    victim: ObjectKey | None


class AsymCacheManager:
    """Worker-owned mapping for the fixed-size B pool.

    Only the worker control thread changes the mapping. The preparation thread
    writes B data to slots already reserved and pinned by the owner.
    """

    def __init__(
        self,
        config: "AsymConfig",
        slot_count: int,
        metrics: AsymMetrics | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        history_window_s: float = 240.0,
    ) -> None:
        if slot_count < 1 or history_window_s <= 0:
            raise ValueError("Asym cache capacity and history window must be positive")
        self.slot_count = slot_count
        self.ephemeral_slots = (
            min(config.ephemeral_slots, slot_count - 1)
            if config.mode == "ours" and config.enable_ephemeral_bypass
            else 0
        )
        self.persistent_slots = self.slot_count - self.ephemeral_slots
        self._persistent = set(range(self.persistent_slots))
        self._ephemeral_slots = set(range(self.persistent_slots, self.slot_count))
        self.eviction_policy = (
            config.eviction_policy if config.mode == "ours" else "lru"
        )
        self._h2d_ms = config.t_h2d_ms
        self.metrics = metrics if metrics is not None else AsymMetrics()
        self._track_atoms = config.mode == "ours"
        self.req_seq = 0
        self.last_seen: dict[int, int] = {}
        self.ewma_gap: dict[int, float] = {}
        self.eviction_age: float | None = None
        self._atom_last_hit: dict[int, int] = {}
        self._clock = clock
        self._sequence = 0
        self._entries: dict[ObjectKey, CacheEntry] = {}
        self._owners: dict[int, ObjectKey] = {}
        history_size = max(4096, slot_count * 16)
        self._combo_hits = _History(history_window_s, history_size)

    def get(self, key: ObjectKey) -> CacheEntry | None:
        return self._entries.get(key)

    def record_request(self, key: ObjectKey) -> None:
        """Call once per request, before attempting to reserve its object."""
        now = self._clock()
        if isinstance(key, int):
            return
        if self._track_atoms:
            self.req_seq += 1
            if self.eviction_age is None:
                pinned = sum(
                    entry.slot in self._persistent and bool(entry.pins)
                    for entry in self._entries.values()
                )
                self.eviction_age = max(
                    1.0, (self.persistent_slots - pinned) / max(1, len(key))
                )
            for atom in {atom for atom, _ in key}:
                if atom in self.last_seen:
                    gap = self.req_seq - self.last_seen[atom]
                    self.ewma_gap[atom] = 0.7 * self.ewma_gap.get(atom, gap) + 0.3 * gap
                self.last_seen[atom] = self.req_seq
        self._combo_hits.add(key, now)

    def _expected_reuses(self, atom: int) -> float:
        gap = self.ewma_gap.get(atom, math.inf)
        return (self.eviction_age or 0.0) / max(1.0, gap)

    def expected_uses(self, atom: int) -> float:
        return 1.0 + self._expected_reuses(atom)

    def _evict(self, key: ObjectKey) -> None:
        if self._track_atoms and isinstance(key, int):
            age = self.req_seq - self._atom_last_hit[key]
            if self.eviction_age is not None:
                self.eviction_age = 0.8 * self.eviction_age + 0.2 * age
        self.discard(key)
        self.metrics.add("evictions")

    def combo_hits(self, key: ComboKey) -> int:
        return self._combo_hits.count(key, self._clock())

    def _eviction_order(self, entry: CacheEntry, now: float) -> tuple[float, int, int]:
        if entry.ephemeral:
            return -1.0, entry.last_used, entry.slot
        value = 0.0
        if self.eviction_policy == "value":
            if isinstance(entry.key, int):
                value = -math.expm1(-self._expected_reuses(entry.key)) * self._h2d_ms
            else:
                value = self._combo_hits.value(entry.key, now) * entry.prep_ms
        return value, entry.last_used, entry.slot

    def _ephemeral(self, key: ObjectKey, now: float, force_persistent: bool) -> bool:
        return (
            not force_persistent
            and bool(self.ephemeral_slots)
            and isinstance(key, tuple)
            and len(key) > 1
            and self._combo_hits.count(key, now) < 2
        )

    def _plan(
        self, keys: tuple[ObjectKey, ...], force_persistent: bool
    ) -> list[_Assignment] | None:
        now = self._clock()
        protected = set(keys)
        claimed: set[int] = set()
        assignments: list[_Assignment] = []
        for key in keys:
            if key in self._entries:
                continue
            ephemeral = self._ephemeral(key, now, force_persistent)
            slots = sorted(self._persistent)
            if ephemeral:
                slots = sorted(self._ephemeral_slots) + slots
            free = next(
                (s for s in slots if s not in self._owners and s not in claimed),
                None,
            )
            if free is not None:
                assignments.append(_Assignment(key, free, ephemeral, None))
                claimed.add(free)
                continue
            candidates = (
                entry
                for entry in self._entries.values()
                if entry.slot in self._persistent
                and not entry.pins
                and entry.key not in protected
                and entry.slot not in claimed
            )
            victim = min(
                candidates,
                key=lambda entry: self._eviction_order(entry, now),
                default=None,
            )
            if victim is None:
                return None
            assignments.append(_Assignment(key, victim.slot, ephemeral, victim.key))
            claimed.add(victim.slot)
        return assignments

    def can_reserve(
        self, keys: Iterable[ObjectKey], *, force_persistent: bool = False
    ) -> bool:
        return self._plan(tuple(dict.fromkeys(keys)), force_persistent) is not None

    def reserve_many(
        self,
        keys: Iterable[ObjectKey],
        *,
        prep_ms: float = 0.0,
        force_persistent: bool = False,
        atom_eviction_headroom_ms: float | None = None,
    ) -> tuple[CacheEntry, ...] | None:
        """Reserve all keys together or leave the cache mapping unchanged."""
        unique = tuple(dict.fromkeys(keys))
        assignments = self._plan(unique, force_persistent)
        if assignments is None:
            return None
        if atom_eviction_headroom_ms is not None:
            penalty = sum(
                -math.expm1(-self._expected_reuses(assignment.victim)) * self._h2d_ms
                for assignment in assignments
                if isinstance(assignment.victim, int)
            )
            if penalty >= atom_eviction_headroom_ms:
                return None
        for assignment in assignments:
            if assignment.victim is not None:
                self._evict(assignment.victim)
            self._entries[assignment.key] = CacheEntry(
                assignment.key, assignment.slot, assignment.ephemeral, prep_ms, 0
            )
            self._owners[assignment.slot] = assignment.key
            if assignment.ephemeral:
                self.metrics.add("ephemeral_bypasses")
        for key in unique:
            if self._track_atoms and isinstance(key, int):
                self._atom_last_hit[key] = self.req_seq
            self._touch(self._entries[key])
        return tuple(self._entries[key] for key in unique)

    def reserve(
        self,
        key: ObjectKey,
        *,
        prep_ms: float = 0.0,
        force_persistent: bool = False,
    ) -> CacheEntry | None:
        entries = self.reserve_many(
            (key,), prep_ms=prep_ms, force_persistent=force_persistent
        )
        return entries[0] if entries else None

    def _touch(self, entry: CacheEntry) -> None:
        self._sequence += 1
        entry.last_used = self._sequence

    def pin(self, key: ObjectKey) -> CacheEntry:
        entry = self._entries[key]
        self._touch(entry)
        entry.pins += 1
        return entry

    def unpin(self, key: ObjectKey, *, promote: bool = True) -> None:
        entry = self._entries[key]
        if not entry.pins:
            raise RuntimeError(f"Asym object {key!r} is already unpinned")
        entry.pins -= 1
        if entry.ephemeral and not entry.pins:
            if (
                promote
                and isinstance(key, tuple)
                and self.combo_hits(key) >= 2
                and self._promote(entry)
            ):
                return
            self.discard(key)

    def _promote(self, entry: CacheEntry) -> bool:
        # Swap the physical slot roles. Promotion preserves the data in
        # place and keeps the original sizes of both regions.
        if entry.slot in self._persistent:
            entry.ephemeral = False
            self._touch(entry)
            return True
        free = self._persistent.difference(self._owners)
        if free:
            swap_slot = min(free)
        else:
            now = self._clock()
            victim = min(
                (
                    e
                    for e in self._entries.values()
                    if e.slot in self._persistent and not e.pins
                ),
                key=lambda e: self._eviction_order(e, now),
                default=None,
            )
            if victim is None:
                return False
            self._evict(victim.key)
            swap_slot = victim.slot
        self._persistent.remove(swap_slot)
        self._ephemeral_slots.remove(entry.slot)
        self._persistent.add(entry.slot)
        self._ephemeral_slots.add(swap_slot)
        entry.ephemeral = False
        self._touch(entry)
        return True

    def discard(self, key: ObjectKey) -> bool:
        entry = self._entries.get(key)
        if entry is None or entry.pins:
            return False
        del self._entries[key]
        del self._owners[entry.slot]
        if self._track_atoms and isinstance(key, int):
            del self._atom_last_hit[key]
        return True

    def asym_reset_state(self) -> None:
        self._entries.clear()
        self._owners.clear()
        self._sequence = 0
        self._persistent = set(range(self.persistent_slots))
        self._ephemeral_slots = set(range(self.persistent_slots, self.slot_count))
        self._combo_hits.clear()
        self.req_seq = 0
        self.last_seen.clear()
        self.ewma_gap.clear()
        self.eviction_age = None
        self._atom_last_hit.clear()

    def snapshot(self) -> dict[ObjectKey, CacheEntry]:
        return {key: replace(entry) for key, entry in self._entries.items()}
