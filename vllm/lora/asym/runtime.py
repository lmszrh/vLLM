# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING

import torch

from vllm.lora.asym.async_prep import AsyncPrepManager, PrepResult
from vllm.lora.asym.augmented_proj import (
    ProjectionWorkspace,
    install_augmented_projections,
)
from vllm.lora.asym.cache_manager import AsymCacheManager
from vllm.lora.asym.materializer import (
    HardwareCostCalibrator,
    gpu_merge_b_weighted,
    merge_weighted_bf16,
)
from vllm.lora.asym.metrics import AsymMetrics
from vllm.lora.asym.shared_storage import SharedStorage
from vllm.lora.request import LoRARequest

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

Combo = tuple[tuple[int, float], ...]
Key = int | Combo
Recipe = tuple[tuple[int, float], ...]
Candidate = tuple[str, LoRARequest, bool]


def _atoms(key: Key) -> Combo:
    return ((key, 1.0),) if isinstance(key, int) else key


def _key(request: LoRARequest) -> Key:
    return request.canonical_combo_key() or request.lora_int_id


def _weights(request: LoRARequest, key: Key) -> tuple[float, ...]:
    if isinstance(key, int):
        return (1.0,)
    assert request.composite_lora_ids is not None
    assert request.composite_weights is not None
    by_id = dict(
        zip(request.composite_lora_ids, request.composite_weights, strict=True)
    )
    return tuple(by_id[atom] for atom, _ in key)


@dataclass
class _Binding:
    keys: tuple[Key, ...]
    weights: tuple[float, ...]
    compute_event: torch.cuda.Event | None = None


@dataclass
class _Job:
    prep: AsyncPrepManager
    missing: tuple[int, ...] = ()
    inputs: tuple[int, ...] = ()


class AsymWorkerRuntime:
    """Owns the residency and readiness state on the worker that owns CUDA."""

    def __init__(self, runner: "GPUModelRunner"):
        lora_config = runner.lora_config
        assert lora_config is not None and lora_config.asym_config is not None
        self.config = lora_config.asym_config
        self.mode = self.config.mode
        self.direct_multi = self.mode in ("direct_sa", "dymerge_lag")
        self.device = runner.device
        self.slot_count = self.config.b_cache_slots
        assert self.slot_count is not None
        if not self.config.shared_a_path:
            raise ValueError(
                "Enabled Asym requires shared_a_path to a reference adapter"
            )

        self.worker_manager = runner.lora_manager
        self.storage = SharedStorage(
            self.worker_manager._adapter_manager, self.slot_count
        )
        self.metrics = AsymMetrics()
        self.cache = AsymCacheManager(self.config, self.slot_count, self.metrics)
        self.costs = HardwareCostCalibrator(self.config)
        self.prep = AsyncPrepManager(
            enabled=self.config.enable_async_prep, workers=1, metrics=self.metrics
        )
        self.stream = torch.cuda.Stream(device=self.device)
        mixed_async = (
            self.mode == "ours"
            and self.config.merge_placement == "auto"
            and self.config.enable_async_prep
        )
        self.cpu_prep = (
            AsyncPrepManager(enabled=True, workers=1, metrics=self.metrics)
            if mixed_async else self.prep
        )
        self.cpu_stream = (
            torch.cuda.Stream(device=self.device) if mixed_async else self.stream
        )
        self._paths = dict(self.config.adapter_paths)
        self._retired_ids: set[int] = set()
        self._host_lock = Lock()
        self._bindings: dict[str, _Binding] = {}
        self._retiring: list[_Binding] = []
        self._jobs: dict[Key, _Job] = {}
        self._preparing: dict[Key, Key] = {}
        self._ready: dict[Key, torch.cuda.Event] = {}
        self._failures: dict[Key, str] = {}
        self._request_errors: dict[str, str] = {}
        self._observed: set[str] = set()
        self._dedup: set[str] = set()
        self._blocked_since: dict[str, float] = {}

        reference_path = self.config.shared_a_path
        reference_id = next(
            (atom for atom, path in self._paths.items() if path == reference_path),
            max(self._paths, default=0) + 1,
        )
        reference = self._load(reference_id, reference_path)
        self.storage.initialize(reference)
        self.metrics.add("h2d_a_bytes", self.storage.h2d_a_bytes)
        if reference_id not in self._paths:
            self.storage.bank.remove(reference_id)
        for atom, path in self._paths.items():
            if atom != reference_id:
                self.storage.add_adapter(self._load(atom, path))

        layers = list(self.storage.modules.values())
        max_tokens = max(
            runner.scheduler_config.max_num_batched_tokens,
            runner.compilation_config.max_cudagraph_capture_size or 0,
        )
        self.workspace = ProjectionWorkspace(
            max_tokens,
            self.slot_count if self.direct_multi else 1,
            self.slot_count,
            self.device,
            lora_config.lora_dtype,
            layers,
            direct_multi=self.direct_multi,
            storage_only=self.mode == "shared_a_storage",
            dense=self.mode == "shared_a_dense",
        )
        install_augmented_projections(
            layers, self.workspace, self.mode, self.config.b_direct_max_m
        )

    def _load(self, atom: int, path: str, request: LoRARequest | None = None):
        if (
            request is None
            or request.composite_lora_ids is not None
            or request.lora_int_id != atom
        ):
            request = LoRARequest(str(atom), atom, path)
        return self.worker_manager._load_adapter(request)

    def _host_b(self, atom: int, request: LoRARequest | None) -> torch.Tensor:
        with self._host_lock:
            if atom in self.storage.bank:
                return self.storage.bank[atom]
            return self.storage.add_adapter(
                self._load(atom, self._paths[atom], request)
            )

    def register(self, request: LoRARequest) -> bool:
        if request.composite_lora_ids is not None or request.load_inplace:
            raise ValueError("Register Asym source adapters with new immutable IDs")
        atom = request.lora_int_id
        with self._host_lock:
            self._validate_path(atom, request.lora_path)
            if atom in self.storage.bank:
                return False
            self.storage.add_adapter(self._load(atom, request.lora_path, request))
            self._paths[atom] = request.lora_path
        self._failures.pop(atom, None)
        return True

    def _validate_path(self, atom: int, path: str) -> None:
        if atom in self._retired_ids:
            raise ValueError(f"Asym adapter ID {atom} has been retired")
        if atom in self._paths and self._paths[atom] != path:
            raise ValueError(f"Asym adapter ID {atom} already has a different path")

    def list_adapters(self) -> set[int]:
        return set(self._paths)

    def remove(self, atom: int) -> bool:
        if atom not in self._paths:
            return False
        keys = {
            key for key in (*self._ready, *self._preparing) if atom in dict(_atoms(key))
        }
        if any((entry := self.cache.get(key)) and entry.pins for key in keys):
            return False
        for key in keys:
            self.cache.discard(key)
            self._ready.pop(key, None)
        with self._host_lock:
            del self._paths[atom]
            self.storage.bank.remove(atom)
            self._retired_ids.add(atom)
        return True

    def _validate(self, request: LoRARequest, key: Key) -> None:
        if request.load_inplace:
            raise ValueError("Asym source adapters have immutable IDs")
        if isinstance(key, int):
            self._validate_path(key, request.lora_path)
            self._paths.setdefault(key, request.lora_path)
        else:
            missing = sorted(atom for atom, _ in key if atom not in self._paths)
            if missing:
                raise ValueError(f"Unknown Asym source adapter IDs: {missing}")
            required = len(key) + self._requires_gpu_merge
            if (
                self._requires_gpu_merge or self.direct_multi
            ) and required > self.cache.persistent_slots:
                raise ValueError(f"Asym recipe requires {required} persistent B slots")

    @property
    def _requires_gpu_merge(self) -> bool:
        return self.mode == "gpu_full" or (
            self.mode == "ours" and self.config.merge_placement == "gpu"
        )

    def _ready_event(self, key: Key) -> torch.cuda.Event | None:
        return self._ready.get(key) if self.cache.get(key) is not None else None

    def _unpin(self, key: Key) -> None:
        self.cache.unpin(key, promote=key in self._ready)
        if key in self._failures or (self.mode == "cpu_full" and isinstance(key, int)):
            self.cache.discard(key)
        if self.cache.get(key) is None:
            self._ready.pop(key, None)

    def _release(self, request_id: str) -> None:
        binding = self._bindings.pop(request_id, None)
        if binding is None:
            return
        if binding.compute_event is not None and not binding.compute_event.query():
            self._retiring.append(binding)
        else:
            for key in binding.keys:
                self._unpin(key)

    def _poll(self) -> None:
        outstanding = []
        for binding in self._retiring:
            assert binding.compute_event is not None
            if binding.compute_event.query():
                for key in binding.keys:
                    self._unpin(key)
            else:
                outstanding.append(binding)
        self._retiring = outstanding

        for key, job in list(self._jobs.items()):
            try:
                result = job.prep.poll(key)
            except Exception as error:
                # The task drains any already submitted writes before raising.
                self._failures[key] = str(error)
                job.prep.forget(key)
                self._complete(key, job, None)
                continue
            if result is not None:
                job.prep.forget(key)
                self._complete(key, job, result.event)

        # Cache evictions can replace a slot without touching its old key here.
        for key in list(self._ready):
            if self.cache.get(key) is None:
                self._ready.pop(key)

    def _complete(self, key: Key, job: _Job, event: torch.cuda.Event | None) -> None:
        del self._jobs[key]
        for produced in (key, *job.missing):
            del self._preparing[produced]
            if event is not None:
                self._ready[produced] = event
        if event is None:
            for request_id, binding in self._bindings.items():
                if any(atom in binding.keys for atom in job.missing):
                    self._request_errors[request_id] = self._failures[key]
        for dependency in (key, *job.inputs):
            self._unpin(dependency)
            if event is None and dependency not in self._ready:
                self.cache.discard(dependency)

    def _submit(
        self,
        key: Key,
        slot: int,
        request: LoRARequest,
        placement: str,
        missing: tuple[int, ...],
        inputs: tuple[int, ...],
        prefetched: bool,
    ) -> None:
        prep = self.prep if placement == "gpu" else self.cpu_prep
        stream = self.stream if placement == "gpu" else self.cpu_stream
        pool = self.storage.pool
        atoms = _atoms(key)
        weights = _weights(request, key)
        source_slots = tuple(self._slot(atom) for atom in inputs)
        source_events = tuple(
            event for atom in inputs if (event := self._ready_event(atom)) is not None
        )
        transfers = tuple((atom, source_slots[inputs.index(atom)]) for atom in missing)

        def prepare() -> PrepResult:
            with torch.inference_mode(), torch.cuda.device(self.device):
                keepalive = []
                if placement == "gpu":
                    keepalive.extend(self._host_b(atom, None) for atom, _ in transfers)
                elif isinstance(key, int):
                    keepalive.append(self._host_b(key, request))
                else:
                    sources = [self._host_b(atom, None) for atom, _ in atoms]
                    merged = self.storage.bank.allocate()
                    merge_weighted_bf16(
                        sources,
                        weights,
                        merged,
                        self.config.cpu_merge_threads,
                    )
                    self.metrics.add("cpu_merges")
                    keepalive.append(merged)
                try:
                    with torch.cuda.stream(stream):
                        if placement == "gpu":
                            for event in source_events:
                                stream.wait_event(event)
                            for (_, source_slot), source in zip(
                                transfers, keepalive, strict=True
                            ):
                                pool[source_slot].copy_(source, non_blocking=True)
                                self.metrics.add("h2d_b_bytes", source.nbytes)
                            keepalive.extend(
                                gpu_merge_b_weighted(pool, source_slots, weights, slot)
                            )
                            self.metrics.add("gpu_merges")
                        else:
                            source = keepalive[0]
                            pool[slot].copy_(source, non_blocking=True)
                            self.metrics.add("h2d_b_bytes", source.nbytes)
                        event = torch.cuda.Event()
                        event.record(stream)
                except Exception:
                    # An exceptional partial submission must finish before its
                    # pinned destination and host buffers can be reclaimed.
                    stream.synchronize()
                    raise
                return PrepResult(event=event, keepalive=keepalive)

        self.cache.pin(key)
        self._jobs[key] = _Job(prep, missing, inputs)
        for produced in (key, *missing):
            self._ready.pop(produced, None)
            self._preparing[produced] = key
        try:
            start = monotonic() if not self.config.enable_async_prep else None
            try:
                prep.submit(key, prepare, prefetched=prefetched)
            finally:
                if start is not None:
                    self.metrics.add(
                        "prep_exposed_wait_ms", (monotonic() - start) * 1000
                    )
        except Exception as error:
            self._failures[key] = str(error)
            self._complete(key, self._jobs[key], None)
            raise ValueError(str(error)) from error

    def _slot(self, key: Key) -> int:
        entry = self.cache.get(key)
        assert entry is not None
        return entry.slot

    def _start(self, key: Key, request: LoRARequest, prefetched: bool) -> bool:
        if key in self._failures:
            raise ValueError(self._failures[key])
        if key in self._preparing or self._ready_event(key) is not None:
            return True
        if isinstance(key, int):
            entry = self.cache.reserve(key)
            if entry is None:
                return False
            self._submit(key, entry.slot, request, "cpu", (), (), prefetched)
            return True

        atoms = tuple(atom for atom, _ in key)
        if self._requires_gpu_merge or (
            self.mode == "ours" and self.config.merge_placement == "auto"
        ):
            missing = tuple(atom for atom in atoms if self._ready_event(atom) is None)
            entries = None
            pending_atoms = tuple(atom for atom in atoms if atom in self._preparing)
            if pending_atoms and not self._requires_gpu_merge:
                # Reuse uploads already queued by another combination.
                unloaded = tuple(atom for atom in missing if atom not in self._preparing)
                gpu_ms = self.costs.gpu_merge_ms(len(atoms)) + sum(
                    self.costs.t_h2d_ms / self.cache.expected_uses(atom)
                    for atom in unloaded
                )
                if gpu_ms < self.costs.cpu_ms(len(atoms)) and self.cache.can_reserve(
                    (key, *atoms)
                ):
                    return False
            if not pending_atoms:
                if self._requires_gpu_merge:
                    entries = self.cache.reserve_many((key, *atoms))
                else:
                    gpu_ms = self.costs.gpu_merge_ms(len(atoms)) + sum(
                        self.costs.t_h2d_ms / self.cache.expected_uses(atom)
                        for atom in missing
                    )
                    entries = self.cache.reserve_many(
                        (key, *atoms),
                        atom_eviction_headroom_ms=self.costs.cpu_ms(len(atoms)) - gpu_ms,
                    )
            if entries is not None:
                resident = len(atoms) - len(missing)
                entries[0].prep_ms = self.costs.gpu_ms(len(atoms), resident)
                for atom in atoms:
                    self.cache.pin(atom)
                self._submit(
                    key, entries[0].slot, request, "gpu", missing, atoms, prefetched
                )
                return True
            if self._requires_gpu_merge:
                return False

        entry = self.cache.reserve(key, prep_ms=self.costs.cpu_ms(len(atoms)))
        if entry is None:
            return False
        self._submit(key, entry.slot, request, "cpu", (), (), prefetched)
        return True

    def _start_atomic(
        self, keys: tuple[Key, ...], request: LoRARequest, prefetched: bool
    ) -> bool:
        for key in keys:
            if key in self._failures:
                raise ValueError(self._failures[key])
        entries = self.cache.reserve_many(keys)
        if entries is None:
            return False
        pinned = []
        try:
            for entry in entries:
                self.cache.pin(entry.key)
                pinned.append(entry.key)
            for entry in entries:
                key = entry.key
                if key not in self._preparing and self._ready_event(key) is None:
                    self._submit(key, entry.slot, request, "cpu", (), (), prefetched)
        except Exception:
            for key in pinned:
                self._unpin(key)
            raise
        return True

    def _prepare(
        self, request_id: str, request: LoRARequest, *, prefetched: bool
    ) -> bool:
        if request_id in self._bindings:
            return True
        key = _key(request)
        self._validate(request, key)
        if self.direct_multi:
            keys: tuple[Key, ...] = tuple(atom for atom, _ in _atoms(key))
            weights = _weights(request, key)
        else:
            keys, weights = (key,), (1.0,)
        if request_id not in self._observed:
            self._observed.add(request_id)
            self.cache.record_request(key)
            if self.direct_multi:
                self.metrics.add("direct_reqs")
            if all(self._ready_event(source) is not None for source in keys):
                self.metrics.add("exact_hits")
        if request_id not in self._dedup and any(
            source in self._preparing for source in keys
        ):
            self._dedup.add(request_id)
            self.metrics.add("in_flight_dedup_hits")

        if self.direct_multi:
            if not self._start_atomic(keys, request, prefetched):
                return False
            self._bindings[request_id] = _Binding(keys, weights)
            return True
        pinned = []
        try:
            for source in keys:
                if source in self._failures:
                    raise ValueError(self._failures[source])
                if not self._start(source, request, prefetched):
                    return False
                self.cache.pin(source)
                pinned.append(source)
            self._bindings[request_id] = _Binding(keys, weights)
            return True
        finally:
            if request_id not in self._bindings:
                for source in pinned:
                    self._unpin(source)

    def synchronize(
        self,
        candidates: list[Candidate],
        running: set[str],
        live: set[str],
        preemptions: int,
        available: int | None = None,
    ) -> tuple[dict[str, Recipe], dict[str, str]]:
        self.metrics.add("preemptions", preemptions)
        for request_id in self._bindings.keys() - (live | running):
            self._release(request_id)
        self._observed.intersection_update(live)
        self._dedup.intersection_update(live)
        self._poll()
        for request_id in self._blocked_since.keys() - live:
            self._finish_wait(request_id)

        errors = dict(self._request_errors)
        self._request_errors.clear()
        if self.mode == "dymerge_lag":
            candidates = self._lag_candidates(candidates, running, available, errors)
        else:
            resident, cold = [], []
            for candidate in candidates:
                request_id, request, _ = candidate
                key = _key(request)
                keys = (
                    tuple(atom for atom, _ in _atoms(key))
                    if self.direct_multi
                    else (key,)
                )
                target = (
                    resident
                    if all(self._ready_event(k) is not None for k in keys)
                    else cold
                )
                target.append(candidate)
            # Pin all immediate hits before cold preparation can evict anything.
            candidates = resident + cold[: self.config.prefetch_window]
        for request_id, request, urgent in candidates:
            if request_id in errors:
                continue
            self._blocked_since.setdefault(request_id, monotonic())
            try:
                prepared = self._prepare(request_id, request, prefetched=bool(running))
                if urgent and not prepared and self.mode != "dymerge_lag" and not (
                    self.mode == "ours" and self.config.merge_placement == "auto"
                ):
                    break
            except ValueError as error:
                errors[request_id] = str(error)

        self._poll()
        errors.update(self._request_errors)
        self._request_errors.clear()
        ready = {}
        for request_id, binding in self._bindings.items():
            failure = next(
                (self._failures[key] for key in binding.keys if key in self._failures),
                None,
            )
            if failure is not None:
                errors[request_id] = failure
            elif request_id not in errors and all(
                self._ready_event(key) is not None for key in binding.keys
            ):
                ready[request_id] = tuple(
                    (self._slot(key), weight)
                    for key, weight in zip(binding.keys, binding.weights, strict=True)
                )
                self._finish_wait(request_id)
        for request_id in errors:
            self._release(request_id)
            self._finish_wait(request_id)
        if self.mode == "dymerge_lag":
            selected = (*running, *(request_id for request_id, _, _ in candidates))
            ready = {
                request_id: ready[request_id]
                for request_id in selected
                if request_id in ready
            }
        return ready, errors

    def _lag_candidates(self, candidates, running, available, errors):
        from vllm.lora.asym.scheduler_ext import lag_order

        valid = []
        for candidate in candidates:
            request_id, request, _ = candidate
            try:
                key = _key(request)
                self._validate(request, key)
                valid.append((candidate, {atom for atom, _ in _atoms(key)}))
            except ValueError as error:
                errors[request_id] = str(error)

        active = {
            key
            for request_id in running
            if request_id in self._bindings
            for key in self._bindings[request_id].keys
        }
        retained = []
        fresh = []
        for candidate, atoms in valid:
            if candidate[0] in self._bindings:
                retained.append(candidate)
                active.update(self._bindings[candidate[0]].keys)
            else:
                fresh.append((candidate, atoms))

        budget = self.slot_count if available is None else max(available, 0)
        selected = retained[:budget]
        return selected + lag_order(
            fresh,
            set(self._ready) | set(self._preparing),
            active,
            self.slot_count,
            budget - len(selected),
        )

    def bound_requests(self) -> set[str]:
        return set(self._bindings)

    def has_pending_sync(self) -> bool:
        return bool(self._jobs or self._retiring)

    def asym_reset_state(self) -> None:
        self.prep.asym_reset_state()
        if self.cpu_prep is not self.prep:
            self.cpu_prep.asym_reset_state()
        bindings = (*self._bindings.values(), *self._retiring)
        for binding in bindings:
            if binding.compute_event is not None:
                binding.compute_event.synchronize()
        with torch.cuda.stream(self.stream):
            self.storage.pool.zero_()
            self.workspace.reset_recipes()
        self.stream.synchronize()
        self.cache.asym_reset_state()
        self._bindings.clear()
        self._retiring.clear()
        self._jobs.clear()
        self._preparing.clear()
        self._ready.clear()
        self._failures.clear()
        self._request_errors.clear()
        self._observed.clear()
        self._dedup.clear()
        self._blocked_since.clear()
        self.metrics.asym_reset_state()

    def _finish_wait(self, request_id: str) -> None:
        start = self._blocked_since.pop(request_id, None)
        if start is not None:
            self.metrics.add("prep_blocked_ms", (monotonic() - start) * 1000)

    def bind(
        self, recipes: dict[str, Recipe], req_ids: Sequence[str], counts: Sequence[int]
    ) -> None:
        stream = torch.cuda.current_stream(self.device)
        tokens: list[Recipe] = []
        waited = set()
        for request_id, count in zip(req_ids, counts, strict=True):
            for key in self._bindings[request_id].keys if request_id in recipes else ():
                if key not in waited:
                    event = self._ready_event(key)
                    assert event is not None
                    stream.wait_event(event)
                    waited.add(key)
            tokens.extend([recipes.get(request_id, ())] * count)
        self.workspace.update(tokens)

    def record_compute(self, recipes: dict[str, Recipe]) -> None:
        if recipes:
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(self.device))
            for request_id in recipes:
                self._bindings[request_id].compute_event = event

    def shutdown(self) -> None:
        self.prep.shutdown()
        if self.cpu_prep is not self.prep:
            self.cpu_prep.shutdown()
        self.stream.synchronize()
        if self.config.metrics_path:
            self.metrics.write_json(self.config.metrics_path)
