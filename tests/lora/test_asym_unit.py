# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only verification of Asym configuration, planning, and data preparation."""

import ast
import json
import pickle
import shutil
from contextlib import nullcontext
from pathlib import Path
import random
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import msgspec
import pytest
import torch
from pydantic import TypeAdapter

from vllm.config.lora import LoRAConfig
from vllm.lora.asym.async_prep import AsyncPrepManager, PrepResult
from vllm.lora.asym.cache_manager import AsymCacheManager
from vllm.lora.asym.config import AsymConfig
from vllm.lora.asym.host_bank import BSlice, HostBBank
from vllm.lora.asym.materializer import (
    HardwareCostCalibrator,
    load_cpu_merge_extension,
    merge_weighted_bf16,
)
from vllm.lora.asym.metrics import AsymMetrics
from vllm.lora.asym.scheduler_ext import AsymSchedulerExt, choose_placement
from vllm.lora.request import LoRARequest
from vllm.utils.hashing import safe_hash

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


@pytest.fixture
def asym_config() -> AsymConfig:
    return AsymConfig(
        mode="ours",
        shared_a_path="/unused/shared-a",
        b_cache_slots=4,
        ephemeral_slots=1,
        starvation_threshold_ms=2000,
        prefetch_window=3,
        t_h2d_ms=2.0,
        t_cpu_merge_base_ms=0.75,
        t_cpu_merge_per_b_ms=0.5,
        t_gpu_merge_base_ms=0.5,
        t_gpu_merge_per_b_ms=0.125,
    )


def test_asym_source_syntax() -> None:
    repo = Path(__file__).resolve().parents[2]
    paths = sorted((repo / "vllm/lora/asym").rglob("*.py"))
    paths.extend(
        repo / path
        for path in (
            "vllm/config/lora.py",
            "vllm/engine/arg_utils.py",
            "vllm/lora/request.py",
            "vllm/lora/lora_model.py",
            "vllm/lora/model_manager.py",
            "vllm/lora/worker_manager.py",
            "vllm/lora/layers/base_linear.py",
            "vllm/lora/layers/column_parallel_linear.py",
            "vllm/lora/ops/triton_ops/utils.py",
            "vllm/lora/ops/triton_ops/kernel_utils.py",
            "vllm/lora/ops/triton_ops/lora_expand_op.py",
            "vllm/lora/ops/triton_ops/lora_shrink_op.py",
            "vllm/compilation/passes/utility/fix_functionalization.py",
            "vllm/v1/core/kv_cache_utils.py",
            "vllm/v1/core/sched/output.py",
            "vllm/v1/core/sched/scheduler.py",
            "vllm/v1/engine/core.py",
            "vllm/v1/engine/input_processor.py",
            "vllm/v1/worker/gpu_model_runner.py",
            "vllm/v1/worker/gpu_worker.py",
            "tests/lora/test_asym_unit.py",
            "tests/lora/test_asym_gpu_smoke.py",
        )
    )
    for path in paths:
        ast.parse(path.read_bytes(), filename=str(path))


def test_asym_off_keeps_native_lora_config() -> None:
    implicit = LoRAConfig(max_loras=4, max_lora_rank=8)
    explicit = TypeAdapter(LoRAConfig).validate_json(
        '{"max_loras": 4, "max_lora_rank": 8, "asym_config": {"mode": "off"}}'
    )
    native_factors = [8, 4, False, "auto", False]
    native_hash = safe_hash(str(native_factors).encode(), usedforsecurity=False)
    assert implicit.asym_config is None
    assert implicit.asym_mode == explicit.asym_mode == "off"
    assert implicit.max_cpu_loras == explicit.max_cpu_loras == 4
    assert implicit.compute_hash() == explicit.compute_hash() == native_hash.hexdigest()


def test_combo_key_and_legacy_request_msgpack() -> None:
    key = ((1, -0.25), (9, 0.75))
    request = LoRARequest(
        "blend",
        22,
        "/unused",
        composite_lora_ids=(9, 1),
        composite_weights=(0.7500001, -0.25),
    )
    equivalent = LoRARequest(
        "same blend",
        23,
        "/unused",
        composite_lora_ids=(1, 9),
        composite_weights=(-0.25, 0.75),
    )
    assert request.canonical_combo_key() == equivalent.canonical_combo_key() == key

    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(request), type=LoRARequest)
    assert decoded.composite_lora_ids == (9, 1)
    assert decoded.composite_weights == (0.7500001, -0.25)
    assert decoded.canonical_combo_key() == key
    legacy = ["legacy", 7, "/legacy", "base", None, False]
    decoded_legacy = msgspec.msgpack.decode(
        msgspec.msgpack.encode(legacy), type=LoRARequest
    )
    assert decoded_legacy.composite_lora_ids is None
    assert decoded_legacy.composite_weights is None
    assert decoded_legacy.lora_path == "/legacy"


def test_host_bank_preserves_contiguous_slices() -> None:
    layout = (BSlice("qkv", 0, 0, 3, 2), BSlice("qkv", 1, 6, 2, 2))
    bank = HostBBank(layout, torch.bfloat16, pin_memory=False)
    first = torch.arange(6, dtype=torch.bfloat16).reshape(3, 2)
    second = torch.arange(4, dtype=torch.bfloat16).reshape(2, 2).neg()
    bank.add(7, [first, second])
    slab = bank[7]
    assert slab.numel() == 10 and slab.is_contiguous()
    assert layout[0].view(slab).data_ptr() == slab.data_ptr()
    torch.testing.assert_close(layout[0].view(slab), first)
    torch.testing.assert_close(layout[1].view(slab), second)
    pool = torch.stack((slab, slab + 2))
    assert layout[1].view(pool).stride(0) == slab.numel()
    torch.testing.assert_close(layout[1].view(pool)[1], second + 2)


@pytest.mark.parametrize("use_native", [False, True], ids=["torch", "cpp-openmp"])
@pytest.mark.parametrize("weights", [(0.125, -1.25), (0.25, -0.75, 2.1, 0.0, -1.5)])
def test_weighted_bf16_merge(weights: tuple[float, ...], use_native: bool) -> None:
    if use_native:
        if not (shutil.which("c++") or shutil.which("cl")):
            pytest.skip("C++ compiler unavailable")
        assert load_cpu_merge_extension() is not None

    generator = torch.Generator().manual_seed(309)
    srcs = [torch.randn(8093, generator=generator).to(torch.bfloat16) for _ in weights]
    ref = torch.zeros_like(srcs[0], dtype=torch.float32)
    for src, alpha in zip(srcs, weights):
        ref.add_(src.float(), alpha=alpha)

    dst = torch.empty_like(srcs[0])
    merge_weighted_bf16(srcs, weights, dst, threads=2, use_native=use_native)
    relative_error = (dst.float() - ref).norm() / ref.norm()
    assert relative_error < 0.0045
    torch.testing.assert_close(dst.float(), ref, rtol=0.008, atol=0.003)


def test_cache_bypass_and_pin_keep_atom_resident(asym_config: AsymConfig) -> None:
    metrics = AsymMetrics()
    cache = AsymCacheManager(asym_config, 4, metrics)
    for atom in (1, 2, 3):
        assert cache.reserve(atom) is not None
        cache.pin(atom)

    cold = ((1, 0.5), (2, 0.5))
    cache.record_request(cold)
    entry = cache.reserve(cold)
    assert entry is not None and entry.ephemeral
    cache.pin(cold)
    assert len({cache.get(k).slot for k in (1, 2, 3, cold)}) == 4
    assert cache.reserve(4) is None
    assert cache.reserve(((2, 0.25), (3, 0.75))) is None
    assert metrics.snapshot()["evictions"] == 0

    cache.unpin(cold)
    assert cache.get(cold) is None
    assert all(cache.get(atom) is not None for atom in (1, 2, 3))
    assert metrics.snapshot()["ephemeral_bypasses"] == 1


def test_cache_value_eviction_and_promotion(asym_config: AsymConfig) -> None:
    metrics = AsymMetrics()
    cache = AsymCacheManager(asym_config, 4, metrics)
    low_value = ((1, 0.25), (2, 0.75))
    high_value = ((1, 0.5), (2, 0.5))
    for key in (low_value, high_value):
        cache.record_request(key)
        first = cache.reserve(key)
        assert first is not None and first.ephemeral
        cache.pin(key)
        cache.unpin(key)
        cache.record_request(key)

    assert not cache.reserve(low_value, prep_ms=1.0).ephemeral
    assert not cache.reserve(high_value, prep_ms=12.0).ephemeral
    assert cache.reserve(3) is not None
    cache.pin(3)
    assert cache.reserve(4) is not None
    assert cache.get(low_value) is None
    assert cache.get(high_value) is not None and cache.get(3) is not None
    assert metrics.snapshot()["evictions"] == 1


@pytest.mark.parametrize("k", [2, 3, 4, 6, 8])
def test_cost_model_crossovers(asym_config: AsymConfig, k: int) -> None:
    costs = HardwareCostCalibrator(asym_config)
    expected_cpu = 2.75 + 0.5 * k
    assert costs.cpu_ms(k) == expected_cpu
    observed = set()
    for m in range(k + 1):
        expected_gpu = (k - m) * 2.0 + 0.5 + 0.125 * k
        assert costs.gpu_ms(k, m) == expected_gpu
        expected = "gpu" if expected_gpu < expected_cpu else "cpu"
        placement = choose_placement(asym_config, costs, k, m)
        assert placement == expected
        assert choose_placement(asym_config, costs, k, m, gpu_feasible=False) == "cpu"
        observed.add(placement)
    assert observed == {"cpu", "gpu"}


class FakeCudaEvent:
    """Model event submission and eventual completion with a CPU event."""

    def __init__(self) -> None:
        self.ready = Event()

    def query(self) -> bool:
        return self.ready.is_set()

    def synchronize(self) -> None:
        pytest.fail("Asynchronous preparation synchronized its event")


def test_async_prep_deduplicates_until_event_ready() -> None:
    metrics = AsymMetrics()
    prep = AsyncPrepManager(enabled=True, workers=2, metrics=metrics)
    event = FakeCudaEvent()
    submitted = Event()
    calls: list[str] = []
    key = ((4, 0.25), (7, 0.75))

    def materialize() -> PrepResult:
        calls.append("prepared")
        submitted.set()
        return PrepResult(event=event)

    try:
        assert prep.submit(key, materialize, prefetched=True)
        assert submitted.wait(timeout=5)
        assert prep.poll(key) is None
        assert not prep.submit(key, materialize, prefetched=True)
        event.ready.set()
        deadline = monotonic() + 5
        while (result := prep.poll(key)) is None and monotonic() < deadline:
            sleep(0.001)
        assert result is not None and result.event is event
        assert calls == ["prepared"]
        ledger = json.loads(metrics.to_json())
        assert ledger["async_prefetched"] == ledger["in_flight_dedup_hits"] == 1
    finally:
        prep.shutdown()


def test_scheduler_prefers_ready_and_ages_cold(asym_config: AsymConfig) -> None:
    scheduler = AsymSchedulerExt(asym_config)
    requests = [(req, req) for req in ("cold", "ready", "third", "fourth")]
    first = scheduler.select(requests, now=100.0)
    assert first == [
        ("cold", "cold", False),
        ("ready", "ready", False),
        ("third", "third", False),
    ]
    recipe = ((2, 1.0),)
    scheduler.update_ready({"ready": recipe})
    assert scheduler.recipe("ready") == recipe
    assert scheduler.prioritize([req for req, _ in requests], now=101.0)[0] == "ready"
    assert not scheduler.aged("cold", now=101.0)
    assert scheduler.aged("cold", now=102.1)
    assert scheduler.select(requests, now=102.1)[0] == ("cold", "cold", True)


def test_scheduler_worker_payload_uses_msgpack_values() -> None:
    from vllm.v1.core.sched.output import SchedulerOutput

    payload = SchedulerOutput.make_empty()
    payload.asym_recipes = {"combo": ((3, -0.25), (2, 1.25))}
    payload.asym_errors = {"bad": "unknown source"}
    # V1's executor serializes the SchedulerOutput dataclass with pickle.
    # The new fields also round-trip independently as typed msgpack values.
    decoded = pickle.loads(pickle.dumps(payload))
    assert decoded.asym_recipes == payload.asym_recipes
    assert decoded.asym_errors == payload.asym_errors
    assert (
        msgspec.msgpack.decode(
            msgspec.msgpack.encode(payload.asym_recipes),
            type=dict[str, tuple[tuple[int, float], ...]],
        )
        == payload.asym_recipes
    )


@pytest.fixture
def cpu_worker_factory(monkeypatch):
    from vllm.lora.asym import runtime as asym_runtime

    class ReadyEvent:
        ready = True

        def record(self, stream) -> None:
            pass

        def query(self) -> bool:
            return self.ready

        def synchronize(self) -> None:
            self.ready = True

    class CPUStream:
        def wait_event(self, event) -> None:
            assert event.query()

        def synchronize(self) -> None:
            pass

    class Storage:
        def __init__(self, manager, slots):
            self.pool = torch.zeros((slots, 4), dtype=torch.bfloat16)
            self.bank = HostBBank(
                (BSlice("linear", 0, 0, 2, 2),), torch.bfloat16, pin_memory=False
            )
            self.modules = {}
            self.h2d_a_bytes = 0

        def initialize(self, reference) -> None:
            self.add_adapter(reference)

        def add_adapter(self, request) -> torch.Tensor:
            return self.bank.add(
                request.lora_int_id,
                [torch.full((2, 2), request.lora_int_id, dtype=torch.bfloat16)],
            )

    stream = CPUStream()
    monkeypatch.setattr(torch.cuda, "Stream", lambda **_: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: stream)
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda *_: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", ReadyEvent)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(asym_runtime, "SharedStorage", Storage)
    copies = []
    monkeypatch.setattr(
        asym_runtime,
        "ProjectionWorkspace",
        lambda *_, **__: SimpleNamespace(
            update=copies.append, reset_recipes=lambda: None
        ),
    )
    monkeypatch.setattr(asym_runtime, "install_augmented_projections", lambda *_: None)

    def create(config):
        runner = SimpleNamespace(
            lora_config=LoRAConfig(
                lora_dtype=torch.bfloat16,
                asym_config=config,
            ),
            device=torch.device("cpu"),
            lora_manager=SimpleNamespace(
                _adapter_manager=None, _load_adapter=lambda req: req
            ),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=4),
            compilation_config=SimpleNamespace(max_cudagraph_capture_size=4),
        )
        return asym_runtime.AsymWorkerRuntime(runner), copies, ReadyEvent

    return create


def test_asym_worker_holds_slots_until_compute_retires(cpu_worker_factory) -> None:
    runtime, copies, _ = cpu_worker_factory(
        AsymConfig(
            mode="ours",
            shared_a_path="/ref",
            adapter_paths={1: "/ref", 2: "/2"},
            b_cache_slots=2,
            ephemeral_slots=1,
            enable_async_prep=False,
            cpu_merge_threads=1,
        )
    )
    combo = LoRARequest(
        "combo", 3, composite_lora_ids=(2, 1), composite_weights=(0.5, -0.25)
    )
    other = LoRARequest(
        "other", 4, composite_lora_ids=(1, 2), composite_weights=(0.75, -0.25)
    )
    try:
        recipes, errors = runtime.synchronize([("a", combo, False)], set(), {"a"}, 0)
        assert not errors and recipes == {"a": ((1, 1.0),)}
        torch.testing.assert_close(
            runtime.storage.pool[1], torch.full((4,), 0.75, dtype=torch.bfloat16)
        )
        runtime.bind(recipes, ["a"], [2])
        assert copies == [[((1, 1.0),), ((1, 1.0),)]]
        runtime.record_compute(recipes)
        event = runtime._bindings["a"].compute_event
        event.ready = False
        # A retired request's event still owns its ephemeral slot.
        recipes, errors = runtime.synchronize([("b", other, True)], set(), {"b"}, 0)
        assert not errors and recipes == {"b": ((0, 1.0),)}
        torch.testing.assert_close(
            runtime.storage.pool[1], torch.full((4,), 0.75, dtype=torch.bfloat16)
        )
        event.ready = True
        recipes, errors = runtime.synchronize([("b", other, True)], set(), {"b"}, 0)
        assert not errors and recipes == {"b": ((0, 1.0),)}
        torch.testing.assert_close(
            runtime.storage.pool[0], torch.full((4,), 0.25, dtype=torch.bfloat16)
        )
        runtime.config.prefetch_window = 1
        cold = LoRARequest("cold", 1, "unused")
        recipes, errors = runtime.synchronize(
            [("cold", cold, False), ("c", other, False)], {"b"}, {"b", "c", "cold"}, 0
        )
        assert "c" in recipes
        runtime.asym_reset_state()
        assert not runtime.cache.snapshot()
        assert not runtime._ready and not runtime._bindings
        assert not runtime.storage.pool.count_nonzero()
        assert not any(runtime.metrics.snapshot().values())
        assert 1 in runtime.storage.bank
    finally:
        runtime.shutdown()


def test_in_flight_combo_promotes_after_last_pin(asym_config: AsymConfig) -> None:
    cache = AsymCacheManager(asym_config, 4)
    combo = ((1, 0.5), (2, 0.5))
    cache.record_request(combo)
    entry = cache.reserve(combo)
    assert entry.ephemeral
    slot = entry.slot
    cache.pin(combo)
    cache.record_request(combo)
    cache.pin(combo)
    cache.unpin(combo)
    assert cache.get(combo).ephemeral
    cache.unpin(combo)
    assert cache.get(combo).slot == slot and not cache.get(combo).ephemeral
    another = ((1, -0.5), (2, 1.5))
    cache.record_request(another)
    second = cache.reserve(another)
    assert second.ephemeral and second.slot != slot


def test_asym_custom_op_fake_impls() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    from vllm.lora.asym.b_kernels import augmented_projection, storage_lora

    with FakeTensorMode():
        x = torch.empty((4, 16), dtype=torch.bfloat16)
        weight = torch.empty((64, 16), dtype=x.dtype)
        packed = torch.empty(256, dtype=x.dtype)
        delta = torch.empty(32, dtype=torch.float32)
        a = torch.empty((1, 1, 8, 16), dtype=x.dtype)
        b = torch.empty((1, 1, 8, 8), dtype=x.dtype)
        slots = torch.empty((4, 1), dtype=torch.int32)
        weights = torch.empty((4, 1), dtype=torch.float32)
        counts = torch.empty(4, dtype=torch.int32)
        rows = torch.empty(4, dtype=torch.int32)
        starts = torch.empty(2, dtype=torch.int32)
        group = torch.empty(1, dtype=torch.int32)
        flag = torch.empty(1, dtype=torch.bool)
        output = augmented_projection(
            x,
            weight,
            None,
            packed,
            delta,
            [b],
            slots,
            weights,
            counts,
            rows,
            weights.reshape(-1),
            counts[:1],
            starts,
            group,
            flag,
            group,
            8,
            16,
            False,
        )
        assert output.shape == (4, 8) and output.dtype == x.dtype
        assert (
            storage_lora(
                x,
                output,
                delta,
                [a],
                [b],
                slots[:, 0],
                rows,
                counts[:1],
                starts,
                group,
                flag,
                group,
            )
            is None
        )


def test_dymerge_lag_fifo_capacity_and_greedy():
    from vllm.lora.asym.scheduler_ext import AsymSchedulerExt, lag_order

    scheduler = AsymSchedulerExt(AsymConfig(mode="dymerge_lag", lag_theta_ms=1000))
    scheduler.select([("aged", 1)], now=0.0)
    candidates = scheduler.select(
        [("cold", 2), ("aged", 1), ("hit", 3)], now=1.01, bounded=False
    )
    atoms = {1: {2}, 2: {3, 4}, 3: {1, 2}}
    selected = lag_order([(c, atoms[c[1]]) for c in candidates], {1}, {1}, 3, 2)
    assert [c[0] for c in selected] == ["aged", "hit"]
    assert not lag_order([(("aged", 1, True), {2, 3})], {1}, {1}, 2, 1)


def test_asym_atomic_reservation_and_reset():
    config = AsymConfig(mode="dymerge_lag", b_cache_slots=2)
    cache = AsymCacheManager(config, 2)
    cache.reserve(1)
    cache.pin(1)
    before = cache.snapshot()
    assert cache.reserve_many((2, 3)) is None
    assert cache.snapshot() == before
    assert cache.reserve_many((1, 2)) is not None
    cache.asym_reset_state()
    assert not cache.snapshot()
    assert cache.reserve_many((2, 3)) is not None


def test_dense_projection_uses_shared_workspace(monkeypatch):
    from types import SimpleNamespace

    from vllm.lora.asym import b_kernels
    from vllm.lora.asym.augmented_proj import DenseProjection

    a = torch.ones(1, 4)
    b = torch.ones(3, 1)
    x = torch.arange(8.0).view(2, 4)
    w = torch.arange(12.0).view(3, 4)
    scratch = torch.zeros(10)
    base = SimpleNamespace(
        quant_method=SimpleNamespace(
            apply=lambda _base, inputs, bias: torch.nn.functional.linear(
                inputs, w, bias
            )
        )
    )
    ws = SimpleNamespace(packed_scratch=scratch)
    for name in (
        "recipe_slots",
        "recipe_weights",
        "recipe_counts",
        "grouped_rows",
        "grouped_counts",
        "grouped_starts",
        "group_ids",
        "native_no_lora",
        "native_active",
    ):
        setattr(ws, name, torch.zeros(1))

    def dense(inputs, output, temporary, aa, bb, *_):
        torch.mm(inputs, aa.t(), out=temporary[:2].view(2, 1))
        output.add_(temporary[:2].view(2, 1) @ bb[0].t())

    monkeypatch.setattr(b_kernels, "dense_lora", dense)
    projection = DenseProjection(SimpleNamespace(base_layer=base), a, [b], ws, 256)
    torch.testing.assert_close(projection(x, None), x @ w.t() + x @ a.t() @ b.t())


def test_ours_borrows_persistent_slots_when_ephemeral_pool_full():
    cache = AsymCacheManager(AsymConfig(mode="ours", ephemeral_slots=8), 64)
    combos = [((1, 0.5), (atom, 0.5)) for atom in range(2, 22)]
    for combo in combos:
        cache.record_request(combo)
        entry = cache.reserve(combo)
        assert entry is not None and entry.ephemeral
        cache.pin(combo)
    assert len({cache.get(combo).slot for combo in combos}) == 20
    borrowed = combos[-1]
    assert cache.get(borrowed).slot < cache.persistent_slots
    cache.record_request(borrowed)
    cache.unpin(borrowed)
    assert not cache.get(borrowed).ephemeral


@pytest.mark.parametrize("mode", ["shared_a_storage", "shared_a_aug"])
def test_asym_16_slots_256_requests_match_lru(cpu_worker_factory, mode):
    from collections import OrderedDict

    from vllm.lora.asym.integration import SchedulerAsym
    from vllm.v1.request import RequestStatus

    # The pool has 256 atoms. Repeated hot groups exercise LRU hits between
    # disjoint cold groups, while more waiting requests exist than slots.
    sequence = [1 + (index // 32) * 24 + index % 16 for index in range(256)]
    paths = {atom: f"/{atom}" for atom in range(1, 257)}
    config = AsymConfig(
        mode=mode,
        shared_a_path="/1",
        adapter_paths=paths,
        b_cache_slots=16,
        enable_async_prep=False,
        prefetch_window=4,
    )
    runtime, _, _ = cpu_worker_factory(config)
    calls = []

    def prepare(candidates, running, live, preemptions, available):
        calls.append(tuple(i for i, _, _ in candidates))
        ready, errors = runtime.synchronize(
            candidates, running, live, preemptions, available
        )
        return ready, errors, runtime.has_pending_sync(), runtime.bound_requests()

    scheduler = SchedulerAsym(config, prepare)
    waiting = [
        SimpleNamespace(
            request_id=str(i),
            lora_request=LoRARequest(str(atom), atom, paths[atom]),
            status=RequestStatus.WAITING,
            arrival_time=0.0,
        )
        for i, atom in enumerate(sequence)
    ]
    live = {req.request_id: req for req in waiting}
    oracle = OrderedDict()
    misses = 0
    try:
        while waiting:
            batch = waiting[:4]
            _, errors = scheduler.update(waiting, [], live, 0, 16)
            assert not errors and len(calls[-1]) == len(waiting)
            assert all(req.request_id in scheduler.recipes(live) for req in batch)
            # Restrict a later worker's candidate view to emulate a moved
            # prefetch window. Live waiting bindings still own their slots.
            slots = {
                req.request_id: runtime._bindings[req.request_id].keys for req in batch
            }
            runtime.synchronize([], set(), set(live), 0)
            assert all(
                runtime._bindings[key].keys == keys for key, keys in slots.items()
            )
            del waiting[:4]
            call_count = len(calls)
            scheduler.update([], batch, live, 0, 16)
            assert len(calls) == call_count  # Decoding makes zero preparation RPCs.
            for request in batch:
                atom = request.lora_request.lora_int_id
                if atom not in oracle:
                    misses += 1
                    if len(oracle) == 16:
                        oracle.popitem(last=False)
                oracle[atom] = None
                oracle.move_to_end(atom)
                live.pop(request.request_id)

        scheduler.update([], [], live, 0, 16)
        assert not runtime._bindings
        uploads = (
            runtime.metrics.snapshot()["h2d_b_bytes"] // runtime.storage.pool[0].nbytes
        )
        assert abs(uploads - misses) <= 0.15 * misses
        assert uploads == misses == 128
    finally:
        runtime.shutdown()


def test_lag_waiting_keeps_inflight_upload(cpu_worker_factory):
    paths = {i: f"/{i}" for i in range(1, 5)}
    runtime, _, event = cpu_worker_factory(
        AsymConfig(
            mode="dymerge_lag",
            shared_a_path="/1",
            adapter_paths=paths,
            b_cache_slots=2,
            enable_async_prep=True,
        )
    )
    event.ready = False
    old = LoRARequest("old", 5, composite_lora_ids=(1, 2), composite_weights=(0.5, 0.5))
    new = LoRARequest("new", 3, "/3")
    try:
        runtime.synchronize([("old", old, False)], set(), {"old"}, 0, 1)
        for future in runtime.prep._active.values():
            future.result(timeout=5)
        for _ in range(3):
            ready, errors = runtime.synchronize(
                [("new", new, True), ("old", old, False)], set(), {"old", "new"}, 0, 1
            )
            assert not ready and not errors
            assert runtime._bindings["old"].keys == (1, 2)
            assert "new" not in runtime._bindings
        event.ready = True
        ready, errors = runtime.synchronize(
            [("new", new, True), ("old", old, False)], set(), {"old", "new"}, 0, 1
        )
        assert "old" in ready and not errors
        assert (
            runtime.metrics.snapshot()["h2d_b_bytes"]
            == 2 * runtime.storage.pool[0].nbytes
        )
    finally:
        runtime.shutdown()



def _simulate_m4(cpu_worker_factory, monkeypatch, group, k, skew, count, *, pinned=0):
    from A.paper_eval_12h.generate_traces import adapter_mapping
    from vllm.lora.asym import runtime as asym_runtime

    def merge(pool, slots, weights, destination):
        pool[destination].copy_(
            sum(pool[slot].float() * weight for slot, weight in zip(slots, weights, strict=True))
        )
        return ()

    monkeypatch.setattr(asym_runtime, "gpu_merge_b_weighted", merge)
    rng = random.Random(f"{group}//0")
    trace = [adapter_mapping(rng, k, skew, 256) for _ in range(count)]
    measurements = {}
    for mode in ("ours", "cpu_full", "gpu_full"):
        worker, _, _ = cpu_worker_factory(
            AsymConfig(
                mode=mode,
                shared_a_path="/1",
                adapter_paths={i: f"/{i}" for i in range(1, 257)},
                b_cache_slots=64,
                enable_async_prep=False,
                cpu_merge_threads=1,
                t_h2d_ms=0.969,
                t_cpu_merge_base_ms=0.427,
                t_cpu_merge_per_b_ms=0.546,
                t_gpu_merge_base_ms=0.181,
                t_gpu_merge_per_b_ms=0.045,
            )
        )
        for i in range(pinned):
            key = ((257 + i, 0.5), (289 + i, 0.5))
            assert worker.cache.reserve(key, force_persistent=True) is not None
            worker.cache.pin(key)
        try:
            for i, row in enumerate(trace):
                rid = str(i)
                request = LoRARequest(
                    rid, row["lora_int_id"], "/1",
                    composite_lora_ids=tuple(row["atoms"]),
                    composite_weights=tuple(row["weights"]),
                )
                ready, errors = worker.synchronize([(rid, request, False)], set(), {rid}, 0)
                assert not errors and rid in ready
            stats = worker.metrics.snapshot()
            stats["prep_cost_ms"] = (
                stats["h2d_b_bytes"] / worker.storage.pool[0].nbytes * worker.costs.t_h2d_ms
                + stats["cpu_merges"] * worker.costs.cpu_merge_ms(k)
                + stats["gpu_merges"] * worker.costs.gpu_merge_ms(k)
            )
            measurements[mode] = stats
            worker.asym_reset_state()
            assert worker.cache.req_seq == 0
            assert not worker.cache.last_seen and not worker.cache.ewma_gap
            assert worker.cache.eviction_age is None
        finally:
            worker.shutdown()
    return measurements["ours"], measurements["cpu_full"], measurements["gpu_full"]


def test_m4_amortizes_hot_atoms_on_zipf_traces(cpu_worker_factory, monkeypatch):
    h2d_comparisons = {}
    for group, k, skew, count in (
        ("T4_comp_k3_zipf12_full", 3, 1.2, 240),
        ("T6_comp_k8_burst_cap32", 8, 1.5, 500),
    ):
        ours, cpu, gpu = _simulate_m4(cpu_worker_factory, monkeypatch, group, k, skew, count)
        assert ours["gpu_merges"] > 150, (group, ours, cpu, gpu)
        assert ours["prep_cost_ms"] <= 0.9 * cpu["prep_cost_ms"], (group, ours, cpu)
        h2d_comparisons[group] = (ours["h2d_b_bytes"], gpu["h2d_b_bytes"])
    assert all(ours <= 0.9 * gpu for ours, gpu in h2d_comparisons.values()), (
        h2d_comparisons
    )


def test_m4_keeps_uniform_trace_uploads_near_cpu(cpu_worker_factory, monkeypatch):
    for pinned in (0, 32):
        ours, cpu, gpu = _simulate_m4(
            cpu_worker_factory, monkeypatch, "T5_comp_k8_unif_full", 8, 0.0, 200,
            pinned=pinned,
        )
        assert ours["h2d_b_bytes"] <= 0.9 * gpu["h2d_b_bytes"], (pinned, ours, gpu)
        if pinned:
            assert ours["gpu_merges"] == 0
            assert ours["h2d_b_bytes"] == cpu["h2d_b_bytes"]



def test_ours_gpu_prep_progresses_behind_pinned_cpu_fallback(cpu_worker_factory, monkeypatch):
    from vllm.lora.asym import runtime as asym_runtime

    cpu_entered, release_cpu, gpu_completed = Event(), Event(), Event()

    def cpu_merge(*args, **kwargs):
        cpu_entered.set()
        assert release_cpu.wait(5)

    def gpu_merge(*args, **kwargs):
        gpu_completed.set()
        return ()

    monkeypatch.setattr(asym_runtime, "merge_weighted_bf16", cpu_merge)
    monkeypatch.setattr(asym_runtime, "gpu_merge_b_weighted", gpu_merge)
    worker, _, ready_event = cpu_worker_factory(
        AsymConfig(
            mode="ours",
            shared_a_path="/1",
            adapter_paths={i: f"/{i}" for i in range(1, 81)},
            b_cache_slots=64,
            enable_async_prep=True,
        )
    )
    try:
        for i in range(32):
            key = ((17 + i, 0.5), (49 + i, 0.5))
            assert worker.cache.reserve(key, force_persistent=True) is not None
            worker.cache.pin(key)
        for atom in range(1, 9):
            assert worker.cache.reserve(atom) is not None
            worker._ready[atom] = ready_event()
        cold = LoRARequest(
            "cold", 10001, "/9",
            composite_lora_ids=tuple(range(9, 17)), composite_weights=(0.125,) * 8,
        )
        hot = LoRARequest(
            "hot", 10002, "/1",
            composite_lora_ids=tuple(range(1, 9)), composite_weights=(0.125,) * 8,
        )
        _, errors = worker.synchronize([("cold", cold, False)], set(), {"cold"}, 0)
        assert not errors and cpu_entered.wait(2)
        _, errors = worker.synchronize([("hot", hot, False)], set(), {"cold", "hot"}, 0)
        assert not errors and gpu_completed.wait(2)
    finally:
        release_cpu.set()
        worker.shutdown()
