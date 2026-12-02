# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only verification of Asym configuration, planning, and data preparation."""

import ast
import json
import pickle
import shutil
from contextlib import nullcontext
from pathlib import Path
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


def test_asym_worker_holds_slots_until_compute_retires(monkeypatch) -> None:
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
    runner = SimpleNamespace(
        lora_config=LoRAConfig(
            lora_dtype=torch.bfloat16,
            asym_config=AsymConfig(
                mode="ours",
                shared_a_path="/ref",
                adapter_paths={1: "/ref", 2: "/2"},
                b_cache_slots=2,
                ephemeral_slots=1,
                enable_async_prep=False,
                cpu_merge_threads=1,
            ),
        ),
        device=torch.device("cpu"),
        lora_manager=SimpleNamespace(
            _adapter_manager=None, _load_adapter=lambda req: req
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=4),
    )
    runtime = asym_runtime.AsymWorkerRuntime(runner)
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
        assert not recipes and not errors
        event.ready = True
        recipes, errors = runtime.synchronize([("b", other, True)], set(), {"b"}, 0)
        assert not errors and recipes == {"b": ((1, 1.0),)}
        torch.testing.assert_close(
            runtime.storage.pool[1], torch.full((4,), 0.25, dtype=torch.bfloat16)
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
