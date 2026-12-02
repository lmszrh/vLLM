# Asym 交互式审查交付包

## 1. 仓库改动清单（git diff --stat）

基线为本地恢复的 vLLM v0.17.0 Asym 分支，HEAD 为 `f945cd850`。下表纳入新增文件，排除报告自身。默认 `mode=off` 保持原生调度与推理分支；论文观测器和图重放计数通过显式 RPC 打开。CPU 已验证原生 LoRA 配置哈希回归，CUDA 上的等价性仍待实机验证。

```text
 A/paper_eval_12h/bench_exec_l2cold.py | 228 +++++++++++++++++++++++++++++++++++++++++++++++++++++++++-
 A/paper_eval_12h/common.py            | 150 ++++++++++++++++++++++++++++++++++++++-
 A/paper_eval_12h/plot_all.py          |  28 ++++----
 A/paper_eval_12h/run_all.py           | 406 ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++--------------
 A/paper_eval_12h/run_curve.py         |  51 ++++++++++---
 tests/lora/test_asym_unit.py          | 196 ++++++++++++++++++++++++++++++++++++++++++++------
 vllm/compilation/counter.py           |   2 +
 vllm/lora/asym/cache_manager.py       |  28 +++++---
 vllm/lora/asym/integration.py         |  36 +++++++---
 vllm/lora/asym/runtime.py             |  32 ++++++---
 vllm/lora/model_manager.py            |  16 +++++
 vllm/v1/engine/core.py                |   2 +
 vllm/v1/worker/gpu_worker.py          |  29 +++++++-
 13 files changed, 1071 insertions(+), 133 deletions(-)
```

## 2. 核心机制实现摘要与完整源码

- 本轮修复了空闲准备 RPC 和等待绑定撤销。16 槽、256 个适配器、256 条请求的两种共享 A 模式均发生 128 次 B 上传，与标准 LRU 一致。8 个瞬态槽占满后可借用持久槽，20 个冷组合全部预约成功。
- LAG 将在途原子计入驻留集合并保留已有绑定。E1a 预热 64 个适配器后仅重置指标，正式窗口用零 B H2D 红线核对。
- Concat 每点清理临时文件，rank-128 只实测 E3b 首点。E6 复用 17 个 seed0 结果。Canary 覆盖 7 种模式、两种客户端及每个引擎两个 RPS 点。CPU 模拟验证四条红线与连续失败熔断。CUDA Graph 重放、实机零换入与 OOM 仍待 GPU 验证。
- 已驻留候选直接进入本轮就绪集合，`prefetch_window` 仅约束冷准备。CPU-Full、GPU-Full 和 Ours 共用后台线程、准备流及事件查询。普通队列和已有 vLLM 并发预算仍决定最终入批。
- Dense 在各投影之间以连续视图共享物理 A，用一次带预分配输出的 GEMM 计算 Z。小批用与 Aug 相同的 Direct B 核，大批复用原生 grouped Expand。
- 依据 DyMerge-LoRA §4.2 Algorithm 1，超阈值 FIFO，普通请求按新增缺失原子数贪心。BAM 额外检查活跃及拟入批原子总容量，未 pin 的驻留对象可按 LRU 驱逐。执行复用本仓的 Shared-A 多 B 实现，评测标识为 `dymerge_lag`。
- 参考 dLoRA Fig. 15，用墙钟划分调度、准备等待和执行。执行时间包含等待 Worker 与采样输出；准备暴露估计由同步提交耗时及只有等待请求时的空步组成，不能视作 GPU 事件计时。正式评测固定 `async_scheduling=False`，后台 Asym 准备仍按配置独立运行。
- M4 硬件预设采用 H2D 0.969、CPU 0.427 + 0.546k、GPU 0.091 + 0.045k，单位为毫秒。原生 Concat 的实际 rank 为 16k，k=3 时 vLLM 的 GPU rank 分配向上取 64。

### shared_a_dense 前向与共享 B 内核

`vllm/lora/asym/augmented_proj.py::DenseProjection.__call__`

```python
    def __call__(self, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        from vllm.lora.asym.b_kernels import dense_lora

        base = self.layer.base_layer
        output = base.quant_method.apply(base, x, bias)
        workspace = self.workspace
        dense_lora(
            x.view(-1, x.shape[-1]),
            output.view(-1, output.shape[-1]),
            workspace.packed_scratch,
            self.a_weight,
            self.b_weights,
            workspace.recipe_slots,
            workspace.recipe_weights,
            workspace.recipe_counts,
            workspace.grouped_rows,
            workspace.grouped_counts,
            workspace.grouped_starts,
            workspace.group_ids,
            workspace.native_no_lora,
            workspace.native_active,
            self.direct_max_m,
        )
        return output
```

`vllm/lora/asym/b_kernels.py::_dense_lora`

```python
@torch.inference_mode()
def _dense_lora(
    x: torch.Tensor,
    output: torch.Tensor,
    scratch: torch.Tensor,
    a_weight: torch.Tensor,
    b_weights: list[torch.Tensor],
    slots: torch.Tensor,
    weights: torch.Tensor,
    counts: torch.Tensor,
    grouped_rows: torch.Tensor,
    grouped_counts: torch.Tensor,
    grouped_starts: torch.Tensor,
    group_ids: torch.Tensor,
    native_no_lora: torch.Tensor,
    native_active: torch.Tensor,
    direct_max_m: int,
) -> None:
    rows, width = output.shape
    rank = b_weights[0].shape[-1]
    features = scratch[: rows * a_weight.shape[0]].view(rows, a_weight.shape[0])
    # F.linear without bias is mm(x, A.T); out reuses workspace storage.
    torch.mm(x, a_weight.t(), out=features)
    z = features.view(rows, len(b_weights), rank).transpose(0, 1)

    if rows > direct_max_m:
        lora_expand(
            z,
            b_weights,
            output,
            slots[:rows, 0],
            grouped_rows[:rows],
            grouped_counts,
            grouped_starts,
            group_ids,
            native_no_lora,
            native_active,
            add_inputs=True,
            static_grid=True,
        )
        return

    offset = 0
    tile_n = 16 if rank >= 128 else 32
    for i, b in enumerate(b_weights):
        out_slice = b.shape[-2]
        _direct_b[(rows, triton.cdiv(out_slice, tile_n))](
            output,
            z[i],
            b,
            output,
            slots,
            weights,
            counts,
            width,
            features.shape[1],
            width,
            offset,
            out_slice,
            0,
            b.stride(0),
            rank,
            slots.shape[1],
            tile_n,
            triton.next_power_of_2(rank),
        )
        offset += out_slice
```

`vllm/lora/asym/b_kernels.py::_direct_b`

```python
@triton.jit
def _direct_b(
    base_ptr,
    z_ptr,
    b,
    output,
    slots,
    weights,
    counts,
    BASE_STRIDE: tl.constexpr,
    Z_STRIDE: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    OUTPUT_OFFSET: tl.constexpr,
    OUTPUT_SLICE: tl.constexpr,
    A_OFFSET: tl.constexpr,
    B_STRIDE: tl.constexpr,
    RANK: tl.constexpr,
    MAX_K: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE_N + tl.arange(0, TILE_N)
    rank = tl.arange(0, TILE_K)
    out_col = OUTPUT_OFFSET + col
    out_mask = col < OUTPUT_SLICE
    base = tl.load(base_ptr + row * BASE_STRIDE + out_col, out_mask, 0).to(tl.float32)
    count = tl.load(counts + row)
    delta = tl.full((TILE_N,), 0, tl.float32)
    if count != 0:
        z = tl.load(z_ptr + row * Z_STRIDE + A_OFFSET + rank, rank < RANK, 0).to(
            tl.float32
        )
        for index in range(count):
            slot = tl.load(slots + row * MAX_K + index).to(tl.int64)
            weight = tl.load(weights + row * MAX_K + index)
            b_tile = tl.load(
                b + slot * B_STRIDE + col[:, None] * RANK + rank[None, :],
                out_mask[:, None] & (rank[None, :] < RANK),
                0,
            ).to(tl.float32)
            delta += weight * tl.sum(b_tile * z[None, :], axis=1)
    tl.store(output + row * OUTPUT_WIDTH + out_col, base + delta, out_mask)
```

### LAG 贪心、容量限制和申请回滚

`vllm/lora/asym/integration.py::SchedulerAsym.update`

```python
    def update(
        self,
        waiting: Iterable["Request"],
        running: Iterable["Request"],
        live: dict[str, "Request"],
        preemptions: int,
        max_running: int,
    ) -> tuple[list["Request"], dict[str, str]]:
        from vllm.v1.request import RequestStatus

        running = tuple(running)
        waiting_by_id = {
            request.request_id: request
            for request in waiting
            if request.lora_request is not None
            and request.status != RequestStatus.WAITING_FOR_STREAMING_REQ
        }
        running_ids = {
            request.request_id
            for request in running
            if request.lora_request is not None
        }
        finished = self._known.difference(live)
        self.policy.forget(finished)
        self._known.difference_update(finished)
        self._known.update(waiting_by_id)
        self._known.update(running_ids)
        self.deferred_preemptions += preemptions
        needs_reclaim = bool(self._worker_bindings.difference(live))
        needs_preparation = any(
            self.policy.recipe(key) is None for key in waiting_by_id
        )
        if not (needs_preparation or needs_reclaim or self._worker_pending):
            return self.ready_waiting(waiting_by_id), {}

        ordered = list(waiting_by_id.values())
        if self._lag:
            ordered.sort(key=lambda request: request.arrival_time)
        now = time.monotonic()
        wall_to_monotonic = now - time.time()
        candidates = self.policy.select(
            ((request.request_id, request.lora_request) for request in ordered),
            now=now,
            include_ready=True,
            arrivals={
                r.request_id: r.arrival_time + wall_to_monotonic for r in ordered
            },
            bounded=False,
        )
        ready, errors, self._worker_pending, self._worker_bindings = self.prepare(
            candidates,
            running_ids,
            self._known,
            self.deferred_preemptions,
            max_running - len(running),
        )
        self.deferred_preemptions = 0
        self.policy.update_ready(ready)
        if self._lag:
            self._lag_ready = tuple(ready)
        return self.ready_waiting(waiting_by_id), errors
```

`vllm/lora/asym/scheduler_ext.py::lag_order`

```python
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
```

`vllm/lora/asym/runtime.py::AsymWorkerRuntime._lag_candidates`

```python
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
```

`vllm/lora/asym/runtime.py::AsymWorkerRuntime._start_atomic`

```python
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
```

`vllm/lora/asym/cache_manager.py::AsymCacheManager._plan`

```python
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
```

`vllm/lora/asym/cache_manager.py::AsymCacheManager.reserve_many`

```python
    def reserve_many(
        self,
        keys: Iterable[ObjectKey],
        *,
        prep_ms: float = 0.0,
        force_persistent: bool = False,
    ) -> tuple[CacheEntry, ...] | None:
        """Reserve all keys together or leave the cache mapping unchanged."""
        unique = tuple(dict.fromkeys(keys))
        assignments = self._plan(unique, force_persistent)
        if assignments is None:
            return None
        for assignment in assignments:
            if assignment.victim is not None:
                self.discard(assignment.victim)
                self.metrics.add("evictions")
            self._entries[assignment.key] = CacheEntry(
                assignment.key, assignment.slot, assignment.ephemeral, prep_ms, 0
            )
            self._owners[assignment.slot] = assignment.key
            if assignment.ephemeral:
                self.metrics.add("ephemeral_bypasses")
        for key in unique:
            self._touch(self._entries[key])
        return tuple(self._entries[key] for key in unique)
```

`vllm/lora/asym/runtime.py::AsymWorkerRuntime.synchronize`

```python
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
                if urgent and not prepared and self.mode != "dymerge_lag":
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
```

### 空闲重置与 RPC

`vllm/v1/engine/core.py::EngineCore.collective_rpc`

```python
    def collective_rpc(
        self,
        method: str | Callable[..., _R],
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict[str, Any] | None = None,
    ) -> list[_R]:
        if method == "asym_eval_observer":
            if self.batch_queue is not None:
                raise ValueError("Evaluation observer requires async_scheduling=False")
            if args and args[0]:
                from vllm.lora.asym.eval_observer import EvalObserver

                self._asym_eval_observer = EvalObserver()
                self.model_executor.collective_rpc("asym_eval_replays", args=(True,))
            observer = self._asym_eval_observer
            result = observer.snapshot()
            result["num_gpu_blocks"] = self.vllm_config.cache_config.num_gpu_blocks
            result["kv_capacity_tokens"] = (
                result["num_gpu_blocks"] * self.vllm_config.cache_config.block_size
            )
            result["cuda_graph_replays"] = sum(
                self.model_executor.collective_rpc("asym_eval_replays")
            )
            return [result]
        if method == "asym_metrics":
            (metrics,) = self.model_executor.collective_rpc(
                method, timeout, args, kwargs
            )
            if asym := getattr(self.scheduler, "asym", None):
                metrics["preemptions"] += asym.deferred_preemptions
            if observer := getattr(self, "_asym_eval_observer", None):
                summary = observer.snapshot()
                sync_wait = metrics["prep_exposed_wait_ms"]
                metrics["scheduler_ctrl_ms"] = max(
                    0.0, summary["scheduler_ctrl_ms"] - sync_wait
                )
                metrics["prep_exposed_wait_ms"] += summary["empty_wait_ms"]
                metrics["gpu_step_exec_ms"] = summary["gpu_step_exec_ms"]
            return [metrics]
        if method == "asym_reset_state":
            asym = getattr(self.scheduler, "asym", None)
            if asym is None:
                raise ValueError("Asym is disabled")
            if any(self.scheduler.get_request_counts()) or self.batch_queue:
                raise RuntimeError("Asym state reset requires an idle engine")
            result = self.model_executor.collective_rpc(method, timeout, args, kwargs)
            asym.asym_reset_state()
            self._asym_eval_observer = type(self._asym_eval_observer)()
            return result
        return self.model_executor.collective_rpc(method, timeout, args, kwargs)
```

`vllm/v1/worker/gpu_worker.py::Worker.asym_reset_state`

```python
    def asym_reset_state(self):
        from vllm.compilation.counter import compilation_counter

        runtime = self.model_runner.asym_runtime
        runtime.asym_reset_state()
        compilation_counter.num_cudagraph_replays = 0
        return {
            "bindings": len(runtime.bound_requests()),
            "pending": runtime.has_pending_sync(),
            "resident_slots": len(runtime.cache.snapshot()),
        }
```

`vllm/lora/asym/integration.py::SchedulerAsym.asym_reset_state`

```python
    def asym_reset_state(self) -> None:
        self.policy.forget(self._known)
        self._known.clear()
        self._worker_pending = False
        self._lag_ready = ()
        self._worker_bindings.clear()
        self.deferred_preemptions = 0
```

`vllm/lora/asym/runtime.py::AsymWorkerRuntime.asym_reset_state`

```python
    def asym_reset_state(self) -> None:
        self.prep.asym_reset_state()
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
```

`vllm/lora/asym/cache_manager.py::AsymCacheManager.asym_reset_state`

```python
    def asym_reset_state(self) -> None:
        self._entries.clear()
        self._owners.clear()
        self._sequence = 0
        self._persistent = set(range(self.persistent_slots))
        self._ephemeral_slots = set(range(self.persistent_slots, self.slot_count))
        self._combo_hits.clear()
        self._atom_fanout.clear()
```

`vllm/lora/asym/async_prep.py::AsyncPrepManager.asym_reset_state`

```python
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
```

### 开环到达、有效步观测和 SLO

`A/paper_eval_12h/run_curve.py::open_loop`

```python
def open_loop(engine, requests, params, loras):
    """Bill latency from the scheduled arrival, including injector delay."""
    start = time.monotonic()
    wall_start = time.time()
    output_queue = getattr(engine.engine_core, "outputs_queue", None)
    injection_lag = {}
    first = {}
    completed = {}
    next_request = 0
    while len(completed) < len(requests):
        now = time.monotonic()
        if now - start >= TIMEOUT:
            raise TimeoutError("Open-loop point exceeded 300 seconds")
        while next_request < len(requests):
            row = requests[next_request]
            if start + row["arrival_offset_s"] > now:
                break
            rid = str(next_request)
            engine.add_request(
                rid,
                {"prompt_token_ids": row["prompt_token_ids"]},
                params[next_request],
                lora_request=loras[next_request],
                arrival_time=wall_start + row["arrival_offset_s"],
            )
            injection_lag[next_request] = max(
                0.0, (time.monotonic() - start - row["arrival_offset_s"]) * 1000
            )
            next_request += 1
        # The output queue has one consumer. Never block on decode while a
        # separate EngineCore process continues to advance the GPU.
        has_output = (
            not output_queue.empty()
            if output_queue is not None
            else engine.has_unfinished_requests()
        )
        if not has_output:
            delay = 0.001
            if next_request < len(requests):
                deadline = start + requests[next_request]["arrival_offset_s"]
                delay = max(0.0, min(delay, deadline - time.monotonic()))
            time.sleep(delay)
            continue
        outputs = engine.step()
        now = time.monotonic()
        for result in outputs:
            if not result.outputs:
                continue
            count = len(result.outputs[0].token_ids)
            if count:
                first.setdefault(result.request_id, now)
            if result.finished:
                if not count:
                    raise RuntimeError(
                        f"Request {result.request_id} finished without tokens"
                    )
                index = int(result.request_id)
                if count != requests[index]["max_tokens"]:
                    raise RuntimeError(
                        f"Request {index} failed to consume its token budget"
                    )
                arrival = start + requests[index]["arrival_offset_s"]
                ttft = (first[result.request_id] - arrival) * 1000
                e2e = (now - arrival) * 1000
                completed[index] = dict(
                    ttft_ms=ttft,
                    tpot_ms=(e2e - ttft) / max(1, count - 1),
                    e2e_ms=e2e,
                    normalized_latency_ms=e2e / count,
                    output_tokens=count,
                    injection_lag_ms=injection_lag[index],
                    arrival_offset_s=requests[index]["arrival_offset_s"],
                )
    return list(completed.values()), time.monotonic() - start
```

`A/paper_eval_12h/run_curve.py::summarize`

```python
def summarize(rows, duration, cap):
    summary = {
        "wall_s": duration,
        "requests": len(rows),
        "request_throughput": len(rows) / duration,
        "output_throughput": sum(row["output_tokens"] for row in rows) / duration,
    }
    for name in ("ttft_ms", "tpot_ms", "e2e_ms", "normalized_latency_ms"):
        samples = sorted(row[name] for row in rows)
        summary[name + "_mean"] = statistics.mean(samples)
        summary[name + "_p95"] = samples[math.ceil(0.95 * len(samples)) - 1]
    for label, (ttft, tpot) in slo(cap).items():
        passed = sum(row["ttft_ms"] <= ttft and row["tpot_ms"] <= tpot for row in rows)
        summary[label + "_slo_goodput"] = passed / duration
        summary[label + "_slo_attainment"] = passed / len(rows)
    return summary
```

`A/paper_eval_12h/run_curve.py::run_point`

```python
def run_point(engine, curve, point, paths, concat_pool):
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    rows = [json.loads(line) for line in Path(point["trace"]).read_text().splitlines()]
    params, loras = [], []
    mode = curve["mode"]
    for row in rows:
        if len(row["prompt_token_ids"]) + row["max_tokens"] > 4096:
            raise ValueError(
                f"Trace source row {row['source_index']} exceeds context length"
            )
        params.append(
            SamplingParams(
                temperature=0.0,
                max_tokens=row["max_tokens"],
                ignore_eos=True,
                detokenize=False,
            )
        )
        identifier = row["lora_int_id"]
        atoms = tuple(row["atoms"])
        weights = tuple(row.get("weights", (1.0,)))
        if mode == "no_lora":
            lora = None
        elif len(atoms) == 1:
            lora = LoRARequest(str(identifier), identifier, paths[identifier])
        elif mode == "vllm_concat":
            path = merge_concat(concat_pool, identifier, atoms, weights, paths)
            lora = LoRARequest(str(identifier), identifier, path)
        else:
            lora = LoRARequest(
                str(identifier),
                identifier,
                paths[atoms[0]],
                composite_lora_ids=atoms,
                composite_weights=weights,
            )
        loras.append(lora)
    has_asym = mode not in {"off", "no_lora", "vllm_concat"}
    if has_asym:
        (reset,) = engine.collective_rpc("asym_reset_state")
        if curve.get("canary") and any(reset.values()):
            raise RuntimeError(f"Asym reset left runtime state: {reset}")
    prewarm_adapters = curve.get("prewarm_adapters", 0)
    if prewarm_adapters and mode != "no_lora":
        warm_rows = [
            {"arrival_offset_s": 0.0, "prompt_token_ids": [256], "max_tokens": 1}
            for _ in range(prewarm_adapters)
        ]
        warm_params = [
            SamplingParams(max_tokens=1, ignore_eos=True, detokenize=False)
            for _ in warm_rows
        ]
        warm_loras = [
            LoRARequest(str(atom), atom, paths[atom])
            for atom in range(1, prewarm_adapters + 1)
        ]
        open_loop(engine, warm_rows, warm_params, warm_loras)
    engine.collective_rpc("asym_eval_observer", args=(True,))
    measured, duration = open_loop(engine, rows, params, loras)
    (observer,) = engine.collective_rpc("asym_eval_observer")
    metrics = engine.collective_rpc("asym_metrics")[0] if has_asym else {}
    (transfer,) = engine.collective_rpc("asym_eval_transfer")
    return dict(
        summarize(measured, duration, point["cap"]),
        **(observer | metrics | transfer),
        completed=len(measured),
        runner_pid=os.getpid(),
        total_output_tokens=sum(row["output_tokens"] for row in measured),
        cuda_graph_verified=observer["cuda_graph_replays"] > 0,
        request_results=measured,
    )
```

`A/paper_eval_12h/run_all.py::Supervisor.record`

```python
    def record(self, curve, point, result):
        status = result["status"]
        alert = None
        if status == "OK":
            if not result.get("cuda_graph_verified"):
                alert = "CUDA Graph replay not verified"
            elif result.get("completed") != point["count"]:
                alert = "Completed request count differs from N"
            elif result.get("total_output_tokens") != expected_tokens(point["trace"]):
                alert = "Output token count differs from the workload budget"
            else:
                uploaded = result.get("h2d_b_bytes")
                slot_bytes = result.get("b_slot_bytes")
                factor = (
                    point["k"] + 1
                    if curve["mode"] in {"gpu_full", "ours"}
                    else (point["k"] if curve["mode"] == "dymerge_lag" else 1)
                )
                if (
                    uploaded is None
                    or slot_bytes is None
                    or uploaded < 0
                    or slot_bytes < 0
                ):
                    alert = "H2D counters are missing or invalid"
                else:
                    attempts = (point["count"] * factor * 115 + 99) // 100
                    limit = (
                        0 if curve.get("prewarm_adapters") else attempts * slot_bytes
                    )
                    if uploaded > limit:
                        alert = f"B H2D over budget ({uploaded} > {limit} bytes)"
            if alert is None and curve.get("canary"):
                pid = result.get("runner_pid")
                key = (curve["method"], curve["multiprocessing"])
                previous = self.canary_pids.setdefault(key, pid)
                if pid is None or pid != previous:
                    alert = "Canary did not reuse a single engine process"
            self.failures = 0
        elif status == "OOM" and point.get("oom_probe"):
            self.failures = 0
        elif status not in {"REUSED_OOM", "SKIPPED_PROBE_SUCCEEDED"}:
            self.failures += 1
            if self.failures >= 2:
                alert = "Two consecutive unexpected failures"

        label = f"{curve['experiment']} {curve['method']} {point['file']}"
        with (self.results / "progress.log").open("a") as log:
            log.write(
                f"{status} {label} completed={result.get('completed', '-')} "
                f"h2d={result.get('h2d_b_bytes', '-')} "
                f"graph={result.get('cuda_graph_verified', '-')} "
                f"{alert or ''}\n"
            )
        if alert:
            self.stop(f"{label}: {alert}")
```

`A/paper_eval_12h/run_all.py::reuse_point`

```python
def reuse_point(point, descriptor):
    source = Path(point.get("reuse_result") or point["reuse_oom"])
    if not source.is_file():
        raise ValueError(f"Run the source point before reusing it: {source}")
    result = json.loads(source.read_text())
    if "reuse_result" in point:
        expected_oom = result["status"] == "OOM" and result["point"].get("oom_probe")
        result.update(curve=descriptor, point=point, reused_from=str(source))
        if expected_oom:
            result["status"] = "REUSED_OOM"
        return result
    source_status = result["status"]
    if not result["point"].get("oom_probe") or source_status not in {"OOM", "OK"}:
        raise ValueError(f"OOM probe must complete or report OOM: {source}")
    return dict(
        status="REUSED_OOM" if source_status == "OOM" else "SKIPPED_PROBE_SUCCEEDED",
        point=point,
        curve=descriptor,
        reused_from=str(source),
        measured_status=source_status,
    )
```

`vllm/lora/asym/eval_observer.py::EvalObserver.record`

```python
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
```

## 3. CPU 单元测试完整输出

`VLLM_TEST_CLEAN_GPU_MEMORY=0 python -m pytest tests/lora/test_asym_unit.py -v` 使用独立的 CPU PyTorch。语法、导入、Ruff、`git diff --check` 和 C++17 点检通过，C++ 分别检查带和不带 OpenMP。未执行模型加载、CUDA 捕获、微基准、外仓代码或微调。6 张样图为 300 DPI，检查每个 axes 的独立性与图例边界。

```text
/workspace/work/asym-cpu/lib/python3.12/site-packages/pytest_asyncio/plugin.py:306: PytestDeprecationWarning: The configuration option "asyncio_default_fixture_loop_scope" is unset.
The event loop scope for asynchronous fixtures will default to the fixture scope. Future versions of pytest-asyncio will default the loop scope for asynchronous fixtures to "function" scope. Set the default fixture loop scope explicitly in order to avoid unexpected behavior in the future. Valid fixture loop scopes are: "function", "class", "module", "package", "session". Set it to "fixture-scope" to keep the current behavior.

  warnings.warn(PytestDeprecationWarning(_DEFAULT_FIXTURE_LOOP_SCOPE_UNSET))
============================= test session starts ==============================
platform linux -- Python 3.12.14, pytest-9.2.0, pluggy-1.7.0 -- /workspace/work/asym-cpu/bin/python
cachedir: .pytest_cache
rootdir: /workspace/work/vllm-v0.17.0
configfile: pyproject.toml
plugins: asyncio-1.5.0, anyio-4.16.0, forked-1.7.5
asyncio: mode=Mode.STRICT, debug=False, asyncio_default_fixture_loop_scope=None, asyncio_default_test_loop_scope=function
collecting ... collected 28 items

tests/lora/test_asym_unit.py::test_asym_source_syntax PASSED             [  3%]
tests/lora/test_asym_unit.py::test_asym_off_keeps_native_lora_config PASSED [  7%]
tests/lora/test_asym_unit.py::test_combo_key_and_legacy_request_msgpack PASSED [ 10%]
tests/lora/test_asym_unit.py::test_host_bank_preserves_contiguous_slices PASSED [ 14%]
tests/lora/test_asym_unit.py::test_weighted_bf16_merge[weights0-torch] PASSED [ 17%]
tests/lora/test_asym_unit.py::test_weighted_bf16_merge[weights0-cpp-openmp] PASSED [ 21%]
tests/lora/test_asym_unit.py::test_weighted_bf16_merge[weights1-torch] PASSED [ 25%]
tests/lora/test_asym_unit.py::test_weighted_bf16_merge[weights1-cpp-openmp] PASSED [ 28%]
tests/lora/test_asym_unit.py::test_cache_bypass_and_pin_keep_atom_resident PASSED [ 32%]
tests/lora/test_asym_unit.py::test_cache_value_eviction_and_promotion PASSED [ 35%]
tests/lora/test_asym_unit.py::test_cost_model_crossovers[2] PASSED       [ 39%]
tests/lora/test_asym_unit.py::test_cost_model_crossovers[3] PASSED       [ 42%]
tests/lora/test_asym_unit.py::test_cost_model_crossovers[4] PASSED       [ 46%]
tests/lora/test_asym_unit.py::test_cost_model_crossovers[6] PASSED       [ 50%]
tests/lora/test_asym_unit.py::test_cost_model_crossovers[8] PASSED       [ 53%]
tests/lora/test_asym_unit.py::test_async_prep_deduplicates_until_event_ready PASSED [ 57%]
tests/lora/test_asym_unit.py::test_scheduler_prefers_ready_and_ages_cold PASSED [ 60%]
tests/lora/test_asym_unit.py::test_scheduler_worker_payload_uses_msgpack_values PASSED [ 64%]
tests/lora/test_asym_unit.py::test_asym_worker_holds_slots_until_compute_retires PASSED [ 67%]
tests/lora/test_asym_unit.py::test_in_flight_combo_promotes_after_last_pin PASSED [ 71%]
tests/lora/test_asym_unit.py::test_asym_custom_op_fake_impls PASSED      [ 75%]
tests/lora/test_asym_unit.py::test_dymerge_lag_fifo_capacity_and_greedy PASSED [ 78%]
tests/lora/test_asym_unit.py::test_asym_atomic_reservation_and_reset PASSED [ 82%]
tests/lora/test_asym_unit.py::test_dense_projection_uses_shared_workspace PASSED [ 85%]
tests/lora/test_asym_unit.py::test_ours_borrows_persistent_slots_when_ephemeral_pool_full PASSED [ 89%]
tests/lora/test_asym_unit.py::test_asym_16_slots_256_requests_match_lru[shared_a_storage] PASSED [ 92%]
tests/lora/test_asym_unit.py::test_asym_16_slots_256_requests_match_lru[shared_a_aug] PASSED [ 96%]
tests/lora/test_asym_unit.py::test_lag_waiting_keeps_inflight_upload PASSED [100%]

=============================== warnings summary ===============================
vllm/__init__.py:7
  /workspace/work/vllm-v0.17.0/vllm/__init__.py:7: RuntimeWarning: Failed to read commit hash:
  No module named 'vllm._version'
    from .version import __version__, __version_tuple__  # isort:skip

../asym-cpu/lib/python3.12/site-packages/torch/jit/_script.py:362: 14 warnings
  /workspace/work/asym-cpu/lib/python3.12/site-packages/torch/jit/_script.py:362: DeprecationWarning: `torch.jit.script_method` is deprecated. Please switch to `torch.compile` or `torch.export`.
    warnings.warn(

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
======================= 28 passed, 15 warnings in 0.46s ========================
```

## 4. 七组 Trace 精确统计表

数据源为用户上传的 `trace/trace.jsonl`，共 1000 条，原始平均输出 224.3950 tokens。源文件仅含长度，输入 token 使用固定种子生成，max_tokens 取原始输出长度并按组设上限。138 份输入重复生成逐字节一致，并逐行验证了长度及 4096 token 上下文限制。原始到达时间和适配器 ID 由计划规定的泊松时间轴与适配器抽样替代。正式入口需显式传入 --allow-length-only 才允许使用这套数据。

| 组 | 变体 | Seed | RPS | N | 输入均值 | 输入 P95 | 输出均值 | 输出 P95 | 原子 | 组合 | 到达窗口 s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T1_single_res64_full | — | 0 | 2 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 64 | 0 | 123.919253 |
| T1_single_res64_full | — | 0 | 3 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 64 | 0 | 75.220082 |
| T1_single_res64_full | — | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 64 | 0 | 56.660025 |
| T1_single_res64_full | — | 0 | 5 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 64 | 0 | 48.198712 |
| T1_single_res64_full | — | 0 | 6 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 64 | 0 | 39.558941 |
| T1_single_res64_full | — | 1 | 2 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 63 | 0 | 114.705230 |
| T1_single_res64_full | — | 1 | 3 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 63 | 0 | 78.656455 |
| T1_single_res64_full | — | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 63 | 0 | 56.271287 |
| T1_single_res64_full | — | 1 | 5 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 63 | 0 | 47.035437 |
| T1_single_res64_full | — | 1 | 6 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 63 | 0 | 41.877097 |
| T1_single_res64_full | — | 2 | 2 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 60 | 0 | 125.783821 |
| T1_single_res64_full | — | 2 | 3 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 60 | 0 | 78.523637 |
| T1_single_res64_full | — | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 60 | 0 | 56.455860 |
| T1_single_res64_full | — | 2 | 5 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 60 | 0 | 49.175388 |
| T1_single_res64_full | — | 2 | 6 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 60 | 0 | 38.501443 |
| T2_single_vram256_full | — | 0 | 1.5 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 157 | 0 | 169.004730 |
| T2_single_vram256_full | — | 0 | 2.5 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 157 | 0 | 96.329751 |
| T2_single_vram256_full | — | 0 | 3.5 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 157 | 0 | 64.421897 |
| T2_single_vram256_full | — | 0 | 4.5 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 157 | 0 | 56.421146 |
| T2_single_vram256_full | — | 0 | 5.5 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 157 | 0 | 38.736892 |
| T2_single_vram256_full | — | 1 | 1.5 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 152 | 0 | 161.462194 |
| T2_single_vram256_full | — | 1 | 2.5 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 152 | 0 | 92.494136 |
| T2_single_vram256_full | — | 1 | 3.5 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 152 | 0 | 70.883464 |
| T2_single_vram256_full | — | 1 | 4.5 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 152 | 0 | 53.981507 |
| T2_single_vram256_full | — | 1 | 5.5 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 152 | 0 | 45.032688 |
| T2_single_vram256_full | — | 2 | 1.5 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 153 | 0 | 139.811660 |
| T2_single_vram256_full | — | 2 | 2.5 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 153 | 0 | 98.116613 |
| T2_single_vram256_full | — | 2 | 3.5 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 153 | 0 | 66.523239 |
| T2_single_vram256_full | — | 2 | 4.5 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 153 | 0 | 58.323642 |
| T2_single_vram256_full | — | 2 | 5.5 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 153 | 0 | 47.950297 |
| T3_single_slot_scale | — | 0 | 10 | 300 | 824.4533 | 1889.45 | 62.2233 | 64.00 | 136 | 0 | 29.048306 |
| T3_single_slot_scale | — | 1 | 10 | 300 | 845.9267 | 1985.80 | 61.8100 | 64.00 | 130 | 0 | 30.116385 |
| T3_single_slot_scale | — | 2 | 10 | 300 | 822.8367 | 2051.40 | 62.0267 | 64.00 | 120 | 0 | 26.423997 |
| T4_comp_k3_zipf12_full | — | 0 | 1.5 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 145 | 224 | 162.525465 |
| T4_comp_k3_zipf12_full | — | 0 | 2.5 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 145 | 224 | 98.714094 |
| T4_comp_k3_zipf12_full | — | 0 | 3.5 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 145 | 224 | 70.166706 |
| T4_comp_k3_zipf12_full | — | 0 | 4.5 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 145 | 224 | 50.695452 |
| T4_comp_k3_zipf12_full | — | 0 | 5.5 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 145 | 224 | 47.112475 |
| T4_comp_k3_zipf12_full | — | 1 | 1.5 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 136 | 229 | 142.176670 |
| T4_comp_k3_zipf12_full | — | 1 | 2.5 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 136 | 229 | 94.584488 |
| T4_comp_k3_zipf12_full | — | 1 | 3.5 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 136 | 229 | 70.350459 |
| T4_comp_k3_zipf12_full | — | 1 | 4.5 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 136 | 229 | 57.924830 |
| T4_comp_k3_zipf12_full | — | 1 | 5.5 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 136 | 229 | 41.970663 |
| T4_comp_k3_zipf12_full | — | 2 | 1.5 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 147 | 211 | 171.767092 |
| T4_comp_k3_zipf12_full | — | 2 | 2.5 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 147 | 211 | 95.893027 |
| T4_comp_k3_zipf12_full | — | 2 | 3.5 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 147 | 211 | 68.740885 |
| T4_comp_k3_zipf12_full | — | 2 | 4.5 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 147 | 211 | 52.261632 |
| T4_comp_k3_zipf12_full | — | 2 | 5.5 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 147 | 211 | 43.753521 |
| T5_comp_k8_unif_full | — | 0 | 1 | 200 | 826.6850 | 1715.40 | 224.3950 | 458.10 | 256 | 200 | 176.357156 |
| T5_comp_k8_unif_full | — | 0 | 2 | 200 | 826.6850 | 1715.40 | 224.3950 | 458.10 | 256 | 200 | 103.547080 |
| T5_comp_k8_unif_full | — | 0 | 3 | 200 | 826.6850 | 1715.40 | 224.3950 | 458.10 | 256 | 200 | 62.339894 |
| T5_comp_k8_unif_full | — | 0 | 4 | 200 | 826.6850 | 1715.40 | 224.3950 | 458.10 | 256 | 200 | 50.616860 |
| T5_comp_k8_unif_full | — | 0 | 5 | 200 | 826.6850 | 1715.40 | 224.3950 | 458.10 | 256 | 200 | 41.377960 |
| T5_comp_k8_unif_full | — | 1 | 1 | 200 | 881.1250 | 2179.65 | 224.3950 | 454.85 | 255 | 200 | 187.952149 |
| T5_comp_k8_unif_full | — | 1 | 2 | 200 | 881.1250 | 2179.65 | 224.3950 | 454.85 | 255 | 200 | 107.778630 |
| T5_comp_k8_unif_full | — | 1 | 3 | 200 | 881.1250 | 2179.65 | 224.3950 | 454.85 | 255 | 200 | 73.551809 |
| T5_comp_k8_unif_full | — | 1 | 4 | 200 | 881.1250 | 2179.65 | 224.3950 | 454.85 | 255 | 200 | 44.414758 |
| T5_comp_k8_unif_full | — | 1 | 5 | 200 | 881.1250 | 2179.65 | 224.3950 | 454.85 | 255 | 200 | 39.067825 |
| T5_comp_k8_unif_full | — | 2 | 1 | 200 | 792.0750 | 2050.95 | 224.3950 | 521.50 | 255 | 200 | 202.473856 |
| T5_comp_k8_unif_full | — | 2 | 2 | 200 | 792.0750 | 2050.95 | 224.3950 | 521.50 | 255 | 200 | 106.034861 |
| T5_comp_k8_unif_full | — | 2 | 3 | 200 | 792.0750 | 2050.95 | 224.3950 | 521.50 | 255 | 200 | 73.249538 |
| T5_comp_k8_unif_full | — | 2 | 4 | 200 | 792.0750 | 2050.95 | 224.3950 | 521.50 | 255 | 200 | 47.439776 |
| T5_comp_k8_unif_full | — | 2 | 5 | 200 | 792.0750 | 2050.95 | 224.3950 | 521.50 | 255 | 200 | 38.390238 |
| T6_comp_k8_burst_cap32 | — | 0 | 10 | 500 | 824.9960 | 2002.90 | 31.7500 | 32.00 | 216 | 498 | 49.957686 |
| T6_comp_k8_burst_cap32 | — | 0 | 18 | 500 | 824.9960 | 2002.90 | 31.7500 | 32.00 | 216 | 498 | 26.459913 |
| T6_comp_k8_burst_cap32 | — | 0 | 26 | 500 | 824.9960 | 2002.90 | 31.7500 | 32.00 | 216 | 498 | 19.270119 |
| T6_comp_k8_burst_cap32 | — | 0 | 34 | 500 | 824.9960 | 2002.90 | 31.7500 | 32.00 | 216 | 498 | 14.613555 |
| T6_comp_k8_burst_cap32 | — | 0 | 42 | 500 | 824.9960 | 2002.90 | 31.7500 | 32.00 | 216 | 498 | 12.032597 |
| T6_comp_k8_burst_cap32 | — | 1 | 10 | 500 | 797.6300 | 1717.60 | 31.6020 | 32.00 | 211 | 500 | 52.111982 |
| T6_comp_k8_burst_cap32 | — | 1 | 18 | 500 | 797.6300 | 1717.60 | 31.6020 | 32.00 | 211 | 500 | 28.627881 |
| T6_comp_k8_burst_cap32 | — | 1 | 26 | 500 | 797.6300 | 1717.60 | 31.6020 | 32.00 | 211 | 500 | 20.788260 |
| T6_comp_k8_burst_cap32 | — | 1 | 34 | 500 | 797.6300 | 1717.60 | 31.6020 | 32.00 | 211 | 500 | 15.183013 |
| T6_comp_k8_burst_cap32 | — | 1 | 42 | 500 | 797.6300 | 1717.60 | 31.6020 | 32.00 | 211 | 500 | 11.872282 |
| T6_comp_k8_burst_cap32 | — | 2 | 10 | 500 | 799.7120 | 1717.60 | 31.6680 | 32.00 | 223 | 499 | 46.603614 |
| T6_comp_k8_burst_cap32 | — | 2 | 18 | 500 | 799.7120 | 1717.60 | 31.6680 | 32.00 | 223 | 499 | 27.475195 |
| T6_comp_k8_burst_cap32 | — | 2 | 26 | 500 | 799.7120 | 1717.60 | 31.6680 | 32.00 | 223 | 499 | 18.683745 |
| T6_comp_k8_burst_cap32 | — | 2 | 34 | 500 | 799.7120 | 1717.60 | 31.6680 | 32.00 | 223 | 499 | 14.691354 |
| T6_comp_k8_burst_cap32 | — | 2 | 42 | 500 | 799.7120 | 1717.60 | 31.6680 | 32.00 | 223 | 499 | 11.230155 |
| T7_comp_sweep_grid | k_sweep_k1_s0 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 163 | 0 | 58.039311 |
| T7_comp_sweep_grid | k_sweep_k1_s0 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 153 | 0 | 58.280430 |
| T7_comp_sweep_grid | k_sweep_k1_s0 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 150 | 0 | 60.302001 |
| T7_comp_sweep_grid | k_sweep_k1_s1.5 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 46 | 0 | 58.082458 |
| T7_comp_sweep_grid | k_sweep_k1_s1.5 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 43 | 0 | 61.865843 |
| T7_comp_sweep_grid | k_sweep_k1_s1.5 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 49 | 0 | 58.811487 |
| T7_comp_sweep_grid | k_sweep_k2_s0 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 214 | 240 | 66.443830 |
| T7_comp_sweep_grid | k_sweep_k2_s0 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 213 | 239 | 56.558843 |
| T7_comp_sweep_grid | k_sweep_k2_s0 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 215 | 238 | 59.146503 |
| T7_comp_sweep_grid | k_sweep_k2_s1.5 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 65 | 113 | 58.939190 |
| T7_comp_sweep_grid | k_sweep_k2_s1.5 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 71 | 105 | 52.251072 |
| T7_comp_sweep_grid | k_sweep_k2_s1.5 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 64 | 105 | 64.986690 |
| T7_comp_sweep_grid | k_sweep_k3_s0 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 241 | 240 | 62.490815 |
| T7_comp_sweep_grid | k_sweep_k3_s0 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 244 | 240 | 59.884285 |
| T7_comp_sweep_grid | k_sweep_k3_s0 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 241 | 240 | 53.580207 |
| T7_comp_sweep_grid | k_sweep_k3_s1.5 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 92 | 157 | 54.517392 |
| T7_comp_sweep_grid | k_sweep_k3_s1.5 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 89 | 162 | 55.272992 |
| T7_comp_sweep_grid | k_sweep_k3_s1.5 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 94 | 163 | 64.728956 |
| T7_comp_sweep_grid | k_sweep_k4_s0 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 249 | 240 | 62.283813 |
| T7_comp_sweep_grid | k_sweep_k4_s0 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 246 | 240 | 55.175984 |
| T7_comp_sweep_grid | k_sweep_k4_s0 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 250 | 240 | 55.594026 |
| T7_comp_sweep_grid | k_sweep_k4_s1.5 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 120 | 213 | 57.075223 |
| T7_comp_sweep_grid | k_sweep_k4_s1.5 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 120 | 217 | 53.089660 |
| T7_comp_sweep_grid | k_sweep_k4_s1.5 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 113 | 214 | 60.992420 |
| T7_comp_sweep_grid | k_sweep_k8_s0 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 256 | 240 | 58.218912 |
| T7_comp_sweep_grid | k_sweep_k8_s0 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 256 | 240 | 56.336013 |
| T7_comp_sweep_grid | k_sweep_k8_s0 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 256 | 240 | 52.794458 |
| T7_comp_sweep_grid | k_sweep_k8_s1.5 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 174 | 240 | 60.586693 |
| T7_comp_sweep_grid | k_sweep_k8_s1.5 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 164 | 240 | 58.482702 |
| T7_comp_sweep_grid | k_sweep_k8_s1.5 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 167 | 240 | 56.610781 |
| T7_comp_sweep_grid | skew_sweep_s0_k3 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 245 | 240 | 65.507543 |
| T7_comp_sweep_grid | skew_sweep_s0_k3 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 237 | 240 | 72.420374 |
| T7_comp_sweep_grid | skew_sweep_s0_k3 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 244 | 240 | 61.818399 |
| T7_comp_sweep_grid | skew_sweep_s0_k8 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 256 | 240 | 59.033854 |
| T7_comp_sweep_grid | skew_sweep_s0_k8 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 256 | 240 | 61.532685 |
| T7_comp_sweep_grid | skew_sweep_s0_k8 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 256 | 240 | 71.077949 |
| T7_comp_sweep_grid | skew_sweep_s0.8_k3 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 201 | 239 | 53.762229 |
| T7_comp_sweep_grid | skew_sweep_s0.8_k3 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 201 | 238 | 56.653654 |
| T7_comp_sweep_grid | skew_sweep_s0.8_k3 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 192 | 240 | 62.107534 |
| T7_comp_sweep_grid | skew_sweep_s0.8_k8 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 252 | 240 | 66.356958 |
| T7_comp_sweep_grid | skew_sweep_s0.8_k8 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 243 | 240 | 61.516411 |
| T7_comp_sweep_grid | skew_sweep_s0.8_k8 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 249 | 240 | 59.834606 |
| T7_comp_sweep_grid | skew_sweep_s1.2_k3 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 124 | 212 | 57.583362 |
| T7_comp_sweep_grid | skew_sweep_s1.2_k3 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 148 | 215 | 60.638823 |
| T7_comp_sweep_grid | skew_sweep_s1.2_k3 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 141 | 215 | 58.361096 |
| T7_comp_sweep_grid | skew_sweep_s1.2_k8 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 221 | 240 | 58.063046 |
| T7_comp_sweep_grid | skew_sweep_s1.2_k8 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 227 | 240 | 62.035994 |
| T7_comp_sweep_grid | skew_sweep_s1.2_k8 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 222 | 240 | 59.486220 |
| T7_comp_sweep_grid | skew_sweep_s1.5_k3 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 94 | 167 | 62.174183 |
| T7_comp_sweep_grid | skew_sweep_s1.5_k3 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 104 | 175 | 64.518947 |
| T7_comp_sweep_grid | skew_sweep_s1.5_k3 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 101 | 158 | 65.618169 |
| T7_comp_sweep_grid | skew_sweep_s1.5_k8 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 170 | 240 | 60.335705 |
| T7_comp_sweep_grid | skew_sweep_s1.5_k8 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 165 | 240 | 63.117427 |
| T7_comp_sweep_grid | skew_sweep_s1.5_k8 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 167 | 240 | 63.094958 |
| T7_comp_sweep_grid | skew_sweep_s2_k3 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 44 | 82 | 56.722064 |
| T7_comp_sweep_grid | skew_sweep_s2_k3 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 43 | 78 | 57.011075 |
| T7_comp_sweep_grid | skew_sweep_s2_k3 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 46 | 80 | 63.095640 |
| T7_comp_sweep_grid | skew_sweep_s2_k8 | 0 | 4 | 240 | 761.2792 | 1632.30 | 224.3958 | 506.70 | 117 | 230 | 63.010030 |
| T7_comp_sweep_grid | skew_sweep_s2_k8 | 1 | 4 | 240 | 839.9042 | 2060.25 | 224.3958 | 487.65 | 116 | 234 | 59.695047 |
| T7_comp_sweep_grid | skew_sweep_s2_k8 | 2 | 4 | 240 | 865.8750 | 2043.40 | 224.3958 | 445.05 | 110 | 235 | 56.621537 |

## 5. 干跑实验计划

Block 1 共 88 个微基准单元。core 有 186 个开环执行点，full 有 261 个。单点硬超时为 300 秒。Block 5 生成 6 张图与结果报告；E7 从已保存点提取数据，不额外消耗 GPU。Asym 同配置曲线复用子进程；失败或超时后对剩余点启动新进程。`--resume` 按已保存 JSON 跳过完成或已判定失败的点。重新运行单个失败点时删除其 JSON 后再续跑。E5 默认使用长输出 3 RPS 和短输出 26 RPS，可由 CLI 改为 E3 曲线实测拐点。

```text
CORE
Block 1: 88 cells -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/block1_exec_l2cold.csv
B2 E1a no_lora slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_no_lora_slots64_T1_single_res64_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a no_lora slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_no_lora_slots64_T1_single_res64_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a no_lora slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_no_lora_slots64_T1_single_res64_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a no_lora slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_no_lora_slots64_T1_single_res64_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a no_lora slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps6.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_no_lora_slots64_T1_single_res64_full_seed0_rps6.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a off slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_off_slots64_T1_single_res64_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a off slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_off_slots64_T1_single_res64_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a off slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_off_slots64_T1_single_res64_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a off slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_off_slots64_T1_single_res64_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a off slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps6.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_off_slots64_T1_single_res64_full_seed0_rps6.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_storage slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_storage_slots64_T1_single_res64_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_storage slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_storage_slots64_T1_single_res64_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_storage slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_storage_slots64_T1_single_res64_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_storage slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_storage_slots64_T1_single_res64_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_storage slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps6.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_storage_slots64_T1_single_res64_full_seed0_rps6.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_dense slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_dense_slots64_T1_single_res64_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_dense slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_dense_slots64_T1_single_res64_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_dense slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_dense_slots64_T1_single_res64_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_dense slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_dense_slots64_T1_single_res64_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_dense slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps6.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_dense_slots64_T1_single_res64_full_seed0_rps6.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_aug slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_aug_slots64_T1_single_res64_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_aug slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_aug_slots64_T1_single_res64_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_aug slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_aug_slots64_T1_single_res64_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_aug slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_aug_slots64_T1_single_res64_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_aug slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps6.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_aug_slots64_T1_single_res64_full_seed0_rps6.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1b off slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps1.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_off_slots256_T2_single_vram256_full_seed0_rps1.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b off slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps2.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_off_slots256_T2_single_vram256_full_seed0_rps2.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b off slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps3.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_off_slots256_T2_single_vram256_full_seed0_rps3.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b off slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_off_slots256_T2_single_vram256_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b off slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps5.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_off_slots256_T2_single_vram256_full_seed0_rps5.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_storage slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps1.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_storage_slots256_T2_single_vram256_full_seed0_rps1.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_storage slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps2.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_storage_slots256_T2_single_vram256_full_seed0_rps2.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_storage slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps3.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_storage_slots256_T2_single_vram256_full_seed0_rps3.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_storage slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_storage_slots256_T2_single_vram256_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_storage slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps5.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_storage_slots256_T2_single_vram256_full_seed0_rps5.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_dense slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps1.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_dense_slots256_T2_single_vram256_full_seed0_rps1.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_dense slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps2.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_dense_slots256_T2_single_vram256_full_seed0_rps2.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_dense slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps3.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_dense_slots256_T2_single_vram256_full_seed0_rps3.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_dense slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_dense_slots256_T2_single_vram256_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_dense slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps5.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_dense_slots256_T2_single_vram256_full_seed0_rps5.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_aug slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps1.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_aug_slots256_T2_single_vram256_full_seed0_rps1.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_aug slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps2.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_aug_slots256_T2_single_vram256_full_seed0_rps2.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_aug slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps3.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_aug_slots256_T2_single_vram256_full_seed0_rps3.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_aug slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_aug_slots256_T2_single_vram256_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_aug slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps5.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_aug_slots256_T2_single_vram256_full_seed0_rps5.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 off slots=16 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_off_slots16_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_storage slots=16 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_storage_slots16_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_aug slots=16 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_aug_slots16_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 off slots=32 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_off_slots32_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_storage slots=32 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_storage_slots32_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_aug slots=32 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_aug_slots32_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 off slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_off_slots64_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_storage slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_storage_slots64_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_aug slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_aug_slots64_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 off slots=128 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_off_slots128_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_storage slots=128 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_storage_slots128_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_aug slots=128 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_aug_slots128_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 off slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_off_slots256_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_storage slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_storage_slots256_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_aug slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_aug_slots256_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps1.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_vllm_concat_slots64_T4_comp_k3_zipf12_full_seed0_rps1.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps2.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_vllm_concat_slots64_T4_comp_k3_zipf12_full_seed0_rps2.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps3.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_vllm_concat_slots64_T4_comp_k3_zipf12_full_seed0_rps3.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_vllm_concat_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps5.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_vllm_concat_slots64_T4_comp_k3_zipf12_full_seed0_rps5.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps1.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_dymerge_lag_slots64_T4_comp_k3_zipf12_full_seed0_rps1.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps2.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_dymerge_lag_slots64_T4_comp_k3_zipf12_full_seed0_rps2.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps3.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_dymerge_lag_slots64_T4_comp_k3_zipf12_full_seed0_rps3.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_dymerge_lag_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps5.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_dymerge_lag_slots64_T4_comp_k3_zipf12_full_seed0_rps5.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps1.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_cpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps1.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps2.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_cpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps2.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps3.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_cpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps3.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_cpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps5.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_cpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps5.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps1.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_gpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps1.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps2.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_gpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps2.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps3.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_gpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps3.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_gpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps5.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_gpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps5.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps1.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_ours_slots64_T4_comp_k3_zipf12_full_seed0_rps1.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps2.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_ours_slots64_T4_comp_k3_zipf12_full_seed0_rps2.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps3.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_ours_slots64_T4_comp_k3_zipf12_full_seed0_rps3.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_ours_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps5.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_ours_slots64_T4_comp_k3_zipf12_full_seed0_rps5.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps1.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E3b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E3b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E3b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E3b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps1.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_dymerge_lag_slots64_T5_comp_k8_unif_full_seed0_rps1.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_dymerge_lag_slots64_T5_comp_k8_unif_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_dymerge_lag_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_dymerge_lag_slots64_T5_comp_k8_unif_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_dymerge_lag_slots64_T5_comp_k8_unif_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps1.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_cpu_full_slots64_T5_comp_k8_unif_full_seed0_rps1.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_cpu_full_slots64_T5_comp_k8_unif_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_cpu_full_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_cpu_full_slots64_T5_comp_k8_unif_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_cpu_full_slots64_T5_comp_k8_unif_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps1.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_gpu_full_slots64_T5_comp_k8_unif_full_seed0_rps1.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_gpu_full_slots64_T5_comp_k8_unif_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_gpu_full_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_gpu_full_slots64_T5_comp_k8_unif_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_gpu_full_slots64_T5_comp_k8_unif_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps1.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_ours_slots64_T5_comp_k8_unif_full_seed0_rps1.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_ours_slots64_T5_comp_k8_unif_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_ours_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_ours_slots64_T5_comp_k8_unif_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_ours_slots64_T5_comp_k8_unif_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3c vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_vllm_concat_slots64_T6_comp_k8_burst_cap32_seed0_rps10.json SLO={'strict': (500, 80)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E3c vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps18.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_vllm_concat_slots64_T6_comp_k8_burst_cap32_seed0_rps18.json SLO={'strict': (500, 80)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E3c vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_vllm_concat_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E3c vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps34.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_vllm_concat_slots64_T6_comp_k8_burst_cap32_seed0_rps34.json SLO={'strict': (500, 80)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E3c vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps42.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_vllm_concat_slots64_T6_comp_k8_burst_cap32_seed0_rps42.json SLO={'strict': (500, 80)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E3c dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_dymerge_lag_slots64_T6_comp_k8_burst_cap32_seed0_rps10.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps18.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_dymerge_lag_slots64_T6_comp_k8_burst_cap32_seed0_rps18.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_dymerge_lag_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps34.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_dymerge_lag_slots64_T6_comp_k8_burst_cap32_seed0_rps34.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps42.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_dymerge_lag_slots64_T6_comp_k8_burst_cap32_seed0_rps42.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_cpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps10.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps18.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_cpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps18.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_cpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps34.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_cpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps34.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps42.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_cpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps42.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_gpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps10.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps18.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_gpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps18.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_gpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps34.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_gpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps34.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps42.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_gpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps42.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_ours_slots64_T6_comp_k8_burst_cap32_seed0_rps10.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps18.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_ours_slots64_T6_comp_k8_burst_cap32_seed0_rps18.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_ours_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps34.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_ours_slots64_T6_comp_k8_burst_cap32_seed0_rps34.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps42.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_ours_slots64_T6_comp_k8_burst_cap32_seed0_rps42.json SLO={'strict': (500, 80)} timeout=300s
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E5_long ours_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_long_ours_full_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E5_long w/o_ephemeral_bypass slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_long_w_o_ephemeral_bypass_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E5_long w/o_async_prep slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_long_w_o_async_prep_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E5_long eviction_lru slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_long_eviction_lru_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E5_long force_cpu_merge slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_long_force_cpu_merge_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E5_long force_gpu_merge slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_long_force_gpu_merge_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E5_short ours_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_short_ours_full_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B4 E5_short w/o_ephemeral_bypass slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_short_w_o_ephemeral_bypass_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B4 E5_short w/o_async_prep slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_short_w_o_async_prep_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B4 E5_short eviction_lru slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_short_eviction_lru_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B4 E5_short force_cpu_merge slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_short_force_cpu_merge_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B4 E5_short force_gpu_merge slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_short_force_gpu_merge_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
Block 4 E7: summarize measured overhead -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/overhead.json
Block 5: 6 figures and PAPER_EVAL_REPORT.md
Derived results without execution: {'reuse_oom': 11}
Open-loop executions: 186
Counts by block: {1: 88, 2: 60, 3: 114, 4: 12, 5: 6}; total=280
Resume skips saved JSON. Native methods use one subprocess per point.
E5 uses the specified knee rates. Set --knee-long/--knee-short after inspecting E3.

FULL
Block 1: 88 cells -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/block1_exec_l2cold.csv
B2 E1a no_lora slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_no_lora_slots64_T1_single_res64_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a no_lora slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_no_lora_slots64_T1_single_res64_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a no_lora slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_no_lora_slots64_T1_single_res64_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a no_lora slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_no_lora_slots64_T1_single_res64_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a no_lora slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps6.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_no_lora_slots64_T1_single_res64_full_seed0_rps6.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a off slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_off_slots64_T1_single_res64_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a off slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_off_slots64_T1_single_res64_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a off slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_off_slots64_T1_single_res64_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a off slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_off_slots64_T1_single_res64_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a off slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps6.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_off_slots64_T1_single_res64_full_seed0_rps6.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_storage slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_storage_slots64_T1_single_res64_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_storage slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_storage_slots64_T1_single_res64_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_storage slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_storage_slots64_T1_single_res64_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_storage slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_storage_slots64_T1_single_res64_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_storage slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps6.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_storage_slots64_T1_single_res64_full_seed0_rps6.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_dense slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_dense_slots64_T1_single_res64_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_dense slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_dense_slots64_T1_single_res64_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_dense slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_dense_slots64_T1_single_res64_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_dense slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_dense_slots64_T1_single_res64_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_dense slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps6.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_dense_slots64_T1_single_res64_full_seed0_rps6.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_aug slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_aug_slots64_T1_single_res64_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_aug slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_aug_slots64_T1_single_res64_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_aug slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_aug_slots64_T1_single_res64_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_aug slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_aug_slots64_T1_single_res64_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1a shared_a_aug slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps6.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_aug_slots64_T1_single_res64_full_seed0_rps6.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B2 E1b off slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps1.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_off_slots256_T2_single_vram256_full_seed0_rps1.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b off slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps2.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_off_slots256_T2_single_vram256_full_seed0_rps2.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b off slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps3.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_off_slots256_T2_single_vram256_full_seed0_rps3.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b off slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_off_slots256_T2_single_vram256_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b off slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps5.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_off_slots256_T2_single_vram256_full_seed0_rps5.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_storage slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps1.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_storage_slots256_T2_single_vram256_full_seed0_rps1.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_storage slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps2.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_storage_slots256_T2_single_vram256_full_seed0_rps2.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_storage slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps3.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_storage_slots256_T2_single_vram256_full_seed0_rps3.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_storage slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_storage_slots256_T2_single_vram256_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_storage slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps5.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_storage_slots256_T2_single_vram256_full_seed0_rps5.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_dense slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps1.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_dense_slots256_T2_single_vram256_full_seed0_rps1.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_dense slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps2.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_dense_slots256_T2_single_vram256_full_seed0_rps2.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_dense slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps3.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_dense_slots256_T2_single_vram256_full_seed0_rps3.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_dense slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_dense_slots256_T2_single_vram256_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_dense slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps5.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_dense_slots256_T2_single_vram256_full_seed0_rps5.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_aug slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps1.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_aug_slots256_T2_single_vram256_full_seed0_rps1.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_aug slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps2.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_aug_slots256_T2_single_vram256_full_seed0_rps2.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_aug slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps3.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_aug_slots256_T2_single_vram256_full_seed0_rps3.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_aug slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_aug_slots256_T2_single_vram256_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E1b shared_a_aug slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T2_single_vram256_full_seed0_rps5.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1b_shared_a_aug_slots256_T2_single_vram256_full_seed0_rps5.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 off slots=16 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_off_slots16_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_storage slots=16 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_storage_slots16_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_aug slots=16 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_aug_slots16_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 off slots=32 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_off_slots32_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_storage slots=32 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_storage_slots32_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_aug slots=32 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_aug_slots32_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 off slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_off_slots64_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_storage slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_storage_slots64_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_aug slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_aug_slots64_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 off slots=128 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_off_slots128_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_storage slots=128 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_storage_slots128_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_aug slots=128 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_aug_slots128_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 off slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_off_slots256_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_storage slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_storage_slots256_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B2 E2 shared_a_aug slots=256 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T3_single_slot_scale_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E2_shared_a_aug_slots256_T3_single_slot_scale_seed0_rps10.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps1.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_vllm_concat_slots64_T4_comp_k3_zipf12_full_seed0_rps1.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps2.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_vllm_concat_slots64_T4_comp_k3_zipf12_full_seed0_rps2.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps3.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_vllm_concat_slots64_T4_comp_k3_zipf12_full_seed0_rps3.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_vllm_concat_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps5.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_vllm_concat_slots64_T4_comp_k3_zipf12_full_seed0_rps5.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps1.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_dymerge_lag_slots64_T4_comp_k3_zipf12_full_seed0_rps1.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps2.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_dymerge_lag_slots64_T4_comp_k3_zipf12_full_seed0_rps2.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps3.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_dymerge_lag_slots64_T4_comp_k3_zipf12_full_seed0_rps3.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_dymerge_lag_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps5.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_dymerge_lag_slots64_T4_comp_k3_zipf12_full_seed0_rps5.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps1.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_cpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps1.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps2.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_cpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps2.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps3.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_cpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps3.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_cpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps5.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_cpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps5.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps1.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_gpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps1.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps2.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_gpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps2.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps3.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_gpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps3.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_gpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps5.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_gpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps5.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps1.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_ours_slots64_T4_comp_k3_zipf12_full_seed0_rps1.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps2.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_ours_slots64_T4_comp_k3_zipf12_full_seed0_rps2.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps3.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_ours_slots64_T4_comp_k3_zipf12_full_seed0_rps3.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_ours_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps5.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_ours_slots64_T4_comp_k3_zipf12_full_seed0_rps5.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps1.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E3b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E3b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E3b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E3b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps1.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_dymerge_lag_slots64_T5_comp_k8_unif_full_seed0_rps1.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_dymerge_lag_slots64_T5_comp_k8_unif_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_dymerge_lag_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_dymerge_lag_slots64_T5_comp_k8_unif_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_dymerge_lag_slots64_T5_comp_k8_unif_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps1.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_cpu_full_slots64_T5_comp_k8_unif_full_seed0_rps1.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_cpu_full_slots64_T5_comp_k8_unif_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_cpu_full_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_cpu_full_slots64_T5_comp_k8_unif_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_cpu_full_slots64_T5_comp_k8_unif_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps1.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_gpu_full_slots64_T5_comp_k8_unif_full_seed0_rps1.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_gpu_full_slots64_T5_comp_k8_unif_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_gpu_full_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_gpu_full_slots64_T5_comp_k8_unif_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_gpu_full_slots64_T5_comp_k8_unif_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps1.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_ours_slots64_T5_comp_k8_unif_full_seed0_rps1.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps2.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_ours_slots64_T5_comp_k8_unif_full_seed0_rps2.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_ours_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_ours_slots64_T5_comp_k8_unif_full_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_ours_slots64_T5_comp_k8_unif_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E3c vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_vllm_concat_slots64_T6_comp_k8_burst_cap32_seed0_rps10.json SLO={'strict': (500, 80)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E3c vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps18.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_vllm_concat_slots64_T6_comp_k8_burst_cap32_seed0_rps18.json SLO={'strict': (500, 80)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E3c vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_vllm_concat_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E3c vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps34.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_vllm_concat_slots64_T6_comp_k8_burst_cap32_seed0_rps34.json SLO={'strict': (500, 80)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E3c vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps42.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_vllm_concat_slots64_T6_comp_k8_burst_cap32_seed0_rps42.json SLO={'strict': (500, 80)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E3c dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_dymerge_lag_slots64_T6_comp_k8_burst_cap32_seed0_rps10.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps18.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_dymerge_lag_slots64_T6_comp_k8_burst_cap32_seed0_rps18.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_dymerge_lag_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps34.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_dymerge_lag_slots64_T6_comp_k8_burst_cap32_seed0_rps34.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps42.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_dymerge_lag_slots64_T6_comp_k8_burst_cap32_seed0_rps42.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_cpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps10.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps18.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_cpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps18.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_cpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps34.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_cpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps34.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps42.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_cpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps42.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_gpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps10.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps18.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_gpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps18.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_gpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps34.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_gpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps34.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps42.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_gpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps42.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps10.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_ours_slots64_T6_comp_k8_burst_cap32_seed0_rps10.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps18.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_ours_slots64_T6_comp_k8_burst_cap32_seed0_rps18.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_ours_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps34.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_ours_slots64_T6_comp_k8_burst_cap32_seed0_rps34.json SLO={'strict': (500, 80)} timeout=300s
B3 E3c ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps42.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_ours_slots64_T6_comp_k8_burst_cap32_seed0_rps42.json SLO={'strict': (500, 80)} timeout=300s
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E4a vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_vllm_concat_slots64_T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_dymerge_lag_slots64_T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_cpu_full_slots64_T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_gpu_full_slots64_T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k1_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k1_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k2_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k2_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k3_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k3_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k4_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k4_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k8_s0_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4a ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4a_ours_slots64_T7_comp_sweep_grid_k_sweep_k8_s1.5_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0.8_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_vllm_concat_slots64_T7_comp_sweep_grid_skew_sweep_s0.8_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0.8_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_vllm_concat_slots64_T7_comp_sweep_grid_skew_sweep_s0.8_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E4b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_vllm_concat_slots64_T7_comp_sweep_grid_skew_sweep_s0_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_vllm_concat_slots64_T7_comp_sweep_grid_skew_sweep_s0_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E4b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.2_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_vllm_concat_slots64_T7_comp_sweep_grid_skew_sweep_s1.2_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.2_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_vllm_concat_slots64_T7_comp_sweep_grid_skew_sweep_s1.2_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E4b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.5_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_vllm_concat_slots64_T7_comp_sweep_grid_skew_sweep_s1.5_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.5_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_vllm_concat_slots64_T7_comp_sweep_grid_skew_sweep_s1.5_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E4b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s2_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_vllm_concat_slots64_T7_comp_sweep_grid_skew_sweep_s2_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s2_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_vllm_concat_slots64_T7_comp_sweep_grid_skew_sweep_s2_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B3 E4b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0.8_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_dymerge_lag_slots64_T7_comp_sweep_grid_skew_sweep_s0.8_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0.8_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_dymerge_lag_slots64_T7_comp_sweep_grid_skew_sweep_s0.8_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_dymerge_lag_slots64_T7_comp_sweep_grid_skew_sweep_s0_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_dymerge_lag_slots64_T7_comp_sweep_grid_skew_sweep_s0_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.2_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_dymerge_lag_slots64_T7_comp_sweep_grid_skew_sweep_s1.2_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.2_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_dymerge_lag_slots64_T7_comp_sweep_grid_skew_sweep_s1.2_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.5_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_dymerge_lag_slots64_T7_comp_sweep_grid_skew_sweep_s1.5_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.5_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_dymerge_lag_slots64_T7_comp_sweep_grid_skew_sweep_s1.5_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s2_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_dymerge_lag_slots64_T7_comp_sweep_grid_skew_sweep_s2_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s2_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_dymerge_lag_slots64_T7_comp_sweep_grid_skew_sweep_s2_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0.8_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_cpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s0.8_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0.8_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_cpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s0.8_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_cpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s0_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_cpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s0_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.2_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_cpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s1.2_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.2_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_cpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s1.2_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.5_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_cpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s1.5_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.5_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_cpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s1.5_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s2_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_cpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s2_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s2_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_cpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s2_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0.8_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_gpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s0.8_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0.8_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_gpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s0.8_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_gpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s0_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_gpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s0_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.2_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_gpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s1.2_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.2_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_gpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s1.2_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.5_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_gpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s1.5_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.5_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_gpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s1.5_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s2_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_gpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s2_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s2_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_gpu_full_slots64_T7_comp_sweep_grid_skew_sweep_s2_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0.8_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_ours_slots64_T7_comp_sweep_grid_skew_sweep_s0.8_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0.8_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_ours_slots64_T7_comp_sweep_grid_skew_sweep_s0.8_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_ours_slots64_T7_comp_sweep_grid_skew_sweep_s0_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s0_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_ours_slots64_T7_comp_sweep_grid_skew_sweep_s0_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.2_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_ours_slots64_T7_comp_sweep_grid_skew_sweep_s1.2_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.2_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_ours_slots64_T7_comp_sweep_grid_skew_sweep_s1.2_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.5_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_ours_slots64_T7_comp_sweep_grid_skew_sweep_s1.5_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s1.5_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_ours_slots64_T7_comp_sweep_grid_skew_sweep_s1.5_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s2_k3_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_ours_slots64_T7_comp_sweep_grid_skew_sweep_s2_k3_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B3 E4b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T7_comp_sweep_grid_skew_sweep_s2_k8_seed0_rps4.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E4b_ours_slots64_T7_comp_sweep_grid_skew_sweep_s2_k8_seed0_rps4.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E5_long ours_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_long_ours_full_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E5_long w/o_ephemeral_bypass slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_long_w_o_ephemeral_bypass_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E5_long w/o_async_prep slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_long_w_o_async_prep_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E5_long eviction_lru slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_long_eviction_lru_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E5_long force_cpu_merge slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_long_force_cpu_merge_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E5_long force_gpu_merge slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_long_force_gpu_merge_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E5_short ours_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_short_ours_full_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B4 E5_short w/o_ephemeral_bypass slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_short_w_o_ephemeral_bypass_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B4 E5_short w/o_async_prep slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_short_w_o_async_prep_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B4 E5_short eviction_lru slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_short_eviction_lru_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B4 E5_short force_cpu_merge slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_short_force_cpu_merge_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B4 E5_short force_gpu_merge slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E5_short_force_gpu_merge_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s
B4 E6a off slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6a_off_slots64_T1_single_res64_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_result=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_off_slots64_T1_single_res64_full_seed0_rps5.json prewarm=64
B4 E6a shared_a_aug slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed0_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6a_shared_a_aug_slots64_T1_single_res64_full_seed0_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_result=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E1a_shared_a_aug_slots64_T1_single_res64_full_seed0_rps5.json prewarm=64
B4 E6b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6b_vllm_concat_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_result=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_vllm_concat_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json
B4 E6b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6b_dymerge_lag_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_result=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_dymerge_lag_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json
B4 E6b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6b_cpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_result=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_cpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json
B4 E6b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6b_gpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_result=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_gpu_full_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json
B4 E6b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed0_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6b_ours_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_result=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3a_ours_slots64_T4_comp_k3_zipf12_full_seed0_rps4.5.json
B4 E6c vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6c_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_result=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps3.json
B4 E6c dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6c_dymerge_lag_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_result=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_dymerge_lag_slots64_T5_comp_k8_unif_full_seed0_rps3.json
B4 E6c cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6c_cpu_full_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_result=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_cpu_full_slots64_T5_comp_k8_unif_full_seed0_rps3.json
B4 E6c gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6c_gpu_full_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_result=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_gpu_full_slots64_T5_comp_k8_unif_full_seed0_rps3.json
B4 E6c ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed0_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6c_ours_slots64_T5_comp_k8_unif_full_seed0_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_result=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_ours_slots64_T5_comp_k8_unif_full_seed0_rps3.json
B4 E6d vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6d_vllm_concat_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s reuse_result=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_vllm_concat_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json
B4 E6d dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6d_dymerge_lag_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s reuse_result=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_dymerge_lag_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json
B4 E6d cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6d_cpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s reuse_result=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_cpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json
B4 E6d gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6d_gpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s reuse_result=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_gpu_full_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json
B4 E6d ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed0_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6d_ours_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json SLO={'strict': (500, 80)} timeout=300s reuse_result=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3c_ours_slots64_T6_comp_k8_burst_cap32_seed0_rps26.json
B4 E6a off slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed1_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6a_off_slots64_T1_single_res64_full_seed1_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B4 E6a shared_a_aug slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed1_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6a_shared_a_aug_slots64_T1_single_res64_full_seed1_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B4 E6b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed1_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6b_vllm_concat_slots64_T4_comp_k3_zipf12_full_seed1_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E6b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed1_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6b_dymerge_lag_slots64_T4_comp_k3_zipf12_full_seed1_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E6b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed1_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6b_cpu_full_slots64_T4_comp_k3_zipf12_full_seed1_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E6b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed1_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6b_gpu_full_slots64_T4_comp_k3_zipf12_full_seed1_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E6b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed1_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6b_ours_slots64_T4_comp_k3_zipf12_full_seed1_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E6c vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed1_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6c_vllm_concat_slots64_T5_comp_k8_unif_full_seed1_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B4 E6c dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed1_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6c_dymerge_lag_slots64_T5_comp_k8_unif_full_seed1_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E6c cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed1_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6c_cpu_full_slots64_T5_comp_k8_unif_full_seed1_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E6c gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed1_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6c_gpu_full_slots64_T5_comp_k8_unif_full_seed1_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E6c ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed1_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6c_ours_slots64_T5_comp_k8_unif_full_seed1_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E6d vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed1_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6d_vllm_concat_slots64_T6_comp_k8_burst_cap32_seed1_rps26.json SLO={'strict': (500, 80)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B4 E6d dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed1_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6d_dymerge_lag_slots64_T6_comp_k8_burst_cap32_seed1_rps26.json SLO={'strict': (500, 80)} timeout=300s
B4 E6d cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed1_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6d_cpu_full_slots64_T6_comp_k8_burst_cap32_seed1_rps26.json SLO={'strict': (500, 80)} timeout=300s
B4 E6d gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed1_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6d_gpu_full_slots64_T6_comp_k8_burst_cap32_seed1_rps26.json SLO={'strict': (500, 80)} timeout=300s
B4 E6d ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed1_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6d_ours_slots64_T6_comp_k8_burst_cap32_seed1_rps26.json SLO={'strict': (500, 80)} timeout=300s
B4 E6a off slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed2_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6a_off_slots64_T1_single_res64_full_seed2_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B4 E6a shared_a_aug slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T1_single_res64_full_seed2_rps5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6a_shared_a_aug_slots64_T1_single_res64_full_seed2_rps5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s prewarm=64
B4 E6b vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed2_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6b_vllm_concat_slots64_T4_comp_k3_zipf12_full_seed2_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E6b dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed2_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6b_dymerge_lag_slots64_T4_comp_k3_zipf12_full_seed2_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E6b cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed2_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6b_cpu_full_slots64_T4_comp_k3_zipf12_full_seed2_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E6b gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed2_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6b_gpu_full_slots64_T4_comp_k3_zipf12_full_seed2_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E6b ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T4_comp_k3_zipf12_full_seed2_rps4.5.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6b_ours_slots64_T4_comp_k3_zipf12_full_seed2_rps4.5.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E6c vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed2_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6c_vllm_concat_slots64_T5_comp_k8_unif_full_seed2_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B4 E6c dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed2_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6c_dymerge_lag_slots64_T5_comp_k8_unif_full_seed2_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E6c cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed2_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6c_cpu_full_slots64_T5_comp_k8_unif_full_seed2_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E6c gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed2_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6c_gpu_full_slots64_T5_comp_k8_unif_full_seed2_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E6c ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T5_comp_k8_unif_full_seed2_rps3.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6c_ours_slots64_T5_comp_k8_unif_full_seed2_rps3.json SLO={'strict': (2000, 100), 'loose': (5000, 120)} timeout=300s
B4 E6d vllm_concat slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed2_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6d_vllm_concat_slots64_T6_comp_k8_burst_cap32_seed2_rps26.json SLO={'strict': (500, 80)} timeout=300s reuse_oom=/workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E3b_vllm_concat_slots64_T5_comp_k8_unif_full_seed0_rps1.json
B4 E6d dymerge_lag slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed2_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6d_dymerge_lag_slots64_T6_comp_k8_burst_cap32_seed2_rps26.json SLO={'strict': (500, 80)} timeout=300s
B4 E6d cpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed2_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6d_cpu_full_slots64_T6_comp_k8_burst_cap32_seed2_rps26.json SLO={'strict': (500, 80)} timeout=300s
B4 E6d gpu_full slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed2_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6d_gpu_full_slots64_T6_comp_k8_burst_cap32_seed2_rps26.json SLO={'strict': (500, 80)} timeout=300s
B4 E6d ours slots=64 /workspace/work/vllm-v0.17.0/A/paper_eval_12h/traces/T6_comp_k8_burst_cap32_seed2_rps26.jsonl -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/runs/E6d_ours_slots64_T6_comp_k8_burst_cap32_seed2_rps26.json SLO={'strict': (500, 80)} timeout=300s
Block 4 E7: summarize measured overhead -> /workspace/work/vllm-v0.17.0/A/paper_eval_12h/results/overhead.json
Block 5: 6 figures and PAPER_EVAL_REPORT.md
Derived results without execution: {'reuse_oom': 20, 'reuse_result': 17}
Open-loop executions: 261
Counts by block: {1: 88, 2: 60, 3: 159, 4: 42, 5: 6}; total=355
Resume skips saved JSON. Native methods use one subprocess per point.
E5 uses the specified knee rates. Set --knee-long/--knee-short after inspecting E3.
```

## 6. 开卡后一键启动命令

在 GPU 机器准备支持 BF16 的 CUDA 驱动和工具链，并使用已上传的长度 trace，位于仓库根目录下的 `trace/trace.jsonl`。使用具有 Llama 模型访问权限的 Hugging Face 账号。下面的启动命令只作为实机执行说明，本轮无人运行。

```bash
cd /path/to/vllm-v0.17.0
python -m venv .venv-paper
source .venv-paper/bin/activate
python -m pip install -U pip
python -m pip install -e . matplotlib
python A/paper_eval_12h/generate_traces.py --allow-length-only
python A/paper_eval_12h/run_all.py --profile core --dry-run-plan
mkdir -p A/paper_eval_12h/results
CUDA_VISIBLE_DEVICES=0 nohup python -u A/paper_eval_12h/run_all.py --profile core --allow-length-only \
  > A/paper_eval_12h/results/paper_run.log 2>&1 &

# 断点恢复
CUDA_VISIBLE_DEVICES=0 nohup python -u A/paper_eval_12h/run_all.py --profile core --allow-length-only --resume \
  >> A/paper_eval_12h/results/paper_run.log 2>&1 &
```
