# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import torch

from vllm.lora.asym.scheduler_ext import AsymSchedulerExt, BRecipe

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.lora.asym.config import AsymConfig
    from vllm.lora.request import LoRARequest
    from vllm.v1.request import Request

Prepare = Callable[
    [list[tuple[str, "LoRARequest", bool]], set[str], set[str], int, int],
    tuple[dict[str, BRecipe], dict[str, str], bool, set[str]],
]


def validate_asym_worker(config: "VllmConfig", use_v2_runner: bool) -> None:
    from vllm.platforms import current_platform

    parallel = config.parallel_config
    model = config.model_config
    lora = config.lora_config
    assert lora is not None and lora.asym_config is not None
    if not lora.asym_config.shared_a_path:
        raise ValueError("Enabled Asym requires asym_config.shared_a_path")
    if (
        not current_platform.is_cuda()
        or use_v2_runner
        or parallel.world_size != 1
        or parallel.data_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.use_ubatching
    ):
        raise ValueError("Asym requires single-worker CUDA V1 without microbatching")
    if (
        model.is_multimodal_model
        or model.is_encoder_decoder
        or model.runner_type != "generate"
        or model.quantization is not None
        or model.enable_sleep_mode
        or config.weight_transfer_config is not None
        or config.speculative_config is not None
        or lora.fully_sharded_loras
        or lora.enable_tower_connector_lora
    ):
        raise ValueError("Asym requires a dense, unquantized text decoder")
    if (
        model.dtype not in (torch.float16, torch.bfloat16)
        or lora.lora_dtype != model.dtype
    ):
        raise ValueError("Asym requires matching model and LoRA BF16 or FP16 dtypes")


class SchedulerAsym:
    """Transfer request identities and ready recipes across the executor boundary."""

    def __init__(self, config: "AsymConfig", prepare: Prepare):
        self.policy = AsymSchedulerExt(config)
        self.prepare = prepare
        self._known: set[str] = set()
        self._lag = config.mode == "dymerge_lag"
        self._worker_pending = False
        self._worker_bindings: set[str] = set()
        self.deferred_preemptions = 0
        self._lag_ready: tuple[str, ...] = ()

    def asym_reset_state(self) -> None:
        self.policy.forget(self._known)
        self._known.clear()
        self._worker_pending = False
        self._lag_ready = ()
        self._worker_bindings.clear()
        self.deferred_preemptions = 0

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

    def ready_waiting(self, waiting_by_id: dict[str, "Request"]) -> list["Request"]:
        if self._lag:
            return [
                waiting_by_id[key] for key in self._lag_ready if key in waiting_by_id
            ]
        return [
            waiting_by_id[request_id]
            for request_id in self.policy.prioritize(waiting_by_id)
            if self.policy.recipe(request_id) is not None
            and self.policy.aged(request_id)
        ]

    def recipes(self, scheduled: Iterable[str]) -> dict[str, BRecipe]:
        return {
            request_id: recipe
            for request_id in scheduled
            if (recipe := self.policy.recipe(request_id)) is not None
        }
