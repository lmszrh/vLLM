# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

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
    [list[tuple[str, "LoRARequest", bool]], set[str], set[str], int],
    tuple[dict[str, BRecipe], dict[str, str]],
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

    def update(
        self,
        waiting: Iterable["Request"],
        running: Iterable["Request"],
        live: dict[str, "Request"],
        preemptions: int,
    ) -> tuple[list["Request"], dict[str, str]]:
        from vllm.v1.request import RequestStatus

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
        if not self._known and not finished and not preemptions:
            return [], {}

        candidates = self.policy.select(
            (
                (request_id, request.lora_request)
                for request_id, request in waiting_by_id.items()
            ),
            include_ready=True,
        )
        ready, errors = self.prepare(candidates, running_ids, self._known, preemptions)
        self.policy.update_ready(ready)
        aged = [
            waiting_by_id[request_id]
            for request_id in self.policy.prioritize(waiting_by_id)
            if self.policy.recipe(request_id) is not None
            and self.policy.aged(request_id)
        ]
        return aged, errors

    def recipes(self, scheduled: Iterable[str]) -> dict[str, BRecipe]:
        return {
            request_id: recipe
            for request_id in scheduled
            if (recipe := self.policy.recipe(request_id)) is not None
        }
