# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING, cast

import torch

from .host_bank import BSlice, HostBBank

if TYPE_CHECKING:
    from torch.nn import Module

    from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA
    from vllm.lora.lora_model import LoRAModel
    from vllm.lora.lora_weights import LoRALayerWeights
    from vllm.lora.model_manager import LoRAModelManager


def supports_asym_layer(module: "Module") -> bool:
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        MergedColumnParallelLinear,
        QKVParallelLinear,
        ReplicatedLinear,
        RowParallelLinear,
        UnquantizedLinearMethod,
    )

    return (
        type(module)
        in (
            ColumnParallelLinear,
            MergedColumnParallelLinear,
            QKVParallelLinear,
            ReplicatedLinear,
            RowParallelLinear,
        )
        and module.tp_size == 1
        and type(module.quant_method) is UnquantizedLinearMethod
    )


def allocate_factor_layout(
    layer: "BaseLinearLayerWithLoRA",
    rank: int,
    output_sizes: tuple[int, ...],
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Allocate one A and record each B shape before allocating the slab."""
    dtype = layer.lora_config.lora_dtype
    shared_a = torch.zeros(
        (len(output_sizes), rank, layer.input_size), dtype=dtype, device=layer.device
    )
    if layer.lora_config.asym_mode == "shared_a_dense":
        layer.asym_dense_a = shared_a.flatten(0, 1)
    return (
        tuple(part.unsqueeze(0).unsqueeze(0) for part in shared_a.unbind()),
        tuple(
            torch.empty(
                (1, 1, output_size, layer.lora_config.max_lora_rank),
                dtype=dtype,
                device="meta",
            )
            for output_size in output_sizes
        ),
    )


def _factors(
    layer: "BaseLinearLayerWithLoRA", weights: "LoRALayerWeights | None"
) -> list[tuple[torch.Tensor | None, torch.Tensor | None]]:
    if weights is None:
        return [(None, None)] * layer.n_slices

    a, b = weights.lora_a, weights.lora_b
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != layer.n_slices or len(b) != layer.n_slices:
            raise ValueError("Asym checkpoint slices do not match the base layer")
        return list(zip(a, b, strict=True))

    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise ValueError("Asym requires paired A and B factors")

    if layer.n_slices == 1:
        return [(a, b)]
    return [(a, part) for part in b.split(layer.output_slices, dim=0)]


class SharedStorage:
    """Shared A and one flat, slot-major GPU slab for all B projections."""

    def __init__(
        self,
        manager: "LoRAModelManager",
        slot_count: int,
        *,
        pin_memory: bool = True,
    ) -> None:
        if slot_count < 1:
            raise ValueError("Asym requires at least one B slot")
        self.manager = manager
        self.modules: dict[str, BaseLinearLayerWithLoRA] = {}
        layout = []
        offset = 0
        for name, module in manager.modules.items():
            layer = cast("BaseLinearLayerWithLoRA", module)
            self.modules[name] = layer
            for projection, b in enumerate(layer.lora_b_stacked):
                output_size, rank = b.shape[-2:]
                part = BSlice(name, projection, offset, output_size, rank)
                layout.append(part)
                offset += part.numel
        if not layout:
            raise ValueError("The model has no supported Asym linear layers")

        self.layout = tuple(layout)
        dtype = manager.lora_config.lora_dtype
        self.bank = HostBBank(self.layout, dtype, pin_memory=pin_memory)
        self.pool = torch.zeros(
            (slot_count, self.bank.numel), dtype=dtype, device=manager.device
        )
        entries: dict[str, list[torch.Tensor]] = {name: [] for name in self.modules}
        for part in self.layout:
            entries[part.module_name].append(part.view(self.pool).unsqueeze(1))
        for name, layer in self.modules.items():
            layer.lora_a_stacked = tuple(
                a.expand(max(2, slot_count), -1, -1, -1)[:slot_count]
                for a in layer.lora_a_stacked
            )
            layer.lora_b_stacked = tuple(entries[name])
            layer.asym_shared_storage = True

        self._canonical_a: tuple[torch.Tensor | None, ...] | None = None
        self._rank: int | None = None
        self.h2d_a_bytes = 0

    def _collect(
        self, adapter: "LoRAModel"
    ) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None]]:
        if not adapter.loras:
            raise ValueError("Asym adapters must contain at least one projection")
        self.manager._create_merged_loras_inplace(adapter, pin_weights=False)
        a_parts: list[torch.Tensor | None] = []
        b_parts: list[torch.Tensor | None] = []
        used_weights = set()
        for name, layer in self.modules.items():
            weights = self.manager._get_lora_layer_weights(adapter, name)
            if weights is not None:
                used_weights.add(id(weights))
            for projection, (a, b) in enumerate(_factors(layer, weights)):
                if a is None and b is None:
                    a_parts.append(None)
                    b_parts.append(None)
                    continue
                if a is None or b is None:
                    raise ValueError(f"Missing Asym factor in {name}[{projection}]")
                rank = adapter.rank
                a_shape = layer.lora_a_stacked[projection].shape
                b_shape = layer.lora_b_stacked[projection].shape
                if (
                    not 0 < rank <= a_shape[-2]
                    or a.shape != (rank, a_shape[-1])
                    or b.shape != (b_shape[-2], rank)
                    or a.device.type != "cpu"
                    or b.device.type != "cpu"
                    or a.dtype != self.bank.dtype
                    or b.dtype != self.bank.dtype
                ):
                    raise ValueError(
                        f"Incompatible Asym factor rank, shape, dtype or device "
                        f"in {name}[{projection}]"
                    )
                a_parts.append(a)
                b_parts.append(b)

        unsupported = sorted(
            name
            for name, weights in adapter.loras.items()
            if id(weights) not in used_weights
        )
        if unsupported:
            raise ValueError(f"Unsupported Asym adapter targets: {unsupported}")
        return a_parts, b_parts

    def initialize(self, reference: "LoRAModel") -> None:
        """Initialize the model's resident A from a reference PEFT checkpoint."""
        if self._canonical_a is not None:
            raise RuntimeError("Asym shared A has already been initialized")
        a_parts, b_parts = self._collect(reference)
        self.bank.add(reference.id, b_parts)

        uploaded = 0
        canonical = []
        for part, source in zip(self.layout, a_parts, strict=True):
            canonical.append(None if source is None else source.detach().clone())
            if source is not None:
                layer = self.modules[part.module_name]
                target = layer.lora_a_stacked[part.projection][0, 0]
                target[: source.shape[0]].copy_(source)
                if target.device.type == "cuda":
                    uploaded += source.numel() * source.element_size()
        self._canonical_a = tuple(canonical)
        self._rank = reference.rank
        self.h2d_a_bytes = uploaded

    def add_adapter(self, adapter: "LoRAModel") -> torch.Tensor:
        """Validate fixed rank/shared A and stage a single contiguous host B."""
        if self._canonical_a is None:
            raise RuntimeError("Asym shared A must be initialized first")
        if adapter.rank != self._rank:
            raise ValueError("Asym adapter rank differs from the shared A rank")

        a_parts, b_parts = self._collect(adapter)
        for part, candidate, reference in zip(
            self.layout, a_parts, self._canonical_a, strict=True
        ):
            if candidate is not None and (
                reference is None or not torch.equal(reference, candidate)
            ):
                raise ValueError(
                    "Asym adapter does not share A in "
                    f"{part.module_name}[{part.projection}]"
                )
        return self.bank.add(adapter.id, b_parts)
