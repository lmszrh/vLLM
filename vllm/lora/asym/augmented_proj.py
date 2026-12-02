# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from vllm.lora.asym.config import AsymMode
    from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA


def _packed_width(layer: "BaseLinearLayerWithLoRA") -> int:
    return round_up(
        sum(layer.output_slices)
        + sum(weight.shape[2] for weight in layer.lora_a_stacked),
        64,
    )


class ProjectionWorkspace:
    """Stable storage shared by all dense Asym projections on the worker."""

    def __init__(
        self,
        max_tokens: int,
        max_k: int,
        slot_count: int,
        device: torch.device | str,
        dtype: torch.dtype,
        layers: Iterable["BaseLinearLayerWithLoRA"],
        *,
        direct_multi: bool = False,
        storage_only: bool = False,
        dense: bool = False,
    ) -> None:
        layers = tuple(layers)
        self.max_tokens = max_tokens
        self.max_k = max_k
        self.slot_count = slot_count
        self.direct_multi = direct_multi
        self.storage_only = storage_only
        self.dense = dense
        self.recipe_slots = torch.zeros(
            (max_tokens, max_k), dtype=torch.int32, device=device
        )
        self.recipe_weights = torch.zeros(
            (max_tokens, max_k), dtype=torch.float32, device=device
        )
        self.recipe_counts = torch.zeros(max_tokens, dtype=torch.int32, device=device)
        self.grouped_rows = torch.zeros(
            max_tokens * max_k, dtype=torch.int32, device=device
        )
        self.grouped_weights = torch.zeros(
            max_tokens * max_k if direct_multi else 0,
            dtype=torch.float32,
            device=device,
        )
        self.grouped_counts = torch.zeros(slot_count, dtype=torch.int32, device=device)
        self.grouped_starts = torch.zeros(
            slot_count + 1, dtype=torch.int32, device=device
        )
        self.group_ids = torch.arange(slot_count, dtype=torch.int32, device=device)
        self.native_no_lora = torch.zeros(1, dtype=torch.bool, device="cpu")
        self.native_active = torch.full(
            (1,), slot_count, dtype=torch.int32, device="cpu"
        )
        self.packed_scratch = torch.empty(
            0
            if storage_only
            else max_tokens * max(_packed_width(layer) for layer in layers),
            dtype=dtype,
            device=device,
        )
        self.delta_scratch = torch.empty(
            0,
            dtype=torch.float32,
            device=device,
        )
        self.shrink_scratch = torch.empty(
            max_tokens
            * max(
                sum(weight.shape[2] for weight in layer.lora_a_stacked)
                for layer in layers
            )
            if storage_only
            else 0,
            dtype=torch.float32,
            device=device,
        )

    def reset_recipes(self) -> None:
        for tensor in (
            self.recipe_slots,
            self.recipe_weights,
            self.recipe_counts,
            self.grouped_rows,
            self.grouped_weights,
            self.grouped_counts,
            self.grouped_starts,
        ):
            tensor.zero_()

    def update(self, recipes: Sequence[Sequence[tuple[int, float]]]) -> None:
        """Enqueue metadata for every real row and clear all graph padding rows."""
        if len(recipes) > self.max_tokens:
            raise ValueError("Batch exceeds the Asym token workspace.")
        rows_by_slot: list[list[int]] = [[] for _ in range(self.slot_count)]
        weights_by_slot: list[list[float]] = [[] for _ in range(self.slot_count)]
        slots = [[0] * self.max_k for _ in recipes]
        weights = [[0.0] * self.max_k for _ in recipes]
        counts = [0] * self.max_tokens
        for row, recipe in enumerate(recipes):
            if len(recipe) > self.max_k:
                raise ValueError("Recipe exceeds the Asym workspace width.")
            if len(recipe) != len({slot for slot, _ in recipe}):
                raise ValueError("A Asym recipe cannot reuse a B slot.")
            if not self.direct_multi and any(weight != 1.0 for _, weight in recipe):
                raise ValueError("A materialized Asym slot requires unit weight.")
            counts[row] = len(recipe)
            for index, (slot, weight) in enumerate(recipe):
                if not 0 <= slot < self.slot_count:
                    raise ValueError("Asym recipe refers to an invalid B slot.")
                slots[row][index] = slot
                weights[row][index] = weight
                rows_by_slot[slot].append(row)
                weights_by_slot[slot].append(weight)

        grouped_counts = [len(rows) for rows in rows_by_slot]
        grouped_starts = [0]
        for count in grouped_counts:
            grouped_starts.append(grouped_starts[-1] + count)
        grouped_rows = [row for group in rows_by_slot for row in group]
        grouped_weights = [weight for group in weights_by_slot for weight in group]

        def copy_to(dst: torch.Tensor, values: list) -> None:
            # A fresh pinned source per enqueue avoids modifying memory that
            # an earlier nonblocking transfer still references.
            if not values:
                return
            src = torch.tensor(values, dtype=dst.dtype, pin_memory=dst.is_cuda)
            dst[: len(values)].copy_(src, non_blocking=dst.is_cuda)

        if recipes:
            copy_to(self.recipe_slots, slots)
            copy_to(self.recipe_weights, weights)
        copy_to(self.recipe_counts, counts)
        copy_to(self.grouped_counts, grouped_counts)
        copy_to(self.grouped_starts, grouped_starts)
        copy_to(self.grouped_rows, grouped_rows)
        if self.direct_multi:
            copy_to(self.grouped_weights, grouped_weights)


@dataclass
class AugmentedProjection:
    packed_weight: torch.Tensor
    packed_bias: torch.Tensor | None
    b_weights: list[torch.Tensor]
    workspace: ProjectionWorkspace
    output_width: int
    direct_max_m: int

    def __call__(self, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        from vllm.lora.asym.b_kernels import augmented_projection

        workspace = self.workspace
        output = augmented_projection(
            x.reshape(-1, x.shape[-1]),
            self.packed_weight,
            self.packed_bias if bias is not None else None,
            workspace.packed_scratch,
            workspace.delta_scratch,
            self.b_weights,
            workspace.recipe_slots,
            workspace.recipe_weights,
            workspace.recipe_counts,
            workspace.grouped_rows,
            workspace.grouped_weights,
            workspace.grouped_counts,
            workspace.grouped_starts,
            workspace.group_ids,
            workspace.native_no_lora,
            workspace.native_active,
            self.output_width,
            self.direct_max_m,
            workspace.direct_multi,
        )
        return output.reshape(*x.shape[:-1], self.output_width)


@dataclass
class StorageProjection:
    layer: "BaseLinearLayerWithLoRA"
    a_weights: list[torch.Tensor]
    b_weights: list[torch.Tensor]
    workspace: ProjectionWorkspace

    def __call__(self, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        from vllm.lora.asym.b_kernels import storage_lora

        base = self.layer.base_layer
        output = base.quant_method.apply(base, x, bias)
        workspace = self.workspace
        storage_lora(
            x.flatten(0, -2).contiguous() if x.ndim > 2 else x.contiguous(),
            output.flatten(0, -2) if output.ndim > 2 else output,
            workspace.shrink_scratch,
            self.a_weights,
            self.b_weights,
            workspace.recipe_slots[:, 0],
            workspace.grouped_rows,
            workspace.grouped_counts,
            workspace.grouped_starts,
            workspace.group_ids,
            workspace.native_no_lora,
            workspace.native_active,
        )
        return output


@dataclass
class DenseProjection:
    layer: "BaseLinearLayerWithLoRA"
    a_weight: torch.Tensor
    b_weights: list[torch.Tensor]
    workspace: ProjectionWorkspace
    direct_max_m: int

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


@torch.inference_mode()
def install_augmented_projections(
    layers: Iterable["BaseLinearLayerWithLoRA"],
    workspace: ProjectionWorkspace,
    mode: "AsymMode",
    b_direct_max_m: int,
) -> None:
    """Pack [W; A] once before the worker profiles the available KV memory."""
    from vllm.lora.asym import b_kernels  # noqa: F401
    from vllm.lora.ops.triton_ops.utils import _get_lora_a_ptr, _get_lora_b_ptr
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    if workspace.direct_multi != (mode in ("direct_sa", "dymerge_lag")):
        raise ValueError("Asym workspace and projection mode disagree.")
    if workspace.storage_only != (mode == "shared_a_storage"):
        raise ValueError("Asym workspace and storage mode disagree.")

    layers = tuple(layers)
    if workspace.dense != (mode == "shared_a_dense"):
        raise ValueError("Asym workspace and dense mode disagree.")
    if workspace.dense:
        for layer in layers:
            b_weights = list(layer.lora_b_stacked)
            _get_lora_b_ptr(b_weights, 0, workspace.packed_scratch.device)
            layer.asym_projection = DenseProjection(
                layer, layer.asym_dense_a, b_weights, workspace, b_direct_max_m
            )
        return
    if workspace.storage_only:
        for layer in layers:
            a_weights = list(layer.lora_a_stacked)
            b_weights = list(layer.lora_b_stacked)
            _get_lora_a_ptr(a_weights, workspace.shrink_scratch.device)
            _get_lora_b_ptr(b_weights, 0, workspace.shrink_scratch.device)
            layer.asym_projection = StorageProjection(
                layer, a_weights, b_weights, workspace
            )
        return

    for layer in layers:
        if layer.tp_size != 1 or not isinstance(
            layer.base_layer.quant_method, UnquantizedLinearMethod
        ):
            raise ValueError("Asym augmentation requires unquantized TP=1 linears.")
        if layer.base_layer.weight.dtype != workspace.packed_scratch.dtype:
            raise ValueError("Asym augmentation requires matching W and A dtypes.")

    if workspace.direct_multi and workspace.max_tokens > b_direct_max_m:
        max_width = max(sum(layer.output_slices) for layer in layers)
        workspace.delta_scratch = workspace.delta_scratch.new_empty(
            workspace.max_tokens * max_width
        )

    for layer in layers:
        weight = layer.base_layer.weight
        output_width, input_width = weight.shape
        if sum(layer.output_slices) != output_width:
            raise ValueError("Asym B output slices do not match the base weight.")

        packed_weight = weight.new_zeros((_packed_width(layer), input_width))
        packed_weight[:output_width].copy_(weight)
        layer.base_layer.weight = torch.nn.Parameter(
            packed_weight[:output_width], requires_grad=False
        )
        del weight

        offset = output_width
        packed_a = []
        for old_a in layer.lora_a_stacked:
            rank = old_a.shape[2]
            a = packed_weight[offset : offset + rank]
            a.copy_(old_a[0, 0])
            slots = old_a.shape[0]
            packed_a.append(
                a.view(1, 1, rank, input_width).expand(max(2, slots), -1, -1, -1)[
                    :slots
                ]
            )
            offset += rank
        layer.lora_a_stacked = tuple(packed_a)
        del old_a

        packed_bias = None
        if layer.base_layer.bias is not None:
            packed_bias = packed_weight.new_zeros(packed_weight.shape[0])
            packed_bias[:output_width].copy_(layer.base_layer.bias)

        b_weights = list(layer.lora_b_stacked)
        if not workspace.direct_multi:
            # The upstream wrapper caches GPU pointer tables. Populate those
            # before profiling or capturing can encounter this batch size.
            _get_lora_b_ptr(b_weights, 0, packed_weight.device)
        layer.asym_projection = AugmentedProjection(
            packed_weight,
            packed_bias,
            b_weights,
            workspace,
            output_width,
            b_direct_max_m,
        )

    if layers and workspace.packed_scratch.is_cuda:
        torch.cuda.empty_cache()
