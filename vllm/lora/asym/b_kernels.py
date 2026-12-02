# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.lora.ops.triton_ops.lora_expand_op import lora_expand
from vllm.lora.ops.triton_ops.lora_shrink_op import lora_shrink
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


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


@triton.jit
def _grouped_weighted_b(
    packed,
    b,
    delta,
    grouped_rows,
    grouped_weights,
    grouped_counts,
    grouped_starts,
    PACKED_WIDTH: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    OUTPUT_OFFSET: tl.constexpr,
    OUTPUT_SLICE: tl.constexpr,
    A_OFFSET: tl.constexpr,
    B_STRIDE: tl.constexpr,
    RANK: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
):
    slot = tl.program_id(2)
    count = tl.load(grouped_counts + slot)
    row_start = tl.program_id(0) * TILE_M
    if row_start < count:
        start = tl.load(grouped_starts + slot)
        group_row = row_start + tl.arange(0, TILE_M)
        row_mask = group_row < count
        row = tl.load(grouped_rows + start + group_row, row_mask, 0)
        alpha = tl.load(grouped_weights + start + group_row, row_mask, 0)
        col = tl.program_id(1) * TILE_N + tl.arange(0, TILE_N)
        col_mask = col < OUTPUT_SLICE
        rank = tl.arange(0, TILE_K)
        accum = tl.full((TILE_M, TILE_N), 0, tl.float32)
        for rank_tile in range(tl.cdiv(RANK, TILE_K)):
            k = rank_tile * TILE_K + rank
            z = tl.load(
                packed + row[:, None] * PACKED_WIDTH + A_OFFSET + k[None, :],
                row_mask[:, None] & (k[None, :] < RANK),
                0,
            )
            b_tile = tl.load(
                b + slot.to(tl.int64) * B_STRIDE + k[:, None] + col[None, :] * RANK,
                (k[:, None] < RANK) & col_mask[None, :],
                0,
            )
            accum = tl.dot(z, b_tile, accum)
        tl.atomic_add(
            delta + row[:, None] * OUTPUT_WIDTH + (OUTPUT_OFFSET + col[None, :]),
            accum * alpha[:, None],
            row_mask[:, None] & col_mask[None, :],
            sem="relaxed",
        )


@triton.jit
def _finish_grouped(
    packed,
    delta,
    output,
    NUMEL: tl.constexpr,
    PACKED_WIDTH: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < NUMEL
    base = tl.load(
        packed + (index // OUTPUT_WIDTH) * PACKED_WIDTH + index % OUTPUT_WIDTH,
        mask,
        0,
    ).to(tl.float32)
    contribution = tl.load(delta + index, mask, 0)
    tl.store(output + index, base + contribution, mask)


@torch.inference_mode()
def _augmented_projection(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    packed_bias: torch.Tensor | None,
    packed_scratch: torch.Tensor,
    delta_scratch: torch.Tensor,
    b_weights: list[torch.Tensor],
    recipe_slots: torch.Tensor,
    recipe_weights: torch.Tensor,
    recipe_counts: torch.Tensor,
    grouped_rows: torch.Tensor,
    grouped_weights: torch.Tensor,
    grouped_counts: torch.Tensor,
    grouped_starts: torch.Tensor,
    group_ids: torch.Tensor,
    native_no_lora: torch.Tensor,
    native_active: torch.Tensor,
    output_width: int,
    direct_max_m: int,
    direct_multi: bool,
) -> torch.Tensor:
    rows = x.shape[0]
    packed_width = packed_weight.shape[0]
    packed = packed_scratch[: rows * packed_width].view(rows, packed_width)
    if packed_bias is None:
        torch.mm(x, packed_weight.t(), out=packed)
    else:
        torch.addmm(packed_bias, x, packed_weight.t(), out=packed)

    base = packed[:, :output_width]
    rank = b_weights[0].shape[-1]
    if rows > direct_max_m and not direct_multi:
        # Native expand uses explicit input strides, so Z can keep its layout.
        z = packed[:, output_width : output_width + rank * len(b_weights)]
        z = z.view(rows, len(b_weights), rank).transpose(0, 1)
        # A one-row strided view can report itself contiguous. Always give the
        # returned layer result independent storage.
        output = base.clone(memory_format=torch.contiguous_format)
        lora_expand(
            z,
            b_weights,
            output,
            recipe_slots[:rows, 0],
            grouped_rows[:rows],
            grouped_counts,
            grouped_starts,
            group_ids,
            native_no_lora,
            native_active,
            add_inputs=True,
            static_grid=True,
        )
        return output

    # Each layer result can escape through residual connections. Only temporary
    # matrix products and FP32 accumulation may alias cross-layer scratch.
    output = torch.empty_like(base, memory_format=torch.contiguous_format)
    grouped = rows > direct_max_m
    if grouped:
        delta = delta_scratch[: rows * output_width]
        delta.zero_()
    offset = 0
    for slice_id, b in enumerate(b_weights):
        width = b.shape[-2]
        arguments = (
            packed_width,
            output_width,
            offset,
            width,
            output_width + slice_id * rank,
            b.stride(0),
            rank,
        )
        if grouped:
            _grouped_weighted_b[
                (triton.cdiv(rows, 16), triton.cdiv(width, 32), b.shape[0])
            ](
                packed,
                b,
                delta,
                grouped_rows,
                grouped_weights,
                grouped_counts,
                grouped_starts,
                *arguments,
                16,
                32,
                32,
            )
        else:
            tile_n = 16 if rank >= 128 else 32
            _direct_b[(rows, triton.cdiv(width, tile_n))](
                packed,
                packed,
                b,
                output,
                recipe_slots,
                recipe_weights,
                recipe_counts,
                packed_width,
                *arguments,
                recipe_slots.shape[1],
                tile_n,
                triton.next_power_of_2(rank),
            )
        offset += width

    if grouped:
        numel = rows * output_width
        _finish_grouped[(triton.cdiv(numel, 256),)](
            packed, delta, output, numel, packed_width, output_width, 256
        )
    return output


def _augmented_projection_fake(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    packed_bias: torch.Tensor | None,
    packed_scratch: torch.Tensor,
    delta_scratch: torch.Tensor,
    b_weights: list[torch.Tensor],
    recipe_slots: torch.Tensor,
    recipe_weights: torch.Tensor,
    recipe_counts: torch.Tensor,
    grouped_rows: torch.Tensor,
    grouped_weights: torch.Tensor,
    grouped_counts: torch.Tensor,
    grouped_starts: torch.Tensor,
    group_ids: torch.Tensor,
    native_no_lora: torch.Tensor,
    native_active: torch.Tensor,
    output_width: int,
    direct_max_m: int,
    direct_multi: bool,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], output_width))


direct_register_custom_op(
    op_name="asym_augmented_projection",
    op_func=_augmented_projection,
    mutates_args=["packed_scratch", "delta_scratch"],
    fake_impl=_augmented_projection_fake,
)

augmented_projection = torch.ops.vllm.asym_augmented_projection


@torch.inference_mode()
def _storage_lora(
    x: torch.Tensor,
    output: torch.Tensor,
    shrink_scratch: torch.Tensor,
    a_weights: list[torch.Tensor],
    b_weights: list[torch.Tensor],
    token_slots: torch.Tensor,
    grouped_rows: torch.Tensor,
    grouped_counts: torch.Tensor,
    grouped_starts: torch.Tensor,
    group_ids: torch.Tensor,
    native_no_lora: torch.Tensor,
    native_active: torch.Tensor,
) -> None:
    slices = len(a_weights)
    rows = x.shape[0]
    rank = a_weights[0].shape[-2]
    z = shrink_scratch[: slices * rows * rank].view(slices, rows, rank)
    metadata = (
        token_slots[:rows],
        grouped_rows[:rows],
        grouped_counts,
        grouped_starts,
        group_ids,
        native_no_lora,
        native_active,
    )
    lora_shrink(x, a_weights, z, *metadata, 1.0, static_grid=True)
    lora_expand(z, b_weights, output, *metadata, add_inputs=True, static_grid=True)


def _storage_lora_fake(
    x: torch.Tensor,
    output: torch.Tensor,
    shrink_scratch: torch.Tensor,
    a_weights: list[torch.Tensor],
    b_weights: list[torch.Tensor],
    token_slots: torch.Tensor,
    grouped_rows: torch.Tensor,
    grouped_counts: torch.Tensor,
    grouped_starts: torch.Tensor,
    group_ids: torch.Tensor,
    native_no_lora: torch.Tensor,
    native_active: torch.Tensor,
) -> None:
    return


direct_register_custom_op(
    op_name="asym_storage_lora",
    op_func=_storage_lora,
    mutates_args=["output", "shrink_scratch"],
    fake_impl=_storage_lora_fake,
)

storage_lora = torch.ops.vllm.asym_storage_lora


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


def _dense_lora_fake(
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
    return


direct_register_custom_op(
    op_name="asym_dense_lora",
    op_func=_dense_lora,
    mutates_args=["output", "scratch"],
    fake_impl=_dense_lora_fake,
)

dense_lora = torch.ops.vllm.asym_dense_lora
