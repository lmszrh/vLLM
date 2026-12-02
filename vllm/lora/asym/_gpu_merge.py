# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _merge_kernel(
    pool, slots, weights, dst_slot, k, SIZE: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < SIZE
    acc = tl.full((BLOCK,), 0, tl.float32)
    for j in range(k):
        src_slot = tl.load(slots + j).to(tl.int64)
        weight = tl.load(weights + j)
        src = tl.load(pool + src_slot * SIZE + offsets, mask, other=0)
        acc = tl.fma(src.to(tl.float32), weight, acc)
    tl.store(pool + tl.cast(dst_slot, tl.int64) * SIZE + offsets, acc, mask)


def launch_gpu_merge(
    pool: torch.Tensor,
    slots: torch.Tensor,
    weights: torch.Tensor,
    dst_slot: int,
    k: int,
) -> None:
    size = pool.shape[1]
    block = 512
    _merge_kernel[(triton.cdiv(size, block),)](
        pool, slots, weights, dst_slot, k, size, block, num_warps=4
    )
