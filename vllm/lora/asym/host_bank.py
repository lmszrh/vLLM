# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BSlice:
    """A projection's contiguous range in a complete adapter buffer."""

    module_name: str
    projection: int
    offset: int
    output_size: int
    rank: int

    @property
    def numel(self) -> int:
        return self.output_size * self.rank

    def view(self, slab: torch.Tensor) -> torch.Tensor:
        return slab.narrow(-1, self.offset, self.numel).unflatten(
            -1, (self.output_size, self.rank)
        )


class HostBBank:
    """One pinned, contiguous host buffer per base adapter."""

    def __init__(
        self,
        layout: tuple[BSlice, ...],
        dtype: torch.dtype,
        *,
        pin_memory: bool = True,
    ) -> None:
        self.layout = layout
        self.numel = 0
        for part in layout:
            if part.offset != self.numel or part.output_size <= 0 or part.rank <= 0:
                raise ValueError("Asym B layout must contain dense, ordered slices")
            self.numel += part.numel
        self.dtype = dtype
        self.pin_memory = pin_memory
        self._adapters: dict[int, torch.Tensor] = {}

    def __contains__(self, adapter_id: int) -> bool:
        return adapter_id in self._adapters

    def __getitem__(self, adapter_id: int) -> torch.Tensor:
        return self._adapters[adapter_id]

    def allocate(self) -> torch.Tensor:
        return torch.empty(
            self.numel, device="cpu", dtype=self.dtype, pin_memory=self.pin_memory
        )

    def add(
        self, adapter_id: int, parts: Iterable[torch.Tensor | None]
    ) -> torch.Tensor:
        buffer = self.allocate()
        buffer.zero_()
        for part, weight in zip(self.layout, parts, strict=True):
            if weight is None:
                continue
            if (
                weight.ndim != 2
                or weight.shape[0] != part.output_size
                or not 0 < weight.shape[1] <= part.rank
                or weight.dtype != self.dtype
                or weight.device.type != "cpu"
            ):
                raise ValueError(
                    f"Invalid host B for {part.module_name}[{part.projection}]"
                )
            part.view(buffer)[:, : weight.shape[1]].copy_(weight)
        self._adapters[adapter_id] = buffer
        return buffer

    def remove(self, adapter_id: int) -> bool:
        return self._adapters.pop(adapter_id, None) is not None
