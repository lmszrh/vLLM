# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Literal

from pydantic import Field, model_validator
from pydantic.dataclasses import dataclass
from typing_extensions import Self

AsymMode = Literal[
    "off",
    "shared_a_storage",
    "shared_a_aug",
    "shared_a_dense",
    "dymerge_lag",
    "direct_sa",
    "cpu_full",
    "gpu_full",
    "ours",
]


@dataclass
class AsymConfig:
    """Shared-A LoRA serving options and calibrated costs in milliseconds."""

    mode: AsymMode = "off"
    shared_a_path: str | None = None
    adapter_paths: dict[int, str] = Field(default_factory=dict)
    b_direct_max_m: int = Field(default=256, ge=0)
    b_cache_slots: int | None = Field(default=None, ge=1)
    ephemeral_slots: int = Field(default=8, ge=0)
    cpu_merge_threads: int = Field(default=4, ge=1)
    enable_ephemeral_bypass: bool = True
    enable_async_prep: bool = True
    eviction_policy: Literal["value", "lru"] = "value"
    merge_placement: Literal["auto", "cpu", "gpu"] = "auto"
    starvation_threshold_ms: float = Field(default=2000.0, ge=0, allow_inf_nan=False)
    lag_theta_ms: float = Field(default=1000.0, ge=0, allow_inf_nan=False)
    prefetch_window: int = Field(default=16, ge=1)
    t_h2d_ms: float = Field(default=0.6, ge=0, allow_inf_nan=False)
    t_cpu_merge_per_b_ms: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    t_cpu_merge_base_ms: float = Field(default=0.1, ge=0, allow_inf_nan=False)
    t_gpu_merge_per_b_ms: float = Field(default=0.06, ge=0, allow_inf_nan=False)
    t_gpu_merge_base_ms: float = Field(default=0.05, ge=0, allow_inf_nan=False)
    metrics_path: str | None = None

    @model_validator(mode="after")
    def _validate_paths(self) -> Self:
        if any(
            adapter_id <= 0 or not path
            for adapter_id, path in self.adapter_paths.items()
        ):
            raise ValueError(
                "Asym adapter_paths needs positive IDs and nonempty paths."
            )
        return self
