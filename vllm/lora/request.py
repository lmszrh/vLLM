# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from math import isfinite

import msgspec


class LoRARequest(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
    array_like=True,
):  # type: ignore[call-arg]
    """
    Request for a LoRA adapter.

    lora_int_id must be globally unique for a given adapter.
    This is currently not enforced in vLLM.

    load_inplace: If True, forces reloading the adapter even if one
        with the same lora_int_id already exists in the cache. This replaces
        the existing adapter in-place. If False (default), only loads if the
        adapter is not already loaded.
    """

    lora_name: str
    lora_int_id: int
    lora_path: str = ""
    base_model_name: str | None = msgspec.field(default=None)
    tensorizer_config_dict: dict | None = None
    load_inplace: bool = False
    composite_lora_ids: tuple[int, ...] | None = None
    composite_weights: tuple[float, ...] | None = None

    def __post_init__(self):
        if self.lora_int_id < 1:
            raise ValueError(f"id must be > 0, got {self.lora_int_id}")

        ids, weights = self.composite_lora_ids, self.composite_weights
        if ids is None:
            if weights is not None:
                raise ValueError("composite_weights requires composite_lora_ids")
            assert self.lora_path, "lora_path cannot be empty"
        elif (
            len(ids) < 2
            or weights is None
            or len(ids) != len(weights)
            or len(set(ids)) != len(ids)
            or any(adapter_id < 1 for adapter_id in ids)
            or any(
                not isfinite(weight) or abs(weight) > 3.4028234663852886e38
                for weight in weights
            )
        ):
            raise ValueError(
                "LoRA recipes need distinct positive IDs and finite FP32 weights"
            )

    def canonical_combo_key(self) -> tuple[tuple[int, float], ...] | None:
        if self.composite_lora_ids is None:
            return None
        assert self.composite_weights is not None
        return tuple(
            sorted(
                (adapter_id, round(weight, 6) or 0.0)
                for adapter_id, weight in zip(
                    self.composite_lora_ids, self.composite_weights, strict=True
                )
            )
        )

    @property
    def adapter_id(self):
        return self.lora_int_id

    @property
    def name(self):
        return self.lora_name

    @property
    def path(self):
        return self.lora_path

    def __eq__(self, value: object) -> bool:
        """
        Overrides the equality method to compare LoRARequest
        instances based on lora_name. This allows for identification
        and comparison lora adapter across engines.
        """
        return isinstance(value, self.__class__) and self.lora_name == value.lora_name

    def __hash__(self) -> int:
        """
        Overrides the hash method to hash LoRARequest instances
        based on lora_name. This ensures that LoRARequest instances
        can be used in hash-based collections such as sets and dictionaries,
        identified by their names across engines.
        """
        return hash(self.lora_name)
