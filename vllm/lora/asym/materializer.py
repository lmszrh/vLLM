# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fixed-rank B materialization on the CPU and on the worker's prep stream."""

from __future__ import annotations

import ctypes
import logging
import math
import os
import shlex
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)
_build_lock = Lock()
_U16Pointer = ctypes.POINTER(ctypes.c_uint16)

Placement = Literal["auto", "cpu", "gpu"]


class CostConfig(Protocol):
    t_h2d_ms: float
    t_cpu_merge_base_ms: float
    t_cpu_merge_per_b_ms: float
    t_gpu_merge_base_ms: float
    t_gpu_merge_per_b_ms: float


class HardwareCostCalibrator:
    """Use configured costs or a fit of externally measured merge timings."""

    def __init__(self, config: CostConfig) -> None:
        self.t_h2d_ms = config.t_h2d_ms
        self.t_cpu_merge_base_ms = config.t_cpu_merge_base_ms
        self.t_cpu_merge_per_b_ms = config.t_cpu_merge_per_b_ms
        self.t_gpu_merge_base_ms = config.t_gpu_merge_base_ms
        self.t_gpu_merge_per_b_ms = config.t_gpu_merge_per_b_ms

    @classmethod
    def from_measurements(
        cls,
        h2d_ms: float,
        cpu_merge_ms: Mapping[int, float],
        gpu_merge_ms: Mapping[int, float],
    ) -> HardwareCostCalibrator:
        from types import SimpleNamespace

        if not math.isfinite(h2d_ms) or h2d_ms < 0:
            raise ValueError("H2D time must be finite and nonnegative")
        cpu_base, cpu_per_b = cls._fit(cpu_merge_ms)
        gpu_base, gpu_per_b = cls._fit(gpu_merge_ms)
        return cls(
            SimpleNamespace(
                t_h2d_ms=h2d_ms,
                t_cpu_merge_base_ms=cpu_base,
                t_cpu_merge_per_b_ms=cpu_per_b,
                t_gpu_merge_base_ms=gpu_base,
                t_gpu_merge_per_b_ms=gpu_per_b,
            )
        )

    @staticmethod
    def _fit(samples: Mapping[int, float]) -> tuple[float, float]:
        if len(samples) < 2 or any(
            k < 2 or not math.isfinite(ms) or ms < 0 for k, ms in samples.items()
        ):
            raise ValueError("Supply two nonnegative timings at distinct k >= 2")
        avg_k = sum(samples) / len(samples)
        avg_ms = sum(samples.values()) / len(samples)
        covariance = sum((k - avg_k) * (ms - avg_ms) for k, ms in samples.items())
        variance = sum((k - avg_k) ** 2 for k in samples)
        slope = max(0.0, covariance / variance)
        intercept = avg_ms - slope * avg_k
        if intercept < 0:
            return 0.0, sum(k * ms for k, ms in samples.items()) / sum(
                k * k for k in samples
            )
        return intercept, slope

    def cpu_merge_ms(self, k: int) -> float:
        return self.t_cpu_merge_base_ms + k * self.t_cpu_merge_per_b_ms

    def gpu_merge_ms(self, k: int) -> float:
        return self.t_gpu_merge_base_ms + k * self.t_gpu_merge_per_b_ms

    def cpu_ms(self, k: int) -> float:
        return self.cpu_merge_ms(k) + self.t_h2d_ms

    def gpu_ms(self, k: int, m: int) -> float:
        if not 0 <= m <= k:
            raise ValueError("Resident B count must be between zero and k")
        return (k - m) * self.t_h2d_ms + self.gpu_merge_ms(k)

    def choose(
        self, k: int, m: int, placement: Placement = "auto"
    ) -> Literal["cpu", "gpu"]:
        gpu_time = self.gpu_ms(k, m)
        if placement == "auto":
            return "gpu" if gpu_time < self.cpu_ms(k) else "cpu"
        return placement


def _build_cpu_extension(source: Path, directory: Path, openmp: bool) -> Path:
    if os.name != "nt":
        compiler = shlex.split(os.environ.get("CXX", ""))
        if not compiler:
            path = next(
                (
                    path
                    for name in ("g++", "clang++", "c++")
                    if (path := shutil.which(name))
                ),
                None,
            )
            if path is None:
                raise FileNotFoundError("No C++ compiler found for Asym CPU merge")
            compiler = [path]
        library = directory / "asym_cpu_merge_bf16.so"
        args = ["-std=c++17", "-O3", "-ffp-contract=off", "-fvisibility=hidden"]
        if openmp:
            args.append("-fopenmp")
        subprocess.run(
            [*compiler, *args, "-shared", "-fPIC", str(source), "-o", str(library)],
            check=True,
            capture_output=True,
        )
        return library

    from setuptools import Distribution, Extension

    extension = Extension(
        "asym_cpu_merge_bf16",
        [str(source)],
        language="c++",
        extra_compile_args=["/O2", "/fp:precise"] + (["/openmp"] if openmp else []),
    )
    distribution = Distribution({"ext_modules": [extension]})
    build = distribution.get_command_obj("build_ext")
    build.build_lib = str(directory)
    build.build_temp = str(directory / "objects")
    distribution.run_command("build_ext")
    return Path(build.get_ext_fullpath(extension.name))


@lru_cache(maxsize=1)
def _load_cpu_merge_extension() -> ctypes.CDLL | None:
    source = Path(__file__).with_name("csrc") / "cpu_merge_bf16.cpp"
    for openmp in (True, False):
        temp = TemporaryDirectory(prefix="vllm-asym-cpu-", ignore_cleanup_errors=True)
        try:
            library = ctypes.CDLL(
                str(_build_cpu_extension(source, Path(temp.name), openmp))
            )
            function = library.merge_weighted_bf16
            function.argtypes = [
                ctypes.POINTER(_U16Pointer),
                ctypes.POINTER(ctypes.c_float),
                _U16Pointer,
                ctypes.c_int64,
                ctypes.c_int,
                ctypes.c_int,
            ]
            function.restype = None
        except Exception:
            # Compiler errors are provided by whichever setuptools compiler backend
            # is installed. A compiler or its dependencies can be unavailable.
            logger.debug("Unable to build Asym's CPU merge extension", exc_info=True)
            temp.cleanup()
        else:
            # Windows keeps a loaded DLL open. Retain the temporary directory for
            # the lifetime of the library so it can be cleaned up at process exit.
            library._asym_directory = temp
            return library
    return None


def load_cpu_merge_extension() -> ctypes.CDLL | None:
    """Compile and load once per process. A missing toolchain returns None."""
    with _build_lock:
        return _load_cpu_merge_extension()


def merge_weighted_bf16(
    srcs: Sequence[torch.Tensor],
    weights: Sequence[float],
    dst: torch.Tensor,
    threads: int = 4,
    *,
    use_native: bool = True,
) -> torch.Tensor:
    """Write the weighted sum of contiguous CPU B slabs into the supplied dst."""
    import torch

    k = len(srcs)
    if k < 2 or len(weights) != k:
        raise ValueError(
            "A B merge requires at least two sources and one weight per source"
        )
    if not 1 <= threads <= 2**31 - 1:
        raise ValueError("CPU merge thread count must be a positive native int")
    if dst.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Asym CPU merge requires BF16 or FP16 slabs")
    for tensor in (*srcs, dst):
        if (
            tensor.device.type != "cpu"
            or tensor.dtype != dst.dtype
            or tensor.numel() != dst.numel()
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                "All B slabs must be contiguous CPU tensors of matching dtype and size"
            )

    # Exact aliasing is safe for the element-wise C++ loop. Offsets into the
    # destination could otherwise create races between OpenMP threads.
    dst_ptr = dst.data_ptr()
    size_bytes = dst.numel() * dst.element_size()
    if any(0 < abs(src.data_ptr() - dst_ptr) < size_bytes for src in srcs):
        raise ValueError("B merge source and destination overlap at different offsets")
    if not dst.numel():
        return dst

    library = (
        load_cpu_merge_extension()
        if use_native and dst.dtype == torch.bfloat16
        else None
    )
    if library is None:
        # The fallback retains FP32 accumulation through every term, including
        # negative and unnormalized weights, and rounds only on the final store.
        with torch.no_grad():
            accumulator = torch.zeros(dst.numel(), dtype=torch.float32)
            for src, weight in zip(srcs, weights):
                accumulator.add_(src.view(-1).float(), alpha=float(weight))
            dst.view(-1).copy_(accumulator)
    else:
        pointers = (_U16Pointer * k)(
            *(ctypes.cast(src.data_ptr(), _U16Pointer) for src in srcs)
        )
        coefficients = (ctypes.c_float * k)(*weights)
        library.merge_weighted_bf16(
            pointers,
            coefficients,
            ctypes.cast(dst_ptr, _U16Pointer),
            dst.numel(),
            k,
            threads,
        )
    return dst


def materialize_cpu(
    srcs: Sequence[torch.Tensor],
    weights: Sequence[float],
    threads: int = 4,
    *,
    pin_memory: bool = True,
    use_native: bool = True,
) -> torch.Tensor:
    """Allocate a CPU materialization buffer suitable for a single async copy."""
    import torch

    if len(srcs) < 2:
        raise ValueError("A B merge requires at least two sources")
    dst = torch.empty(
        srcs[0].shape, dtype=srcs[0].dtype, device="cpu", pin_memory=pin_memory
    )
    return merge_weighted_bf16(srcs, weights, dst, threads, use_native=use_native)


def upload_b(
    dst: torch.Tensor, src: torch.Tensor, stream: torch.cuda.Stream
) -> torch.cuda.Event:
    """Upload one whole B slab and return its readiness event."""
    import torch

    if src.device.type != "cpu" or not src.is_pinned():
        raise ValueError("Asym asynchronous uploads require a pinned host slab")
    with torch.cuda.stream(stream):
        dst.copy_(src, non_blocking=True)
        return stream.record_event()


def gpu_merge_b_weighted(
    pool: torch.Tensor,
    src_slots: Sequence[int],
    weights: Sequence[float],
    dst_slot: int,
) -> tuple[torch.Tensor, ...]:
    """Merge entire B slabs on the current stream, using one Triton launch.

    Keep the returned host and device metadata alive through the completion
    event. The caller owns the slot pins and publishes that event to consumers.
    """
    import torch

    from vllm.lora.asym._gpu_merge import launch_gpu_merge

    k = len(src_slots)
    if k < 2 or len(weights) != k:
        raise ValueError(
            "A B merge requires at least two source slots and matching weights"
        )
    if (
        pool.ndim != 2
        or not pool.is_contiguous()
        or pool.device.type != "cuda"
        or pool.dtype not in (torch.bfloat16, torch.float16)
    ):
        raise ValueError("B pool must be a contiguous CUDA [slots, elements] tensor")
    if any(not 0 <= slot < pool.shape[0] for slot in (*src_slots, dst_slot)):
        raise ValueError("B merge slot is outside the GPU pool")
    host_slots = torch.tensor(src_slots, dtype=torch.int32, pin_memory=True)
    host_weights = torch.tensor(weights, dtype=torch.float32, pin_memory=True)
    device_slots = host_slots.to(pool.device, non_blocking=True)
    device_weights = host_weights.to(pool.device, non_blocking=True)
    if pool.shape[1]:
        launch_gpu_merge(pool, device_slots, device_weights, dst_slot, k)
    return host_slots, host_weights, device_slots, device_weights
