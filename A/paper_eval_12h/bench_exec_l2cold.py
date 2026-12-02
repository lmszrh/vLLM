#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Profile paired CUDA Graph replays of the four linear projections of one layer."""

import argparse
import csv
import statistics
from pathlib import Path

from common import DEFAULT_MODEL, HERE, resolve_adapter_pool

METHODS = ("native_indep_a", "shared_a_storage", "shared_a_dense", "shared_a_aug")
SIZES = (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)


def layer_zero_factors(paths, projections, slots):
    """Read only layer-zero factors for the active benchmark slots."""
    from safetensors import safe_open

    shared = {}
    factors = {name: [] for name in projections}
    prefix = "base_model.model.model.layers.0."
    for atom in range(1, slots + 1):
        adapter = Path(paths[atom]) / "adapter_model.safetensors"
        with safe_open(adapter, framework="pt", device="cpu") as file:
            for name in projections:
                a = file.get_tensor(f"{prefix}{name}.lora_A.weight")
                if atom == 1:
                    shared[name] = a
                elif not a.equal(shared[name]):
                    raise ValueError(f"Adapter {atom} does not share A for {name}")
                factors[name].append(file.get_tensor(f"{prefix}{name}.lora_B.weight"))
    return shared, factors


def measure(model, paths):
    from types import SimpleNamespace

    import torch
    from transformers import AutoConfig

    from vllm.lora.asym.augmented_proj import ProjectionWorkspace
    from vllm.lora.asym.b_kernels import (
        _augmented_projection,
        _dense_lora,
        _storage_lora,
    )
    from vllm.lora.ops.triton_ops.lora_expand_op import lora_expand
    from vllm.lora.ops.triton_ops.lora_shrink_op import lora_shrink

    cfg = AutoConfig.from_pretrained(model)
    hidden = cfg.hidden_size
    intermediate = cfg.intermediate_size
    head = getattr(cfg, "head_dim", hidden // cfg.num_attention_heads)
    q, kv = cfg.num_attention_heads * head, cfg.num_key_value_heads * head
    shapes = (
        (hidden, (q, kv, kv)),
        (q, (hidden,)),
        (hidden, (intermediate, intermediate)),
        (intermediate, (hidden,)),
    )
    rank, slots, layers = 16, 32, 28
    projection_names = (
        ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
        ("self_attn.o_proj",),
        ("mlp.gate_proj", "mlp.up_proj"),
        ("mlp.down_proj",),
    )
    shared_a, adapter_b = layer_zero_factors(
        paths, [name for names in projection_names for name in names], slots
    )
    device, dtype = "cuda", torch.bfloat16
    random = torch.Generator(device=device).manual_seed(101)
    flush = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    proj = []
    for (in_width, slices), names in zip(shapes, projection_names, strict=True):
        width = sum(slices)
        w = torch.randn((width, in_width), device=device, dtype=dtype, generator=random)
        a = [
            torch.randn(
                (slots, 1, rank, in_width), device=device, dtype=dtype, generator=random
            )
            for _ in slices
        ]
        b = []
        for name, size, independent_a in zip(names, slices, a, strict=True):
            b_rows = torch.stack(adapter_b[name])
            if shared_a[name].shape != (rank, in_width) or b_rows.shape != (
                slots,
                size,
                rank,
            ):
                raise ValueError(f"Unexpected rank or shape in adapter pool for {name}")
            independent_a[0, 0].copy_(shared_a[name])
            b.append(b_rows.unsqueeze(1).to(device=device, dtype=dtype))
        shared = [part[:1].expand_as(part) for part in a]
        packed = torch.nn.functional.pad(
            torch.cat([w, *(part[0, 0] for part in shared)]),
            (0, 0, 0, -(width + rank * len(slices)) % 64),
        )
        proj.append((w, a, b, shared, packed))
    mock_layers = [
        SimpleNamespace(output_slices=shape[1], lora_a_stacked=a)
        for shape, (_, a, _, _, _) in zip(shapes, proj, strict=True)
    ]
    dense_factors = [
        torch.cat([v[0, 0] for v in shared]) for _, _, _, shared, _ in proj
    ]
    ws = ProjectionWorkspace(max(SIZES), 1, slots, device, dtype, mock_layers)
    shrink_buffers = [
        torch.empty((len(a), max(SIZES), rank), device=device, dtype=torch.float32)
        for _, a, _, _, _ in proj
    ]
    for rows in SIZES:
        inputs = [
            torch.randn((rows, width), device=device, dtype=dtype, generator=random)
            for width, _ in shapes
        ]
        for requested in (1, 32):
            active = min(rows, requested)
            ws.update([((i % active, 1.0),) for i in range(rows)])
            grouped = (
                ws.recipe_slots[:, 0],
                ws.grouped_rows,
                ws.grouped_counts,
                ws.grouped_starts,
                ws.group_ids,
                ws.native_no_lora,
                ws.native_active,
            )
            native_active = torch.tensor([active], dtype=torch.int32)
            native_meta = (
                grouped[0][:rows],
                grouped[1][:rows],
                *grouped[2:-1],
                native_active,
            )
            graphs = {}
            for method in METHODS:

                def forward(
                    method=method,
                    inputs=inputs,
                    grouped=grouped,
                    rows=rows,
                    native_meta=native_meta,
                ):
                    for x, (w, a, b, shared, packed), shrink, dense in zip(
                        inputs, proj, shrink_buffers, dense_factors, strict=True
                    ):
                        if method == "shared_a_aug":
                            _augmented_projection(
                                x,
                                packed,
                                None,
                                ws.packed_scratch,
                                ws.delta_scratch,
                                b,
                                ws.recipe_slots,
                                ws.recipe_weights,
                                ws.recipe_counts,
                                ws.grouped_rows,
                                ws.grouped_weights,
                                ws.grouped_counts,
                                ws.grouped_starts,
                                ws.group_ids,
                                ws.native_no_lora,
                                ws.native_active,
                                w.shape[0],
                                256,
                                False,
                            )
                        else:
                            out = torch.nn.functional.linear(x, w)
                            if method == "shared_a_dense":
                                _dense_lora(
                                    x,
                                    out,
                                    ws.packed_scratch,
                                    dense,
                                    b,
                                    ws.recipe_slots,
                                    ws.recipe_weights,
                                    ws.recipe_counts,
                                    *grouped[1:],
                                    256,
                                )
                            elif method == "shared_a_storage":
                                _storage_lora(x, out, shrink, shared, b, *grouped)
                            else:
                                z = shrink.view(-1)[: len(a) * rows * rank].view(
                                    len(a), rows, rank
                                )
                                lora_shrink(x, a, z, *native_meta, 1.0)
                                lora_expand(z, b, out, *native_meta, add_inputs=True)

                warmup = torch.cuda.Stream()
                warmup.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warmup):
                    for _ in range(3):
                        forward()
                torch.cuda.current_stream().wait_stream(warmup)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    forward()
                graphs[method] = graph
            samples = {method: [] for method in METHODS}
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            for trial in range(30):
                for method in METHODS[trial % 4 :] + METHODS[: trial % 4]:
                    flush.zero_()
                    start.record()
                    graphs[method].replay()
                    end.record()
                    end.synchronize()
                    samples[method].append(start.elapsed_time(end))
            for method, values in samples.items():
                median = statistics.median(values)
                yield dict(
                    method=method,
                    m=rows,
                    active_target=requested,
                    active=active,
                    samples=len(values),
                    measured_median_ms=median,
                    layers=layers,
                    estimated_exec_ms=median * layers,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--adapter-pool",
        "--pool",
        type=Path,
        help="Existing Shared-A pool with all 256 adapters",
    )
    parser.add_argument(
        "--output", type=Path, default=HERE / "results/block1_exec_l2cold.csv"
    )
    args = parser.parse_args()
    try:
        _, paths = resolve_adapter_pool(args.adapter_pool, args.model)
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as file:
        writer = None
        for row in measure(args.model, paths):
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            file.flush()
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
