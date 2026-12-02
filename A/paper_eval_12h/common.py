# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
DEFAULT_POOL = HERE.parent / "eval_meeting/shared_a_pool_256"
COSTS = dict(
    t_h2d_ms=0.969,
    t_cpu_merge_base_ms=0.427,
    t_cpu_merge_per_b_ms=0.546,
    t_gpu_merge_base_ms=0.091,
    t_gpu_merge_per_b_ms=0.045,
)
TIMEOUT = 300


def slo(cap):
    return (
        {"strict": (500, 80)}
        if cap == 32
        else {"strict": (2000, 100), "loose": (5000, 120)}
    )


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def adapter_paths(pool):
    paths = {}
    for i in range(1, 257):
        candidates = [pool / name for name in (f"adapter_{i}", f"adapter-{i}", str(i))]
        path = next(
            (
                p
                for p in candidates
                if (p / "adapter_config.json").is_file()
                and (p / "adapter_model.safetensors").is_file()
            ),
            None,
        )
        if path is None:
            return {}
        paths[i] = str(path.resolve())
    return paths


def resolve_adapter_pool(directory, model):
    """Reuse an explicit pool, or prepare the default pool if needed."""
    if directory is None:
        return DEFAULT_POOL, ensure_pool(DEFAULT_POOL, model)
    pool = directory.expanduser().resolve()
    paths = adapter_paths(pool)
    if not paths:
        raise ValueError(f"Expected all 256 Shared-A adapters in {pool}")
    return pool, paths


def ensure_pool(pool, model):
    """Generate PEFT adapters using model configuration only."""
    if paths := adapter_paths(pool):
        return paths
    import torch
    from safetensors.torch import save_file
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model)
    pool.mkdir(parents=True, exist_ok=True)
    head_dim = getattr(
        config, "head_dim", config.hidden_size // config.num_attention_heads
    )
    dimensions = {
        "self_attn.q_proj": (config.hidden_size, config.num_attention_heads * head_dim),
        "self_attn.k_proj": (config.hidden_size, config.num_key_value_heads * head_dim),
        "self_attn.v_proj": (config.hidden_size, config.num_key_value_heads * head_dim),
        "self_attn.o_proj": (config.num_attention_heads * head_dim, config.hidden_size),
        "mlp.gate_proj": (config.hidden_size, config.intermediate_size),
        "mlp.up_proj": (config.hidden_size, config.intermediate_size),
        "mlp.down_proj": (config.intermediate_size, config.hidden_size),
    }
    peft = dict(
        peft_type="LORA",
        task_type="CAUSAL_LM",
        r=16,
        lora_alpha=16,
        bias="none",
        target_modules=[name.split(".")[-1] for name in dimensions],
    )

    def normal(shape, generator):
        return (torch.randn(shape, generator=generator, device="cpu") * 0.01).bfloat16()

    generator = torch.Generator().manual_seed(0)
    shared_a = {
        f"base_model.model.model.layers.{layer}.{name}.lora_A.weight": normal(
            (16, input_size), generator
        )
        for layer in range(config.num_hidden_layers)
        for name, (input_size, _) in dimensions.items()
    }
    for atom in range(1, 257):
        path = pool / f"adapter_{atom}"
        path.mkdir(exist_ok=True)
        generator = torch.Generator().manual_seed(atom)
        factors = {
            key.replace(".lora_A.", ".lora_B."): normal(
                (dimensions[key.split(".", 5)[-1].rsplit(".lora_A.", 1)[0]][1], 16),
                generator,
            )
            for key in shared_a
        }
        temporary = path / "adapter_model.safetensors.tmp"
        save_file(shared_a | factors, temporary)
        temporary.replace(path / "adapter_model.safetensors")
        atomic_json(path / "adapter_config.json", peft)
    return adapter_paths(pool)


def merge_concat(pool, identifier, atoms, weights, paths):
    import torch
    from safetensors.torch import load_file, save_file

    path = pool / str(identifier)
    if (path / "adapter_config.json").is_file() and (
        path / "adapter_model.safetensors"
    ).is_file():
        return str(path)
    path.mkdir(parents=True, exist_ok=True)
    states = [
        load_file(Path(paths[i]) / "adapter_model.safetensors", device="cpu")
        for i in atoms
    ]
    merged = {}
    for key in states[0]:
        if ".lora_A." in key:
            merged[key] = torch.cat([state[key] for state in states], dim=0)
        else:
            merged[key] = torch.cat(
                [
                    (state[key].float() * weight).to(state[key].dtype)
                    for state, weight in zip(states, weights, strict=True)
                ],
                dim=1,
            )
    temporary = path / "adapter_model.safetensors.tmp"
    save_file(merged, temporary)
    temporary.replace(path / "adapter_model.safetensors")
    config = json.loads((Path(paths[atoms[0]]) / "adapter_config.json").read_text())
    rank = 16 * len(atoms)
    config.update(r=rank, lora_alpha=rank, use_rslora=False)
    atomic_json(path / "adapter_config.json", config)
    return str(path)
