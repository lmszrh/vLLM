# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Asym checks for an authorized BF16 CUDA worker."""

import json
import weakref
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
    reason="Asym smoke needs a CUDA device with BF16 support",
)

RANK = 8
VOCAB_SIZE = 32
Asym_MODES = (
    "off",
    "shared_a_storage",
    "shared_a_aug",
    "direct_sa",
    "cpu_full",
    "gpu_full",
    "ours",
)


@pytest.mark.parametrize("rows", [4, 48], ids=["small-m", "large-m"])
@pytest.mark.parametrize("mode", ["shared_a_aug", "direct_sa"])
@torch.inference_mode()
def test_augmented_projection_releases_weight_and_replays(
    dist_init, rows: int, mode: str
) -> None:
    from vllm.config.lora import LoRAConfig
    from vllm.lora.asym.augmented_proj import (
        ProjectionWorkspace,
        install_augmented_projections,
    )
    from vllm.lora.layers import LoRAMapping
    from vllm.lora.layers.column_parallel_linear import ColumnParallelLinearWithLoRA
    from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
    from vllm.model_executor.layers.linear import ColumnParallelLinear

    device = torch.device("cuda")
    dtype = torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(10)
    with torch.device(device):
        base = ColumnParallelLinear(
            1536, 1280, bias=False, params_dtype=dtype, return_bias=False
        )
    base.weight.normal_(std=0.02, generator=generator)
    layer = ColumnParallelLinearWithLoRA(base)
    config = LoRAConfig(max_loras=3, max_lora_rank=RANK, lora_dtype=dtype)
    layer.create_lora_weights(3, config)
    punica = PunicaWrapperGPU(rows, rows, device, lora_config=config)
    layer.set_mapping(punica)

    a = torch.randn(RANK, 1536, dtype=dtype, device=device, generator=generator) * 0.02
    b = (
        torch.randn(2, 1280, RANK, dtype=dtype, device=device, generator=generator)
        * 0.1
    )
    blended = (b[0].float() * 0.5 - b[1].float() * 0.25).to(dtype)
    for slot, factor in enumerate((b[0], b[1], blended)):
        layer.set_lora(slot, a, factor)

    x = torch.randn(rows, 1536, dtype=dtype, device=device, generator=generator)
    first_ids = tuple((1, 2, -1)[idx % 3] for idx in range(rows))
    second_ids = (
        tuple(3 if idx % 2 == 0 else 2 for idx in range(rows))
        if mode == "direct_sa"
        else tuple(2 if idx % 2 == 0 else 1 for idx in range(rows))
    )

    def native(ids: tuple[int, ...]) -> torch.Tensor:
        mapping = LoRAMapping(ids, ids, is_prefill=True)
        punica.update_metadata(mapping, [1, 2, 3], 3, VOCAB_SIZE)
        return layer.apply(x).clone()

    first_ref, second_ref = native(first_ids), native(second_ids)
    layer.lora_a_stacked = (a[None, None].expand(3, -1, -1, -1),)
    workspace = ProjectionWorkspace(
        rows, 2, 3, device, dtype, [layer], direct_multi=mode == "direct_sa"
    )

    old_parameter = weakref.ref(base.weight)
    old_storage_ptr = base.weight.untyped_storage().data_ptr()
    old_bytes = base.weight.untyped_storage().nbytes()
    torch.cuda.synchronize()
    allocated_before = torch.cuda.memory_allocated()
    install_augmented_projections([layer], workspace, mode, b_direct_max_m=16)
    torch.cuda.synchronize()
    packed = layer.asym_projection.packed_weight
    packed_storage = packed.untyped_storage()
    assert packed.shape[0] % 64 == 0
    assert old_parameter() is None
    assert packed_storage.data_ptr() != old_storage_ptr
    assert torch.cuda.memory_allocated() - allocated_before <= (
        packed_storage.nbytes() - old_bytes + 512 * 1024
    )

    def recipe(adapter_id: int) -> tuple[tuple[int, float], ...]:
        if adapter_id < 0:
            return ()
        if adapter_id == 3:
            return ((0, 0.5), (1, -0.25))
        return ((adapter_id - 1, 1.0),)

    workspace.update([recipe(adapter_id) for adapter_id in first_ids])
    for _ in range(2):
        layer.apply(x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = layer.apply(x)
    graph.replay()
    torch.testing.assert_close(captured, first_ref, rtol=0.02, atol=0.012)

    workspace.update([recipe(adapter_id) for adapter_id in second_ids])
    graph.replay()
    torch.testing.assert_close(captured, second_ref, rtol=0.02, atol=0.012)


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory) -> tuple[Path, dict[int, str]]:
    from safetensors.torch import save_file
    from transformers import LlamaConfig, LlamaForCausalLM

    root = tmp_path_factory.mktemp("asym-smoke")
    model_path = root / "model"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(190)
        config = LlamaConfig(
            vocab_size=VOCAB_SIZE,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=128,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        LlamaForCausalLM(config).save_pretrained(model_path)

    dimensions = {
        "self_attn.q_proj": (64, 64),
        "self_attn.k_proj": (64, 32),
        "self_attn.v_proj": (64, 32),
        "self_attn.o_proj": (64, 64),
        "mlp.gate_proj": (64, 128),
        "mlp.up_proj": (64, 128),
        "mlp.down_proj": (128, 64),
    }
    adapter_config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": RANK,
        "lora_alpha": RANK,
        "bias": "none",
        "lora_dropout": 0.0,
        "target_modules": [name.rsplit(".", 1)[-1] for name in dimensions],
    }
    generator = torch.Generator().manual_seed(310)
    factors: dict[int, dict[str, torch.Tensor]] = {i: {} for i in range(1, 5)}
    for name, (input_size, output_size) in dimensions.items():
        prefix = f"base_model.model.model.layers.0.{name}"
        a = (torch.randn(RANK, input_size, generator=generator) * 0.05).bfloat16()
        b1 = (torch.randn(output_size, RANK, generator=generator) * 0.1).bfloat16()
        b2 = (torch.randn(output_size, RANK, generator=generator) * 0.1).bfloat16()
        combinations = (
            b1,
            b2,
            (0.75 * b1.float() + 0.25 * b2.float()).bfloat16(),
            (-0.25 * b1.float() + 1.25 * b2.float()).bfloat16(),
        )
        for identifier, b in enumerate(combinations, 1):
            factors[identifier][f"{prefix}.lora_A.weight"] = a.clone()
            factors[identifier][f"{prefix}.lora_B.weight"] = b

    paths: dict[int, str] = {}
    for identifier, state in factors.items():
        directory = root / f"adapter-{identifier}"
        directory.mkdir()
        (directory / "adapter_config.json").write_text(
            json.dumps(adapter_config), encoding="utf-8"
        )
        save_file(state, directory / "adapter_model.safetensors")
        paths[identifier] = str(directory)
    return model_path, paths


def _generate(
    mode: str, checkpoints: tuple[Path, dict[int, str]]
) -> list[list[dict[int, float]]]:
    from vllm import LLM, SamplingParams
    from vllm.distributed import cleanup_dist_env_and_memory
    from vllm.lora.request import LoRARequest

    model, paths = checkpoints
    asym_config: dict = {"mode": mode}
    if mode != "off":
        asym_config.update(
            shared_a_path=paths[1],
            adapter_paths={1: paths[1], 2: paths[2]},
            b_cache_slots=6,
            ephemeral_slots=2,
            b_direct_max_m=8,
        )
    llm = LLM(
        model=str(model),
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=RANK,
        max_loras=4,
        max_model_len=64,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        gpu_memory_utilization=0.25,
        skip_tokenizer_init=True,
        enforce_eager=False,
        enable_prefix_caching=False,
        max_logprobs=VOCAB_SIZE,
        asym_config=asym_config,
        compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64]},
    )
    try:
        requests = [LoRARequest(f"adapter-{i}", i, paths[i]) for i in range(1, 3)]
        for i, weights in enumerate(((0.75, 0.25), (-0.25, 1.25)), 3):
            kwargs = (
                {"composite_lora_ids": (1, 2), "composite_weights": weights}
                if mode != "off"
                else {}
            )
            requests.append(LoRARequest(f"adapter-{i}", i, paths[i], **kwargs))
        prompts = [{"prompt_token_ids": list(range(i, i + 6))} for i in range(3, 7)]
        results = llm.generate(
            prompts,
            SamplingParams(
                temperature=0,
                max_tokens=3,
                ignore_eos=True,
                logprobs=VOCAB_SIZE,
                detokenize=False,
            ),
            lora_request=requests,
            use_tqdm=False,
        )
        assert len(results) == 4
        logprobs = []
        for result in results:
            assert result.finished and len(result.outputs) == 1
            completion = result.outputs[0]
            assert len(completion.token_ids) == 3 and completion.logprobs is not None
            logprobs.append(
                [
                    {token: entry.logprob for token, entry in step.items()}
                    for step in completion.logprobs
                ]
            )
        return logprobs
    finally:
        llm.llm_engine.engine_core.shutdown()
        del llm
        cleanup_dist_env_and_memory(shutdown_ray=True)


@pytest.fixture(scope="module")
def native_logprobs(checkpoints):
    return _generate("off", checkpoints)


@pytest.mark.parametrize("mode", Asym_MODES)
def test_four_request_graph_serving(mode: str, checkpoints, native_logprobs) -> None:
    observed = native_logprobs if mode == "off" else _generate(mode, checkpoints)
    assert len(observed) == len(native_logprobs) == 4
    for actual_request, native_request in zip(observed, native_logprobs):
        assert len(actual_request) == len(native_request) == 3
        # The same prompt histories hold through the end-to-end greedy test.
        for actual_step, native_step in zip(actual_request, native_request):
            assert len(actual_step) == len(native_step) == VOCAB_SIZE
            assert actual_step == pytest.approx(native_step, abs=0.035)
