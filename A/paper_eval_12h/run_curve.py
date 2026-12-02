#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Replay open-loop arrivals on a single engine and save each finished point."""

import argparse
import json
import math
import os
import shutil
import statistics
import time
from collections import OrderedDict
from pathlib import Path

from common import TIMEOUT, adapter_paths, atomic_json, merge_concat, slo


class ConcatDiskPool:
    def __init__(self, directory, paths, k):
        self.directory = directory
        self.paths = paths
        atom_bytes = (Path(paths[1]) / "adapter_model.safetensors").stat().st_size
        self.max_disk_entries = min(40, (8 * 1024**3 - 1) // (k * atom_bytes))
        self.in_use = OrderedDict()

    def acquire(self, identifier, atoms, weights):
        if identifier not in self.in_use:
            if len(self.in_use) >= self.max_disk_entries:
                victim = next((key for key, refs in self.in_use.items() if refs == 0), None)
                if victim is None:
                    return None
                shutil.rmtree(self.directory / str(victim))
                del self.in_use[victim]
            path = merge_concat(self.directory, identifier, atoms, weights, self.paths)
            self.in_use[identifier] = 0
        else:
            path = str(self.directory / str(identifier))
        self.in_use.move_to_end(identifier)
        self.in_use[identifier] += 1
        return path

    def release(self, identifier):
        self.in_use[identifier] -= 1


def open_loop(engine, requests, params, loras, concat=None):
    """Bill latency from the scheduled arrival, including injector delay."""
    start = time.monotonic()
    wall_start = time.time()
    output_queue = getattr(engine.engine_core, "outputs_queue", None)
    injection_lag = {}
    first = {}
    completed = {}
    next_request = 0
    while len(completed) < len(requests):
        now = time.monotonic()
        if now - start >= TIMEOUT:
            raise TimeoutError("Open-loop point exceeded 300 seconds")
        while next_request < len(requests):
            row = requests[next_request]
            if start + row["arrival_offset_s"] > now:
                break
            rid = str(next_request)
            lora = loras[next_request]
            if concat is not None and lora is None:
                from vllm.lora.request import LoRARequest

                identifier = row["lora_int_id"]
                path = concat.acquire(identifier, tuple(row["atoms"]), tuple(row["weights"]))
                if path is None:
                    break
                lora = LoRARequest(str(identifier), identifier, path)
            engine.add_request(
                rid,
                {"prompt_token_ids": row["prompt_token_ids"]},
                params[next_request],
                lora_request=lora,
                arrival_time=wall_start + row["arrival_offset_s"],
            )
            injection_lag[next_request] = max(
                0.0, (time.monotonic() - start - row["arrival_offset_s"]) * 1000
            )
            next_request += 1
        # The output queue has one consumer. Never block on decode while a
        # separate EngineCore process continues to advance the GPU.
        has_output = (
            not output_queue.empty()
            if output_queue is not None
            else engine.has_unfinished_requests()
        )
        if not has_output:
            delay = 0.001
            if next_request < len(requests):
                deadline = start + requests[next_request]["arrival_offset_s"]
                delay = max(0.0, min(delay, deadline - time.monotonic()))
            time.sleep(delay)
            continue
        outputs = engine.step()
        now = time.monotonic()
        for result in outputs:
            if not result.outputs:
                continue
            count = len(result.outputs[0].token_ids)
            if count:
                first.setdefault(result.request_id, now)
            if result.finished:
                if not count:
                    raise RuntimeError(
                        f"Request {result.request_id} finished without tokens: "
                        f"{result.outputs[0].finish_reason}: {result.outputs[0].stop_reason}"
                    )
                index = int(result.request_id)
                if count != requests[index]["max_tokens"]:
                    raise RuntimeError(
                        f"Request {index} failed to consume its token budget"
                    )
                if concat is not None and loras[index] is None:
                    concat.release(requests[index]["lora_int_id"])
                arrival = start + requests[index]["arrival_offset_s"]
                ttft = (first[result.request_id] - arrival) * 1000
                e2e = (now - arrival) * 1000
                completed[index] = dict(
                    ttft_ms=ttft,
                    tpot_ms=(e2e - ttft) / max(1, count - 1),
                    e2e_ms=e2e,
                    normalized_latency_ms=e2e / count,
                    output_tokens=count,
                    injection_lag_ms=injection_lag[index],
                    arrival_offset_s=requests[index]["arrival_offset_s"],
                )
    return list(completed.values()), time.monotonic() - start


def summarize(rows, duration, cap):
    summary = {
        "wall_s": duration,
        "requests": len(rows),
        "request_throughput": len(rows) / duration,
        "output_throughput": sum(row["output_tokens"] for row in rows) / duration,
    }
    for name in ("ttft_ms", "tpot_ms", "e2e_ms", "normalized_latency_ms"):
        samples = sorted(row[name] for row in rows)
        summary[name + "_mean"] = statistics.mean(samples)
        summary[name + "_p95"] = samples[math.ceil(0.95 * len(samples)) - 1]
    for label, (ttft, tpot) in slo(cap).items():
        passed = sum(row["ttft_ms"] <= ttft and row["tpot_ms"] <= tpot for row in rows)
        summary[label + "_slo_goodput"] = passed / duration
        summary[label + "_slo_attainment"] = passed / len(rows)
    return summary


def make_engine(curve, model, paths):
    from common import COSTS

    from vllm import EngineArgs, LLMEngine

    method = curve["mode"]
    native = method in {"off", "no_lora", "vllm_concat"}
    config = (
        None
        if native
        else dict(
            COSTS,
            mode=method,
            shared_a_path=paths[1],
            adapter_paths=paths,
            b_cache_slots=curve["slots"],
            **curve["overrides"],
        )
    )
    args = EngineArgs(
        model=model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_num_batched_tokens=2048,
        max_model_len=4096,
        max_num_seqs=64,
        gpu_memory_utilization=0.90,
        enforce_eager=False,
        async_scheduling=False,
        enable_lora=method != "no_lora",
        max_loras=curve["slots"],
        max_cpu_loras=max(curve["slots"], 256),
        max_lora_rank=2 ** (16 * curve["k"] - 1).bit_length()
        if method == "vllm_concat"
        else 16,
        asym_config=config,
        skip_tokenizer_init=True,
    )
    return LLMEngine.from_engine_args(
        args,
        enable_multiprocessing=os.getenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1") == "1",
    )


def run_point(engine, curve, point, paths, concat_pool):
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    rows = [json.loads(line) for line in Path(point["trace"]).read_text().splitlines()]
    params, loras = [], []
    mode = curve["mode"]
    for row in rows:
        if len(row["prompt_token_ids"]) + row["max_tokens"] > 4096:
            raise ValueError(
                f"Trace source row {row['source_index']} exceeds context length"
            )
        params.append(
            SamplingParams(
                temperature=0.0,
                max_tokens=row["max_tokens"],
                ignore_eos=True,
                detokenize=False,
            )
        )
        identifier = row["lora_int_id"]
        atoms = tuple(row["atoms"])
        weights = tuple(row.get("weights", (1.0,)))
        if mode == "no_lora":
            lora = None
        elif len(atoms) == 1:
            lora = LoRARequest(str(identifier), identifier, paths[identifier])
        elif mode == "vllm_concat":
            lora = None
        else:
            lora = LoRARequest(
                str(identifier),
                identifier,
                paths[atoms[0]],
                composite_lora_ids=atoms,
                composite_weights=weights,
            )
        loras.append(lora)
    has_asym = mode not in {"off", "no_lora", "vllm_concat"}
    if has_asym:
        (reset,) = engine.collective_rpc("asym_reset_state")
        if curve.get("canary") and any(reset.values()):
            raise RuntimeError(f"Asym reset left runtime state: {reset}")
    prewarm_adapters = curve.get("prewarm_adapters", 0)
    if prewarm_adapters and mode != "no_lora":
        warm_rows = [
            {"arrival_offset_s": 0.0, "prompt_token_ids": [256], "max_tokens": 1}
            for _ in range(prewarm_adapters)
        ]
        warm_params = [
            SamplingParams(max_tokens=1, ignore_eos=True, detokenize=False)
            for _ in warm_rows
        ]
        warm_loras = [
            LoRARequest(str(atom), atom, paths[atom])
            for atom in range(1, prewarm_adapters + 1)
        ]
        open_loop(engine, warm_rows, warm_params, warm_loras)
    engine.collective_rpc("asym_eval_observer", args=(True,))
    concat = ConcatDiskPool(concat_pool, paths, curve["k"]) if mode == "vllm_concat" else None
    measured, duration = open_loop(engine, rows, params, loras, concat)
    (observer,) = engine.collective_rpc("asym_eval_observer")
    metrics = engine.collective_rpc("asym_metrics")[0] if has_asym else {}
    (transfer,) = engine.collective_rpc("asym_eval_transfer")
    return dict(
        summarize(measured, duration, point["cap"]),
        **(observer | metrics | transfer),
        completed=len(measured),
        runner_pid=os.getpid(),
        total_output_tokens=sum(row["output_tokens"] for row in measured),
        cuda_graph_verified=observer["cuda_graph_replays"] > 0,
        request_results=measured,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curve", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--pool", type=Path, required=True)
    args = parser.parse_args()
    curve = json.loads(args.curve.read_text())
    paths = adapter_paths(args.pool)
    engine = None
    for point in curve["points"]:
        concat_pool = Path(point["output"]).with_suffix(".concat_pool")
        try:
            if engine is None:
                engine = make_engine(curve, args.model, paths)
            result = run_point(engine, curve, point, paths, concat_pool)
            status = "OK"
        except Exception as error:
            kind = type(error).__name__
            status = (
                "TIMEOUT"
                if isinstance(error, TimeoutError)
                else "OOM"
                if "out of memory" in str(error).lower() or kind == "OutOfMemoryError"
                else "ERROR"
            )
            result = {"error": str(error), "exception": kind}
        finally:
            if curve["mode"] == "vllm_concat" and concat_pool.exists():
                shutil.rmtree(concat_pool)
        atomic_json(
            point["output"],
            dict(
                curve={k: v for k, v in curve.items() if k != "points"},
                point=point,
                status=status,
                **result,
            ),
        )
        if status != "OK":
            break


if __name__ == "__main__":
    main()
