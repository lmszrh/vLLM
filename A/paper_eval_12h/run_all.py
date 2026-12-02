#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Plan, run and resume the five Asym paper evaluation blocks."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from common import (
    DEFAULT_MODEL,
    DEFAULT_POOL,
    HERE,
    TIMEOUT,
    atomic_json,
    ensure_pool,
    slo,
)

COMPOSITES = ("vllm_concat", "dymerge_lag", "cpu_full", "gpu_full", "ours")
ABLATIONS = {
    "ours_full": {},
    "w/o_ephemeral_bypass": {"enable_ephemeral_bypass": False},
    "w/o_async_prep": {"enable_async_prep": False},
    "eviction_lru": {"eviction_policy": "lru"},
    "force_cpu_merge": {"merge_placement": "cpu"},
    "force_gpu_merge": {"merge_placement": "gpu"},
}


def plan(manifest, results, knee_long, knee_short):
    trace_index = json.loads(manifest.read_text())["points"]
    curves = []

    def add(
        block,
        experiment,
        group,
        methods,
        *,
        slots=64,
        seed=0,
        rate=None,
        variant_prefix=None,
        overrides=None,
    ):
        selected = [
            entry
            for entry in trace_index
            if entry["group"].startswith(group)
            and entry["seed"] == seed
            and (rate is None or rate == entry["rps"])
            and (variant_prefix is None or entry["variant"].startswith(variant_prefix))
        ]
        assert selected, (experiment, group, seed, rate)
        variants = sorted({entry["variant"] for entry in selected})
        for method in methods:
            for variant in variants:
                points = []
                for entry in selected:
                    if entry["variant"] != variant:
                        continue
                    trace = manifest.parent / entry["file"]
                    if not trace.is_file():
                        raise FileNotFoundError(trace)
                    method_name = method.replace("/", "_")
                    stem = f"{experiment}_{method_name}_slots{slots}_{trace.stem}"
                    points.append(
                        dict(
                            entry,
                            trace=str(trace),
                            output=str(results / "runs" / (stem + ".json")),
                            timeout_s=TIMEOUT,
                            slo=slo(entry["cap"]),
                        )
                    )
                curves.append(
                    dict(
                        block=block,
                        experiment=experiment,
                        method=method,
                        mode="ours" if overrides is not None else method,
                        slots=slots,
                        k=points[0]["k"],
                        variant=variant,
                        overrides=(overrides or {}).get(method, {}),
                        points=points,
                    )
                )

    add(
        2,
        "E1a",
        "T1",
        ("no_lora", "off", "shared_a_storage", "shared_a_dense", "shared_a_aug"),
    )
    add(
        2,
        "E1b",
        "T2",
        ("off", "shared_a_storage", "shared_a_dense", "shared_a_aug"),
        slots=256,
    )
    for slots in (16, 32, 64, 128, 256):
        add(2, "E2", "T3", ("off", "shared_a_storage", "shared_a_aug"), slots=slots)
    for experiment, group in (("E3a", "T4"), ("E3b", "T5"), ("E3c", "T6")):
        add(3, experiment, group, COMPOSITES)
    add(3, "E4a", "T7", COMPOSITES, variant_prefix="k_sweep")
    add(3, "E4b", "T7", COMPOSITES, variant_prefix="skew_sweep")
    add(4, "E5_long", "T5", ABLATIONS, rate=knee_long, overrides=ABLATIONS)
    add(4, "E5_short", "T6", ABLATIONS, rate=knee_short, overrides=ABLATIONS)
    for seed in range(3):
        for experiment, group, rate, methods in (
            ("E6a", "T1", 5.0, ("off", "shared_a_aug")),
            ("E6b", "T4", 4.5, COMPOSITES),
            ("E6c", "T5", 3.0, COMPOSITES),
            ("E6d", "T6", 26.0, COMPOSITES),
        ):
            add(4, experiment, group, methods, seed=seed, rate=rate)
    return curves


def print_plan(curves, results):
    counters = Counter()
    counters[1] = 4 * 11 * 2
    counters[5] = 6
    print(f"Block 1: {counters[1]} cells -> {results / 'block1_exec_l2cold.csv'}")
    for curve in curves:
        for point in curve["points"]:
            counters[curve["block"]] += 1
            print(
                f"B{curve['block']} {curve['experiment']} {curve['method']} "
                f"slots={curve['slots']} {point['trace']} -> "
                f"{point['output']} SLO={point['slo']} timeout={TIMEOUT}s"
            )
    print(f"Block 4 E7: summarize measured overhead -> {results / 'overhead.json'}")
    print(f"Block 5: {counters[5]} figures and PAPER_EVAL_REPORT.md")
    print(
        f"Counts by block: {dict(sorted(counters.items()))}; "
        f"total={sum(counters.values())}"
    )
    print("Resume skips saved point JSON; native methods use one subprocess per point.")
    print(
        "E5 uses the specified knee rates. "
        "Set --knee-long/--knee-short after inspecting E3."
    )


def stop_process(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run_curve(curve, model, pool, work, resume):
    pending = []
    for point in curve["points"]:
        output = Path(point["output"])
        if not resume:
            output.unlink(missing_ok=True)
        if not output.exists():
            pending.append(point)
    native = curve["mode"] in {"off", "no_lora", "vllm_concat"}
    spec = work / "curve.json"
    while pending:
        attempt = pending[:1] if native else pending
        atomic_json(spec, dict(curve, points=attempt))
        process = subprocess.Popen(
            [
                sys.executable,
                str(HERE / "run_curve.py"),
                "--curve",
                str(spec),
                "--model",
                model,
                "--pool",
                str(pool),
            ],
            start_new_session=True,
        )
        try:
            for point in attempt:
                output = Path(point["output"])
                deadline = time.monotonic() + TIMEOUT
                while (
                    not output.exists()
                    and process.poll() is None
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.10)
                if not output.exists():
                    status = "TIMEOUT" if process.poll() is None else "ERROR"
                    atomic_json(
                        output,
                        dict(
                            status=status,
                            point=point,
                            curve={k: v for k, v in curve.items() if k != "points"},
                            error=f"Point was not saved (exit={process.poll()})",
                        ),
                    )
                pending.pop(0)
                if json.loads(output.read_text())["status"] != "OK":
                    break
        finally:
            stop_process(process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run-plan", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument(
        "--manifest", type=Path, default=HERE / "traces/trace_manifest.json"
    )
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--knee-long", type=float, default=3.0)
    parser.add_argument("--knee-short", type=float, default=26.0)
    parser.add_argument(
        "--blocks", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6))
    )
    parser.add_argument("--allow-length-only", action="store_true")
    args = parser.parse_args()
    args.results = args.results.resolve()
    curves = plan(
        args.manifest.resolve(), args.results, args.knee_long, args.knee_short
    )
    if args.dry_run_plan:
        print_plan(curves, args.results)
        return
    source = json.loads(args.manifest.read_text())["source"]["kind"]
    if source != "provided" and not (
        source == "provided_lengths_synthetic_tokens" and args.allow_length_only
    ):
        parser.error(
            "Generate traces from the original tokenized file with --require-real"
        )
    args.results.mkdir(parents=True, exist_ok=True)
    if set(args.blocks) & {1, 2, 3, 4}:
        ensure_pool(args.pool, args.model)
    benchmark = args.results / "block1_exec_l2cold.csv"
    if 1 in args.blocks and not (args.resume and benchmark.is_file()):
        subprocess.run(
            [
                sys.executable,
                str(HERE / "bench_exec_l2cold.py"),
                "--model",
                args.model,
                "--pool",
                str(args.pool),
                "--output",
                str(benchmark),
            ],
            check=True,
        )
    for curve in curves:
        if curve["block"] in args.blocks:
            run_curve(curve, args.model, args.pool, args.results, args.resume)
    if 4 in args.blocks:
        rows = [
            json.loads(p.read_text())
            for p in sorted((args.results / "runs").glob("*.json"))
        ]
        fields = ("scheduler_ctrl_ms", "prep_exposed_wait_ms", "gpu_step_exec_ms")
        atomic_json(
            args.results / "overhead.json",
            [
                dict(
                    point=r["point"]["file"],
                    method=r["curve"]["method"],
                    **{field: r[field] for field in fields if field in r},
                )
                for r in rows
                if r["status"] == "OK"
            ],
        )
    if 5 in args.blocks:
        subprocess.run(
            [sys.executable, str(HERE / "plot_all.py"), "--results", str(args.results)],
            check=True,
        )


if __name__ == "__main__":
    main()
