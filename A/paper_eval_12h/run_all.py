#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Plan, run and resume the five Asym paper evaluation blocks."""

import argparse
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

from common import (
    DEFAULT_MODEL,
    HERE,
    TIMEOUT,
    atomic_json,
    resolve_adapter_pool,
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
                        prewarm_adapters=64 if group == "T1" else 0,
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
    previous = {}
    probe = None
    for curve in curves:
        for point in curve["points"]:
            experiment = curve["experiment"]
            method = curve["method"]
            if experiment in {"E1a", "E3a", "E3b", "E3c"}:
                previous[method, point["file"]] = point["output"]
            if experiment.startswith("E6") and point["seed"] == 0:
                point["reuse_result"] = previous[method, point["file"]]
            elif method == "vllm_concat" and point["k"] == 8:
                if probe is None:
                    assert experiment == "E3b"
                    probe = point["output"]
                    point["oom_probe"] = True
                else:
                    point["reuse_oom"] = probe
    return curves


def print_plan(curves, results, blocks=None):
    counters = Counter()
    blocks = set(range(1, 6)) if blocks is None else set(blocks)
    aliases = Counter()
    if 1 in blocks:
        counters[1] = 4 * 11 * 2
        print(f"Block 1: {counters[1]} cells -> {results / 'block1_exec_l2cold.csv'}")
    if 5 in blocks:
        counters[5] = 6
    for curve in curves:
        if curve["block"] not in blocks:
            continue
        for point in curve["points"]:
            alias = next(
                (key for key in ("reuse_result", "reuse_oom") if key in point), None
            )
            if alias:
                aliases[alias] += 1
            else:
                counters[curve["block"]] += 1
            print(
                f"B{curve['block']} {curve['experiment']} {curve['method']} "
                f"slots={curve['slots']} {point['trace']} -> "
                f"{point['output']} SLO={point['slo']} timeout={TIMEOUT}s"
                + (f" {alias}={point[alias]}" if alias else "")
                + (
                    f" prewarm={curve.get('prewarm_adapters', 0)}"
                    if curve.get("prewarm_adapters")
                    else ""
                )
                + (
                    f" multiprocessing={curve['multiprocessing']}"
                    if "multiprocessing" in curve
                    else ""
                )
            )
    if 4 in blocks:
        print(f"Block 4 E7: summarize measured overhead -> {results / 'overhead.json'}")
    if 5 in blocks:
        print(f"Block 5: {counters[5]} figures and PAPER_EVAL_REPORT.md")
    print(f"Derived results without execution: {dict(sorted(aliases.items()))}")
    print(f"Open-loop executions: {sum(counters[b] for b in (2, 3, 4))}")
    print(
        f"Counts by block: {dict(sorted(counters.items()))}; "
        f"total={sum(counters.values())}"
    )
    if any(curve.get("canary") for curve in curves):
        print("Canary: two points per engine; 600s total after adapter preparation.")
    else:
        print("Resume skips saved JSON. Native methods use one subprocess per point.")
    print(
        "E5 uses the specified knee rates. "
        "Set --knee-long/--knee-short after inspecting E3."
    )


def stop_process(process):
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(5)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


class Supervisor:
    def __init__(self, results):
        self.results = results
        self.failures = 0
        self.canary_pids = {}
        self.canary_deadline = None

    def record(self, curve, point, result):
        status = result["status"]
        alert = None
        if status == "OK":
            if not result.get("cuda_graph_verified"):
                alert = "CUDA Graph replay not verified"
            elif result.get("completed") != point["count"]:
                alert = "Completed request count differs from N"
            elif result.get("total_output_tokens") != expected_tokens(point["trace"]):
                alert = "Output token count differs from the workload budget"
            else:
                uploaded = result.get("h2d_b_bytes")
                slot_bytes = result.get("b_slot_bytes")
                factor = (
                    point["k"] + 1
                    if curve["mode"] in {"gpu_full", "ours"}
                    else (point["k"] if curve["mode"] == "dymerge_lag" else 1)
                )
                if (
                    uploaded is None
                    or slot_bytes is None
                    or uploaded < 0
                    or slot_bytes < 0
                ):
                    alert = "H2D counters are missing or invalid"
                else:
                    attempts = point["count"] * factor * 3
                    limit = (
                        0 if curve.get("prewarm_adapters") else attempts * slot_bytes
                    )
                    if uploaded > limit:
                        alert = f"B H2D over budget ({uploaded} > {limit} bytes)"
            if alert is None and curve.get("canary"):
                pid = result.get("runner_pid")
                key = (curve["method"], curve["multiprocessing"])
                previous = self.canary_pids.setdefault(key, pid)
                if pid is None or pid != previous:
                    alert = "Canary did not reuse a single engine process"
            self.failures = 0
        elif status == "OOM" and point.get("oom_probe"):
            self.failures = 0
        elif status not in {"TIMEOUT", "REUSED_OOM", "SKIPPED_PROBE_SUCCEEDED"}:
            self.failures += 1
            if self.failures >= 2:
                alert = "Two consecutive unexpected failures"

        label = f"{curve['experiment']} {curve['method']} {point['file']}"
        with (self.results / "progress.log").open("a") as log:
            log.write(
                f"{status} {label} completed={result.get('completed', '-')} "
                f"h2d={result.get('h2d_b_bytes', '-')} "
                f"graph={result.get('cuda_graph_verified', '-')} "
                f"{alert or ''}\n"
            )
        if alert:
            self.stop(f"{label}: {alert}")

    def stop(self, message):
        (self.results / "STOP_ALERT.txt").write_text(message + "\n")
        raise SystemExit(message)


@lru_cache(maxsize=256)
def expected_tokens(trace):
    with Path(trace).open() as file:
        return sum(json.loads(line)["max_tokens"] for line in file if line.strip())


def reuse_point(point, descriptor):
    source = Path(point.get("reuse_result") or point["reuse_oom"])
    if not source.is_file():
        raise ValueError(f"Run the source point before reusing it: {source}")
    result = json.loads(source.read_text())
    if "reuse_result" in point:
        expected_oom = result["status"] == "OOM" and result["point"].get("oom_probe")
        result.update(curve=descriptor, point=point, reused_from=str(source))
        if expected_oom:
            result["status"] = "REUSED_OOM"
        return result
    source_status = result["status"]
    if not result["point"].get("oom_probe") or source_status not in {"OOM", "OK"}:
        raise ValueError(f"OOM probe must complete or report OOM: {source}")
    return dict(
        status="REUSED_OOM" if source_status == "OOM" else "SKIPPED_PROBE_SUCCEEDED",
        point=point,
        curve=descriptor,
        reused_from=str(source),
        measured_status=source_status,
    )


def run_curve(curve, model, pool, work, resume, supervisor):
    pending = []
    derived = []
    descriptor = {k: v for k, v in curve.items() if k != "points"}
    if resume and curve.get("canary"):
        saved = [Path(point["output"]) for point in curve["points"]]
        if not all(path.is_file() for path in saved):
            resume = False  # Both points must share an engine for this check.
    for point in curve["points"]:
        output = Path(point["output"])
        if not resume:
            output.unlink(missing_ok=True)
        if "reuse_result" in point or "reuse_oom" in point:
            derived.append(point)
        elif output.exists():
            supervisor.record(curve, point, json.loads(output.read_text()))
        else:
            pending.append(point)
    native = curve["mode"] in {"off", "no_lora", "vllm_concat"} and not curve.get(
        "canary"
    )
    spec = work / "curve.json"
    while pending:
        if (
            supervisor.canary_deadline is not None
            and time.monotonic() >= supervisor.canary_deadline
        ):
            supervisor.stop("Canary exceeded its 600-second budget")
        attempt = pending[:1] if native else pending.copy()
        atomic_json(spec, dict(curve, points=attempt))
        env = dict(os.environ)
        if "multiprocessing" in curve:
            env["VLLM_ENABLE_V1_MULTIPROCESSING"] = str(curve["multiprocessing"])
        log_path = Path(attempt[0]["output"]).with_suffix(".worker.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w") as log:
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
                env=env,
                start_new_session=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        current = None
        try:
            for point in attempt:
                current = output = Path(point["output"])
                deadline = time.monotonic() + point["timeout_s"]
                if supervisor.canary_deadline is not None:
                    deadline = min(deadline, supervisor.canary_deadline)
                while (
                    not output.exists()
                    and process.poll() is None
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.10)
                if not output.exists():
                    status = "TIMEOUT" if process.poll() is None else "ERROR"
                    stop_process(process)
                    if not output.exists():
                        atomic_json(
                            output,
                            dict(
                                status=status,
                                point=point,
                                curve=descriptor,
                                error=f"Point was not saved (exit={process.poll()})",
                            ),
                        )
                pending.pop(0)
                result = json.loads(output.read_text())
                result["worker_log"] = str(log_path)
                if point.get("oom_probe") and result["status"] == "ERROR":
                    diagnostic = log_path.read_text(errors="replace").lower()
                    if (
                        "cuda out of memory" in diagnostic
                        or "torch.outofmemoryerror" in diagnostic
                    ):
                        result.update(status="OOM", oom_evidence=str(log_path))
                atomic_json(output, result)
                supervisor.record(curve, point, result)
                if (
                    supervisor.canary_deadline is not None
                    and time.monotonic() >= supervisor.canary_deadline
                    and (result["status"] != "OK" or pending)
                ):
                    supervisor.stop("Canary exceeded its 600-second budget")
                if result["status"] != "OK":
                    break
        finally:
            stop_process(process)
            if current is not None and curve["mode"] == "vllm_concat":
                temporary = current.with_suffix(".concat_pool")
                if temporary.exists():
                    shutil.rmtree(temporary)

    for point in derived:
        output = Path(point["output"])
        result = reuse_point(point, descriptor)
        atomic_json(output, result)
        supervisor.record(curve, point, result)


def canary_plan(manifest, results):
    index = json.loads(manifest.read_text())["points"]
    output_dir = results / "canary"
    output_dir.mkdir(parents=True, exist_ok=True)
    curves = []
    for group, methods in (
        ("T1", ("off", "shared_a_dense", "shared_a_aug")),
        ("T4", ("dymerge_lag", "cpu_full", "gpu_full", "ours")),
    ):
        entry = next(
            p for p in index if p["group"].startswith(group) and p["seed"] == 0
        )
        with (manifest.parent / entry["file"]).open() as file:
            rows = [json.loads(line) for line in file]
        long_rows = [row for row in rows if len(row["prompt_token_ids"]) >= 512]
        assert len(long_rows) >= 2, (
            "Canary requires two prompts with at least 512 tokens"
        )
        long_ids = {row["source_index"] for row in long_rows[:2]}
        chosen = (
            long_rows[:2]
            + [row for row in rows if row["source_index"] not in long_ids][:14]
        )
        assert len(chosen) == 16
        for multiprocessing in (0, 1):
            for method in methods:
                points = []
                for rate in (8, 16):
                    stem = f"{group}_rps{rate}"
                    trace = output_dir / f"{stem}.jsonl"
                    trace.write_text(
                        "".join(
                            json.dumps(
                                dict(
                                    row,
                                    arrival_offset_s=i / rate,
                                    max_tokens=8,
                                    output_tokens=8,
                                )
                            )
                            + "\n"
                            for i, row in enumerate(chosen)
                        )
                    )
                    points.append(
                        dict(
                            entry,
                            count=16,
                            cap=32,
                            rps=rate,
                            file=trace.name,
                            trace=str(trace),
                            slo=slo(32),
                            timeout_s=TIMEOUT,
                            seed=0,
                            output=str(
                                output_dir / f"{method}_mp{multiprocessing}_{stem}.json"
                            ),
                        )
                    )
                curves.append(
                    dict(
                        block=2,
                        experiment=f"Canary-MP{multiprocessing}",
                        method=method,
                        mode=method,
                        slots=64,
                        k=entry["k"],
                        overrides={},
                        multiprocessing=multiprocessing,
                        canary=True,
                        points=points,
                    )
                )
    return curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run-plan", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--canary", action="store_true")
    parser.add_argument("--profile", choices=("core", "full"), default="full")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--adapter-pool",
        "--pool",
        type=Path,
        help="Existing Shared-A pool with all 256 adapters",
    )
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
    blocks = {2} if args.canary else set(args.blocks)
    if args.canary:
        curves = canary_plan(args.manifest.resolve(), args.results)
    else:
        curves = plan(
            args.manifest.resolve(), args.results, args.knee_long, args.knee_short
        )
        if args.profile == "core":
            curves = [
                c
                for c in curves
                if c["experiment"] != "E4b" and not c["experiment"].startswith("E6")
            ]
    curves = [curve for curve in curves if curve["block"] in blocks]
    if args.dry_run_plan:
        print_plan(curves, args.results, blocks)
        return
    source = json.loads(args.manifest.read_text())["source"]["kind"]
    if source != "provided" and not (
        source == "provided_lengths_synthetic_tokens" and args.allow_length_only
    ):
        parser.error(
            "Generate traces from the original tokenized file with --require-real"
        )
    args.results.mkdir(parents=True, exist_ok=True)
    supervisor = Supervisor(args.results)
    if blocks & {1, 2, 3, 4}:
        try:
            pool, _ = resolve_adapter_pool(args.adapter_pool, args.model)
        except ValueError as error:
            parser.error(str(error))
    if args.canary:
        supervisor.canary_deadline = time.monotonic() + 600
    benchmark = args.results / "block1_exec_l2cold.csv"
    if 1 in blocks and not (args.resume and benchmark.is_file()):
        subprocess.run(
            [
                sys.executable,
                str(HERE / "bench_exec_l2cold.py"),
                "--model",
                args.model,
                "--adapter-pool",
                str(pool),
                "--output",
                str(benchmark),
            ],
            check=True,
        )
    for curve in curves:
        run_curve(curve, args.model, pool, args.results, args.resume, supervisor)
    if 4 in blocks:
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
    if 5 in blocks:
        subprocess.run(
            [sys.executable, str(HERE / "plot_all.py"), "--results", str(args.results)],
            check=True,
        )


if __name__ == "__main__":
    main()
