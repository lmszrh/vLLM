#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Render the six paper figures with a common style and single-axis panels."""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from common import HERE

STYLE = {
    "no_lora": ("#555555", "o"),
    "off": ("#000000", "s"),
    "native_indep_a": ("#000000", "s"),
    "shared_a_storage": ("#9467bd", "P"),
    "shared_a_dense": ("#17becf", "D"),
    "shared_a_aug": ("#0072b2", "^"),
    "vllm_concat": ("#e69f00", "v"),
    "dymerge_lag": ("#d55e00", "X"),
    "cpu_full": ("#009e73", "p"),
    "gpu_full": ("#cc79a7", "h"),
    "ours": ("#4c78a8", "*"),
}
ABLATION = (
    "ours_full",
    "w/o_ephemeral_bypass",
    "w/o_async_prep",
    "eviction_lru",
    "force_cpu_merge",
    "force_gpu_merge",
)
FILES = (
    "fig1_exec_l2cold.png",
    "fig2_single_lora_e2e.png",
    "fig3_composite_rps_slo.png",
    "fig4_k_and_skew_scaling.png",
    "fig5_ablation_and_ci.png",
    "fig6_overhead_breakdown.png",
)
OVERHEAD = ("scheduler_ctrl_ms", "prep_exposed_wait_ms", "gpu_step_exec_ms")


def dummy():
    from run_all import COMPOSITES

    baseline = []
    for active in (1, 32):
        for method_index, method in enumerate(
            ("native_indep_a", "shared_a_storage", "shared_a_dense", "shared_a_aug")
        ):
            for m in (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
                baseline.append(
                    dict(
                        method=method,
                        active_target=active,
                        m=m,
                        estimated_exec_ms=(1 + m / 64) * (6 - method_index),
                    )
                )
    rows = []

    def add(exp, methods, xs, **extra):
        for i, method in enumerate(methods):
            for x in xs:
                curve = dict(experiment=exp, method=method, slots=x)
                point = dict(rps=x, k=x, skew=x, seed=0, cap=0)
                point.update(extra)
                rows.append(
                    dict(
                        curve=curve,
                        point=point,
                        status="OK",
                        ttft_ms_p95=(x + 1) * 850 / (i + 1),
                        strict_slo_goodput=x * (0.45 + 0.08 * i),
                        scheduler_ctrl_ms=50 + 4 * i,
                        prep_exposed_wait_ms=120 + 8 * i,
                        gpu_step_exec_ms=300 + 22 * i,
                    )
                )

    for exp in ("E1a", "E1b", "E2"):
        add(
            exp,
            ("off", "shared_a_storage", "shared_a_dense", "shared_a_aug"),
            (2, 4, 6),
        )
    for exp in ("E3a", "E3b", "E3c"):
        add(exp, COMPOSITES, (2, 4, 6))
    for skew in (0.0, 1.5):
        add("E4a", COMPOSITES, (1, 2, 3, 4, 8), skew=skew)
    for k in (3, 8):
        add("E4b", COMPOSITES, (0.0, 0.8, 1.2, 1.5, 2.0), k=k)
    for exp in ("E5_long", "E5_short"):
        add(exp, ABLATION, (3,))
    for seed in range(3):
        for exp in ("E6a", "E6b", "E6c", "E6d"):
            add(exp, COMPOSITES, (1 + seed / 10,), seed=seed)
    return baseline, rows


def load(results):
    benchmark = results / "block1_exec_l2cold.csv"
    with benchmark.open() as file:
        baseline = [
            {
                **r,
                "active_target": int(r["active_target"]),
                "m": int(r["m"]),
                "estimated_exec_ms": float(r["estimated_exec_ms"]),
            }
            for r in csv.DictReader(file)
        ]
    rows = [
        json.loads(p.read_text()) for p in sorted((results / "runs").glob("*.json"))
    ]
    return baseline, rows


def render(baseline, rows, output, is_dummy):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}
    )
    complete = [r for r in rows if r["status"] == "OK"]

    def setup(n, rows=1):
        fig, axes = plt.subplots(
            rows, n, figsize=(3.65 * n, 3.35 * rows), squeeze=False
        )
        return fig, list(axes.flat)

    def save(fig, axes, index):
        handles = {}
        for ax in axes:
            ax.grid(axis="y", color=".90", linewidth=0.5)
            ax.set_axisbelow(True)
            for label, shared_axes in (
                (ax, ax.get_shared_y_axes()),
                (ax, ax.get_shared_x_axes()),
            ):
                assert len(shared_axes.get_siblings(label)) == 1, "Shared or twin axis"
            h, labels = ax.get_legend_handles_labels()
            handles.update(zip(labels, h, strict=True))
        assert len(fig.axes) == len(axes) and handles
        legend = fig.legend(
            handles.values(),
            handles.keys(),
            ncol=min(5, len(handles)),
            loc="upper center",
            fontsize=8,
            frameon=False,
        )
        if is_dummy:
            fig.text(0.5, 0.01, "SYNTHETIC LAYOUT CHECK", ha="center", color=".4")
        fig.tight_layout(
            rect=(0, 0.045 if is_dummy else 0, 1, 1 - 0.77 / fig.get_figheight())
        )
        fig.canvas.draw()
        bounds = legend.get_window_extent()
        assert 0 <= bounds.x0 < bounds.x1 <= fig.bbox.width
        assert 0 <= bounds.y0 < bounds.y1 <= fig.bbox.height
        fig.savefig(output / FILES[index], dpi=300)
        plt.close(fig)

    def line(ax, series):
        for method, points in sorted(series.items()):
            if not points:
                continue
            color, marker = STYLE[method]
            x, y = zip(*sorted(points), strict=True)
            ax.plot(x, y, label=method, marker=marker, color=color, markersize=4)

    fig, axes = setup(2)
    for ax, active in zip(axes, (1, 32), strict=True):
        points = defaultdict(list)
        for r in baseline:
            if r["active_target"] == active:
                points[r["method"]].append((r["m"], r["estimated_exec_ms"]))
        line(ax, points)
        ax.set(
            xscale="log",
            xlabel="Tokens per step",
            ylabel="28-layer estimate (ms)",
            title=f"Up to {active} active adapters",
        )
    save(fig, axes, 0)

    def curve_panel(ax, exp, x_getter, metric, xlabel, ylabel, subset=lambda _: True):
        series = defaultdict(list)
        for r in complete:
            if r["curve"]["experiment"] == exp and subset(r):
                series[r["curve"]["method"]].append((x_getter(r), r[metric]))
        line(ax, series)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=exp)

    fig, axes = setup(3)
    for ax, exp in zip(axes, ("E1a", "E1b", "E2"), strict=True):
        if exp == "E2":
            curve_panel(
                ax,
                exp,
                lambda r: r["curve"]["slots"],
                "ttft_ms_p95",
                "GPU slots",
                "P95 TTFT (ms)",
            )
        else:
            curve_panel(
                ax,
                exp,
                lambda r: r["point"]["rps"],
                "ttft_ms_p95",
                "Offered RPS",
                "P95 TTFT (ms)",
            )
        ax.axhline(
            2000, color=".5", linestyle="--", linewidth=0.8, label="Strict TTFT SLO"
        )
    save(fig, axes, 1)

    fig, axes = setup(3, rows=2)
    for ax, exp in zip(axes[:3], ("E3a", "E3b", "E3c"), strict=True):
        curve_panel(
            ax,
            exp,
            lambda r: r["point"]["rps"],
            "ttft_ms_p95",
            "Offered RPS",
            "P95 TTFT (ms)",
        )
        ax.axhline(
            500 if exp == "E3c" else 2000,
            color=".5",
            linestyle="--",
            linewidth=0.8,
            label="Strict TTFT SLO",
        )
    for ax, exp in zip(axes[3:], ("E3a", "E3b", "E3c"), strict=True):
        curve_panel(
            ax,
            exp,
            lambda r: r["point"]["rps"],
            "strict_slo_goodput",
            "Offered RPS",
            "Strict SLO goodput (req/s)",
        )
    save(fig, axes, 2)

    sweeps = [("E4a", "k", "skew", 0.0), ("E4a", "k", "skew", 1.5)]
    experiments = {row["curve"]["experiment"] for row in rows}
    if "E4b" in experiments:
        sweeps.extend([("E4b", "skew", "k", 3), ("E4b", "skew", "k", 8)])
    fig, axes = setup(len(sweeps))
    for ax, (exp, field, fixed, setting) in zip(axes, sweeps, strict=True):
        curve_panel(
            ax,
            exp,
            lambda r, field=field: r["point"][field],
            "strict_slo_goodput",
            field,
            "SLO goodput (req/s)",
            lambda r, fixed=fixed, setting=setting: r["point"][fixed] == setting,
        )
        ax.set_title(f"{exp} · {fixed}={setting:g}")
    save(fig, axes, 3)

    ablation_panels = ["E5_long", "E5_short"]
    if "E6a" in experiments:
        ablation_panels.extend(("E6a", "E6b", "E6c", "E6d"))
    fig, axes = setup(3, rows=2) if len(ablation_panels) == 6 else setup(2)
    for ax, exp in zip(axes, ablation_panels, strict=True):
        values = defaultdict(list)
        for r in complete:
            if r["curve"]["experiment"] == exp:
                values[r["curve"]["method"]].append(r["ttft_ms_p95"])
        for i, (method, samples) in enumerate(values.items()):
            width = (
                (4.303 * statistics.stdev(samples) / math.sqrt(3))
                if len(samples) == 3
                else 0
            )
            color = STYLE.get(method, STYLE["ours"])[0]
            ax.bar(
                i,
                statistics.mean(samples),
                yerr=width,
                color=color,
                alpha=0.6 + 0.35 * ((i % 3) / 2),
                label=method if method in STYLE else ("ours" if i == 0 else None),
            )
        ax.set_xticks(
            range(len(values)), list(values), rotation=40, ha="right", fontsize=7
        )
        ax.set(title=exp, ylabel="P95 TTFT (ms)")
    save(fig, axes, 4)

    fig, axes = setup(1)
    ax = axes[0]
    values = defaultdict(list)
    for r in complete:
        if r["curve"]["experiment"] == "E3c" and all(key in r for key in OVERHEAD):
            values[r["curve"]["method"]].append(r)
    bottoms = [0.0] * len(values)
    for field, color, label in zip(
        OVERHEAD,
        ("#de8f05", "#cc78bc", "#0173b2"),
        ("Scheduler", "Prep wait", "Execution"),
        strict=True,
    ):
        heights = [statistics.mean(r[field] for r in rs) for rs in values.values()]
        ax.bar(range(len(values)), heights, bottom=bottoms, color=color, label=label)
        bottoms = [a + b for a, b in zip(bottoms, heights, strict=True)]
    ax.set_xticks(range(len(values)), list(values), rotation=30, ha="right")
    ax.set(
        ylabel="Mean per-run wall time (ms)", title="E3c execution and control overhead"
    )
    save(fig, axes, 5)
    if not is_dummy:
        summary = [
            "# Asym paper evaluation",
            "",
            (
                "| Experiment | Method | RPS | Status | P95 TTFT (ms) | "
                "Strict SLO goodput (req/s) |"
            ),
            "|---|---|---:|---|---:|---:|",
        ]
        for r in rows:
            curve, point = r["curve"], r["point"]
            summary.append(
                f"| {curve['experiment']} | {curve['method']} | {point['rps']:g} | "
                f"{r['status']} | {r.get('ttft_ms_p95', 0):.2f} | "
                f"{r.get('strict_slo_goodput', 0):.2f} |"
            )
        (output.parent / "PAPER_EVAL_REPORT.md").write_text("\n".join(summary) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run-dummy", action="store_true")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if args.dry_run_dummy:
        render(*dummy(), HERE / "figures_dryrun", True)
    else:
        render(*load(args.results), args.results / "figures", False)


if __name__ == "__main__":
    main()
