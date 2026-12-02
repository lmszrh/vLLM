#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Render the six paper figures with a common style and single-axis panels."""

import argparse
import csv
import json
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
LABELS = {
    "no_lora": "Base (No LoRA)",
    "off": "vLLM (Native)",
    "native_indep_a": "vLLM (Native)",
    "shared_a_storage": "Shared-A (Storage)",
    "shared_a_dense": "Shared-A (Dense)",
    "shared_a_aug": "Shared-A (Aug)",
    "vllm_concat": "vLLM-Concat",
    "dymerge_lag": "DyMerge-LAG",
    "cpu_full": "Asym-CPU",
    "gpu_full": "Asym-GPU",
    "ours": "Asym (Ours)",
    "ours_full": "Asym (Ours)",
    "w/o_async_prep": "-Async",
    "w/o_ephemeral_bypass": "-Ephemeral",
    "eviction_lru": "LRU",
    "force_cpu_merge": "Force-CPU",
    "force_gpu_merge": "Force-GPU",
}
ABLATION = (
    "ours_full", "w/o_async_prep", "w/o_ephemeral_bypass",
    "eviction_lru", "force_cpu_merge", "force_gpu_merge",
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
                        h2d_b_bytes=10**9 * (i + 1),
                        wall_s=1.0,
                    )
                )

    for exp in ("E1a", "E1b", "E2"):
        add(
            exp,
            ("off", "shared_a_storage", "shared_a_dense", "shared_a_aug"),
            (16, 32, 64, 128, 256) if exp == "E2" else (2, 4, 6),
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
        {
            "font.family": "STIXGeneral", "font.size": 8,
            "axes.spines.top": False, "axes.spines.right": False,
            "axes.linewidth": 0.6, "xtick.labelsize": 7, "ytick.labelsize": 7,
            "pdf.fonttype": 42,
        }
    )
    complete = [r for r in rows if r["status"] == "OK"]

    def setup(n, rows=1):
        fig, axes = plt.subplots(
            rows, n, figsize=(3.4 if n == 1 else 7.0, 1.95 * rows), squeeze=False
        )
        return fig, list(axes.flat)

    def save(fig, axes, index):
        handles = {}
        for i, ax in enumerate(axes):
            ax.grid(axis="y", color=".90", linewidth=0.5)
            ax.set_axisbelow(True)
            if len(axes) > 1:
                title = ax.get_title()
                ax.set_title("")
                ax.set_title(f"({chr(97 + i)}) {title}", loc="left")
            h, labels = ax.get_legend_handles_labels()
            handles.update(zip(labels, h, strict=True))
        top = 1
        if handles:
            ncol = min(4, len(handles))
            legend = fig.legend(
                handles.values(), handles.keys(), ncol=ncol, loc="upper center",
                bbox_to_anchor=(0.5, 1), fontsize=7, frameon=False,
                columnspacing=1.2, handletextpad=0.4, borderaxespad=0,
            )
            fig.canvas.draw()
            top = legend.get_window_extent().y0 / fig.bbox.height
        fig.tight_layout(rect=(0, 0.035 if is_dummy else 0, 1, top), pad=0.55)
        if is_dummy:
            fig.text(0.5, 0.01, "SYNTHETIC LAYOUT CHECK", ha="center", color=".4")
        fig.savefig(output / FILES[index], dpi=300)
        fig.savefig(output / Path(FILES[index]).with_suffix(".pdf"))
        plt.close(fig)

    def line(ax, series):
        for method, points in sorted(series.items()):
            if not points:
                continue
            color, marker = STYLE[method]
            x, y = zip(*sorted(points), strict=True)
            ax.plot(x, y, label=LABELS.get(method, method), marker=marker, color=color, markersize=3, linewidth=1.0)

    fig, axes = setup(2)
    for ax, active in zip(axes, (1, 32), strict=True):
        points = defaultdict(list)
        for r in baseline:
            if r["active_target"] == active:
                points[r["method"]].append((r["m"], r["estimated_exec_ms"]))
        line(ax, points)
        ax.set(
            xscale="log",
            yscale="log",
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

    slots = (16, 32, 64, 128, 256)
    fig, axes = setup(3, rows=2)
    for i, (exp, title) in enumerate((
        ("E1a", "64 resident adapters"), ("E1b", "256 adapters"), ("E2", "Slot capacity"),
    )):
        x = (
            (lambda r: slots.index(r["curve"]["slots"])) if exp == "E2"
            else (lambda r: r["point"]["rps"])
        )
        for ax, metric, ylabel in (
            (axes[i], "ttft_ms_p95", "P95 TTFT (ms)"),
            (axes[i + 3], "strict_slo_goodput", "Strict SLO goodput (req/s)"),
        ):
            curve_panel(ax, exp, x, metric, "GPU slots" if exp == "E2" else "Offered RPS", ylabel)
            ax.set_title(title)
            if exp == "E2":
                ax.set_xticks(range(len(slots)), slots)
        axes[i].axhline(2000, color=".45", ls="--", lw=0.8,
                        label="Strict TTFT SLO")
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
    for i, exp in enumerate(("E3a", "E3b", "E3c")):
        if i < 2:
            axes[i].set(yscale="log", ylim=(100, 100000))
        if any(r["curve"]["experiment"] == exp and r["status"] in {"OOM", "REUSED_OOM"} for r in rows):
            axes[i].text(0.96 if i == 1 else 0.04, 0.66 if i == 1 else 0.94,
                         "vLLM-Concat: OOM",
                         transform=axes[i].transAxes, ha="right" if i == 1 else "left",
                         va="top", color="#955c00", fontsize=7,
                         bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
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
        ax.set_title(f"{fixed}={setting:g}")
        if field == "k":
            ax.set_xticks((1, 2, 3, 4, 8))
            if any(
                r["curve"]["experiment"] == exp and r["point"][fixed] == setting
                and r["point"]["k"] == 8 and r["status"] in {"OOM", "REUSED_OOM"}
                for r in rows
            ):
                ax.text(8, 0.49, "vLLM-Concat: OOM", transform=ax.get_xaxis_transform(),
                        ha="right", va="top", fontsize=7, color="#955c00",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    save(fig, axes, 3)

    fig, axes = setup(2, rows=2)
    for col, (exp, title) in enumerate((("E5_long", "Long requests"), ("E5_short", "Short bursts"))):
        measured = {r["curve"]["method"]: r for r in complete if r["curve"]["experiment"] == exp}
        methods = [m for m in ABLATION if m in measured]
        for row, (field, ylabel, scale) in enumerate((
            ("ttft_ms_p95", "P95 TTFT (ms)", 1),
            ("h2d_b_bytes", "B H2D (GB)", 1e9),
        )):
            ax = axes[row * 2 + col]
            bars = ax.bar(
                range(len(methods)), [measured[m][field] / scale for m in methods],
                width=0.32, color=[STYLE["ours"][0] if m == "ours_full" else "#aab4bf" for m in methods],
            )
            ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=6.5)
            ax.margins(y=0.19)
            ax.set_xticks(range(len(methods)), [LABELS[m] for m in methods], rotation=23, ha="right")
            ax.set(title=title, ylabel=ylabel, ylim=(0, ax.get_ylim()[1]))
    save(fig, axes, 4)

    overhead = [r for r in complete if all(key in r for key in (*OVERHEAD, "wall_s"))]
    method_order = ("dymerge_lag", "cpu_full", "gpu_full", "ours_full", "w/o_async_prep")
    samples = defaultdict(list)
    for r in overhead:
        exp, method = r["curve"]["experiment"], r["curve"]["method"]
        if (exp == "E3c" and r["point"]["rps"] == 20 and method in method_order[:3]) or (
            exp == "E5_short" and method in method_order[3:]
        ):
            samples[method].append(r)
    fig, axes = setup(1)
    ax = axes[0]
    methods = [m for m in method_order if samples[m]]
    for i, (field, label, color) in enumerate(zip(
        OVERHEAD[:2], ("Scheduler", "Exposed prep wait"), ("#4c78a8", "#d55e00"), strict=True
    )):
        ax.bar(
            [x + (i - 0.5) * 0.19 for x in range(len(methods))],
            [100 * statistics.mean(r[field] / (1000 * r["wall_s"]) for r in samples[m]) for m in methods],
            width=0.18, label=label, color=color,
        )
    ax.set_xticks(range(len(methods)), [LABELS[m] for m in methods], rotation=18, ha="right")
    ax.set(ylabel="Share of wall time (%)", ylim=(0, max(10, ax.get_ylim()[1])))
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
                f"| {curve['experiment']} | {LABELS.get(curve['method'], curve['method'])} | {point['rps']:g} | "
                f"{r['status']} | "
                + (" | ".join(f"{r[k]:.2f}" for k in ("ttft_ms_p95", "strict_slo_goodput"))
                   if r["status"] == "OK" else "— | —")
                + " |"
            )
        summary.extend((
            "", "## Measured overhead", "",
            "Shares use elapsed point wall time as the denominator. Timer categories "
            "can overlap and need not sum to 100%.",
            "",
            "| Experiment | Method | Trace | Slots | Wall (ms) | Scheduler (ms) | "
            "Exposed prep wait (ms) | GPU step (ms) | Scheduler (%) | Exposed prep wait (%) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ))
        for r in overhead:
            c, p = r["curve"], r["point"]
            wall = 1000 * r["wall_s"]
            scheduler, prep, execution = (r[field] for field in OVERHEAD)
            summary.append(
                f"| {c['experiment']} | {LABELS[c['method']]} | {p['file']} | {c['slots']} | "
                f"{wall:.6f} | {scheduler:.6f} | {prep:.6f} | {execution:.6f} | "
                f"{100 * scheduler / wall:.6f} | {100 * prep / wall:.6f} |"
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
