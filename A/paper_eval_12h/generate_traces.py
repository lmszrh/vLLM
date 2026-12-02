#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Generate deterministic open-loop workloads from tokenized requests."""

import argparse
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
SPECS = {
    "T1_single_res64_full": (240, 0, 1, 0.0, 64, (2.0, 3.0, 4.0, 5.0, 6.0)),
    "T2_single_vram256_full": (240, 0, 1, 0.0, 256, (1.5, 2.5, 3.5, 4.5, 5.5)),
    "T3_single_slot_scale": (300, 64, 1, 0.8, 256, (10.0,)),
    "T4_comp_k3_zipf12_full": (240, 0, 3, 1.2, 256, (1.5, 2.5, 3.5, 4.5, 5.5)),
    "T5_comp_k8_unif_full": (200, 0, 8, 0.0, 256, (1.0, 2.0, 3.0, 4.0, 5.0)),
    "T6_comp_k8_burst_cap32": (500, 32, 8, 1.5, 256, (8.0, 14.0, 20.0, 26.0, 32.0)),
}


def synthetic_source():
    rng = random.Random(224)
    for i in range(1000):
        length = 48 + (i % 101) * 3
        output = 224 + (i % 200) - 100 + (i % 2)
        yield {
            "prompt_token_ids": rng.choices(range(256, 8000), k=length),
            "output_tokens": output,
            "max_tokens": output,
        }


def stratified(source, count, rng):
    ordered = sorted(range(len(source)), key=lambda i: source[i]["output_tokens"])
    bins = [
        ordered[len(ordered) * i // 10 : len(ordered) * (i + 1) // 10]
        for i in range(10)
    ]
    chosen = [rng.sample(bucket, count // 10) for bucket in bins]
    target = round(statistics.mean(row["output_tokens"] for row in source) * count)
    values = [row["output_tokens"] for row in source]
    delta = target - sum(values[i] for sample in chosen for i in sample)
    # Swap within strata to match the population mean to integer-token precision
    # where attainable without replacement.
    while delta:
        best = None
        for sample, bucket in zip(chosen, bins, strict=True):
            selected = set(sample)
            for replacement in bucket:
                if replacement in selected:
                    continue
                for position, original in enumerate(sample):
                    change = values[replacement] - values[original]
                    error = abs(delta - change)
                    if error < abs(delta) and (best is None or error < best[0]):
                        best = error, sample, position, replacement, change
                if best is not None and best[0] == 0:
                    break
            if best is not None and best[0] == 0:
                break
        if best is None:
            break
        _, sample, position, replacement, change = best
        sample[position] = replacement
        delta -= change
    ids = [i for sample in chosen for i in sample]
    assert len(set(ids)) == count
    assert abs(delta) <= 1, f"Cannot match source token total for N={count}: {delta}"
    rng.shuffle(ids)
    return ids


def adapter_mapping(rng, k, skew, maximum):
    from vllm.lora.request import LoRARequest

    atoms = list(range(1, maximum + 1))
    weights = [i**-skew for i in atoms]
    selected = []
    for _ in range(k):
        index = rng.choices(range(len(atoms)), weights)[0]
        selected.append(atoms.pop(index))
        weights.pop(index)
    if k == 1:
        return {"lora_int_id": selected[0], "atoms": selected}
    recipe = LoRARequest(
        "trace",
        10001,
        "unused",
        composite_lora_ids=tuple(selected),
        composite_weights=(1 / k,) * k,
    )
    key = recipe.canonical_combo_key()
    digest = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).digest()
    identifier = 10001 + int.from_bytes(digest[:7], "big")
    return {
        "lora_int_id": identifier,
        "atoms": sorted(selected),
        "weights": [1 / k] * k,
    }


def variants():
    for group, spec in SPECS.items():
        yield group, "", spec
    for k in (1, 2, 3, 4, 8):
        for skew in (0.0, 1.5):
            yield (
                "T7_comp_sweep_grid",
                f"k_sweep_k{k}_s{skew:g}",
                (240, 0, k, skew, 256, (4.0,)),
            )
    for skew in (0.0, 0.8, 1.2, 1.5, 2.0):
        for k in (3, 8):
            yield (
                "T7_comp_sweep_grid",
                f"skew_sweep_s{skew:g}_k{k}",
                (240, 0, k, skew, 256, (4.0,)),
            )


def p95(values):
    return statistics.quantiles(values, n=100, method="inclusive")[94]


def generate(source, provenance, out, *, t6_only=False):
    assert len(source) >= 500
    for row in source:
        assert isinstance(row["output_tokens"], int) and row["output_tokens"] > 0
        assert isinstance(row["max_tokens"], int) and row["max_tokens"] > 0
        assert row["prompt_token_ids"] and all(
            isinstance(x, int) and x >= 0 for x in row["prompt_token_ids"]
        )
    out.mkdir(parents=True, exist_ok=True)
    points = []
    combos = {}
    for group, variant, (n, cap, k, skew, maximum, rates) in variants():
        if t6_only and not group.startswith("T6_"):
            continue
        in_cap = 128 if group.startswith("T6_") else None
        for seed in range(3):
            ids = stratified(source, n, random.Random(seed))
            adapters = random.Random(f"{group}/{variant}/{seed}")
            rows = []
            for i in ids:
                src = source[i]
                mapping = adapter_mapping(adapters, k, skew, maximum)
                atoms = mapping["atoms"]
                assert len(set(atoms)) == k and all(1 <= a <= maximum for a in atoms)
                if k > 1:
                    identifier = mapping["lora_int_id"]
                    assert identifier >= 10001
                    combo = tuple(atoms)
                    assert combos.setdefault(identifier, combo) == combo
                rows.append(
                    dict(
                        mapping,
                        source_index=i,
                        prompt_token_ids=src["prompt_token_ids"][:in_cap],
                        output_tokens=min(src["output_tokens"], cap)
                        if cap
                        else src["output_tokens"],
                        max_tokens=min(src["output_tokens"], cap)
                        if cap
                        else src["max_tokens"],
                    )
                )
            input_lengths = [len(r["prompt_token_ids"]) for r in rows]
            output_lengths = [r["output_tokens"] for r in rows]
            for rate in rates:
                arrivals = random.Random(f"arrival/{group}/{variant}/{seed}/{rate}")
                offset = 0.0
                prefix = f"{group}_{variant}" if variant else group
                name = f"{prefix}_seed{seed}_rps{rate:g}.jsonl"
                with (out / name).open("w") as file:
                    for row in rows:
                        offset += arrivals.expovariate(rate)
                        file.write(
                            json.dumps(
                                dict(row, arrival_offset_s=offset),
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                points.append(
                    dict(
                        group=group,
                        variant=variant,
                        count=n,
                        cap=cap,
                        k=k,
                        skew=skew,
                        seed=seed,
                        rps=rate,
                        file=name,
                        input_mean=statistics.mean(input_lengths),
                        input_p95=p95(input_lengths),
                        output_mean=statistics.mean(output_lengths),
                        output_p95=p95(output_lengths),
                        unique_atoms=len({a for row in rows for a in row["atoms"]}),
                        unique_combos=len(
                            {row["lora_int_id"] for row in rows if k > 1}
                        ),
                        arrival_window_s=offset,
                    )
                )
    if t6_only:
        manifest = json.loads((out / "trace_manifest.json").read_text())
        assert manifest["source"] == provenance
        old_points = manifest["points"]
        position = next(i for i, p in enumerate(old_points) if p["group"].startswith("T6_"))
        old_t6 = [p for p in old_points if p["group"].startswith("T6_")]
        new_files = {p["file"] for p in points}
        for point in old_t6:
            if point["file"] not in new_files:
                (out / point["file"]).unlink()
        unchanged = [p for p in old_points if not p["group"].startswith("T6_")]
        points = unchanged[:position] + points + unchanged[position:]
    assert len(points) == 138
    (out / "trace_manifest.json").write_text(
        json.dumps(
            {
                "source": provenance,
                "source_rows": len(source),
                "source_output_mean": statistics.mean(
                    row["output_tokens"] for row in source
                ),
                "points": points,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"{len(points)} traces generated from {provenance}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "trace/trace.jsonl")
    parser.add_argument("--out", type=Path, default=HERE / "traces")
    parser.add_argument("--require-real", action="store_true")
    parser.add_argument(
        "--allow-length-only",
        action="store_true",
        help="Generate deterministic tokens for a length-only source",
    )
    parser.add_argument("--t6-only", action="store_true")
    args = parser.parse_args()
    if args.require_real and args.allow_length_only:
        parser.error("Choose either original token IDs or length-only input")
    if args.source.is_file():
        raw = args.source.read_bytes()
        source = [json.loads(line) for line in raw.splitlines() if line.strip()]
        provenance = {
            "kind": "provided",
            "path": str(args.source),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        if any("prompt_token_ids" not in row for row in source):
            if not args.allow_length_only:
                parser.error(
                    "Source lacks prompt_token_ids. Use --allow-length-only explicitly."
                )
            if any("prompt_token_ids" in row for row in source):
                parser.error("Mixed length-only and tokenized rows are unsupported")
            for index, row in enumerate(source):
                length = row.get("input_tokens")
                if type(length) is not int or length <= 0:
                    parser.error(f"Invalid input_tokens on row {index + 1}")
                row["prompt_token_ids"] = random.Random(
                    f"length-only/224/{index}"
                ).choices(range(256, 8000), k=length)
                row.setdefault("max_tokens", row["output_tokens"])
            provenance.update(kind="provided_lengths_synthetic_tokens", token_seed=224)
    elif args.require_real or args.source != ROOT / "trace/trace.jsonl":
        parser.error(f"Missing tokenized request trace: {args.source}")
    else:
        source = list(synthetic_source())
        provenance = {"kind": "synthetic_cpu_fixture", "seed": 224}
    generate(source, provenance, args.out, t6_only=args.t6_only)


if __name__ == "__main__":
    main()
