#!/usr/bin/env python3
"""Choose L1 profile cells and paired prompts from the completed L0 matrix."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[4]


# Read per-repeat throughput and source provenance from the canonical L0 outputs.
def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--l0-root", type=Path, default=REPO / "experiments/hierarchical_profile/results/L0_end_to_end/benchmark")
    parser.add_argument("--trace-root", type=Path, default=REPO / "experiments/hierarchical_profile/inputs/prompt_traces")
    parser.add_argument("--output", type=Path, default=REPO / "experiments/hierarchical_profile/results/selected_l1_cases.json")
    args = parser.parse_args()

    # Load the per-cell GPU setting provenance so selected reruns match L0.
    source_rows = read_rows(args.l0_root.parent / "CELL_SOURCES.csv")
    gpu_util = {
        (r["paired_algorithm"].upper(), r["dataset"], int(r["concurrency"]), r["method"].lower(), int(r["k"])):
        float(r["gpu_memory_utilization"])
        for r in source_rows
    }
    selected_sd: list[dict] = []
    selected_ar: dict[tuple[str, int, tuple[str, ...]], dict] = {}

    # For each dataset and algorithm, retain one median-repeat winner and loser.
    for algorithm, label, method in (("eagle3", "EAGLE3", "eagle3"), ("ngram", "Ngram", "ngram_gpu")):
        run_rows = read_rows(args.l0_root / algorithm / "run_summary.csv")
        index = {
            (r["dataset"], int(r["concurrency"]), r["method"], int(r["k"]), int(r["repeat"])): r
            for r in run_rows
        }
        for dataset in ("instructcoder", "sharegpt"):
            candidates = []
            for batch in (1, 2, 4, 6, 8):
                for k in (1, 2, 4, 6, 8):
                    ratios = []
                    for repeat in range(1, 6):
                        ar = index[(dataset, batch, "AR", 0, repeat)]
                        sd = index[(dataset, batch, f"{label} k{k}", k, repeat)]
                        if ar["source_ids"] != sd["source_ids"]:
                            raise ValueError(f"L0 prompt mismatch: {dataset} B{batch} {label} k{k} r{repeat}")
                        ratios.append((repeat, float(sd["tokens_per_second"]) / float(ar["tokens_per_second"])))
                    center = statistics.median(value for _, value in ratios)
                    representative_repeat, representative_ratio = min(ratios, key=lambda pair: abs(pair[1] - center))
                    candidates.append({
                        "dataset": dataset, "concurrency": batch, "method": method, "label": label, "k": k,
                        "paired_speedup_mean": statistics.mean(value for _, value in ratios),
                        "paired_speedup_median": center,
                        "representative_repeat": representative_repeat,
                        "representative_repeat_speedup": representative_ratio,
                    })
            for role, choice in (("best", max(candidates, key=lambda row: row["paired_speedup_mean"])),
                                 ("worst", min(candidates, key=lambda row: row["paired_speedup_mean"]))):
                ds, batch, k, repeat = (choice["dataset"], choice["concurrency"], choice["k"], choice["representative_repeat"])
                sd_path = args.l0_root / algorithm / "runs" / ds / f"b{batch}" / f"{method}_k{k}" / f"{method}_k{k}_offline_b{batch}_r{repeat}.json"
                ar_path = args.l0_root / "ar" / "runs" / f"{algorithm}_reference" / ds / f"b{batch}" / "ar_k0" / f"ar_k0_offline_b{batch}_r{repeat}.json"
                sd_run, ar_run = json.loads(sd_path.read_text()), json.loads(ar_path.read_text())
                if sd_run["selected_source_ids"] != ar_run["selected_source_ids"]:
                    raise ValueError(f"L0 paired source IDs differ: {sd_path} vs {ar_path}")
                choice = {**choice, "role": role, "source_ids": sd_run["selected_source_ids"],
                          "l0_run": str(sd_path.relative_to(args.l0_root)),
                          "l0_ar_run": str(ar_path.relative_to(args.l0_root))}
                choice["gpu_memory_utilization"] = gpu_util[(algorithm.upper(), ds, batch, label.lower(), k)]
                selected_sd.append(choice)
                ar_key = (ds, batch, tuple(choice["source_ids"]))
                if ar_key not in selected_ar:
                    selected_ar[ar_key] = {
                        "dataset": ds, "concurrency": batch, "method": "ar", "label": "AR", "k": 0,
                        "role": "paired_baseline", "source_ids": choice["source_ids"],
                        "gpu_memory_utilization": 0.86,
                        "paired_cells": [],
                    }
                selected_ar[ar_key]["paired_cells"].append(f"{label}:{role}:k{k}")

    # Give every selected model/method run and reused AR prompt batch a stable ID.
    cases = []
    for row in selected_sd:
        row["case_id"] = f"{row['dataset']}_b{row['concurrency']}_{row['method']}_k{row['k']}_{row['role']}"
        cases.append(row)
    for (dataset, batch, prompt_ids), row in selected_ar.items():
        row["case_id"] = f"{dataset}_b{batch}_ar_p{len(cases)}"
        cases.append(row)

    # Validate selected IDs against the same immutable trace files used by L0.
    for case in cases:
        trace_name = f"{case['dataset']}_30.jsonl"
        trace_path = args.trace_root / trace_name
        trace_ids = {str(json.loads(line).get("id") or json.loads(line).get("source_id"))
                     for line in trace_path.read_text(encoding="utf-8").splitlines() if line}
        if not set(map(str, case["source_ids"])).issubset(trace_ids):
            raise ValueError(f"Selected IDs are absent from {trace_path}: {case['source_ids']}")
        case["trace"] = f"prompt_traces/{trace_name}"

    payload = {
        "profile_id": "qwen3_8b_awq_rtx4060_hierarchical_v1",
        "selection_source": str(args.l0_root),
        "selection_rule": "best and worst mean of five paired per-repeat throughput ratios per dataset and algorithm; use the repeat nearest the median paired ratio for prompt identity",
        "paired_prompt_batches": len(selected_ar),
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected_speculative_cells": len(selected_sd), "paired_ar_cases": len(selected_ar),
                      "total_l1_cases": len(cases), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
