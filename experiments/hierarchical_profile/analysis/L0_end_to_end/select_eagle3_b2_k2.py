#!/usr/bin/env python3
"""Select the median L0 repeat at B=2, K=2 and its exact AR prompt pair."""
import csv
import json
import statistics
import sys
from pathlib import Path

archive, output = map(Path, sys.argv[1:])
benchmark = archive / "benchmark"
with (benchmark / "eagle3/run_summary.csv").open(newline="", encoding="utf-8-sig") as stream:
    rows = list(csv.DictReader(stream))
cases = []
for dataset in ("instructcoder", "sharegpt"):
    indexed = {(int(r["k"]), int(r["repeat"])): r for r in rows
               if r["dataset"] == dataset and int(r["concurrency"]) == 2}
    ratios = []
    for repeat in range(1, 6):
        ar, sd = indexed[0, repeat], indexed[2, repeat]
        if ar["source_ids"] != sd["source_ids"]:
            raise ValueError(f"Prompt mismatch: {dataset}, repeat {repeat}")
        ratios.append((repeat, float(sd["tokens_per_second"]) / float(ar["tokens_per_second"])))
    median = statistics.median(ratio for _, ratio in ratios)
    repeat, ratio = min(ratios, key=lambda item: abs(item[1] - median))
    sd_path = Path(f"eagle3/runs/{dataset}/b2/eagle3_k2/eagle3_k2_offline_b2_r{repeat}.json")
    ar_path = Path(f"ar/runs/eagle3_reference/{dataset}/b2/ar_k0/ar_k0_offline_b2_r{repeat}.json")
    sd_raw, ar_raw = [json.loads((benchmark / f).read_text()) for f in (sd_path, ar_path)]
    if sd_raw["selected_source_ids"] != ar_raw["selected_source_ids"]:
        raise ValueError(f"Raw prompt mismatch: {dataset}, repeat {repeat}")
    common = {"dataset": dataset, "concurrency": 2, "source_ids": sd_raw["selected_source_ids"],
              "trace": f"prompt_traces/{dataset}_30.jsonl"}
    cases.append(dict(common, case_id=f"{dataset}_b2_ar_eagle3_k2_pair", method="ar", k=0,
                      role="paired_baseline", label="AR",
                      gpu_memory_utilization=ar_raw["runtime_config"]["gpu_memory_utilization"]))
    cases.append(dict(common, case_id=f"{dataset}_b2_eagle3_k2_probe", method="eagle3", k=2,
                      role="probe", label="EAGLE3", representative_repeat=repeat,
                      representative_repeat_speedup=ratio, paired_speedup_median=median,
                      paired_speedup_mean=statistics.mean(v for _, v in ratios),
                      l0_run=str(sd_path), l0_ar_run=str(ar_path),
                      gpu_memory_utilization=sd_raw["runtime_config"]["gpu_memory_utilization"]))
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps({
    "profile_id": "qwen3_8b_awq_rtx4060_eagle3_b2_k2",
    "selection_rule": "For each dataset take the B2 K2 L0 repeat nearest the median paired throughput ratio",
    "paired_prompt_batches": 2,
    "cases": cases,
}, indent=2) + "\n")
print(f"B2_K2_SELECTION_OK cases={len(cases)} output={output}", flush=True)
