#!/usr/bin/env python3
"""Summarize expansion_v3 AR/EAGLE3 runs and audit token exactness."""
import csv
import json
import os
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("PROFILE_RESULTS_DIR", "runs")).resolve()
RUNS_ROOT = Path(os.environ.get("PROFILE_RUNS_DIR", ROOT)).resolve()
AR_RUNS_ROOT = Path(os.environ.get("PROFILE_AR_RESULTS_DIR", RUNS_ROOT)).resolve()
DATASETS = tuple(os.environ.get("PROFILE_MATRIX_DATASETS", "sharegpt cnn_dailymail gsm8k").split())
CONCURRENCY = tuple(int(x) for x in os.environ.get("PROFILE_MATRIX_BATCHES", "1").split())
REPEATS = tuple(int(x) for x in os.environ.get("PROFILE_MATRIX_REPEATS", "1 2 3 4 5").split())
SD_KEY = os.environ.get("PROFILE_MATRIX_SD_KEY", "eagle3")
SD_LABEL = os.environ.get("PROFILE_MATRIX_SD_LABEL", "Ngram" if SD_KEY == "ngram_gpu" else "EAGLE3")
K_VALUES = tuple(int(x) for x in os.environ.get("PROFILE_MATRIX_DRAFT_LENGTHS", "1 2 4 6 8").split())
CELLS = [("ar", 0, "AR")] + [(SD_KEY, k, f"{SD_LABEL} k{k}") for k in K_VALUES]
STAGES = ("Drafting", "Verification", "Sampling", "Other")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_optional(values):
    available = [value for value in values if value is not None]
    return statistics.mean(available) if available else None


def folder_for(dataset, batch, method, k):
    base = AR_RUNS_ROOT if method == "ar" else RUNS_ROOT
    return base / dataset / f"b{batch}" / f"{method}_k{k}"


def artifact_paths(folder, method, k, batch, repeat):
    stem = f"{method}_k{k}"
    suffix = f"_b{batch}_r{repeat}.json"
    return (folder / f"{stem}_offline{suffix}",
            folder / f"{stem}_step_timings{suffix}",
            folder / f"{stem}_spec_metrics{suffix}")


def parse_memory(path):
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    def last(pattern, cast=float):
        matches = re.findall(pattern, text)
        return cast(matches[-1].replace(",", "")) if matches else None
    return {
        "loaded_weights_gib": last(r"Model loading took ([0-9.]+) GiB memory"),
        "consumed_gib": last(r"Actual usage is ([0-9.]+) GiB for consumed memory"),
        "kv_capacity_tokens": last(r"GPU KV cache size: ([0-9,]+) tokens", int),
        "kv_budget_gib": last(r"Available KV cache memory: ([0-9.]+) GiB"),
    }


def main():
    expect_step_timings = os.environ.get("PROFILE_STEP_TIMING", "1") == "1"
    runs, steps, acceptance, correctness = [], [], [], []
    missing = []
    ar_outputs = {}
    for dataset in DATASETS:
        for batch in CONCURRENCY:
            for repeat in REPEATS:
                folder = folder_for(dataset, batch, "ar", 0)
                result_path, _, _ = artifact_paths(folder, "ar", 0, batch, repeat)
                if result_path.exists():
                    ar_outputs[(dataset, batch, repeat)] = read_json(result_path)

    for dataset in DATASETS:
        for batch in CONCURRENCY:
            for method, k, label in CELLS:
                folder = folder_for(dataset, batch, method, k)
                for repeat in REPEATS:
                    result_path, timing_path, metrics_path = artifact_paths(folder, method, k, batch, repeat)
                    if not result_path.exists() or (expect_step_timings and not timing_path.exists()):
                        missing.append({"dataset": dataset, "concurrency": batch, "method": label, "repeat": repeat})
                        continue
                    result = read_json(result_path)
                    timing = read_json(timing_path) if timing_path.exists() else {}
                    outputs = result.get("results", [])
                    decode_durations = defaultdict(float)
                    per_run_steps = []
                    decode_steps = []
                    for event in timing.get("steps", []):
                        phase = event.get("phase_ms", {})
                        draft = sum(phase.get("drafting", []))
                        verify = sum(phase.get("target_verification", []))
                        sample = sum(phase.get("sampling", [])) + sum(phase.get("rejection_sampling", []))
                        total = float(event["step_ms"])
                        other = total - draft - verify - sample
                        if other < -0.05 or total <= 0:
                            raise ValueError(f"Bad timing accounting: {dataset}/B{batch}/{label}/r{repeat}")
                        other = max(0.0, other)
                        values = (draft, verify, sample, other)
                        row = {"dataset": dataset, "concurrency": batch, "method": label, "k": k,
                               "repeat": repeat, "step": event.get("step"),
                               "scheduled_tokens": event.get("scheduled_tokens"),
                               "new_requests": event.get("new_requests"), "step_ms": total}
                        for stage, value in zip(STAGES, values):
                            row[f"{stage.lower()}_ms"] = value
                            row[f"{stage.lower()}_share_pct"] = 100 * value / total
                        row["accounting_error_ms"] = total - sum(values)
                        steps.append(row)
                        per_run_steps.append(row)
                        # Decode-step statistics exclude prefill/admission and terminal events.
                        # Preserve every event in the raw CSV and scheduler-wall accounting.
                        if int(event.get("new_requests") or 0) == 0 and int(event.get("scheduled_tokens") or 0) > 0:
                            decode_steps.append(row)
                            for stage, value in zip(STAGES, values):
                                decode_durations[stage] += value
                    if expect_step_timings and not per_run_steps:
                        missing.append({"dataset": dataset, "concurrency": batch, "method": label,
                                        "repeat": repeat, "reason": "no scheduler steps"})
                        continue
                    elapsed = float(result["elapsed_s"])
                    completion_tokens = sum(int(x.get("completion_tokens", 0)) for x in outputs)
                    memory = parse_memory(folder / "run.log")
                    run = {"dataset": dataset, "concurrency": batch, "method": label,
                           "method_key": method, "k": k, "repeat": repeat,
                           "requests": len(outputs), "unique_prompts": len({x.get("source_id") for x in outputs}),
                           "source_ids": ";".join(str(x.get("source_id")) for x in outputs),
                           "steps": len(per_run_steps), "decode_steps": len(decode_steps),
                           "completion_tokens": completion_tokens,
                           "e2e_ms": elapsed * 1000, "tokens_per_second": completion_tokens / elapsed,
                           "mean_step_ms": statistics.mean(x["step_ms"] for x in decode_steps) if decode_steps else None,
                           "scheduler_wall_ms": sum(x["step_ms"] for x in per_run_steps) if per_run_steps else None,
                           "scheduler_to_outer_wall_pct": (100 * sum(x["step_ms"] for x in per_run_steps) / (elapsed * 1000) if per_run_steps else None),
                           "mean_step_share_pct": {s: mean_optional(x[f"{s.lower()}_share_pct"] for x in decode_steps) for s in STAGES},
                           "aggregate_share_pct": {s: (100 * decode_durations[s] / sum(x["step_ms"] for x in decode_steps) if decode_steps else None) for s in STAGES},
                           "memory": memory, "trace_sha256": result.get("trace_sha256"),
                           "prompt_reuse_policy": result.get("prompt_reuse_policy"),
                           "max_num_seqs": result.get("max_num_seqs"),
                           "max_num_batched_tokens": result.get("max_num_batched_tokens")}
                    runs.append(run)

                    baseline = ar_outputs.get((dataset, batch, repeat))
                    if method != "ar" and baseline:
                        base = baseline.get("results", [])
                        matches = []
                        for idx, (sd_req, ar_req) in enumerate(zip(outputs, base), 1):
                            same_source = sd_req.get("source_id") == ar_req.get("source_id")
                            same_tokens = sd_req.get("token_ids") == ar_req.get("token_ids")
                            matches.append(same_source and same_tokens)
                        correctness.append({"dataset": dataset, "concurrency": batch, "method": label,
                                            "repeat": repeat, "requests_compared": min(len(outputs), len(base)),
                                            "matching_requests": sum(matches),
                                            "all_tokens_match_ar": len(outputs) == len(base) and bool(matches) and all(matches)})
                    if metrics_path.exists():
                        for step_metric in read_json(metrics_path):
                            for req in step_metric.get("requests", []):
                                for pos, accepted in enumerate(req.get("accepted_by_position", []), 1):
                                    acceptance.append({"dataset": dataset, "concurrency": batch,
                                                       "method": label, "repeat": repeat,
                                                       "position": pos, "accepted": int(bool(accepted))})

    groups = defaultdict(list)
    for run in runs:
        groups[(run["dataset"], run["concurrency"], run["method"], run["k"])].append(run)
    summaries = []
    for (dataset, batch, method, k), items in sorted(groups.items()):
        row = {"dataset": dataset, "concurrency": batch, "method": method, "k": k,
               "repeats_found": len(items), "requests_per_repeat": items[0]["requests"],
               "steps_mean": statistics.mean(x["steps"] for x in items),
               "decode_steps_mean": statistics.mean(x["decode_steps"] for x in items),
               "e2e_ms_mean": statistics.mean(x["e2e_ms"] for x in items),
               "e2e_ms_sd": statistics.stdev(x["e2e_ms"] for x in items) if len(items)>1 else 0,
               "tokens_per_second_mean": statistics.mean(x["tokens_per_second"] for x in items),
               "tokens_per_second_sd": statistics.stdev(x["tokens_per_second"] for x in items) if len(items)>1 else 0,
               "mean_step_ms": mean_optional(x["mean_step_ms"] for x in items),
               "scheduler_to_outer_wall_pct_mean": mean_optional(x["scheduler_to_outer_wall_pct"] for x in items),
               "loaded_weights_gib": statistics.mean(x["memory"]["loaded_weights_gib"] for x in items if x["memory"].get("loaded_weights_gib") is not None) if any(x["memory"].get("loaded_weights_gib") is not None for x in items) else None,
               "consumed_gib": statistics.mean(x["memory"]["consumed_gib"] for x in items if x["memory"].get("consumed_gib") is not None) if any(x["memory"].get("consumed_gib") is not None for x in items) else None,
               "kv_capacity_tokens": statistics.mean(x["memory"]["kv_capacity_tokens"] for x in items if x["memory"].get("kv_capacity_tokens") is not None) if any(x["memory"].get("kv_capacity_tokens") is not None for x in items) else None,
               "kv_budget_gib": statistics.mean(x["memory"]["kv_budget_gib"] for x in items if x["memory"].get("kv_budget_gib") is not None) if any(x["memory"].get("kv_budget_gib") is not None for x in items) else None}
        for stage in STAGES:
            row[f"{stage.lower()}_step_share_pct_mean"] = mean_optional(x["mean_step_share_pct"][stage] for x in items)
            row[f"{stage.lower()}_aggregate_share_pct_mean"] = mean_optional(x["aggregate_share_pct"][stage] for x in items)
        summaries.append(row)

    summary_index = {(x["dataset"], x["concurrency"], x["method"]): x for x in summaries}
    for row in summaries:
        baseline = summary_index.get((row["dataset"], row["concurrency"], "AR"))
        row["throughput_speedup_vs_ar"] = (row["tokens_per_second_mean"] / baseline["tokens_per_second_mean"] if baseline else None)
        row["latency_speedup_vs_ar"] = (baseline["e2e_ms_mean"] / row["e2e_ms_mean"] if baseline else None)

    write_csv(ROOT / "run_summary.csv", runs)
    write_csv(ROOT / "per_step_timing.csv", steps)
    write_csv(ROOT / "cell_summary.csv", summaries)
    write_csv(ROOT / "correctness_vs_ar.csv", correctness)
    write_csv(ROOT / "acceptance_by_position.csv", acceptance)
    manifest_rows = []
    status_counts = defaultdict(int)
    for dataset in DATASETS:
        for batch in CONCURRENCY:
            for method, k, label in CELLS:
                folder = folder_for(dataset, batch, method, k)
                marker_path = folder / "execution_status.json"
                marker = read_json(marker_path) if marker_path.exists() else {}
                found = len(groups.get((dataset, batch, label, k), []))
                marker_status = marker.get("status")
                if marker_status == "skipped_unavailable":
                    cell_status = "skipped_unavailable"
                elif found == len(REPEATS):
                    cell_status = "completed"
                elif marker_status == "failed":
                    cell_status = "failed"
                elif found:
                    cell_status = "partial"
                else:
                    cell_status = "pending"
                reason = marker.get("reason", "")
                log_path = folder / "run.log"
                if cell_status == "failed" and log_path.exists() and not reason:
                    log_text = log_path.read_text(encoding="utf-8", errors="replace")
                    match = re.findall(r"(?:ValueError|RuntimeError|OutOfMemoryError): (.+)", log_text)
                    reason = match[-1][:240] if match else f"exit_code={marker.get('exit_code')}"
                manifest_rows.append({"dataset": dataset, "concurrency": batch,
                                      "method": label, "method_key": method, "k": k,
                                      "status": cell_status, "repeats_found": found,
                                      "repeats_expected": len(REPEATS), "reason": reason,
                                      "result_dir": os.path.relpath(folder, ROOT)})
                status_counts[cell_status] += 1
    write_csv(ROOT / "matrix_manifest.csv", manifest_rows)
    status = {"expected_cells": len(DATASETS)*len(CONCURRENCY)*len(CELLS),
              "cell_status_counts": dict(status_counts),
              "cells_with_any_runs": len(groups), "expected_repeats": len(DATASETS)*len(CONCURRENCY)*len(CELLS)*len(REPEATS),
              "run_repeats_found": len(runs), "missing_repeats": missing,
              "correctness_checks": len(correctness),
              "token_exact_checks": sum(bool(x["all_tokens_match_ar"]) for x in correctness),
              "all_completed_sd_outputs_token_exact": all(x["all_tokens_match_ar"] for x in correctness)}
    (ROOT / "matrix_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in status.items() if k != "missing_repeats"}, indent=2))


if __name__ == "__main__":
    main()
