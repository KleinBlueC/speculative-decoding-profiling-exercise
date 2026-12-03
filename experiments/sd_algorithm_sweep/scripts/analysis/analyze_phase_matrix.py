#!/usr/bin/env python3
"""Summarize the four-phase timing runs that mirror the 30-prompt sweep."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path


def avg(values):
    return statistics.mean(values) if values else math.nan


def stdev(values):
    return statistics.stdev(values) if len(values) > 1 else 0.0


def phase_sum(phases, name):
    return sum(float(x) for x in phases.get(name, []) or [])


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_case(path: Path, root: Path):
    rel = path.relative_to(root).as_posix()
    match = re.search(r"/(sharegpt|instructcoder)/b(\d+)/(ar|eagle3|ngram_gpu)_k(\d+)/", "/" + rel)
    if not match:
        return None
    return match.group(1), int(match.group(2)), match.group(3), int(match.group(4))


def main():
    here = Path(__file__).resolve()
    repo = here.parents[4]
    default_root = repo / "experiments/sd_algorithm_sweep/results/unified_30prompt_matrix/phase_timing"
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase-root", type=Path, default=default_root)
    parser.add_argument("--output-dir", type=Path, default=None, help="Write summaries here; defaults to --phase-root.")
    args = parser.parse_args()
    root = args.phase_root.resolve()
    output_root = args.output_dir.resolve() if args.output_dir else root
    output_root.mkdir(parents=True, exist_ok=True)
    if not root.exists():
        raise SystemExit(f"Phase result directory does not exist: {root}")

    step_rows = []
    invocation_rows = []
    repeat_groups = defaultdict(list)
    repeat_output = {}
    pairing_audit = []
    run_files = sorted(root.rglob("*_offline_b*_r*.json"))
    for path in run_files:
        parsed = parse_case(path, root)
        if not parsed:
            continue
        dataset, batch, method, k = parsed
        run = json.loads(path.read_text(encoding="utf-8"))
        repeat_match = re.search(r"_r(\d+)\.json$", path.name)
        if not repeat_match:
            continue
        repeat = int(repeat_match.group(1))
        repeat_output[(dataset, batch, method, k, repeat)] = sum(
            int(record.get("completion_tokens", 0)) for record in run.get("results", []))
        sweep_root = root.parent
        basename = f"{method}_k{k}_offline_b{batch}_r{repeat}.json"
        if method == "ar":
            reference_paths = [
                sweep_root / "benchmark/ar/runs" / ref / dataset / f"b{batch}" / "ar_k0" / basename
                for ref in ("eagle3_reference", "ngram_reference")
            ]
        else:
            method_dir = "eagle3" if method == "eagle3" else "ngram"
            reference_paths = [sweep_root / f"benchmark/{method_dir}/runs" / dataset / f"b{batch}" / f"{method}_k{k}" / basename]
        for reference_path in reference_paths:
            reference = json.loads(reference_path.read_text(encoding="utf-8")) if reference_path.exists() else {}
            fields = ("max_tokens", "max_model_len", "max_num_batched_tokens", "max_num_seqs", "ignore_eos")
            mismatch = [name for name in fields if reference and run.get(name) != reference.get(name)]
            for name in ("gpu_memory_utilization",):
                phase_value = (run.get("runtime_config") or {}).get(name)
                sweep_value = (reference.get("runtime_config") or {}).get(name)
                if reference and phase_value != sweep_value:
                    mismatch.append(name)
            ids_match = bool(reference) and run.get("selected_source_ids") == reference.get("selected_source_ids")
            hash_match = bool(reference) and run.get("trace_sha256") == reference.get("trace_sha256")
            pairing_audit.append({
                "dataset": dataset, "B": batch, "method": method, "k": k, "repeat": repeat,
                "reference": str(reference_path.relative_to(sweep_root)) if reference else "missing",
                "prompt_ids_match": ids_match, "trace_hash_match": hash_match,
                "runtime_mismatches": ",".join(mismatch),
                "status": "pass" if reference and ids_match and hash_match and not mismatch else "fail",
            })
        timing_path = path.with_name(path.name.replace("_offline_", "_step_timings_"))
        if not timing_path.exists():
            continue
        timing = json.loads(timing_path.read_text(encoding="utf-8"))
        for event in timing.get("steps", []):
            phases = event.get("phase_ms", {}) or {}
            draft = phase_sum(phases, "drafting")
            verify = phase_sum(phases, "target_verification")
            sample_reject = phase_sum(phases, "sampling") + phase_sum(phases, "rejection_sampling")
            overhead = float(event.get("system_overhead_ms", 0.0) or 0.0)
            step_ms = float(event.get("step_ms", 0.0) or 0.0)
            new_requests = event.get("new_requests")
            scheduled = event.get("scheduled_tokens")
            try:
                decode_only = int(new_requests) == 0 and int(scheduled) > 0
            except (TypeError, ValueError):
                decode_only = False
            row = {
                "dataset": dataset, "B": batch, "method": method, "k": k,
                "repeat": repeat, "step": event.get("step"),
                "new_requests": new_requests, "scheduled_tokens": scheduled,
                "decode_only": decode_only, "drafting_ms": draft,
                "target_verification_ms": verify,
                "sampling_or_rejection_ms": sample_reject,
                "system_overhead_ms": overhead, "step_ms": step_ms,
            }
            step_rows.append(row)
            if decode_only:
                repeat_groups[(dataset, batch, method, k, repeat)].append(row)
        for event in timing.get("phase_events", []):
            invocation_rows.append({
                "dataset": dataset, "B": batch, "method": method, "k": k,
                "repeat": repeat, "step": event.get("step"),
                "phase": event.get("phase"), "duration_ms": event.get("duration_ms"),
            })

    repeat_summary = []
    metrics = ("drafting_ms", "target_verification_ms", "sampling_or_rejection_ms", "system_overhead_ms", "step_ms")
    for key, events in sorted(repeat_groups.items()):
        dataset, batch, method, k, repeat = key
        denom = sum(row["step_ms"] for row in events)
        sums = {name: sum(row[name] for row in events) for name in metrics}
        count = len(events)
        repeat_summary.append({
            "dataset": dataset, "B": batch, "method": method, "k": k, "repeat": repeat,
            "decode_steps": count, "output_tokens": repeat_output.get(key),
            "mean_decode_step_ms": sums["step_ms"] / count if count else math.nan,
            **{name: sums[name] / count if count else math.nan for name in metrics[:-1]},
            **{name.replace("_ms", "_pct"): sums[name] / denom * 100 if denom else math.nan
               for name in metrics[:-1]},
        })

    cell_groups = defaultdict(list)
    for row in repeat_summary:
        cell_groups[(row["dataset"], row["B"], row["method"], row["k"])].append(row)
    cell_summary = []
    for key, rows in sorted(cell_groups.items()):
        dataset, batch, method, k = key
        output_tokens = [r["output_tokens"] for r in rows if r["output_tokens"] is not None]
        result = {"dataset": dataset, "B": batch, "method": method, "k": k,
                  "measured_repeats": len(rows), "decode_steps_total": sum(r["decode_steps"] for r in rows),
                  "mean_output_tokens_per_batch": avg(output_tokens)}
        for name in ("mean_decode_step_ms", "drafting_ms", "target_verification_ms",
                     "sampling_or_rejection_ms", "system_overhead_ms", "drafting_pct",
                     "target_verification_pct", "sampling_or_rejection_pct", "system_overhead_pct"):
            result[f"mean_{name}"] = avg([r[name] for r in rows])
            result[f"sd_{name}"] = stdev([r[name] for r in rows])
        cell_summary.append(result)

    write_csv(output_root / "phase_step_events.csv", step_rows)
    write_csv(output_root / "phase_invocations.csv", invocation_rows)
    write_csv(output_root / "phase_repeat_summary.csv", repeat_summary)
    write_csv(output_root / "phase_cell_summary.csv", cell_summary)
    write_csv(output_root / "prompt_pairing_audit.csv", pairing_audit)

    expected_cells = 110
    expected_repeats = 550
    observed_cells = len(cell_groups)
    observed_repeats = len(repeat_summary)
    audit_pass = sum(row["status"] == "pass" for row in pairing_audit)
    report = [
        "# Four-phase timing for the unified 30-prompt sweep", "",
        "This is a separate instrumented rerun of the completed end-to-end matrix. It uses the same prompt traces, deterministic prompt sampling seeds, methods, B/k cells, and dataset-specific runtime limits. It does not overwrite benchmark results.",
        "",
        "## Coverage", "",
        f"- Expected configurations: {expected_cells} (2 datasets × 5 batch sizes × [AR + 5 EAGLE3 k values + 5 Ngram k values]).",
        f"- Configurations with phase data: {observed_cells}/{expected_cells}.",
        f"- Expected repeat records: {expected_repeats}; repeat summaries with decode steps: {observed_repeats}/{expected_repeats}.",
        f"- Raw scheduler-step rows retained: {len(step_rows)}; raw phase invocations retained: {len(invocation_rows)}.",
        "- AR phase runs are recorded once per dataset and B. The sweep seed rule pairs those prompts with both EAGLE3 and Ngram.",
        f"- Pairing/runtime audit: {audit_pass}/{len(pairing_audit)} checks pass against the original end-to-end run records.",
        "",
        "## Measurement definitions", "",
        "- Drafting: EAGLE3 or GPU Ngram proposal function; zero for AR.",
        "- Target verification: target model forward call(s) in the scheduler iteration.",
        "- Sampling/rejection: token sampling plus speculative rejection-sampling calls.",
        "- System overhead: measured scheduler-iteration wall time minus the three timed categories above.",
        "- The primary summaries include decode-only steps (`new_requests == 0` and `scheduled_tokens > 0`). Prefill and mixed events remain in `phase_step_events.csv` and the original JSON.",
        "- Timing hooks synchronize CUDA around instrumented calls. Treat these as phase attribution, not uninstrumented end-to-end latency; compare end-to-end performance only with the benchmark matrix.",
        "",
        "## Files", "",
        "- `phase_step_events.csv`: all scheduler-step events, including prefill/mixed events.",
        "- `phase_invocations.csv`: each recorded phase-timer invocation.",
        "- `phase_repeat_summary.csv`: decode-step phase means and shares by repeated run.",
        "- `phase_cell_summary.csv`: means and standard deviations across repeats for each dataset/B/method/k cell.",
        "- `prompt_pairing_audit.csv`: confirms prompt IDs, trace hashes and key runtime settings against the original sweep.",
        "- Per-cell `*_step_timings_*.json` and `*_spec_metrics_*.json` files remain the authoritative raw records.",
        "",
    ]
    (output_root / "PHASE_TIMING_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote phase summaries to {output_root}")
    print(f"cells={observed_cells}/{expected_cells} repeat_summaries={observed_repeats}/{expected_repeats} steps={len(step_rows)} invocations={len(invocation_rows)}")


if __name__ == "__main__":
    main()
