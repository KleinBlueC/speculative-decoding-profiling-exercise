#!/usr/bin/env python3
"""Summarize benchmark, stage instrumentation, Nsight Systems, and NCU data."""
from __future__ import annotations

import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
PROFILE = HERE.parents[2]
RESULTS = PROFILE / "results"
MATRIX = RESULTS / "matrix_runs"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_nsys_json(path: Path):
    raw = path.read_text(encoding="utf-8")
    return json.loads(raw[raw.index("[\n"):])


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean(xs):
    return statistics.mean(xs) if xs else math.nan


def stdev(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def parse_memory(log: str):
    def first(pattern, cast=float):
        m = re.search(pattern, log)
        return cast(m.group(1)) if m else None
    return {
        "model_loading_gib": first(r"Model loading took ([0-9.]+) GiB memory"),
        "kv_cache_gib": first(r"Available KV cache memory: ([0-9.]+) GiB"),
        "kv_cache_tokens": first(r"GPU KV cache size: ([0-9,]+) tokens", lambda x: int(x.replace(",", ""))),
    }


def benchmark_rows():
    raw = []
    for path in sorted((MATRIX / "benchmark").rglob("*_offline_b*_r*.json")):
        item = read_json(path)
        tokens = sum(r.get("completion_tokens", 0) for r in item.get("results", []))
        raw.append({
            "B": int(item["concurrency"]), "method": item["method"], "k": int(item["k"]),
            "repeat": int(item["measurement_repeat"]), "elapsed_s": float(item["elapsed_s"]),
            "completion_tokens": tokens, "tokens_per_s": tokens / float(item["elapsed_s"]),
            "selected_source_ids": ",".join(map(str, item.get("selected_source_ids", []))),
            "trace_sha256": item.get("trace_sha256"), "path": str(path.relative_to(MATRIX)),
        })
    grouped = defaultdict(list)
    for row in raw:
        grouped[(row["B"], row["method"], row["k"])].append(row)
    summary = []
    for (b, method, k), rows in sorted(grouped.items()):
        ts = [r["tokens_per_s"] for r in rows]
        es = [r["elapsed_s"] for r in rows]
        summary.append({"B": b, "method": method, "k": k, "n": len(rows),
                        "median_tokens_per_s": statistics.median(ts),
                        "mean_tokens_per_s": mean(ts), "sd_tokens_per_s": stdev(ts),
                        "median_elapsed_s": statistics.median(es),
                        "mean_elapsed_s": mean(es), "sd_elapsed_s": stdev(es),
                        "mean_output_tokens_per_batch": mean([r["completion_tokens"] for r in rows]),
                        "prompt_ids_per_repeat": " | ".join(sorted({r["selected_source_ids"] for r in rows}))})
    ar = {r["B"]: r["median_tokens_per_s"] for r in summary if r["method"] == "ar"}
    for row in summary:
        row["throughput_speedup_vs_ar"] = row["median_tokens_per_s"] / ar[row["B"]]
    write_csv(MATRIX / "benchmark_raw.csv", raw, list(raw[0]) if raw else ["B", "method", "k"])
    write_csv(MATRIX / "benchmark_summary.csv", summary, list(summary[0]) if summary else ["B", "method", "k"])
    return raw, summary


def step_and_phase_rows(stage: str):
    phase_by_key = defaultdict(list)
    acceptance_by_key = defaultdict(list)
    root = MATRIX / stage
    for path in sorted(root.rglob("*_step_timings_b*_r*.json")):
        run = read_json(path)
        m = re.search(r"/(?:instructcoder/)?b(\d+)/(ar|eagle3)_k(\d+)/", path.as_posix())
        if not m:
            continue
        b, method, k = int(m.group(1)), m.group(2), int(m.group(3))
        repeat_m = re.search(r"_r(\d+)\.json$", path.name)
        repeat = int(repeat_m.group(1)) if repeat_m else 1
        for event in run.get("steps", []):
            # Match the matrix-plan decode-only rule. Prompt-prefill steps are retained in raw JSON.
            if event.get("new_requests") != 0 or not event.get("scheduled_tokens"):
                continue
            phases = event.get("phase_ms", {})
            phase_by_key[(b, method, k)].append({
                "repeat": repeat, "step": event.get("step"),
                "drafting_ms": sum(phases.get("drafting", [])),
                "target_verification_ms": sum(phases.get("target_verification", [])),
                "sampling_or_rejection_ms": sum(phases.get("sampling", [])) + sum(phases.get("rejection_sampling", [])),
                "sampling_ms": sum(phases.get("sampling", [])),
                "rejection_sampling_ms": sum(phases.get("rejection_sampling", [])),
                "system_overhead_ms": float(event.get("system_overhead_ms", 0.0)),
                "step_ms": float(event.get("step_ms", 0.0)),
                "active_requests": event.get("new_requests"),
                "scheduled_tokens": event.get("scheduled_tokens"),
            })
    if stage == "step":
        for path in sorted(root.rglob("*_spec_metrics_b*_r*.json")):
            events = read_json(path)
            m = re.search(r"/(?:instructcoder/)?b(\d+)/(ar|eagle3)_k(\d+)/", path.as_posix())
            if not m:
                continue
            key = (int(m.group(1)), m.group(2), int(m.group(3)))
            repeat_m = re.search(r"_r(\d+)\.json$", path.name)
            repeat = int(repeat_m.group(1)) if repeat_m else 1
            proposed = accepted = rejected = fallback = sampled = 0
            for event in events:
                for req in event.get("requests", []):
                    proposed += int(req.get("proposed_draft_tokens", 0))
                    accepted += int(req.get("accepted_prefix_tokens", 0))
                    rejected += int(req.get("rejected_draft_tokens", 0))
                    fallback += int(req.get("target_fallback_or_bonus_tokens", 0))
                    sampled += int(req.get("sampled_output_tokens_this_step", 0))
            acceptance_by_key[key].append({"repeat": repeat, "proposed": proposed,
                                           "accepted": accepted, "rejected": rejected,
                                           "fallback_or_bonus": fallback, "sampled": sampled,
                                           "acceptance_rate": accepted / proposed if proposed else 0.0})
    phase_raw = []
    phase_summary = []
    for key, rows in sorted(phase_by_key.items()):
        b, method, k = key
        phase_raw.extend([{"B": b, "method": method, "k": k, **row} for row in rows])
        metrics = ("drafting_ms", "target_verification_ms", "sampling_or_rejection_ms", "system_overhead_ms", "step_ms")
        means = {name: mean([r[name] for r in rows]) for name in metrics}
        total = means["step_ms"]
        phase_summary.append({"B": b, "method": method, "k": k, "decode_steps": len(rows),
                              "mean_decode_step_ms": total,
                              "drafting_ms": means["drafting_ms"],
                              "drafting_pct": means["drafting_ms"] / total * 100 if total else 0,
                              "target_verification_ms": means["target_verification_ms"],
                              "target_verification_pct": means["target_verification_ms"] / total * 100 if total else 0,
                              "sampling_or_rejection_ms": means["sampling_or_rejection_ms"],
                              "sampling_or_rejection_pct": means["sampling_or_rejection_ms"] / total * 100 if total else 0,
                              "system_overhead_ms": means["system_overhead_ms"],
                              "system_overhead_pct": means["system_overhead_ms"] / total * 100 if total else 0})
    write_csv(MATRIX / f"{stage}_decode_step_events.csv", phase_raw,
              list(phase_raw[0]) if phase_raw else ["B", "method", "k"])
    write_csv(MATRIX / f"{stage}_phase_summary.csv", phase_summary,
              list(phase_summary[0]) if phase_summary else ["B", "method", "k"])
    acceptance_summary = []
    for key, rows in sorted(acceptance_by_key.items()):
        b, method, k = key
        acceptance_summary.append({"B": b, "method": method, "k": k, "repeats": len(rows),
                                   "mean_proposed_tokens": mean([r["proposed"] for r in rows]),
                                   "mean_accepted_tokens": mean([r["accepted"] for r in rows]),
                                   "mean_rejected_tokens": mean([r["rejected"] for r in rows]),
                                   "mean_fallback_or_bonus_tokens": mean([r["fallback_or_bonus"] for r in rows]),
                                   "aggregate_acceptance_rate": sum(r["accepted"] for r in rows) / max(1, sum(r["proposed"] for r in rows))})
    if stage == "step":
        write_csv(MATRIX / "acceptance_summary.csv", acceptance_summary,
                  list(acceptance_summary[0]) if acceptance_summary else ["B", "method", "k"])
    return phase_summary, acceptance_summary


def nsys_summary():
    rows = []
    root = MATRIX / "nsys_final"
    for case in sorted(d for d in root.iterdir() if d.is_dir()):
        projection = read_nsys_json(case / "decode_nvtx_projection.json")
        kernels = read_nsys_json(case / "decode_nvtx_kernels.json")
        layers = {}
        for item in projection:
            match = re.fullmatch(r":target_layer_(\d+)", item.get("Range", ""))
            if match:
                layers[int(match.group(1))] = item
        if not layers:
            continue
        top = max(layers, key=lambda i: layers[i]["Total Proj Time (ns)"])
        target_total = sum(item["Total Proj Time (ns)"] for item in layers.values())
        layer_kernels = [k for k in kernels if k.get("NVTX Range") == f":target_layer_{top}"]
        top_kernel = max(layer_kernels, key=lambda k: k["Total Time (ns)"]) if layer_kernels else {}
        method = "ar" if "_ar_" in case.name else "eagle3"
        b = int(re.search(r"_b(\d+)_", case.name).group(1))
        k = 0 if method == "ar" else int(re.search(r"_k(\d+)", case.name).group(1))
        rows.append({"case": case.name, "B": b, "method": method, "k": k,
                     "target_layers": len(layers), "top_layer": top,
                     "top_layer_projected_ms": layers[top]["Total Proj Time (ns)"] / 1e6,
                     "top_layer_pct_of_target_layer_sum": layers[top]["Total Proj Time (ns)"] / target_total * 100,
                     "target_layer_sum_ms_nonadditive_nested_ranges": target_total / 1e6,
                     "top_kernel_instances": top_kernel.get("Kern Inst"),
                     "top_kernel_total_ms": top_kernel.get("Total Time (ns)", 0) / 1e6,
                     "top_kernel_avg_us": top_kernel.get("Avg (ns)", 0) / 1e3,
                     "top_kernel_name": top_kernel.get("Kernel Name", "")})
    write_csv(MATRIX / "nsys_layer_kernel_summary.csv", rows, list(rows[0]) if rows else ["case"])
    return rows


def memory_rows():
    rows = []
    for path in sorted((MATRIX / "benchmark").rglob("run.log")):
        m = re.search(r"/(?:instructcoder/)?b(\d+)/(ar|eagle3)_k(\d+)/", path.as_posix())
        if not m:
            continue
        b, method, k = int(m.group(1)), m.group(2), int(m.group(3))
        rows.append({"B": b, "method": method, "k": k,
                     **parse_memory(path.read_text(encoding="utf-8", errors="replace")),
                     "log": str(path.relative_to(MATRIX))})
    write_csv(MATRIX / "memory_summary.csv", rows, list(rows[0]) if rows else ["B", "method", "k"])
    return rows


def main():
    raw, bench = benchmark_rows()
    step_phase, acceptance = step_and_phase_rows("step")
    phase, _ = step_and_phase_rows("phase")
    nsys = nsys_summary()
    memory = memory_rows()
    md = ["# Fine-Grained Profile Matrix Results", "",
          "All generated summaries are derived from the raw per-repeat JSON and Nsys exports in this directory.",
          "The 30-prompt Sweep is the end-to-end dataset; this profile matrix uses the planned fixed InstructCoder prefix per B, with five repeats per cell.",
          "Nsys and NCU are diagnostic captures and are not used as uninstrumented latency measurements.", "",
          "## Completion", "",
          f"- Benchmark cells: {len(bench)}/12; raw repeats: {len(raw)}.",
          f"- Step-instrumentation cells: {len({(r['B'],r['method'],r['k']) for r in acceptance})}/12; measured repeat rows: {sum(r['repeats'] for r in acceptance)}.",
          f"- Phase-timing cells: {len(phase)}/12; decode-step events: {sum(r['decode_steps'] for r in phase)}.",
          f"- Nsys cases with correlated target-layer projections: {len(nsys)}/6.",
          f"- Memory-configuration log records: {len(memory)}/12.", "",
          "## Benchmark throughput", "",
          "The primary comparison uses median per-repeat batch throughput. EAGLE3 shows large first-repeat transients even after warmup, so means are not representative; mean and standard deviation remain in the CSV for audit.", "",
          "| B | AR median tok/s | EAGLE3 k2 median tok/s | k2 speedup | EAGLE3 k8 median tok/s | k8 speedup |",
          "|---:|---:|---:|---:|---:|---:|"]
    by = {(r["B"], r["method"], r["k"]): r for r in bench}
    for b in (1, 4, 6, 8):
        ar = by.get((b, "ar", 0), {})
        k2 = by.get((b, "eagle3", 2), {})
        k8 = by.get((b, "eagle3", 8), {})
        md.append(f"| {b} | {ar.get('median_tokens_per_s', math.nan):.2f} | {k2.get('median_tokens_per_s', math.nan):.2f} | {k2.get('throughput_speedup_vs_ar', math.nan):.3f}× | {k8.get('median_tokens_per_s', math.nan):.2f} | {k8.get('throughput_speedup_vs_ar', math.nan):.3f}× |")
    md += ["", "## Stage timing", "", "Decode-only step events use `new_requests == 0` and `scheduled_tokens > 0`; prefill/mixed events remain in the raw JSON.",
           "Per-phase timing uses synchronized host wall time and includes instrumentation overhead. Use for decomposition, not as the benchmark latency. Benchmark and phase matrices are distinct runs; phase timing does not decompose each benchmark repeat.",
           "See `phase_phase_summary.csv`, `step_phase_summary.csv`, and `acceptance_summary.csv`.", "",
           "## GPU layer/kernel attribution", "",
           "Nsight Systems projects CUDA kernels onto NVTX layer ranges. Layer, attention, and MLP projections are nested; do not sum child and parent totals.",
           "See `nsys_layer_kernel_summary.csv` and each case's `.nsys-rep`/SQLite export.", "",
           "## Memory and NCU", "",
           "`memory_summary.csv` reports vLLM model-loading memory and configured KV-cache capacity from the benchmark startup logs.",
           "NCU profile reports are collected for selected Marlin and FlashAttention shapes; NCU replay perturbs wall time and is used only for kernel counters.", ""]
    (MATRIX / "MATRIX_RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote profile matrix summaries to {MATRIX}")


if __name__ == "__main__":
    main()
