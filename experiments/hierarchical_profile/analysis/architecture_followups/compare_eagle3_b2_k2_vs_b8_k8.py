#!/usr/bin/env python3
"""Summarize the B2 K2 probe alongside the existing B8 K8 EAGLE-3/AR pair."""
import csv
import json
import re
import statistics
import sys
from pathlib import Path


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def mean(rows, key):
    return statistics.mean(float(row[key]) for row in rows)


def summarize(root, case, l0):
    cid = case["case_id"]
    dataset = case["dataset"]
    b, k = int(case["concurrency"]), int(case["k"])
    method = case["method"]
    stage = root / "L1_scheduler_step"
    step_rows = [r for r in read_csv(stage / "L1_2_request_outcomes/generation_step_repeat_summary.csv")
                 if r["case_id"] == cid]
    phase_rows = [r for r in read_csv(stage / "L1_1_phase_timing/phase_case_summary.csv")
                  if r["case_id"] == cid]
    phase = phase_rows[0]
    elapsed = float(phase["mean_elapsed_s"])
    output_tokens = mean(step_rows, "output_tokens")

    # Derive acceptance from raw per-request step data rather than historical repeat totals.
    accepted = [0] * k
    proposed = [0] * k
    run_root = stage / "runs" / dataset / f"b{b}" / cid
    for log in sorted(run_root.glob("*spec_metrics*.json")):
        outcomes = {int(e["step"]): e["requests"] for e in json.loads(log.read_text())}
        steps = json.loads(log.with_name(log.name.replace("spec_metrics", "step_timings")).read_text())["steps"]
        for step in steps:
            if int(step.get("new_requests") or 0) or not int(step.get("scheduled_tokens") or 0):
                continue
            for request in outcomes.get(int(step["step"]), []):
                for position in range(int(request["proposed_draft_tokens"])):
                    proposed[position] += 1
                    accepted[position] += int(request["accepted_by_position"][position])
    pair_index = [r for r in l0 if r["dataset"] == dataset and int(r["concurrency"]) == b]
    sd_l0 = next(r for r in pair_index if r["method"].lower().startswith("eagle3") and int(r["k"]) == k) if k else None
    ar_l0 = next(r for r in pair_index if int(r["k"]) == 0)
    layer_rows = [r for r in read_csv(root / "L2_layerwise/layer_gpu_projection.csv") if r["case_id"] == cid]
    family_rows = [r for r in read_csv(root / "L3_kernel_level/L3_1_kernel_family/kernel_family_summary.csv") if r["case_id"] == cid]
    trace_file = root / "L2_layerwise" / dataset / f"b{b}" / cid / f"{method}_k{k}_offline_b{b}.json"
    trace_tokens = sum(int(r["completion_tokens"]) for r in json.loads(trace_file.read_text())["results"])
    report = (trace_file.parent / "decode_nvtx_kernels.json").read_text()
    start = re.search(r"(?m)^\[\s*$", report)
    kernel_report = json.loads(report[start.start():report.rfind("]") + 1])
    module_ns = {"attention": 0, "mlp": 0}
    for row in kernel_report:
        module = re.fullmatch(r":target_layer_\d+_(attention|mlp)", row.get("NVTX Range", ""))
        if module:
            module_ns[module[1]] += row["Total Time (ns)"]
    selection = [r for r in read_csv(root / "L3_kernel_level/L3_2_hot_kernel_selection/ncu_selection.csv")
                 if r["case_id"] == cid and "eagle3" in r["comparison_group_id"]][0]
    capture_spec = json.loads((root / "L3_kernel_level/L3_2_hot_kernel_selection/ncu_selection.json").read_text())
    capture = next(item for item in capture_spec["cases"] if item["case"]["case_id"] == cid
                   and item["kernel_name"] == selection["kernel_name"])
    capture_id = capture.get("selection_id", cid)
    ncu_dir = root / "L4_ncu" / dataset / f"b{b}" / capture_id
    ncu_status = json.loads((ncu_dir / "execution_status.json").read_text())
    raw = (ncu_dir / "hot_kernel_raw.txt").read_text(errors="replace")
    shape = re.search(r"\((\d+), (\d+), (\d+)\)x\((\d+), (\d+), (\d+)\), Context", raw)
    if shape is None:
        raise ValueError(f"NCU launch geometry missing: {capture_id}")
    ncu_grid = "x".join(shape.groups()[:3])
    ncu_block = "x".join(shape.groups()[3:])
    ncu_metrics = read_csv(root / "L4_ncu/ncu_metrics.csv")
    metric_keys = {"gpu__time_duration.sum", "dram__bytes.sum.per_second",
                   "sm__throughput.avg.pct_of_peak_sustained_elapsed", "launch__grid_size"}
    return {
        "case_id": cid, "dataset": dataset, "B": b, "K": k, "method": method,
        "prompt_ids": case["source_ids"],
        "l0_mean_tokens_per_second": float((sd_l0 or ar_l0)["tokens_per_second_mean"]),
        "l0_mean_elapsed_s": float((sd_l0 or ar_l0)["e2e_ms_mean"]) / 1000,
        "l0_throughput_speedup": float((sd_l0 or ar_l0)["throughput_speedup_vs_ar"]),
        "l1": {
            "repeats": len(step_rows), "elapsed_s": elapsed, "output_tokens": output_tokens,
            "decode_steps": mean(step_rows, "decode_steps"),
            "mean_step_ms": mean(step_rows, "mean_decode_step_ms"),
            "draft_ms_step": mean(step_rows, "drafting_ms"),
            "verify_ms_step": mean(step_rows, "verification_ms"),
            "draft_total_ms": float(phase["mean_drafting_ms"]),
            "verify_total_ms": float(phase["mean_target_verification_ms"]),
            "acceptance": sum(accepted) / sum(proposed) if sum(proposed) else None,
            "accepted_by_position": accepted, "proposed_by_position": proposed,
        },
        "l2_layers": [{"layer": int(r["layer"]), "role": r["role"], "gpu_projected_ms": float(r["gpu_projected_ms"])}
                      for r in layer_rows],
        "l2_output_tokens": trace_tokens,
        "l2_module_kernel_ms": {name: ns / 1e6 for name, ns in module_ns.items()},
        "l3_families": [{"family": r["family"], "ms": float(r["kernel_sum_ms"]), "launches": int(r["launches"])}
                        for r in family_rows],
        "l3_selection": selection,
        "l4_capture": {"grid": ncu_grid, "block": ncu_block,
                       "matches_nsys_shape": ncu_grid == selection["grid"] and ncu_block == selection["block"],
                       "max_tokens": ncu_status.get("effective_max_tokens"),
                       "max_model_len": ncu_status.get("effective_max_len"),
                       "gpu_memory_utilization": ncu_status.get("effective_gpu_util"),
                       "prompt_compact_tokens": ncu_status.get("prompt_compact_tokens", 0)},
        "l4_metrics": {r["metric"]: {"value": r["value"], "unit": r["unit"]} for r in ncu_metrics
                       if r["selection_id"] == capture_id and r["metric"] in metric_keys
                       and r["kernel"] == selection["kernel_name"]},
    }


def main():
    root = Path(sys.argv[1]).resolve()
    probe = root / "comparisons/eagle3_b2_k2"
    l0 = read_csv(root / "L0_end_to_end/benchmark/eagle3/cell_summary.csv")
    pairs = {
        "instructcoder": "instructcoder_b8_ar_p9",
        "sharegpt": "sharegpt_b8_ar_p11",
    }
    cases = []
    for data_root, selection_file in ((probe, probe / "selected_l1_cases.json"),
                                       (root, root / "selected_l1_cases.json")):
        selection = json.loads(selection_file.read_text())
        for case in selection["cases"]:
            cid = case["case_id"]
            if data_root == probe or cid in pairs.values() or cid in {
                "instructcoder_b8_eagle3_k8_worst", "sharegpt_b8_eagle3_k8_worst"
            }:
                cases.append(summarize(data_root, case, l0))
    if len(cases) != 8:
        raise ValueError(f"Expected eight cases, found {len(cases)}")
    output = probe / "b2_k2_vs_b8_k8.json"
    output.write_text(json.dumps({"comparison": "Each EAGLE-3 point uses its own prompt-matched AR. B, K, and the selected prompt batches differ between points.", "cases": cases}, indent=2) + "\n")
    rows = []
    for case in cases:
        layer_draft = sum(row["gpu_projected_ms"] for row in case["l2_layers"] if row["role"] == "draft")
        kernel_ms = sum(row["ms"] for row in case["l3_families"])
        row = {key: case[key] for key in ("case_id", "dataset", "B", "K", "method",
                                          "l0_mean_elapsed_s", "l0_mean_tokens_per_second", "l0_throughput_speedup")}
        row.update({f"l1_{key}": value for key, value in case["l1"].items() if not isinstance(value, list)})
        row.update({"l2_capture_output_tokens": case["l2_output_tokens"],
                    "l2_draft_projected_ms": layer_draft,
                    "l3_kernel_sum_ms_per_output_token": kernel_ms / case["l2_output_tokens"],
                    "l4_captured_grid": case["l4_capture"]["grid"],
                    "l4_matches_nsys_shape": case["l4_capture"]["matches_nsys_shape"]})
        rows.append(row)
    with (probe / "b2_k2_vs_b8_k8.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
