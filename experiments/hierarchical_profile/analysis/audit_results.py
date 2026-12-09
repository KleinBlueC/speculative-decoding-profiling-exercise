#!/usr/bin/env python3
"""Audit completeness and cross-level identity for the hierarchical profile run."""
from __future__ import annotations
import hashlib
import csv, json, os, re, sqlite3
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get("PROFILE_HIERARCHICAL_RESULTS", "/results"))
SELECTED = Path(os.environ.get("PROFILE_SELECTED_CASES", str(ROOT / "selected_l1_cases.json")))
L0_ROOT = Path(os.environ.get("PROFILE_L0_ROOT", "/l0_archive/benchmark"))
L0_PLAN = Path(os.environ.get("PROFILE_L0_PLAN", "/experiments/hierarchical_profile/inputs/plans/l0_matrix_plan.json"))
HIERARCHY = Path(os.environ.get("PROFILE_HIERARCHY_ROOT", "/experiments/hierarchical_profile"))
TRACES = Path(os.environ.get("PROFILE_TRACE_ROOT", "/data/prompt_traces"))
checks: list[dict] = []
errors: list[str] = []
warnings: list[str] = []

def check(name: str, passed: bool, detail: str, severity: str = "error") -> None:
    checks.append({"name": name, "passed": bool(passed), "detail": detail})
    if not passed:
        (errors if severity == "error" else warnings).append(f"{name}: {detail}")

def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def report_rows(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"(?m)^\[\s*$", text)
    end = text.rfind("]")
    if not match or end <= match.start():
        raise ValueError(f"No JSON array in {path}")
    return json.loads(text[match.start():end + 1])

def source_ids(row: dict) -> list[str]:
    value = row.get("source_ids", "")
    if isinstance(value, list):
        return list(map(str, value))
    if not value:
        return []
    try:
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return list(map(str, parsed))
    except (json.JSONDecodeError, TypeError):
        pass
    return [x for x in re.split(r"[;,|]", str(value)) if x]

def main() -> None:
    plan = json.loads((HIERARCHY / "inputs/plans/hierarchical_profile_plan.json").read_text())
    selection = json.loads(SELECTED.read_text())
    l0_plan = json.loads(L0_PLAN.read_text())
    cases = selection["cases"]
    trace_hashes = {}
    for ds, spec in l0_plan["datasets"].items():
        actual = hashlib.sha256((TRACES / f"{ds}_30.jsonl").read_bytes()).hexdigest()
        trace_hashes[ds] = actual
        check(f"L0 {ds} trace hash", actual == spec["sha256"], f"actual={actual}; expected={spec['sha256']}")

    # Recheck all expected L0 cells and exact AR/speculative prompt pairing.
    l0_counts = {}
    for alg, label in (("eagle3", "EAGLE3"), ("ngram", "Ngram")):
        rows = read_csv(L0_ROOT / alg / "run_summary.csv")
        l0_counts[alg] = len(rows)
        index = {(r["dataset"], int(r["concurrency"]), r["method"], int(r["k"]), int(r["repeat"])): r for r in rows}
        missing = []
        mismatches = []
        for ds in ("sharegpt", "instructcoder"):
            for batch in (1, 2, 4, 6, 8):
                for rep in range(1, 6):
                    ar = index.get((ds, batch, "AR", 0, rep))
                    if ar is None: missing.append(f"{ds}/B{batch}/AR/r{rep}")
                    for k in (1, 2, 4, 6, 8):
                        sd = index.get((ds, batch, f"{label} k{k}", k, rep))
                        if sd is None: missing.append(f"{ds}/B{batch}/{label}/k{k}/r{rep}")
                        elif ar and sd.get("source_ids") != ar.get("source_ids"):
                            mismatches.append(f"{ds}/B{batch}/k{k}/r{rep}")
        check(f"L0 {alg} coverage", len(rows) == 300 and not missing,
              f"rows={len(rows)}/300; missing={missing[:5]}")
        check(f"L0 {alg} paired prompts", not mismatches,
              f"mismatches={mismatches[:5]}")

    expected_hash = {ds: data["sha256"] for ds, data in l0_plan["datasets"].items()}
    l1_bad = []
    expected_repeats = 0
    for case in cases:
        ds, method, k, batch = case["dataset"], case["method"], int(case["k"]), int(case["concurrency"])
        out = ROOT / "L1_scheduler_step" / "runs" / ds / f"b{batch}" / case["case_id"]
        status = json.loads((out / "execution_status.json").read_text())
        if status.get("status") != "completed": l1_bad.append(f"{case['case_id']}:status")
        manifest = json.loads((out / "case_manifest.json").read_text())
        if manifest.get("case", {}).get("source_ids") != case["source_ids"]: l1_bad.append(f"{case['case_id']}:manifest_ids")
        trace = (TRACES / f"{ds}_30.jsonl").read_bytes()
        if hashlib.sha256(trace).hexdigest() != expected_hash[ds]: l1_bad.append(f"{case['case_id']}:trace_file_hash")
        expected_repeats += int(manifest["measured_repeats"])
        for rep in range(1, int(manifest["measured_repeats"]) + 1):
            base = out / f"{method}_k{k}"
            raw = json.loads(Path(f"{base}_offline_b{batch}_r{rep}.json").read_text())
            if raw.get("profile_level") != "L1": l1_bad.append(f"{case['case_id']}:level_r{rep}")
            if list(map(str, raw.get("selected_source_ids", []))) != list(map(str, case["source_ids"])): l1_bad.append(f"{case['case_id']}:ids_r{rep}")
            if raw.get("trace_sha256") != expected_hash[ds]: l1_bad.append(f"{case['case_id']}:hash_r{rep}")
            for suffix in ("step_timings", "spec_metrics"):
                if not Path(f"{base}_{suffix}_b{batch}_r{rep}.json").is_file(): l1_bad.append(f"{case['case_id']}:{suffix}_r{rep}")
    check("L1 artifacts and L0 identity", not l1_bad, f"cases={len(cases)}; issues={l1_bad[:8]}")

    l1_summary = read_csv(ROOT / "L1_scheduler_step" / "L1_1_phase_timing" / "phase_case_summary.csv")
    l1_steps = read_csv(ROOT / "L1_scheduler_step" / "L1_1_phase_timing" / "phase_step_events.csv")
    l2_steps = read_csv(ROOT / "L1_scheduler_step" / "L1_2_request_outcomes" / "generation_step_events.csv")
    l2_requests = read_csv(ROOT / "L1_scheduler_step" / "L1_2_request_outcomes" / "generation_step_requests.csv")
    l2_repeats = read_csv(ROOT / "L1_scheduler_step" / "L1_2_request_outcomes" / "generation_step_repeat_summary.csv")
    l2_bad = []
    if len(l1_summary) != len(cases): l2_bad.append(f"L1 cases={len(l1_summary)}")
    if len(l2_repeats) != expected_repeats: l2_bad.append(f"L2 repeat summaries={len(l2_repeats)}")
    if len(l1_steps) != len(l2_steps): l2_bad.append(f"L1/L2 step rows={len(l1_steps)}/{len(l2_steps)}")
    if len(l2_requests) == 0: l2_bad.append("no request-step rows")
    if len({(r["case_id"], r["repeat"], r["step"]) for r in l2_steps}) != len(l2_steps): l2_bad.append("duplicate case/repeat/step key")
    l2_completion = json.loads((ROOT / "L1_scheduler_step" / "L1_2_request_outcomes" / "completion.json").read_text())
    if l2_completion.get("step_events") != len(l2_steps): l2_bad.append("completion step count mismatch")
    if l2_completion.get("request_step_events") != len(l2_requests): l2_bad.append("completion request-step count mismatch")
    check("L1_1-L1_2 shared scheduler-step alignment", not l2_bad,
          f"L1 cases={len(l1_summary)}, step rows={len(l2_steps)}, request-step rows={len(l2_requests)}, issues={l2_bad}")

    l2_trace_bad = []
    l2_kernel_counts = Counter()
    for case in cases:
        ds, method, k, batch = case["dataset"], case["method"], int(case["k"]), int(case["concurrency"])
        out = ROOT / "L2_layerwise" / ds / f"b{batch}" / case["case_id"]
        required = [out / "capture.nsys-rep", out / "capture.sqlite", out / "decode_nvtx_projection.json", out / "decode_nvtx_kernels.json"]
        if any(not p.is_file() or p.stat().st_size == 0 for p in required): l2_trace_bad.append(f"{case['case_id']}:missing_capture_or_report")
        status_path = out / "execution_status.json"
        if not status_path.is_file() or json.loads(status_path.read_text()).get("status") != "completed": l2_trace_bad.append(f"{case['case_id']}:status")
        raw_path = out / f"{method}_k{k}_offline_b{batch}.json"
        if not raw_path.is_file(): l2_trace_bad.append(f"{case['case_id']}:raw_result")
        else:
            raw = json.loads(raw_path.read_text())
            if raw.get("profile_level") != "L2": l2_trace_bad.append(f"{case['case_id']}:level")
            if list(map(str, raw.get("selected_source_ids", []))) != list(map(str, case["source_ids"])): l2_trace_bad.append(f"{case['case_id']}:prompt_ids")
            if raw.get("trace_sha256") != expected_hash[ds]: l2_trace_bad.append(f"{case['case_id']}:trace_hash")
        try:
            projection = report_rows(out / "decode_nvtx_projection.json")
            layers = [x for x in projection if re.fullmatch(r":(target|draft)_layer_\d+", x.get("Range", ""))]
            if not any(x.get("Range", "").startswith(":target_layer_") for x in layers): l2_trace_bad.append(f"{case['case_id']}:no_target_layer_projection")
            with sqlite3.connect(out / "capture.sqlite") as con:
                measured = con.execute("SELECT start,end FROM NVTX_EVENTS WHERE text LIKE 'measured_generate%' ORDER BY start LIMIT 1").fetchone()
                if not measured: l2_trace_bad.append(f"{case['case_id']}:no_measured_nvtx")
                else:
                    events = con.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND start<?", measured).fetchone()[0]
                    l2_kernel_counts[case["case_id"]] = events
                    if events == 0: l2_trace_bad.append(f"{case['case_id']}:no_cuda_kernels")
        except Exception as exc:
            l2_trace_bad.append(f"{case['case_id']}:parse:{type(exc).__name__}:{exc}")
    check("L0 selection to L2 trace continuity", not l2_trace_bad, f"cases={len(cases)}; issues={l2_trace_bad[:10]}")

    l3_bad = []
    layer_rows = read_csv(ROOT / "L2_layerwise" / "layer_gpu_projection.csv")
    kernel_rows = read_csv(ROOT / "L3_kernel_level" / "L3_1_kernel_family" / "kernel_instances_decode.csv")
    family_rows = read_csv(ROOT / "L3_kernel_level" / "L3_1_kernel_family" / "kernel_family_summary.csv")
    for case in cases:
        cid = case["case_id"]
        if not any(r["case_id"] == cid and r["role"] == "target" for r in layer_rows): l3_bad.append(f"{cid}:no_target_layer_rows")
        if not any(r["case_id"] == cid for r in kernel_rows): l3_bad.append(f"{cid}:no_kernel_rows")
        if not any(r["case_id"] == cid for r in family_rows): l3_bad.append(f"{cid}:no_family_rows")
    l3_2_selection_path = ROOT / "L3_kernel_level" / "L3_2_hot_kernel_selection" / "ncu_selection.json"
    l3_2_items = json.loads(l3_2_selection_path.read_text())["cases"]
    l3_2_sd = [x for x in l3_2_items if x["case"]["method"] != "ar"]
    roles = set(os.environ.get("PROFILE_HOT_KERNEL_ROLES", "worst").split(","))
    expected_hot = sum(c["method"] != "ar" and c["role"] in roles for c in cases)
    if len(l3_2_sd) != expected_hot:
        l3_bad.append(f"L3_2 speculative selections={len(l3_2_sd)}/{expected_hot}")
    for item in l3_2_sd:
        case = item["case"]
        if not item.get("kernel_name") or int(item.get("launch_skip", -1)) < 0: l3_bad.append(f"{case['case_id']}:invalid_hot_kernel_selection")
    check("L2 to L3 attribution continuity", not l3_bad,
          f"layer rows={len(layer_rows)}, kernel rows={len(kernel_rows)}, families={len(family_rows)}, L3_2 selections={len(l3_2_items)}; issues={l3_bad[:10]}")

    ncu_bad = []
    metric_rows = read_csv(ROOT / "L4_ncu" / "ncu_metrics.csv")
    metrics_by_selection = Counter(r.get("selection_id", r["case_id"]) for r in metric_rows)
    for item in l3_2_items:
        case = item["case"]; capture_id = item.get("selection_id", case["case_id"]); out = ROOT / "L4_ncu" / case["dataset"] / f"b{case['concurrency']}" / capture_id
        status_path=out/"execution_status.json"; rep=out/"hot_kernel.ncu-rep"; raw=out/"hot_kernel_raw.txt"
        ncu_status=json.loads(status_path.read_text()) if status_path.is_file() else {}
        if ncu_status.get("status") != "completed": ncu_bad.append(f"{case['case_id']}:status")
        if not rep.is_file() or rep.stat().st_size == 0: ncu_bad.append(f"{case['case_id']}:missing_ncu_report")
        if not raw.is_file() or raw.stat().st_size == 0: ncu_bad.append(f"{case['case_id']}:missing_raw_counters")
        if metrics_by_selection[capture_id] == 0: ncu_bad.append(f"{capture_id}:no_parsed_counter_rows")
        if ncu_status.get("selected_kernel") != item["kernel_name"]: ncu_bad.append(f"{capture_id}:kernel_identity")
        if ncu_status.get("selection_id", case["case_id"]) != capture_id: ncu_bad.append(f"{capture_id}:selection_identity")
    check("L3_2 to L4 NCU continuity", not ncu_bad,
          f"selected launches={len(l3_2_items)}, parsed counter rows={len(metric_rows)}, issues={ncu_bad[:10]}")

    report = {"profile_id": plan["profile_id"], "status": "passed" if not errors else "failed",
              "l0_raw_run_rows_per_method": l0_counts, "selected_l1_l2_cases": len(cases),
              "l1_1_phase_steps": len(l1_steps), "l1_2_steps": len(l2_steps),
              "l1_2_request_step_events": len(l2_requests), "l2_kernel_activity_counts": dict(l2_kernel_counts),
              "l2_layer_projection_rows": len(layer_rows), "l3_1_kernel_launch_rows": len(kernel_rows),
              "l3_2_ncu_selections": len(l3_2_items), "l4_counter_rows": len(metric_rows),
              "checks": checks, "errors": errors, "warnings": warnings}
    (ROOT / "hierarchical_data_quality_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "checks": len(checks), "errors": errors[:10],
                      "warnings": warnings, "l2_cases": len(l2_kernel_counts), "l3_2": len(l3_2_items),
                      "l4_counter_rows": len(metric_rows)}, indent=2))
    if errors: raise SystemExit(1)

if __name__ == "__main__": main()
