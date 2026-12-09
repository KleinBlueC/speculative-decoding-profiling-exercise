#!/usr/bin/env python3
"""Join parallel phase-time and speculative-progress views by scheduler step."""
from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[5]


# Keep row writing deterministic so summaries can be diffed across profile revisions.
def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    root = Path(__import__("os").environ.get("PROFILE_HIERARCHICAL_RESULTS", "/results"))
    selected_path = Path(__import__("os").environ.get(
        "PROFILE_SELECTED_CASES", "/experiments/hierarchical_profile/results/selected_l1_cases.json"))
    selection = json.loads(selected_path.read_text(encoding="utf-8"))
    step_rows, request_rows, case_rows = [], [], []

    # L1 timings and L2 token outcomes are parallel measurements from the same run.
    # Scheduler-step ID is their join key; token outcomes are not a timing sub-phase.
    for case in selection["cases"]:
        dataset, method, batch, k = case["dataset"], case["method"], int(case["concurrency"]), int(case["k"])
        case_root = root / "L1_scheduler_step" / "runs" / dataset / f"b{batch}" / case["case_id"]
        for repeat in range(1, int(json.loads((case_root / "case_manifest.json").read_text())["measured_repeats"]) + 1):
            decode_rows = []
            base = case_root / f"{method}_k{k}"
            run = json.loads(Path(f"{base}_offline_b{batch}_r{repeat}.json").read_text(encoding="utf-8"))
            timings = json.loads(Path(f"{base}_step_timings_b{batch}_r{repeat}.json").read_text(encoding="utf-8"))
            metrics_path = Path(f"{base}_spec_metrics_b{batch}_r{repeat}.json")
            metric_events = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else []
            metrics_by_step = {int(event["step"]): event.get("requests", []) for event in metric_events}
            for event in timings.get("steps", []):
                step = int(event.get("step", 0))
                phases = event.get("phase_ms", {}) or {}
                proposed = accepted = rejected = sampled = fallback = 0
                requests = metrics_by_step.get(step, [])
                for request in requests:
                    proposed += int(request.get("proposed_draft_tokens", 0))
                    accepted += int(request.get("accepted_prefix_tokens", 0))
                    rejected += int(request.get("rejected_draft_tokens", 0))
                    sampled += int(request.get("sampled_output_tokens_this_step", 0))
                    fallback += int(request.get("target_fallback_or_bonus_tokens", 0))
                    request_rows.append({
                        "case_id": case["case_id"], "dataset": dataset, "B": batch,
                        "method": method, "k": k, "repeat": repeat, "step": step,
                        "request_id": request.get("request_id"),
                        "proposed_tokens": request.get("proposed_draft_tokens", 0),
                        "accepted_prefix_tokens": request.get("accepted_prefix_tokens", 0),
                        "rejected_tokens": request.get("rejected_draft_tokens", 0),
                        "sampled_output_tokens": request.get("sampled_output_tokens_this_step", 0),
                        "fallback_or_bonus_tokens": request.get("target_fallback_or_bonus_tokens", 0),
                    })
                decode_only = int(event.get("new_requests") or 0) == 0 and int(event.get("scheduled_tokens") or 0) > 0
                row = {
                    "case_id": case["case_id"], "dataset": dataset, "B": batch,
                    "method": method, "k": k, "role": case["role"], "repeat": repeat,
                    "step": step, "new_requests": event.get("new_requests"),
                    "scheduled_tokens": event.get("scheduled_tokens"), "decode_only": decode_only,
                    "step_ms": float(event.get("step_ms", 0.0)),
                    "drafting_ms": sum(map(float, phases.get("drafting", []))),
                    "target_verification_ms": sum(map(float, phases.get("target_verification", []))),
                    "sampling_ms": sum(map(float, phases.get("sampling", []))),
                    "rejection_sampling_ms": sum(map(float, phases.get("rejection_sampling", []))),
                    "system_overhead_ms": float(event.get("system_overhead_ms", 0.0)),
                    "proposed_tokens": proposed, "accepted_tokens": accepted,
                    "rejected_tokens": rejected, "sampled_output_tokens": sampled,
                    "fallback_or_bonus_tokens": fallback,
                    "acceptance_rate": accepted / proposed if proposed else None,
                }
                step_rows.append(row)
                if decode_only:
                    decode_rows.append(row)
            case_rows.append({
                "case_id": case["case_id"], "dataset": dataset, "B": batch,
                "method": method, "k": k, "role": case["role"], "repeat": repeat,
                "output_tokens": sum(int(item.get("completion_tokens", 0)) for item in run.get("results", [])),
                "decode_steps": len(decode_rows),
                "mean_decode_step_ms": statistics.mean([r["step_ms"] for r in decode_rows]) if decode_rows else None,
                "drafting_ms": statistics.mean([r["drafting_ms"] for r in decode_rows]) if decode_rows else None,
                "verification_ms": statistics.mean([r["target_verification_ms"] for r in decode_rows]) if decode_rows else None,
                "sampling_rejection_ms": statistics.mean([r["sampling_ms"] + r["rejection_sampling_ms"] for r in decode_rows]) if decode_rows else None,
                "system_overhead_ms": statistics.mean([r["system_overhead_ms"] for r in decode_rows]) if decode_rows else None,
                "proposed_tokens": sum(r["proposed_tokens"] for r in decode_rows),
                "accepted_tokens": sum(r["accepted_tokens"] for r in decode_rows),
                "rejected_tokens": sum(r["rejected_tokens"] for r in decode_rows),
                "sampled_output_tokens": sum(r["sampled_output_tokens"] for r in decode_rows),
                "acceptance_rate": (sum(r["accepted_tokens"] for r in decode_rows)
                                    / max(1, sum(r["proposed_tokens"] for r in decode_rows))),
                "source_ids": ";".join(map(str, case["source_ids"])),
            })

    # Write the joined step view, request-level outcomes, and repeat summaries.
    out = root / "L1_scheduler_step" / "L1_2_request_outcomes"
    write_csv(out / "generation_step_events.csv", step_rows)
    write_csv(out / "generation_step_requests.csv", request_rows)
    write_csv(out / "generation_step_repeat_summary.csv", case_rows)
    (out / "completion.json").write_text(json.dumps({
        "cases_expected": len(selection["cases"]),
        "step_events": len(step_rows), "request_step_events": len(request_rows),
        "decode_rows": len(case_rows),
        "source_selection": str(selected_path),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"L1_2_ANALYSIS_OK cases={len(case_rows)} steps={len(step_rows)} request_events={len(request_rows)}")


if __name__ == "__main__":
    main()
