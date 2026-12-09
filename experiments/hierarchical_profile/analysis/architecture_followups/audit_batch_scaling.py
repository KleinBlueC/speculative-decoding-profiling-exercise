#!/usr/bin/env python3
"""Check fixed-prompt batch-scaling outputs, pairing, repeats, and runtime limits."""
from __future__ import annotations
import json, os
from pathlib import Path

PLAN = Path(os.environ.get("ARCH_FOLLOWUP_PLAN", "/experiments/hierarchical_profile/inputs/plans/batch_scaling_confirmatory_plan.json"))
RESULTS = Path(os.environ.get("ARCH_FOLLOWUP_RESULTS", "/results"))


def main() -> None:
    plan = json.loads(PLAN.read_text())
    root = RESULTS / plan.get("results_subdir", "batch_scaling")
    errors: list[str] = []
    checked = 0
    for batch in plan["batch_sizes"]:
        ids = plan["source_ids"][:batch]
        for config in plan["methods"]:
            method, k = config["method"], int(config["k"])
            cid = f"sharegpt_b{batch}_{method}_k{k}"
            cell = root / f"b{batch}" / f"{method}_k{k}"
            try:
                status = json.loads((cell / "execution_status.json").read_text())
            except Exception as exc:
                errors.append(f"{cid}: missing status ({exc})")
                continue
            if status.get("status") != "completed":
                errors.append(f"{cid}: status={status.get('status')}")
            out = Path(status.get("effective_output_dir", ""))
            container_root = Path("/results") / plan.get("results_subdir", "batch_scaling")
            if not out.exists() and str(out).startswith(str(container_root) + "/"):
                out = root / out.relative_to(container_root)
            if not out.exists():
                errors.append(f"{cid}: missing output dir {out}")
                continue
            if status.get("source_ids") != ids:
                errors.append(f"{cid}: status prompt ids mismatch")
            for repeat in range(1, int(plan["measured_repeats"]) + 1):
                raw_path = out / f"{method}_k{k}_offline_b{batch}_r{repeat}.json"
                step_path = out / f"{method}_k{k}_step_timings_b{batch}_r{repeat}.json"
                spec_path = out / f"{method}_k{k}_spec_metrics_b{batch}_r{repeat}.json"
                try:
                    raw = json.loads(raw_path.read_text())
                    step = json.loads(step_path.read_text())
                    json.loads(spec_path.read_text())
                except Exception as exc:
                    errors.append(f"{cid}/r{repeat}: artifact error ({exc})")
                    continue
                checked += 1
                if raw.get("selected_source_ids") != ids:
                    errors.append(f"{cid}/r{repeat}: prompt ids mismatch")
                for key, expected in (("max_model_len", plan["max_model_len"]),
                                      ("max_tokens", plan["max_tokens"]),
                                      ("max_num_batched_tokens", plan["max_num_batched_tokens"])):
                    if int(raw.get(key, -1)) != int(expected):
                        errors.append(f"{cid}/r{repeat}: {key}={raw.get(key)} expected={expected}")
                actual_util = raw.get("runtime_config", {}).get("gpu_memory_utilization")
                if actual_util is None or abs(float(actual_util) - float(plan["gpu_memory_utilization"])) > 1e-6:
                    errors.append(f"{cid}/r{repeat}: gpu utilization={actual_util} expected={plan['gpu_memory_utilization']}")
                if len(raw.get("results", [])) != batch:
                    errors.append(f"{cid}/r{repeat}: requests={len(raw.get('results', []))} expected={batch}")
                if float(raw.get("elapsed_s", 0)) <= 0 or not step:
                    errors.append(f"{cid}/r{repeat}: invalid timing data")
                if plan.get("ignore_eos") and any(int(x.get("completion_tokens", -1)) != int(plan["max_tokens"]) for x in raw.get("results", [])):
                    errors.append(f"{cid}/r{repeat}: output tokens did not hit fixed cap")
    report = {"experiment_id": plan["experiment_id"], "expected_cells": len(plan["batch_sizes"]) * len(plan["methods"]),
              "expected_repeats_per_cell": plan["measured_repeats"], "checked_repeat_rows": checked,
              "errors": errors, "status": "passed" if not errors else "failed"}
    root.mkdir(parents=True, exist_ok=True)
    (root / "data_quality_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
