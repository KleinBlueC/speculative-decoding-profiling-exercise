#!/usr/bin/env python3
"""L1 shared run for parallel L1_1 phase timings and L1_2 request outcomes.

PROFILE MAP: run_cell mode=phase; stage_hooks wraps execute_model/sample/speculator,
records synchronized scheduler-step phases and per-request speculative outcomes;
NVTX provides context ranges, with no external Nsight collector.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[5]
PLAN_PATH = REPO / "experiments/hierarchical_profile/inputs/plans/hierarchical_profile_plan.json"
SELECTION_PATH = Path(os.environ.get("PROFILE_SELECTED_CASES",
    "/experiments/hierarchical_profile/results/selected_l1_cases.json"))


# Resolve all inputs and preserve the parent L0 identity in each case directory.
def main() -> None:
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    core_root = Path(os.environ.get("PROFILE_CORE_ROOT", "/experiments/profiling_core"))
    hierarchy_root = Path(os.environ.get("PROFILE_HIERARCHY_ROOT", "/experiments/hierarchical_profile"))
    results_root = Path(os.environ.get("PROFILE_HIERARCHICAL_RESULTS", "/results"))
    trace_root = Path(os.environ.get("PROFILE_TRACE_ROOT", "/data"))
    runner = Path(os.environ.get("PROFILE_RUNNER", str(core_root / "runtime/run_cell.py")))
    measured_repeats = int(os.environ.get("PROFILE_PROFILE_REPEATS", plan["profile_policy"]["measured_repeats"]))
    failures = []

    # Execute one matched prompt batch per selected condition, with AR shared by matching IDs.
    for case in selection["cases"]:
        dataset = case["dataset"]
        workload = plan["datasets"][dataset]
        method, k, batch = case["method"], int(case["k"]), int(case["concurrency"])
        # One shared L1 run supplies both parallel scheduler-step views.
        case_root = results_root / "L1_scheduler_step" / "runs" / dataset / f"b{batch}" / case["case_id"]
        case_root.mkdir(parents=True, exist_ok=True)
        manifest_path = case_root / "case_manifest.json"
        manifest_path.write_text(json.dumps({
            "profile_id": plan["profile_id"], "profile_level": "L1",
            "case": case, "measured_repeats": measured_repeats,
            "trace_sha256": next((d.get("sha256") for d in json.loads(
                (REPO / "experiments/hierarchical_profile/inputs/plans/l0_matrix_plan.json").read_text()
            )["datasets"].values() if d["file"].endswith(workload["trace"])), None),
        }, indent=2) + "\n", encoding="utf-8")

        # Resume only when all expected repeat outputs and timing sidecars are present.
        outputs_ok = all(
            (case_root / f"{method}_k{k}_offline_b{batch}_r{repeat}.json").is_file()
            and (case_root / f"{method}_k{k}_step_timings_b{batch}_r{repeat}.json").is_file()
            and (case_root / f"{method}_k{k}_spec_metrics_b{batch}_r{repeat}.json").is_file()
            for repeat in range(1, measured_repeats + 1)
        )
        if outputs_ok:
            print(f"SKIP_COMPLETE {case['case_id']}", flush=True)
            continue

        env = os.environ.copy()
        # PROFILE MAP: L1 / phase / collector=none. Hook switches come from the
        # central mode preset; keep workload parameters below, not hook toggles.
        env.update({
            "PROFILE_CORE_ROOT": str(core_root),
            "PROFILE_HIERARCHY_ROOT": str(hierarchy_root),
            "PROFILE_LEVEL": "L1",
            "PROFILE_EXPERIMENT_ID": plan["profile_id"],
            "PROFILE_RUN_MODE": "phase",
            "PROFILE_CAPTURE_TOOL": "none",
            "PROFILE_MODEL": "/models",
            "PROFILE_CONCURRENCY": str(batch),
            "PROFILE_METHOD": method,
            "PROFILE_K": str(k),
            "PROFILE_TRACE": str(trace_root / workload["trace"]),
            "PROFILE_OUT": str(case_root),
            "PROFILE_PROMPT_IDS": ",".join(map(str, case["source_ids"])),
            "PROFILE_MEASURED_REPEATS": str(measured_repeats),
            "PROFILE_WARMUP_TOKENS": os.environ.get(
                "PROFILE_WARMUP_TOKENS", str(plan["profile_policy"]["warmup_tokens"])),
            "PROFILE_WARMUP_REPEATS": os.environ.get(
                "PROFILE_WARMUP_REPEATS", str(plan["profile_policy"].get("warmup_repeats", 3))),
            "PROFILE_MAX_TRACE_SAMPLES": "30",
            "PROFILE_MAX_NUM_SEQS": str(batch),
            "PROFILE_MAX_TOKENS": str(workload["max_tokens"]),
            "PROFILE_MAX_LEN": str(workload["max_model_len"]),
            "PROFILE_MAX_BATCHED_TOKENS": str(workload["max_num_batched_tokens"]),
            "PROFILE_IGNORE_EOS": "1" if workload["ignore_eos"] else "0",
            "PROFILE_ENABLE_THINKING": "1" if workload["enable_thinking"] else "0",
            "PROFILE_GPU_UTIL": str(case["gpu_memory_utilization"]),
            "PROFILE_ENFORCE_EAGER": os.environ.get("PROFILE_ENFORCE_EAGER", "1"),
            "PROFILE_RANDOM_SEED": "1729",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        })
        # Pass graph mode, shape captures, and compatibility switches through to run_cell.
        for name in (
            "PROFILE_EXPECT_CUDAGRAPH", "PROFILE_CUDAGRAPH_MODE",
            "PROFILE_CUDAGRAPH_CAPTURE_SIZES", "PROFILE_COMPILE_MODE",
            "PROFILE_COMPILE_BACKEND", "PROFILE_CPU_OFFLOAD_GB",
            "VLLM_USE_FLASHINFER_SAMPLER", "PROFILE_ATTENTION_BACKEND",
        ):
            value = os.environ.get(f"{name}_B{batch}", os.environ.get(name))
            if value is not None:
                env[name] = value
        if method == "eagle3":
            env["PROFILE_SPEC_MODEL"] = "/drafter"
        status = {"case_id": case["case_id"], "status": "running", "profile_level": "L1"}
        (case_root / "execution_status.json").write_text(json.dumps(status, indent=2) + "\n")
        print(f"L1_START {case['case_id']} repeats={measured_repeats}", flush=True)
        attempts_limit = max(1, int(os.environ.get("PROFILE_MAX_ATTEMPTS", "3")))
        completed = None
        attempts = 0
        for attempt in range(1, attempts_limit + 1):
            attempts = attempt
            with (case_root / "run.log").open("a", encoding="utf-8") as log:
                log.write(f"\nATTEMPT_START={attempt}/{attempts_limit}\n")
                completed = subprocess.run([sys.executable, str(runner)], env=env, stdout=log,
                                           stderr=subprocess.STDOUT, check=False)
            outputs_ok = completed.returncode == 0 and all(
                (case_root / f"{method}_k{k}_offline_b{batch}_r{repeat}.json").is_file()
                and (case_root / f"{method}_k{k}_step_timings_b{batch}_r{repeat}.json").is_file()
                and (case_root / f"{method}_k{k}_spec_metrics_b{batch}_r{repeat}.json").is_file()
                for repeat in range(1, measured_repeats + 1)
            )
            if outputs_ok:
                break
            print(f"L1_RETRY {case['case_id']} attempt={attempt} rc={completed.returncode}", flush=True)
        if completed and completed.returncode == 0 and outputs_ok:
            status.update({"status": "completed", "exit_code": 0, "attempts": attempts, "attempt_limit": attempts_limit})
        else:
            status.update({"status": "failed", "exit_code": completed.returncode if completed else 1,
                           "attempts": attempts, "attempt_limit": attempts_limit,
                           "all_repeat_artifacts_present": outputs_ok})
            failures.append(case["case_id"])
        (case_root / "execution_status.json").write_text(json.dumps(status, indent=2) + "\n")
        print(f"L1_END {case['case_id']} status={status['status']} attempts={attempts} rc={status['exit_code']}", flush=True)

    if failures:
        raise SystemExit(f"L1 selected profiles failed: {failures}")


if __name__ == "__main__":
    main()
