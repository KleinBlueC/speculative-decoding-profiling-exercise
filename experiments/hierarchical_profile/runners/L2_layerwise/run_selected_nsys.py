#!/usr/bin/env python3
"""L2 Nsight Systems layer capture for selected L0 cases.

PROFILE MAP: run_cell mode=nsys_layers; stage_hooks adds step/phase and speculative
metrics plus target/draft layer NVTX ranges; NSYS collects CUDA/NVTX/OSRT activity.
"""
from __future__ import annotations
import json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[4]

def main() -> None:
    plan = json.loads((REPO / "experiments/hierarchical_profile/inputs/plans/hierarchical_profile_plan.json").read_text())
    selected_path = Path(os.environ.get("PROFILE_SELECTED_CASES", "/results/selected_l1_cases.json"))
    selected = json.loads(selected_path.read_text())
    core = Path(os.environ.get("PROFILE_CORE_ROOT", "/experiments/profiling_core"))
    results = Path(os.environ.get("PROFILE_HIERARCHICAL_RESULTS", "/results"))
    traces = Path(os.environ.get("PROFILE_TRACE_ROOT", "/data"))
    runner = Path(os.environ.get("PROFILE_RUNNER", str(core / "runtime/run_cell.py")))
    attempts_limit = max(1, int(os.environ.get("PROFILE_MAX_ATTEMPTS", "3")))
    failures = []

    # Reuse only artifacts with a completed status from this profile level.
    for case in selected["cases"]:
        ds, method, batch, k = case["dataset"], case["method"], int(case["concurrency"]), int(case["k"])
        workload = plan["datasets"][ds]
        out = results / "L2_layerwise" / ds / f"b{batch}" / case["case_id"]
        out.mkdir(parents=True, exist_ok=True)
        rep, db = out / "capture.nsys-rep", out / "capture.sqlite"
        status_path = out / "execution_status.json"
        required = [rep, db, out / "decode_nvtx_projection.json", out / "decode_nvtx_kernels.json"]
        if status_path.is_file() and all(p.is_file() and p.stat().st_size for p in required):
            previous = json.loads(status_path.read_text())
            if previous.get("status") == "completed" and previous.get("profile_level") == "L2":
                print(f"SKIP_COMPLETE {case['case_id']}", flush=True)
                continue

        env = os.environ.copy()
        # PROFILE MAP: L2 / nsys_layers / collector=nsys. Hook switches are in
        # profile_modes.json; this runner owns the external nsys command below.
        env.update({
            "PROFILE_CORE_ROOT": str(core), "PROFILE_LEVEL": "L2", "PROFILE_EXPERIMENT_ID": plan["profile_id"],
            "PROFILE_RUN_MODE": "nsys_layers", "PROFILE_CAPTURE_TOOL": "nsys",
            "PROFILE_MODEL": "/models", "PROFILE_CONCURRENCY": str(batch),
            "PROFILE_METHOD": method, "PROFILE_K": str(k), "PROFILE_TRACE": str(traces / workload["trace"]),
            "PROFILE_OUT": str(out), "PROFILE_PROMPT_IDS": ",".join(map(str, case["source_ids"])),
            "PROFILE_MEASURED_REPEATS": "1",
            "PROFILE_WARMUP_TOKENS": os.environ.get(
                "PROFILE_WARMUP_TOKENS", str(plan["profile_policy"]["warmup_tokens"])),
            "PROFILE_WARMUP_REPEATS": os.environ.get(
                "PROFILE_WARMUP_REPEATS", str(plan["profile_policy"].get("warmup_repeats", 3))),
            "PROFILE_MAX_TRACE_SAMPLES": "30",
            "PROFILE_MAX_NUM_SEQS": str(batch), "PROFILE_MAX_TOKENS": str(workload["max_tokens"]),
            "PROFILE_MAX_LEN": str(workload["max_model_len"]),
            "PROFILE_MAX_BATCHED_TOKENS": str(workload["max_num_batched_tokens"]),
            "PROFILE_IGNORE_EOS": "1" if workload["ignore_eos"] else "0",
            "PROFILE_ENABLE_THINKING": "1" if workload["enable_thinking"] else "0",
            "PROFILE_GPU_UTIL": str(case["gpu_memory_utilization"]),
            "PROFILE_ENFORCE_EAGER": os.environ.get("PROFILE_ENFORCE_EAGER", "1"),
            "PROFILE_RANDOM_SEED": "1729", "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        })
        # Carry graph settings into run_cell as well as selecting Nsight's node trace.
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

        command = ["nsys", "profile", "--trace=cuda,nvtx,osrt", "--sample=none",
                   "--force-overwrite=true", f"--output={out / 'capture'}", sys.executable, str(runner)]
        if (env["PROFILE_ENFORCE_EAGER"] == "0"
                and env.get("PROFILE_CUDAGRAPH_MODE", "").upper() != "NONE"):
            command.insert(5, "--cuda-graph-trace=node")
        rc, completed = 1, False
        for attempt in range(1, attempts_limit + 1):
            with (out / "capture.log").open("a", encoding="utf-8") as log:
                log.write(f"\nATTEMPT_START={attempt}/{attempts_limit}\n")
                run_rc = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
                if run_rc == 0:
                    export_rc = subprocess.run(
                        ["nsys", "export", "--force-overwrite=true", "--type=sqlite", f"--output={db}", str(rep)],
                        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT).returncode
                    run_rc = export_rc
                if run_rc == 0:
                    export_rc = subprocess.run(
                        [sys.executable, str(Path(os.environ.get("PROFILE_HIERARCHY_ROOT", "/experiments/hierarchical_profile"))
                                             / "analysis/L2_layerwise/export_nsys_reports.py"), str(out)],
                        stdout=log, stderr=subprocess.STDOUT).returncode
                    run_rc = export_rc
            rc = run_rc
            completed = rc == 0 and all(p.is_file() and p.stat().st_size for p in required)
            if completed:
                break
            print(f"L2_RETRY {case['case_id']} attempt={attempt} rc={rc}", flush=True)

        status = {"case_id": case["case_id"], "profile_level": "L2",
                  "status": "completed" if completed else "failed", "exit_code": rc,
                  "attempts": attempt, "attempt_limit": attempts_limit}
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        print(f"L2_END {case['case_id']} status={status['status']} attempts={attempt} rc={rc}", flush=True)
        if not completed:
            failures.append(case["case_id"])
    if failures:
        raise SystemExit(f"L2 failed after {attempts_limit} attempts: {failures}")

if __name__ == "__main__":
    main()
