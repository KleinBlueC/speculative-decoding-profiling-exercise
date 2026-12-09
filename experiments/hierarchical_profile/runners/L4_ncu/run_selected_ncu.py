#!/usr/bin/env python3
"""Replay L3_2-selected GPU kernel launches with Nsight Compute.

PROFILE MAP: run_cell mode=ncu; stage_hooks is not imported. run_cell's measured
range and vLLM layerwise tracing identify context; NCU captures one selected launch.
"""
from __future__ import annotations
import json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[4]

def main() -> None:
    root = Path(os.environ.get("PROFILE_HIERARCHICAL_RESULTS", "/results"))
    selection = json.loads((root / "L3_kernel_level/L3_2_hot_kernel_selection/ncu_selection.json").read_text())
    plan = json.loads((REPO / "experiments/hierarchical_profile/inputs/plans/hierarchical_profile_plan.json").read_text())
    core = Path(os.environ.get("PROFILE_CORE_ROOT", "/experiments/profiling_core"))
    traces = Path(os.environ.get("PROFILE_TRACE_ROOT", "/data"))
    runner = Path(os.environ.get("PROFILE_RUNNER", str(core / "runtime/run_cell.py")))
    attempts_limit = max(1, int(os.environ.get("PROFILE_MAX_ATTEMPTS", "3")))
    failures = []
    focus = os.environ.get("PROFILE_NCU_FOCUS_CASE")
    override_gpu_util = os.environ.get("PROFILE_NCU_GPU_UTIL")

    # Profile only complete selection records; rerun interrupted reports on resume.
    for item in selection["cases"]:
        case = item["case"]
        capture_id = item.get("selection_id", case["case_id"])
        if focus and capture_id != focus:
            continue
        ds, method = case["dataset"], case["method"]
        batch, k = int(case["concurrency"]), int(case["k"])
        workload = plan["datasets"][ds]
        out = root / "L4_ncu" / ds / f"b{batch}" / capture_id
        out.mkdir(parents=True, exist_ok=True)
        report, raw, status_path = out / "hot_kernel.ncu-rep", out / "hot_kernel_raw.txt", out / "execution_status.json"
        if status_path.is_file() and report.is_file() and raw.is_file():
            previous = json.loads(status_path.read_text())
            if previous.get("status") == "completed" and previous.get("profile_level") == "L4":
                print(f"SKIP_COMPLETE {case['case_id']}", flush=True)
                continue

        env = os.environ.copy()
        # PROFILE MAP: L4 / ncu / collector=ncu; in-process hook settings are
        # centralized in profile_modes.json, while this runner selects the launch.
        env.update({
            "PROFILE_CORE_ROOT": str(core), "PROFILE_LEVEL": "L4", "PROFILE_EXPERIMENT_ID": plan["profile_id"],
            "PROFILE_RUN_MODE": "ncu", "PROFILE_CAPTURE_TOOL": "ncu",
            "PROFILE_MODEL": "/models", "PROFILE_CONCURRENCY": str(batch),
            "PROFILE_METHOD": method, "PROFILE_K": str(k), "PROFILE_TRACE": str(traces / workload["trace"]),
            "PROFILE_OUT": str(out), "PROFILE_PROMPT_IDS": ",".join(map(str, case["source_ids"])),
            "PROFILE_MEASURED_REPEATS": "1",
            "PROFILE_WARMUP_TOKENS": os.environ.get(
                "PROFILE_NCU_WARMUP_TOKENS", os.environ.get("PROFILE_WARMUP_TOKENS",
                    str(plan["profile_policy"]["warmup_tokens"]))),
            "PROFILE_WARMUP_REPEATS": os.environ.get(
                "PROFILE_NCU_WARMUP_REPEATS", os.environ.get("PROFILE_WARMUP_REPEATS",
                    str(plan["profile_policy"].get("warmup_repeats", 3)))),
            "PROFILE_MAX_TRACE_SAMPLES": "30",
            "PROFILE_MAX_NUM_SEQS": str(batch), "PROFILE_MAX_TOKENS": str(workload["max_tokens"]),
            "PROFILE_MAX_LEN": str(workload["max_model_len"]),
            "PROFILE_MAX_BATCHED_TOKENS": str(workload["max_num_batched_tokens"]),
            "PROFILE_IGNORE_EOS": "1" if workload["ignore_eos"] else "0",
            "PROFILE_ENABLE_THINKING": "1" if workload["enable_thinking"] else "0",
            "PROFILE_GPU_UTIL": override_gpu_util or str(case["gpu_memory_utilization"]),
            "PROFILE_ENFORCE_EAGER": os.environ.get("PROFILE_ENFORCE_EAGER", "1"),
            "PROFILE_RANDOM_SEED": "1729", "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        })
        # Carry graph settings into run_cell; the command below enables node replay profiling.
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

        command = ["ncu", "--force-overwrite", "--target-processes", "all", "--launch-skip", str(item["launch_skip"]),
                   "--kernel-name-base", "demangled", "--kernel-name", "regex:" + item["kernel_regex"],
                   "--launch-count", "1", "--set", "full", "--export", str(out / "hot_kernel"),
                   sys.executable, str(runner)]
        if (env["PROFILE_ENFORCE_EAGER"] == "0"
                and env.get("PROFILE_CUDAGRAPH_MODE", "").upper() != "NONE"):
            command[command.index("--set"):command.index("--set")] = ["--graph-profiling", "node"]
        rc, completed = 1, False
        for attempt in range(1, attempts_limit + 1):
            with (out / "ncu.log").open("a", encoding="utf-8") as log:
                log.write(f"\nATTEMPT_START={attempt}/{attempts_limit} GPU_UTIL={env['PROFILE_GPU_UTIL']} MAX_LEN={env['PROFILE_MAX_LEN']} MAX_TOKENS={env['PROFILE_MAX_TOKENS']} COMPACT={env.get('PROFILE_PROMPT_COMPACT_TOKENS', '0')}\n")
                rc = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
                if rc == 0 and report.is_file() and report.stat().st_size:
                    with raw.open("w", encoding="utf-8") as raw_stream:
                        rc = subprocess.run(["ncu", "--import", str(report), "--page", "raw"],
                                            stdout=raw_stream, stderr=subprocess.STDOUT).returncode
            completed = rc == 0 and report.is_file() and report.stat().st_size > 0 and raw.is_file() and raw.stat().st_size > 0
            if completed:
                break
            log_text = (out / "ncu.log").read_text(encoding="utf-8", errors="replace")
            if (not os.environ.get("PROFILE_NCU_DISABLE_COMPACT")
                    and "larger than the available KV cache memory" in log_text):
                # Keep B/method/kernel fixed; shorten the L4-only capture workload after the exact configuration fails.
                env["PROFILE_PROMPT_COMPACT_TOKENS"] = "128"
                env["PROFILE_MAX_LEN"] = "512"
                env["PROFILE_MAX_TOKENS"] = "128"
            print(f"L4_RETRY {capture_id} attempt={attempt} rc={rc} gpu_util={env['PROFILE_GPU_UTIL']} max_len={env['PROFILE_MAX_LEN']} max_tokens={env['PROFILE_MAX_TOKENS']} compact={env.get('PROFILE_PROMPT_COMPACT_TOKENS', '0')}", flush=True)

        status = {"case_id": case["case_id"], "selection_id": capture_id, "profile_level": "L4",
                  "status": "completed" if completed else "failed", "exit_code": rc,
                  "selected_kernel": item["kernel_name"], "launch_skip": item["launch_skip"],
                  "attempts": attempt, "attempt_limit": attempts_limit,
                  "effective_gpu_util": env["PROFILE_GPU_UTIL"], "effective_max_len": env["PROFILE_MAX_LEN"],
                  "effective_max_tokens": env["PROFILE_MAX_TOKENS"],
                  "prompt_compact_tokens": int(env.get("PROFILE_PROMPT_COMPACT_TOKENS", "0"))}
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        print(f"L4_END {capture_id} status={status['status']} attempts={attempt} rc={rc}", flush=True)
        if not completed:
            failures.append(capture_id)
    if failures:
        raise SystemExit(f"L4 failed after {attempts_limit} attempts: {failures}")

if __name__ == "__main__":
    main()

