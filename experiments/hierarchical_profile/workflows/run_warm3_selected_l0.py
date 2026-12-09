#!/usr/bin/env python3
"""Run matched warm3 L0 benchmark cases for the B2K2/B8K8 comparison."""
from __future__ import annotations
import json, os, pathlib, subprocess, time

REPO = pathlib.Path(__file__).resolve().parents[3]
HIER = REPO / "experiments/hierarchical_profile"
SELECTED = pathlib.Path(os.environ.get("PROFILE_SELECTED_CASES", str(HIER / "results/repeatability/instructcoder_b8k8_warm3_20261209/selected_cases.json")))
OUT_ROOT = pathlib.Path(os.environ.get("PROFILE_WARM3_L0_OUT", str(HIER / "results/repeatability/instructcoder_b8k8_warm3_20261209/L0_matched")))
MODEL = pathlib.Path(os.environ.get("PROFILE_TARGET_MODEL_DIR", "/home/feelcoder/huggingface/models/Qwen--Qwen3-8B-AWQ"))
DRAFTER = pathlib.Path(os.environ.get("PROFILE_EAGLE3_DRAFTER_DIR", "/home/feelcoder/huggingface/models/AngelSlim--Qwen3-8B_eagle3"))
IMAGE = os.environ.get("PROFILE_DOCKER_IMAGE", "kleinbluecqh/profile-vllm-sd@sha256:9648c1dea715b60e7f4c37c6de64c7ce1fe7e34dbacd84fc6d5bec561e4a7cdf")
REPEATS = int(os.environ.get("PROFILE_MEASURED_REPEATS", "5"))
ATTEMPTS = max(1, int(os.environ.get("PROFILE_MAX_ATTEMPTS", "3")))

def main() -> None:
    selected = json.loads(SELECTED.read_text())
    trace_root = HIER / "inputs"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    failures = []
    for index, case in enumerate(selected["cases"], 1):
        cid = case["case_id"]
        batch, method, k = int(case["concurrency"]), case["method"], int(case["k"])
        out = OUT_ROOT / cid
        out.mkdir(parents=True, exist_ok=True)
        prefix = f"{method}_k{k}_offline_b{batch}_r"
        expected = ([out / f"{method}_k{k}_offline_b{batch}.json"] if REPEATS == 1 else
                    [out / f"{prefix}{repeat}.json" for repeat in range(1, REPEATS + 1)])
        if all(p.exists() and p.stat().st_size for p in expected):
            print(f"L0_SKIP {index}/{len(selected['cases'])} {cid}", flush=True)
            continue
        env_values = {
            "PROFILE_CORE_ROOT": "/experiments/profiling_core", "PROFILE_LEVEL": "L0",
            "PROFILE_RUN_MODE": "benchmark", "PROFILE_CAPTURE_TOOL": "none",
            "PROFILE_MODEL": "/models", "PROFILE_CONCURRENCY": str(batch),
            "PROFILE_METHOD": method, "PROFILE_K": str(k),
            "PROFILE_TRACE": f"/data/{case['trace']}",
            "PROFILE_PROMPT_IDS": ",".join(case["source_ids"]),
            "PROFILE_OUT": f"/results/{cid}", "PROFILE_MEASURED_REPEATS": str(REPEATS),
            "PROFILE_WARMUP_TOKENS": "48", "PROFILE_WARMUP_REPEATS": "3",
            "PROFILE_MAX_TRACE_SAMPLES": "30", "PROFILE_MAX_NUM_SEQS": str(batch),
            "PROFILE_MAX_TOKENS": "48", "PROFILE_MAX_LEN": "256",
            "PROFILE_MAX_BATCHED_TOKENS": "128", "PROFILE_IGNORE_EOS": "1",
            "PROFILE_ENABLE_THINKING": "0", "PROFILE_GPU_UTIL": str(case["gpu_memory_utilization"]),
            "PROFILE_ENFORCE_EAGER": os.environ.get("PROFILE_ENFORCE_EAGER", "1"),
            "PROFILE_RANDOM_SEED": "1729",
            "PROFILE_NVTX": "0", "PROFILE_LAYERWISE_NVTX": "0",
            "PROFILE_STAGE_HOOKS": "0", "PROFILE_STEP_TIMING": "0",
            "PROFILE_LOG_SPEC_METRICS": "0", "PROFILE_TIMING_MARKERS": "0",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        }
        # Pass through opt-in CUDA Graph settings for the graph-enabled rerun.
        for name in (
            "PROFILE_EXPECT_CUDAGRAPH", "PROFILE_CUDAGRAPH_MODE",
            "PROFILE_CUDAGRAPH_CAPTURE_SIZES", "PROFILE_COMPILE_MODE",
            "PROFILE_COMPILE_BACKEND", "PROFILE_CPU_OFFLOAD_GB",
            "VLLM_USE_FLASHINFER_SAMPLER", "PROFILE_ATTENTION_BACKEND",
        ):
            value = os.environ.get(f"{name}_B{batch}", os.environ.get(name))
            if value is not None:
                env_values[name] = value
        if method == "eagle3":
            env_values["PROFILE_SPEC_MODEL"] = "/drafter"
        command = ["docker", "run", "--rm", "--gpus", "device=0", "--ipc=host",
            "--mount", f"type=bind,source={MODEL},target=/models,readonly",
            "--mount", f"type=bind,source={DRAFTER},target=/drafter,readonly",
            "--mount", f"type=bind,source={trace_root},target=/data,readonly",
            "--mount", f"type=bind,source={REPO / 'experiments'},target=/experiments,readonly",
            "--mount", f"type=bind,source={OUT_ROOT},target=/results"]
        for key, value in env_values.items():
            command.extend(["-e", f"{key}={value}"])
        command.extend(["--entrypoint", "python3", IMAGE, "/experiments/profiling_core/runtime/run_cell.py"])
        completed = False
        for attempt in range(1, ATTEMPTS + 1):
            started = time.time()
            result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            elapsed = time.time() - started
            (out / f"container_attempt{attempt}.log").write_text(result.stdout)
            valid = result.returncode == 0 and all(p.exists() and p.stat().st_size for p in expected)
            if valid:
                for path in expected:
                    d = json.loads(path.read_text())
                    if d.get("warmup_tokens") != 48 or d.get("warmup_repeats") != 3:
                        valid = False
                        break
            if valid:
                completed = True
                break
            print(f"L0_RETRY {cid} attempt={attempt}/{ATTEMPTS} rc={result.returncode} elapsed={elapsed:.1f}s", flush=True)
        status = {"case_id": cid, "status": "completed" if completed else "failed",
                  "attempts": attempt, "exit_code": result.returncode,
                  "warmup_tokens": 48, "warmup_repeats": 3, "measured_repeats": REPEATS}
        (out / "execution_status.json").write_text(json.dumps(status, indent=2) + "\n")
        print(f"L0_END {index}/{len(selected['cases'])} {cid} {status['status']} attempts={attempt}", flush=True)
        if not completed:
            failures.append(cid)
    if failures:
        raise SystemExit(f"L0 selected paired comparison failed after retries: {failures}")

if __name__ == "__main__":
    main()

