#!/usr/bin/env python3
"""Isolate warmup policy at fixed B2/K2 and fixed InstructCoder prompts."""
import json
import pathlib
import subprocess
import time

root = pathlib.Path.home() / "AAASecond/codes/speculative_decoding_profiling"
hierarchy = root / "experiments/hierarchical_profile"
out = hierarchy / "results/repeatability/instructcoder_b2k2_warmup_ab_20261208"
out.mkdir(parents=True, exist_ok=True)
image = "kleinbluecqh/profile-vllm-sd@sha256:9648c1dea715b60e7f4c37c6de64c7ce1fe7e34dbacd84fc6d5bec561e4a7cdf"
model = "/home/feelcoder/huggingface/models/Qwen--Qwen3-8B-AWQ"
drafter = "/home/feelcoder/huggingface/models/AngelSlim--Qwen3-8B_eagle3"
prompt_ids = "instructcoder-valid-3849,instructcoder-valid-41"
conditions = [
    ("warm32x1", "32", "1", "ar"),
    ("warm48x3", "48", "3", "ar"),
    ("warm48x3", "48", "3", "eagle3"),
    ("warm32x1", "32", "1", "eagle3"),
]
records = []

for condition, warm_tokens, warm_repeats, method in conditions:
    run_id = f"{condition}_{method}"
    host_out = out / run_id
    host_out.mkdir(exist_ok=True)
    env = {
        "PROFILE_CORE_ROOT": "/experiments/profiling_core",
        "PROFILE_LEVEL": "L0", "PROFILE_RUN_MODE": "benchmark", "PROFILE_CAPTURE_TOOL": "none",
        "PROFILE_MODEL": "/models", "PROFILE_CONCURRENCY": "2",
        "PROFILE_METHOD": method, "PROFILE_K": "2" if method == "eagle3" else "0",
        "PROFILE_SPEC_MODEL": "/drafter", "PROFILE_TRACE": "/data/prompt_traces/instructcoder_30.jsonl",
        "PROFILE_OUT": f"/results/{run_id}", "PROFILE_PROMPT_IDS": prompt_ids,
        "PROFILE_MEASURED_REPEATS": "5", "PROFILE_WARMUP_TOKENS": warm_tokens,
        "PROFILE_WARMUP_REPEATS": warm_repeats, "PROFILE_MAX_TRACE_SAMPLES": "30",
        "PROFILE_MAX_NUM_SEQS": "2", "PROFILE_MAX_TOKENS": "48", "PROFILE_MAX_LEN": "256",
        "PROFILE_MAX_BATCHED_TOKENS": "128", "PROFILE_IGNORE_EOS": "1",
        "PROFILE_ENABLE_THINKING": "0", "PROFILE_GPU_UTIL": "0.86",
        "PROFILE_ENFORCE_EAGER": "1", "PROFILE_RANDOM_SEED": "1729",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    }
    cmd = ["docker", "run", "--rm", "--name", f"warmup-ab-{run_id}",
           "--gpus", "device=0", "--ipc=host",
           "--mount", f"type=bind,source={model},target=/models,readonly",
           "--mount", f"type=bind,source={drafter},target=/drafter,readonly",
           "--mount", f"type=bind,source={hierarchy / 'inputs'},target=/data,readonly",
           "--mount", f"type=bind,source={root / 'experiments'},target=/experiments,readonly",
           "--mount", f"type=bind,source={out},target=/results"]
    for key, value in env.items():
        cmd.extend(["-e", f"{key}={value}"])
    cmd.extend(["--entrypoint", "/bin/bash", image, "-lc",
                "python3 /experiments/profiling_core/runtime/run_cell.py"])
    print(f"WARMUP_AB_START {run_id}", flush=True)
    started = time.time()
    result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    elapsed = time.time() - started
    (host_out / "container.log").write_text(result.stdout)
    records.append({"run_id": run_id, "method": method, "warmup_tokens": int(warm_tokens),
                    "warmup_repeats": int(warm_repeats), "exit_code": result.returncode,
                    "container_wall_s": elapsed,
                    "result_files": len(list(host_out.glob("*_r*.json")))})
    (out / "status.json").write_text(json.dumps(records, indent=2))
    print(f"WARMUP_AB_DONE {run_id} exit={result.returncode} elapsed={elapsed:.1f}s",
          flush=True)
    if result.returncode:
        print(result.stdout[-5000:], flush=True)
        break
