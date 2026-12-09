#!/usr/bin/env python3
"""Diagnostic CPU-sampled L0 captures for one matched InstructCoder B2 prompt pair."""
import json
import pathlib
import subprocess
import time

root = pathlib.Path.home() / "AAASecond/codes/speculative_decoding_profiling"
hierarchy = root / "experiments/hierarchical_profile"
out = hierarchy / "results/repeatability/instructcoder_b2k2_warm3_nsys_20261208/cpu_sampling"
out.mkdir(parents=True, exist_ok=True)
image = "kleinbluecqh/profile-vllm-sd@sha256:9648c1dea715b60e7f4c37c6de64c7ce1fe7e34dbacd84fc6d5bec561e4a7cdf"
model = "/home/feelcoder/huggingface/models/Qwen--Qwen3-8B-AWQ"
drafter = "/home/feelcoder/huggingface/models/AngelSlim--Qwen3-8B_eagle3"
prompt_ids = "instructcoder-valid-3849,instructcoder-valid-41"
records = []
for method in ("ar", "eagle3"):
    run_id = method
    host_out = out / run_id
    host_out.mkdir(exist_ok=True)
    env = {
        "PROFILE_CORE_ROOT": "/experiments/profiling_core",
        "PROFILE_LEVEL": "L0", "PROFILE_RUN_MODE": "nsys", "PROFILE_CAPTURE_TOOL": "nsys",
        "PROFILE_MODEL": "/models", "PROFILE_CONCURRENCY": "2",
        "PROFILE_METHOD": method, "PROFILE_K": "2" if method == "eagle3" else "0",
        "PROFILE_SPEC_MODEL": "/drafter", "PROFILE_TRACE": "/data/prompt_traces/instructcoder_30.jsonl",
        "PROFILE_OUT": f"/results/{run_id}", "PROFILE_PROMPT_IDS": prompt_ids,
        "PROFILE_MEASURED_REPEATS": "1", "PROFILE_WARMUP_TOKENS": "48",
        "PROFILE_WARMUP_REPEATS": "3", "PROFILE_MAX_TRACE_SAMPLES": "30",
        "PROFILE_MAX_NUM_SEQS": "2", "PROFILE_MAX_TOKENS": "48", "PROFILE_MAX_LEN": "256",
        "PROFILE_MAX_BATCHED_TOKENS": "128", "PROFILE_IGNORE_EOS": "1",
        "PROFILE_ENABLE_THINKING": "0", "PROFILE_GPU_UTIL": "0.86",
        "PROFILE_ENFORCE_EAGER": "1", "PROFILE_RANDOM_SEED": "1729",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    }
    cmd = ["docker", "run", "--rm", "--name", f"cpu-sample-{run_id}",
           "--cap-add", "SYS_ADMIN", "--security-opt", "seccomp=unconfined",
           "--gpus", "device=0", "--ipc=host",
           "--mount", f"type=bind,source={model},target=/models,readonly",
           "--mount", f"type=bind,source={drafter},target=/drafter,readonly",
           "--mount", f"type=bind,source={hierarchy / 'inputs'},target=/data,readonly",
           "--mount", f"type=bind,source={root / 'experiments'},target=/experiments,readonly",
           "--mount", f"type=bind,source={out},target=/results"]
    for key, value in env.items():
        cmd.extend(["-e", f"{key}={value}"])
    shell_script = (
        "set -euo pipefail; "
        f"nsys profile --trace=cuda,nvtx,osrt --sample=process-tree --cpuctxsw=process-tree "
        f"--python-sampling=true --python-sampling-frequency=500 --force-overwrite=true "
        f"--output=/results/{run_id}/capture python3 /experiments/profiling_core/runtime/run_cell.py; "
        f"nsys export --force-overwrite=true --type=sqlite "
        f"--output=/results/{run_id}/capture.sqlite /results/{run_id}/capture.nsys-rep"
    )
    cmd.extend(["--entrypoint", "/bin/bash", image, "-lc", shell_script])
    print(f"CPU_SAMPLE_START {method}", flush=True)
    start = time.time()
    result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    elapsed = time.time() - start
    (host_out / "container.log").write_text(result.stdout)
    record = {"method": method, "exit_code": result.returncode, "container_wall_s": elapsed,
              "nsys_rep": (host_out / "capture.nsys-rep").is_file(),
              "sqlite": (host_out / "capture.sqlite").is_file()}
    records.append(record)
    print(f"CPU_SAMPLE_DONE {method} exit={result.returncode} elapsed={elapsed:.1f}s "
          f"rep={record['nsys_rep']} sqlite={record['sqlite']}", flush=True)
    if result.returncode:
        print(result.stdout[-5000:], flush=True)
    if result.returncode or not record["sqlite"]:
        break
(out / "status.json").write_text(json.dumps(records, indent=2))
