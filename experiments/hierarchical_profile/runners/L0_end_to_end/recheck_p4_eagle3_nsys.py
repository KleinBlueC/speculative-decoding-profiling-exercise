#!/usr/bin/env python3
"""Recheck the p4 EAGLE-3 timer/NVTX discrepancy with a fresh warmed capture."""
import os
import pathlib
import subprocess

root = pathlib.Path.home() / "AAASecond/codes/speculative_decoding_profiling"
hierarchy = root / "experiments/hierarchical_profile"
out = hierarchy / "results/repeatability/instructcoder_b2k2_warm3_nsys_20261208/p4_eagle3_recheck"
out.mkdir(parents=True, exist_ok=True)
image = "kleinbluecqh/profile-vllm-sd@sha256:9648c1dea715b60e7f4c37c6de64c7ce1fe7e34dbacd84fc6d5bec561e4a7cdf"
model = "/home/feelcoder/huggingface/models/Qwen--Qwen3-8B-AWQ"
drafter = "/home/feelcoder/huggingface/models/AngelSlim--Qwen3-8B_eagle3"
env = {
    "PROFILE_CORE_ROOT": "/experiments/profiling_core", "PROFILE_LEVEL": "L0",
    "PROFILE_RUN_MODE": "nsys", "PROFILE_CAPTURE_TOOL": "nsys", "PROFILE_MODEL": "/models",
    "PROFILE_CONCURRENCY": "2", "PROFILE_METHOD": "eagle3", "PROFILE_K": "2",
    "PROFILE_SPEC_MODEL": "/drafter", "PROFILE_TRACE": "/data/prompt_traces/instructcoder_30.jsonl",
    "PROFILE_OUT": "/results/p4_eagle3_recheck", "PROFILE_PROMPT_IDS": "instructcoder-valid-286,instructcoder-valid-2718",
    "PROFILE_MEASURED_REPEATS": "3", "PROFILE_WARMUP_TOKENS": "48", "PROFILE_WARMUP_REPEATS": "3",
    "PROFILE_MAX_TRACE_SAMPLES": "30", "PROFILE_MAX_NUM_SEQS": "2", "PROFILE_MAX_TOKENS": "48",
    "PROFILE_MAX_LEN": "256", "PROFILE_MAX_BATCHED_TOKENS": "128", "PROFILE_IGNORE_EOS": "1",
    "PROFILE_ENABLE_THINKING": "0", "PROFILE_GPU_UTIL": "0.86", "PROFILE_ENFORCE_EAGER": "1",
    "PROFILE_RANDOM_SEED": "1729", "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
}
cmd = ["docker", "run", "--rm", "--name", "nsys-recheck-p4-eagle3", "--gpus", "device=0", "--ipc=host",
       "--mount", f"type=bind,source={model},target=/models,readonly",
       "--mount", f"type=bind,source={drafter},target=/drafter,readonly",
       "--mount", f"type=bind,source={hierarchy / 'inputs'},target=/data,readonly",
       "--mount", f"type=bind,source={root / 'experiments'},target=/experiments,readonly",
       "--mount", f"type=bind,source={hierarchy / 'results/repeatability/instructcoder_b2k2_warm3_nsys_20261208'},target=/results"]
for key, value in env.items():
    cmd.extend(["-e", f"{key}={value}"])
shell = ("set -euo pipefail; nsys profile --trace=cuda,nvtx,osrt --sample=none --force-overwrite=true "
         "--output=/results/p4_eagle3_recheck/capture python3 /experiments/profiling_core/runtime/run_cell.py; "
         "nsys export --force-overwrite=true --type=sqlite "
         "--output=/results/p4_eagle3_recheck/capture.sqlite /results/p4_eagle3_recheck/capture.nsys-rep")
cmd.extend(["--entrypoint", "/bin/bash", image, "-lc", shell])
result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
(out / "container.log").write_text(result.stdout)
print(f"exit={result.returncode} capture={(out / 'capture.sqlite').is_file()}")
if result.returncode:
    print(result.stdout[-5000:])
