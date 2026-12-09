#!/usr/bin/env python3
"""Collect diagnostic main-thread cProfile stats for one matched L0 prompt pair."""
import pathlib
import subprocess
import time

root = pathlib.Path.home() / "AAASecond/codes/speculative_decoding_profiling"
hierarchy = root / "experiments/hierarchical_profile"
out = hierarchy / "results/repeatability/instructcoder_b2k2_warm3_nsys_20261208/cprofile"
out.mkdir(parents=True, exist_ok=True)
image = "kleinbluecqh/profile-vllm-sd@sha256:9648c1dea715b60e7f4c37c6de64c7ce1fe7e34dbacd84fc6d5bec561e4a7cdf"
model = "/home/feelcoder/huggingface/models/Qwen--Qwen3-8B-AWQ"
drafter = "/home/feelcoder/huggingface/models/AngelSlim--Qwen3-8B_eagle3"
prompt_ids = "instructcoder-valid-3849,instructcoder-valid-41"

for method in ("ar", "eagle3"):
    host_out = out / method
    host_out.mkdir(exist_ok=True)
    env = {
        "PROFILE_CORE_ROOT": "/experiments/profiling_core",
        "PROFILE_LEVEL": "L0", "PROFILE_RUN_MODE": "benchmark", "PROFILE_CAPTURE_TOOL": "none",
        "PROFILE_MODEL": "/models", "PROFILE_CONCURRENCY": "2",
        "PROFILE_METHOD": method, "PROFILE_K": "2" if method == "eagle3" else "0",
        "PROFILE_SPEC_MODEL": "/drafter", "PROFILE_TRACE": "/data/prompt_traces/instructcoder_30.jsonl",
        "PROFILE_OUT": f"/results/{method}", "PROFILE_PROMPT_IDS": prompt_ids,
        "PROFILE_MEASURED_REPEATS": "1", "PROFILE_WARMUP_TOKENS": "48",
        "PROFILE_WARMUP_REPEATS": "3", "PROFILE_MAX_TRACE_SAMPLES": "30",
        "PROFILE_MAX_NUM_SEQS": "2", "PROFILE_MAX_TOKENS": "48", "PROFILE_MAX_LEN": "256",
        "PROFILE_MAX_BATCHED_TOKENS": "128", "PROFILE_IGNORE_EOS": "1",
        "PROFILE_ENABLE_THINKING": "0", "PROFILE_GPU_UTIL": "0.86",
        "PROFILE_ENFORCE_EAGER": "1", "PROFILE_RANDOM_SEED": "1729",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    }
    cmd = ["docker", "run", "--rm", "--name", f"cpu-cprofile-{method}",
           "--gpus", "device=0", "--ipc=host",
           "--mount", f"type=bind,source={model},target=/models,readonly",
           "--mount", f"type=bind,source={drafter},target=/drafter,readonly",
           "--mount", f"type=bind,source={hierarchy / 'inputs'},target=/data,readonly",
           "--mount", f"type=bind,source={root / 'experiments'},target=/experiments,readonly",
           "--mount", f"type=bind,source={out},target=/results"]
    for key, value in env.items():
        cmd.extend(["-e", f"{key}={value}"])
    wrapper = (
        "import cProfile,runpy; p=cProfile.Profile(); p.enable(); "
        "runpy.run_path('/experiments/profiling_core/runtime/run_cell.py', run_name='__main__'); "
        f"p.disable(); p.dump_stats('/results/{method}/main_thread.pstats')"
    )
    cmd.extend(["--entrypoint", "/bin/bash", image, "-lc",
                f"python3 -c {subprocess.list2cmdline([wrapper])}"])
    print(f"CPROFILE_START {method}", flush=True)
    started = time.time()
    result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    elapsed = time.time() - started
    (host_out / "container.log").write_text(result.stdout)
    print(f"CPROFILE_DONE {method} exit={result.returncode} elapsed={elapsed:.1f}s "
          f"pstats={(host_out / 'main_thread.pstats').is_file()}", flush=True)
    if result.returncode:
        print(result.stdout[-5000:], flush=True)
        break
