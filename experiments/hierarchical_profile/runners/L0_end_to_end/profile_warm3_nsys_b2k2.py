#!/usr/bin/env python3
"""Capture matched, warm L0 Nsight timelines for the five InstructCoder B2 pairs."""
import csv
import json
import pathlib
import subprocess
import time

root = pathlib.Path.home() / "AAASecond/codes/speculative_decoding_profiling"
hierarchy = root / "experiments/hierarchical_profile"
source = hierarchy / "results/L0_end_to_end/benchmark/eagle3/run_summary.csv"
out = hierarchy / "results/repeatability/instructcoder_b2k2_warm3_nsys_20261208"
out.mkdir(parents=True, exist_ok=True)
rows = [r for r in csv.DictReader(source.open())
        if r["dataset"] == "instructcoder" and r["concurrency"] == "2"
        and r["method"] in ("AR", "EAGLE3 k2")]
by_repeat = {}
for row in rows:
    by_repeat.setdefault(int(row["repeat"]), {})[row["method"]] = row["source_ids"].split(";")
assert len(by_repeat) == 5 and all(set(v) == {"AR", "EAGLE3 k2"} for v in by_repeat.values())
image = "kleinbluecqh/profile-vllm-sd@sha256:9648c1dea715b60e7f4c37c6de64c7ce1fe7e34dbacd84fc6d5bec561e4a7cdf"
model = "/home/feelcoder/huggingface/models/Qwen--Qwen3-8B-AWQ"
drafter = "/home/feelcoder/huggingface/models/AngelSlim--Qwen3-8B_eagle3"
records = []

# Alternate method order across prompt pairs to balance thermal and clock drift.
order = []
for pair in range(1, 6):
    methods = ["ar", "eagle3"] if pair % 2 else ["eagle3", "ar"]
    order.extend((pair, method) for method in methods)

for idx, (pair, method) in enumerate(order, 1):
    method_label = "AR" if method == "ar" else "EAGLE3 k2"
    ids = by_repeat[pair][method_label]
    run_id = f"p{pair}_{method}"
    host_out = out / run_id
    host_out.mkdir(exist_ok=True)
    telemetry = subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,memory.used,clocks.current.sm,pstate",
         "--format=csv,noheader,nounits"], text=True, capture_output=True, check=True).stdout.strip()
    env = {
        "PROFILE_CORE_ROOT": "/experiments/profiling_core",
        "PROFILE_LEVEL": "L0", "PROFILE_RUN_MODE": "nsys", "PROFILE_CAPTURE_TOOL": "nsys",
        "PROFILE_MODEL": "/models", "PROFILE_CONCURRENCY": "2",
        "PROFILE_METHOD": method, "PROFILE_K": "2" if method == "eagle3" else "0",
        "PROFILE_SPEC_MODEL": "/drafter",
        "PROFILE_TRACE": "/data/prompt_traces/instructcoder_30.jsonl",
        "PROFILE_OUT": f"/results/{run_id}", "PROFILE_PROMPT_IDS": ",".join(ids),
        "PROFILE_MEASURED_REPEATS": "3", "PROFILE_WARMUP_TOKENS": "48",
        "PROFILE_WARMUP_REPEATS": "3", "PROFILE_MAX_TRACE_SAMPLES": "30",
        "PROFILE_MAX_NUM_SEQS": "2", "PROFILE_MAX_TOKENS": "48",
        "PROFILE_MAX_LEN": "256", "PROFILE_MAX_BATCHED_TOKENS": "128",
        "PROFILE_IGNORE_EOS": "1", "PROFILE_ENABLE_THINKING": "0",
        "PROFILE_GPU_UTIL": "0.86", "PROFILE_ENFORCE_EAGER": "1",
        "PROFILE_RANDOM_SEED": "1729", "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    }
    cmd = ["docker", "run", "--rm", "--name", f"nsys-warm3-{run_id}",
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
        f"nsys profile --trace=cuda,nvtx,osrt --sample=none --force-overwrite=true "
        f"--output=/results/{run_id}/capture python3 /experiments/profiling_core/runtime/run_cell.py; "
        f"nsys export --force-overwrite=true --type=sqlite "
        f"--output=/results/{run_id}/capture.sqlite /results/{run_id}/capture.nsys-rep"
    )
    cmd.extend(["--entrypoint", "/bin/bash", image, "-lc", shell_script])
    print(f"NSYS_START {idx}/{len(order)} {run_id} prompts={','.join(ids)} GPU={telemetry}", flush=True)
    started = time.time()
    result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    elapsed = time.time() - started
    (host_out / "container.log").write_text(result.stdout)
    record = {"run_id": run_id, "pair": pair, "method": method,
              "prompt_ids": ";".join(ids), "container_wall_s": elapsed,
              "exit_code": result.returncode, "gpu_before": telemetry,
              "nsys_rep": (host_out / "capture.nsys-rep").is_file(),
              "sqlite": (host_out / "capture.sqlite").is_file()}
    records.append(record)
    (out / "progress.json").write_text(json.dumps(
        {"completed": idx, "total": len(order), "records": records}, indent=2))
    print(f"NSYS_DONE {idx}/{len(order)} {run_id} exit={result.returncode} "
          f"container={elapsed:.1f}s rep={record['nsys_rep']} sqlite={record['sqlite']}", flush=True)
    if result.returncode or not record["sqlite"]:
        print(result.stdout[-5000:], flush=True)

with (out / "capture_status.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
