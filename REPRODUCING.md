# Reproducing the speculative decoding experiments

The repository profiles Qwen3-8B-AWQ with autoregressive decoding (AR), EAGLE-3, and GPU N-gram. The recorded reference platform is a single NVIDIA GeForce RTX 4060 (8 GiB) running vLLM 0.32.0. The instructions below launch the **current checkout** from Linux or WSL2 Bash. The hierarchy uses five levels, from end-to-end throughput (L0) through a selected launch's hardware counters (L4).

## 1. Prepare Docker, the checkpoints, and an output directory

Run these commands from the repository root. Use Docker with NVIDIA GPU support. On native Linux, configure the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html). On Windows, use a GPU-enabled WSL2 distribution with Docker available inside it.

Download the measured container from [Docker Hub](https://hub.docker.com/r/kleinbluecqh/profile-vllm-sd/tags). The digest keeps the reference immutable even if the tag changes.

```bash
export PROFILE_DOCKER_IMAGE='kleinbluecqh/profile-vllm-sd@sha256:9648c1dea715b60e7f4c37c6de64c7ce1fe7e34dbacd84fc6d5bec561e4a7cdf'
docker pull "$PROFILE_DOCKER_IMAGE"

# Pick one NVIDIA GPU as seen by Docker.
export GPU_ID=0
nvidia-smi -L
docker run --rm --gpus "device=$GPU_ID" --entrypoint /bin/bash   "$PROFILE_DOCKER_IMAGE" -lc 'nvidia-smi && nsys --version && ncu --version && python3 -c "import torch,vllm; print(torch.__version__,vllm.__version__); assert torch.cuda.is_available()"'
```

The reference image records PyTorch 2.13.0+cu130, vLLM 0.32.0, Nsight Systems 2025.5.1, and Nsight Compute 2025.3.1. Use the digest above for the measured toolchain. The [Dockerfile](Dockerfile) currently specifies newer Nsight tool versions. See the [container manifest](experiments/hierarchical_profile/inputs/environment/container-image.json).

The checkpoints are [Qwen/Qwen3-8B-AWQ](https://huggingface.co/Qwen/Qwen3-8B-AWQ) and [AngelSlim/Qwen3-8B_eagle3](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3). Use complete local snapshots, including config, weights, and tokenizer assets supplied by the checkpoint. If you have the Hugging Face CLI, you can download them as follows. For exact snapshot identity, use `--revision` with the revision of the archived checkpoint if known and record it alongside the run. The repository's environment manifest does not pin both checkpoint revisions.

```bash
export PROFILE_TARGET_MODEL_DIR="$PWD/models/qwen3-8b-awq"
export PROFILE_EAGLE3_DRAFTER_DIR="$PWD/models/qwen3-8b-eagle3"
hf download Qwen/Qwen3-8B-AWQ --local-dir "$PROFILE_TARGET_MODEL_DIR"
hf download AngelSlim/Qwen3-8B_eagle3 --local-dir "$PROFILE_EAGLE3_DRAFTER_DIR"
test -r "$PROFILE_TARGET_MODEL_DIR/config.json"
test -r "$PROFILE_EAGLE3_DRAFTER_DIR/config.json"
```

Use the fixed `sharegpt_30.jsonl` and `instructcoder_30.jsonl` in [inputs/prompt_traces](experiments/hierarchical_profile/inputs/prompt_traces/). The [L0 plan](experiments/hierarchical_profile/inputs/plans/l0_matrix_plan.json) records prompt IDs and SHA-256 hashes. AR and SD runs are paired by the same ordered prompt IDs.

## 2. Smoke test and run the L0 matrix

Keep new results separate from archived measurements. The helper below bind-mounts the host checkpoints and prompt inputs read-only, mounts the checkout's current runner and hooks, and writes to a fresh host directory. Copy this Bash block into the shell used for the remaining steps.

```bash
export REPO="$PWD"
export HIER="$REPO/experiments/hierarchical_profile"
export RESULTS="$REPO/reproduced-results/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RESULTS"

profile_container() {
  docker run --rm --gpus "device=$GPU_ID" --ipc=host     --mount "type=bind,source=$PROFILE_TARGET_MODEL_DIR,target=/models,readonly"     --mount "type=bind,source=$PROFILE_EAGLE3_DRAFTER_DIR,target=/drafter,readonly"     --mount "type=bind,source=$HIER/inputs,target=/data,readonly"     --mount "type=bind,source=$REPO/experiments,target=/experiments,readonly"     --mount "type=bind,source=$RESULTS,target=/results"     --mount "type=bind,source=${L0_INPUT:-$RESULTS},target=/l0_archive,readonly"     --env PROFILE_CORE_ROOT=/experiments/profiling_core     --env PROFILE_HIERARCHY_ROOT=/experiments/hierarchical_profile     --env PROFILE_EAGLE3_MODEL=/drafter     --env PROFILE_GPU_UTIL     --env PROFILE_WARMUP_TOKENS     --env PROFILE_WARMUP_REPEATS     --entrypoint /bin/bash "$PROFILE_DOCKER_IMAGE" "$@"
}

profile_container -lc '
  bash "$PROFILE_HIERARCHY_ROOT/runners/L0_end_to_end/run_matrix.sh" --smoke
'
```

The smoke test runs the default AR/EAGLE-3 pair with InstructCoder, B=1, K=2, and one measured repeat. Check for `CORE_MATRIX_FAILURES=0` and the outputs beneath `$RESULTS/L0_end_to_end/benchmark`. It checks model loading and generation on the chosen GPU.

For the full current matrix, run both speculative methods. Each pairs against its AR baseline on both datasets, with B and K in `{1,2,4,6,8}` and five measured repeats. The resulting `eagle3/`, `ngram/`, and `ar/` directories contain cell records and per-algorithm summaries.

```bash
profile_container -lc '
  set -e
  export PROFILE_RUN_MODE=benchmark
  runner="$PROFILE_HIERARCHY_ROOT/runners/L0_end_to_end/run_matrix.sh"
  PROFILE_MATRIX_SD_KEY=eagle3 PROFILE_MATRIX_SD_LABEL=EAGLE3 bash "$runner"
  PROFILE_MATRIX_SD_KEY=ngram_gpu PROFILE_MATRIX_SD_LABEL=Ngram bash "$runner"
'
```

A smaller diagnostic can set `PROFILE_MATRIX_DATASETS=instructcoder`, `PROFILE_MATRIX_BATCHES="1 2"`, and `PROFILE_MATRIX_DRAFT_LENGTHS="1 2"` inside the container before calling the runner without `--smoke`. Use a separate output directory for reduced sweeps. The complete matrix audit expects the full grid and both methods.

## 3. Run L1–L4 from a complete L0 archive or a new matrix

Use **one** source for selection and for the audit. To profile the original reference operating points, point `L0_INPUT` at the archived L0 results. To profile a different GPU, first run L0 on that same GPU and point `L0_INPUT` at its output. The input must contain `benchmark/eagle3/run_summary.csv` and `benchmark/ngram/run_summary.csv` and the matching benchmark records.

```bash
# Reference selection from the archived RTX 4060 matrix, if present.
export L0_INPUT="$HIER/results/L0_end_to_end"
# For a fresh complete L0 run, use this instead:
# export L0_INPUT="$RESULTS/L0_end_to_end"

find "$L0_INPUT/benchmark" -name run_summary.csv

profile_container -lc '
  set -euo pipefail
  cd "$PROFILE_HIERARCHY_ROOT"
  export PROFILE_HIERARCHICAL_RESULTS=/results
  export PROFILE_SELECTED_CASES=/results/selected_l1_cases.json
  export PROFILE_TRACE_ROOT=/data

  python3 analysis/L0_end_to_end/select_profile_cells.py     --l0-root /l0_archive/benchmark --trace-root /data/prompt_traces     --output "$PROFILE_SELECTED_CASES"

  python3 runners/L1_scheduler_step/L1_1_phase_timing/run_selected_phase.py
  python3 analysis/L1_scheduler_step/L1_1_phase_timing/analyze_selected_phase.py
  python3 analysis/L1_scheduler_step/L1_2_request_outcomes/analyze_generation_steps.py

  python3 runners/L2_layerwise/run_selected_nsys.py
  python3 analysis/L3_kernel_level/L3_1_kernel_family/analyze_kernel_families.py
  python3 analysis/L3_kernel_level/L3_2_hot_kernel_selection/select_hot_kernels.py
  python3 runners/L4_ncu/run_selected_ncu.py
  python3 analysis/L4_ncu/analyze_ncu.py

  PROFILE_TRACE_ROOT=/data/prompt_traces python3 analysis/audit_results.py
'
```

| Level | What to inspect under `$RESULTS` |
|---|---|
| L0 | `L0_end_to_end/benchmark/` for generation latency, throughput, and prompt pairing |
| L1 | `L1_scheduler_step/` for synchronized phase times and request outcomes |
| L2 | `L2_layerwise/` for Nsight Systems captures, SQLite exports, and layer projections |
| L3 | `L3_kernel_level/` for per-launch attribution and the selected kernel, geometry, and launch index |
| L4 | `L4_ncu/` for Nsight Compute reports and extracted hardware counters |
| Audit | `hierarchical_data_quality_report.json` for coverage and cross-level case consistency |

These explicit commands use the same level scripts as the [hierarchy wrapper](experiments/hierarchical_profile/workflows/run_hierarchy_docker.sh). In the reviewed working tree, that wrapper and the batch-scaling wrapper resolve the repository root one directory too shallow. The hierarchy wrapper also passes the runner-style trace directory to the audit. The explicit invocation above uses the repo root from the current shell and sets the audit's trace directory separately.

## 4. Running on a different GPU

- **Start with one visible GPU and the smoke test.** The documented path uses a Linux x86-64 NVIDIA CUDA container and one device. Check the host driver, container visibility, and the runtime's support for the GPU architecture. Validate vLLM's AWQ backend and each profiler separately before treating a new GPU as supported.
- **Keep the paper's workload settings for a hardware comparison.** Record GPU model and VRAM, driver, image digest, checkpoint revisions, prompt IDs, output limits, B/K, warmup, eager or CUDA Graph mode, and memory utilization. The current L0 default is `PROFILE_GPU_UTIL=0.86`, with 48 warmup tokens and three warmup rounds. The [recorded L0 configuration](experiments/hierarchical_profile/results/L0_end_to_end/RUN_CONFIG.md) documents historical settings and the ShareGPT cells run at 0.862.
- **If initialization runs out of memory, start with a smaller B on InstructCoder.** If needed, adjust `PROFILE_GPU_UTIL` for L0 or reduce model context/output limits using the dataset-specific knobs in [experiment_defaults.sh](experiments/profiling_core/config/experiment_defaults.sh). Apply the same changed workload settings to AR and SD and record the change. Downstream L1/L2 runners load the selected case and plan values, so carry revised settings into those inputs. Altered prompt or output limits define a different workload.
- **Collect a fresh L2 trace before selecting an L4 launch.** GPU architecture, kernel backend, shapes, and scheduling can change the selected kernel or its launch index. Compare exact signatures, launch geometry and operation attribution on the new device. For `ERR_NVGPUCTRPERM`, follow [NVIDIA's counter permission guidance](https://developer.nvidia.com/ERR_NVGPUCTRPERM) for the host. If L4 counters remain unavailable, retain the L0–L3 results and report L4 as unavailable.
- **Treat new hardware numbers as a separate measurement.** Reusing the same workload and procedure enables a comparison with RTX 4060. Absolute latency, throughput, and the point where EAGLE-3 slows down can vary with hardware.

## 5. What this reproduces for the paper

The command in Section 3 rebuilds the general best/worst-case hierarchy. The paper's matched InstructCoder warm3 B2K2/B8K8 analysis and CUDA Graph ablation are separate experiments. Their local artifacts live under `results/repeatability/instructcoder_b8k8_warm3_20261209/` (relative to the hierarchy) and `output/cudagraph/analysis/FULL_graph/` (relative to the repo). In the current working tree, Git ignore rules exclude those inputs and outputs. The original main result directory also holds a mixture of different L2/L3 case cohorts. Use a fresh output directory for collection and consult the per-cohort audit before combining results.

The standalone paper bundle is currently in the desktop `SD_Paper` directory. Given that bundle, run `python scripts/build_figures.py` with Pillow installed, followed by `pdflatex main.tex` twice. It contains the figure inputs, including explicitly labeled transcriptions of slide summaries where plot source data was retained only at that level. A clean clone of the current published commit alone lacks the latest workflow and that bundle. Use a checkout containing the paths above, or the complete local working tree, until the release artifacts are published.
