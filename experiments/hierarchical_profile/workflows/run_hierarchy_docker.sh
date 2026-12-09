#!/usr/bin/env bash
set -euo pipefail

# Mount the verified model, drafter, traces, archived L0 results, and shared scripts into the profile container.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
RESULTS="$REPO_ROOT/experiments/hierarchical_profile/results"
IMAGE="${PROFILE_DOCKER_IMAGE:-kleinbluecqh/profile-vllm-sd@sha256:9648c1dea715b60e7f4c37c6de64c7ce1fe7e34dbacd84fc6d5bec561e4a7cdf}"
MODEL="${PROFILE_TARGET_MODEL_DIR:-/home/feelcoder/huggingface/models/Qwen--Qwen3-8B-AWQ}"
DRAFTER="${PROFILE_EAGLE3_DRAFTER_DIR:-/home/feelcoder/huggingface/models/AngelSlim--Qwen3-8B_eagle3}"
TRACE_INPUTS="$REPO_ROOT/experiments/hierarchical_profile/inputs"
L0="$REPO_ROOT/experiments/hierarchical_profile/results/L0_end_to_end"
mkdir -p "$RESULTS"

# Run the data-driven selection and each profiling level in order; a failed level stops downstream profiling.
docker run --rm --gpus device=0 --ipc=host \
  --mount "type=bind,source=$MODEL,target=/models,readonly" \
  --mount "type=bind,source=$DRAFTER,target=/drafter,readonly" \
  --mount "type=bind,source=$TRACE_INPUTS,target=/data,readonly" \
  --mount "type=bind,source=$REPO_ROOT/experiments,target=/experiments,readonly" \
  --mount "type=bind,source=$L0,target=/l0_archive,readonly" \
  --mount "type=bind,source=$RESULTS,target=/results" \
  --entrypoint /bin/bash "$IMAGE" -lc '
    set -euo pipefail
    export PROFILE_CORE_ROOT=/experiments/profiling_core
    export PROFILE_HIERARCHY_ROOT=/experiments/hierarchical_profile
    export PROFILE_HIERARCHICAL_RESULTS=/results
    export PROFILE_SELECTED_CASES=/results/selected_l1_cases.json
    export PROFILE_TRACE_ROOT=/data
    python3 /experiments/hierarchical_profile/analysis/L0_end_to_end/select_profile_cells.py \
      --l0-root /l0_archive/benchmark --trace-root /data/prompt_traces --output "$PROFILE_SELECTED_CASES"
    python3 /experiments/hierarchical_profile/runners/L1_scheduler_step/L1_1_phase_timing/run_selected_phase.py
    python3 /experiments/hierarchical_profile/analysis/L1_scheduler_step/L1_1_phase_timing/analyze_selected_phase.py
    python3 /experiments/hierarchical_profile/analysis/L1_scheduler_step/L1_2_request_outcomes/analyze_generation_steps.py
    python3 /experiments/hierarchical_profile/runners/L2_layerwise/run_selected_nsys.py
    python3 /experiments/hierarchical_profile/analysis/L3_kernel_level/L3_1_kernel_family/analyze_kernel_families.py
    python3 /experiments/hierarchical_profile/analysis/L3_kernel_level/L3_2_hot_kernel_selection/select_hot_kernels.py
    python3 /experiments/hierarchical_profile/runners/L4_ncu/run_selected_ncu.py
    python3 /experiments/hierarchical_profile/analysis/L4_ncu/analyze_ncu.py
    PROFILE_TRACE_ROOT=/data/prompt_traces python3 /experiments/hierarchical_profile/analysis/audit_results.py
  '
