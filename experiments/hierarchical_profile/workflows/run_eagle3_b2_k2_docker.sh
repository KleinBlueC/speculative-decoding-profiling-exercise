#!/usr/bin/env bash
# Run the B=2, K=2 EAGLE-3 probe independently of the canonical best/worst profiles.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
hierarchy="$root/experiments/hierarchical_profile"
results="$hierarchy/results/comparisons/eagle3_b2_k2"
l0="$hierarchy/results/L0_end_to_end"
image="${PROFILE_DOCKER_IMAGE:-kleinbluecqh/profile-vllm-sd@sha256:9648c1dea715b60e7f4c37c6de64c7ce1fe7e34dbacd84fc6d5bec561e4a7cdf}"
model="${PROFILE_TARGET_MODEL_DIR:-/home/feelcoder/huggingface/models/Qwen--Qwen3-8B-AWQ}"
drafter="${PROFILE_EAGLE3_DRAFTER_DIR:-/home/feelcoder/huggingface/models/AngelSlim--Qwen3-8B_eagle3}"
mkdir -p "$results"
python3 "$hierarchy/analysis/L0_end_to_end/select_eagle3_b2_k2.py" "$l0" "$results/selected_l1_cases.json"

docker run --rm --name eagle3-b2-k2-profile --gpus device=0 --ipc=host \
  --mount "type=bind,source=$model,target=/models,readonly" \
  --mount "type=bind,source=$drafter,target=/drafter,readonly" \
  --mount "type=bind,source=$hierarchy/inputs,target=/data,readonly" \
  --mount "type=bind,source=$root/experiments,target=/experiments,readonly" \
  --mount "type=bind,source=$l0,target=/l0_archive,readonly" \
  --mount "type=bind,source=$results,target=/results" \
  -e PROFILE_MAX_ATTEMPTS \
  --entrypoint /bin/bash "$image" -lc '
    set -euo pipefail
    export PROFILE_CORE_ROOT=/experiments/profiling_core
    export PROFILE_HIERARCHY_ROOT=/experiments/hierarchical_profile
    export PROFILE_HIERARCHICAL_RESULTS=/results
    export PROFILE_SELECTED_CASES=/results/selected_l1_cases.json
    export PROFILE_TRACE_ROOT=/data
    export PROFILE_HOT_KERNEL_ROLES=probe
    cd "$PROFILE_HIERARCHY_ROOT"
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
python3 "$hierarchy/analysis/architecture_followups/compare_eagle3_b2_k2_vs_b8_k8.py" "$hierarchy/results"
