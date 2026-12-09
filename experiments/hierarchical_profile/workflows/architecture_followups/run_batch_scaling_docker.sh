#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../../.." && pwd)"
RESULTS="$REPO_ROOT/experiments/hierarchical_profile/results"
IMAGE="${PROFILE_DOCKER_IMAGE:-kleinbluecqh/profile-vllm-sd@sha256:9648c1dea715b60e7f4c37c6de64c7ce1fe7e34dbacd84fc6d5bec561e4a7cdf}"
MODEL="${PROFILE_TARGET_MODEL_DIR:-/home/feelcoder/huggingface/models/Qwen--Qwen3-8B-AWQ}"
DRAFTER="${PROFILE_EAGLE3_DRAFTER_DIR:-/home/feelcoder/huggingface/models/AngelSlim--Qwen3-8B_eagle3}"
TRACE_INPUTS="$REPO_ROOT/experiments/hierarchical_profile/inputs"
PLAN_NAME="${ARCH_FOLLOWUP_PLAN_NAME:-batch_scaling_confirmatory_plan.json}"
mkdir -p "$RESULTS"

docker run --rm --gpus device=0 --ipc=host \
  --mount "type=bind,source=$MODEL,target=/models,readonly" \
  --mount "type=bind,source=$DRAFTER,target=/drafter,readonly" \
  --mount "type=bind,source=$TRACE_INPUTS,target=/data,readonly" \
  --mount "type=bind,source=$REPO_ROOT/experiments,target=/experiments,readonly" \
  --mount "type=bind,source=$REPO_ROOT/experiments/hierarchical_profile/results,target=/results" \
  --env "ARCH_FOLLOWUP_PLAN_NAME=$PLAN_NAME" \
  --entrypoint /bin/bash "$IMAGE" -lc '
    set -euo pipefail
    export PROFILE_CORE_ROOT=/experiments/profiling_core PROFILE_TRACE_ROOT=/data
    export ARCH_FOLLOWUP_PLAN="/experiments/hierarchical_profile/inputs/plans/$ARCH_FOLLOWUP_PLAN_NAME"
    export ARCH_FOLLOWUP_RESULTS=/results
    python3 /experiments/hierarchical_profile/workflows/architecture_followups/run_batch_scaling.py
    python3 /experiments/hierarchical_profile/analysis/architecture_followups/analyze_batch_scaling.py
    python3 /experiments/hierarchical_profile/analysis/architecture_followups/audit_batch_scaling.py
  '
