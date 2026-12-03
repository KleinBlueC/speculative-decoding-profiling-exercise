#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
IMAGE=kleinbluecqh/profile-vllm-sd:profile-tools
if [[ -n "${PROFILE_IMAGE:-}" ]]; then IMAGE="$PROFILE_IMAGE"; fi
TARGET_MODEL_DIR="${PROFILE_TARGET_MODEL_DIR:?Set PROFILE_TARGET_MODEL_DIR to the target model directory}"
EAGLE3_DRAFTER_DIR="${PROFILE_EAGLE3_DRAFTER_DIR:?Set PROFILE_EAGLE3_DRAFTER_DIR to the EAGLE3 drafter directory}"
SWEEP_INPUTS="$ROOT/experiments/sd_algorithm_sweep/inputs"
SWEEP_SCRIPTS="$ROOT/experiments/sd_algorithm_sweep/scripts"
SWEEP_RESULTS="$ROOT/experiments/sd_algorithm_sweep/results/unified_30prompt_matrix"
docker run --rm --gpus device=0 --ipc=host \
  -v "$TARGET_MODEL_DIR:/models:ro" \
  -v "$EAGLE3_DRAFTER_DIR:/drafter:ro" \
  -v "$SWEEP_INPUTS:/data:ro" \
  -v "$SWEEP_SCRIPTS:/workspace:ro" \
  -v "$SWEEP_RESULTS:/benchmark:ro" \
  -v "$SWEEP_RESULTS/phase_timing:/results" \
  -e PROFILE_SPEC_MODEL=/drafter \
  --entrypoint /bin/bash "$IMAGE" -lc \
  'bash /workspace/profiling/run_phase_matrix.sh'
