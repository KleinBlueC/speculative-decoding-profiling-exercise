#!/usr/bin/env bash
set -euo pipefail

# Stage 2, after nsys identifies the hottest layer and kernel family.
METHOD="${1:?usage: run_ncu_hot_layer.sh ar-or-eagle3 HOT_LAYER HOT_KERNEL_REGEX [LAUNCH_SKIP] [outdir]}"
LAYER="${2:?missing zero-based decoder layer index}"
KERNEL_REGEX="${3:?missing an ncu --kernel-name regex fragment}"
LAUNCH_SKIP="${4:-0}"
OUT="${5:-/results/case_study_single_prompt/ncu_${METHOD}_layer_${LAYER}_decode_hot}"
[[ "$METHOD" == ar || "$METHOD" == eagle3 ]] || { echo "method must be ar or eagle3" >&2; exit 2; }
[[ "$LAYER" =~ ^[0-9]+$ ]] || { echo "HOT_LAYER must be a zero-based integer" >&2; exit 2; }
[[ "$LAUNCH_SKIP" =~ ^[0-9]+$ ]] || { echo "LAUNCH_SKIP must be a non-negative integer" >&2; exit 2; }
K=0
[[ "$METHOD" == eagle3 ]] && K=2
mkdir -p "$OUT"
export PROFILE_STAGE_HOOKS=1 PROFILE_LAYERWISE_NVTX=1 PROFILE_STEP_TIMING=1
export PROFILE_LOG_SPEC_METRICS=1 PROFILE_TIMING_MARKERS=1 PROFILE_MEASURED_REPEATS=1
export PROFILE_WARMUP_TOKENS=8 PROFILE_BATCHES=1 PROFILE_CONCURRENCY=1
export PROFILE_MAX_NUM_SEQS=1 PROFILE_MAX_TOKENS=48 PROFILE_MAX_BATCHED_TOKENS=256
export PROFILE_GPU_UTIL=0.86 PROFILE_MAX_LEN=256 PROFILE_ENFORCE_EAGER=1
export PROFILE_MAX_TRACE_SAMPLES=1 PROFILE_CYCLE_PROMPTS=0 PROFILE_ROTATE_PROMPTS=0
export PROFILE_METHOD="$METHOD" PROFILE_K="$K" PROFILE_TRACE=/profile-input/instructcoder_5_unique.jsonl
if [[ -z "${PROFILE_SPEC_MODEL:-}" ]]; then PROFILE_SPEC_MODEL=/models/eagle3; fi
export PROFILE_OUT="$OUT" PROFILE_SPEC_MODEL
runner="${PROFILE_RUNNER:-/workspace/runtime/offline_profile_eagle3_matrix.py}"

# First profile the selected kernel only within the Nsys-hot layer. Use a
# reproducible full set on one kernel launch; reruns can use section filters.
# On WSL's multi-process vLLM engine, NCU does not consistently match NVTX
# ranges emitted by the engine worker. Select the Nsys-identified kernel
# family and skip to its first occurrence in the selected Nsys layer.
printf '{"method":"%s","layer":%s,"kernel_regex":"%s","launch_skip":%s}\n' \
  "$METHOD" "$LAYER" "$KERNEL_REGEX" "$LAUNCH_SKIP" > "$OUT/selection.json"
ncu --force-overwrite --target-processes all --launch-skip "$LAUNCH_SKIP" \
  --kernel-name-base demangled --kernel-name "regex:.*${KERNEL_REGEX}.*" \
  --launch-count 1 --set full --export "$OUT/hot_kernel" \
  python "$runner" > "$OUT/ncu.log" 2>&1
ncu --import "$OUT/hot_kernel.ncu-rep" --page raw > "$OUT/hot_kernel_raw.txt" 2>&1
echo "NCU_CASE_OK layer=$LAYER kernel_regex=$KERNEL_REGEX output=$OUT/hot_kernel.ncu-rep"
