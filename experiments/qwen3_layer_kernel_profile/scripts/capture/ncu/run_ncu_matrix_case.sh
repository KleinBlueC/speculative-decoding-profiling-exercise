#!/usr/bin/env bash
set -euo pipefail

METHOD="${1:?usage: run_ncu_matrix_case.sh ar|eagle3 B K KERNEL_REGEX OUTDIR [LAUNCH_COUNT]}"
BATCH="${2:?missing B}"
K="${3:?missing k (0 for AR)}"
KERNEL_REGEX="${4:?missing kernel-name regex}"
OUT="${5:?missing output directory}"
LAUNCH_COUNT="${6:-3}"
[[ "$METHOD" == ar || "$METHOD" == eagle3 ]] || { echo "invalid method" >&2; exit 2; }
[[ "$BATCH" =~ ^[1-9][0-9]*$ && "$LAUNCH_COUNT" =~ ^[1-9][0-9]*$ ]] || { echo "B and launch count must be positive integers" >&2; exit 2; }
[[ "$METHOD" == ar && "$K" == 0 || "$METHOD" == eagle3 && "$K" =~ ^[1-9][0-9]*$ ]] || { echo "invalid method/k pair" >&2; exit 2; }

mkdir -p "$OUT"
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export PROFILE_STAGE_HOOKS=0 PROFILE_LAYERWISE_NVTX=1 PROFILE_STEP_TIMING=0
export PROFILE_LOG_SPEC_METRICS=0 PROFILE_TIMING_MARKERS=1 PROFILE_MEASURED_REPEATS=1
export PROFILE_WARMUP_TOKENS=8 PROFILE_BATCHES="$BATCH" PROFILE_CONCURRENCY="$BATCH"
export PROFILE_MAX_NUM_SEQS="$BATCH" PROFILE_MAX_TOKENS=48 PROFILE_MAX_BATCHED_TOKENS=128
export PROFILE_GPU_UTIL=0.86 PROFILE_MAX_LEN=256 PROFILE_ENFORCE_EAGER=1
export PROFILE_MAX_TRACE_SAMPLES="$BATCH" PROFILE_CYCLE_PROMPTS=0 PROFILE_ROTATE_PROMPTS=0
export PROFILE_METHOD="$METHOD" PROFILE_K="$K" PROFILE_TRACE=/data/prompt_traces/instructcoder_30.jsonl
export PROFILE_OUT="$OUT" PROFILE_SPEC_MODEL=/models/eagle3 PROFILE_NVTX=1
RUNNER="${PROFILE_RUNNER:-/workspace/runtime/offline_profile_eagle3_matrix.py}"
NVTX_RANGE="measured_generate_${METHOD}_k${K}_b${BATCH}_r1]"

printf '{"method":"%s","B":%s,"k":%s,"kernel_regex":"%s","nvtx_include":"%s","launch_count":%s,"warmup_tokens":8,"max_model_len":256,"max_num_batched_tokens":128}\n' \
  "$METHOD" "$BATCH" "$K" "$KERNEL_REGEX" "$NVTX_RANGE" "$LAUNCH_COUNT" > "$OUT/selection.json"

ncu --force-overwrite --target-processes all --nvtx \
  --nvtx-include "$NVTX_RANGE" \
  --kernel-name-base demangled --kernel-name "regex:.*${KERNEL_REGEX}.*" \
  --launch-count "$LAUNCH_COUNT" --set full --export "$OUT/hot_kernel" \
  python "$RUNNER" > "$OUT/ncu.log" 2>&1
ncu --import "$OUT/hot_kernel.ncu-rep" --page raw > "$OUT/hot_kernel_raw.txt" 2>&1
echo "NCU_CASE_OK method=$METHOD B=$BATCH k=$K count=$LAUNCH_COUNT output=$OUT/hot_kernel.ncu-rep"
