#!/usr/bin/env bash
set -euo pipefail

# Run inside the profile-tools container. Capture the full process tree because
# the measured NVTX range is emitted in the parent while CUDA work runs in the
# vLLM engine worker; analyze_nsys.py clips GPU events to that measured range.
METHOD="${1:?usage: run_nsys_case.sh ar-or-eagle3 [outdir] [batch] [draft-k]}"
OUT="${2:-/results/case_study_single_prompt/$METHOD}"
BATCH="${3:-1}"
K="${4:-2}"
TRACE="${PROFILE_TRACE:-/profile-input/instructcoder_5_unique.jsonl}"
MODEL="${PROFILE_MODEL:-/models}"
RUNNER="${PROFILE_RUNNER:-/workspace/runtime/offline_profile_eagle3_matrix.py}"
[[ "$METHOD" == ar || "$METHOD" == eagle3 ]] || { echo "method must be ar or eagle3" >&2; exit 2; }
[[ "$BATCH" =~ ^[1-9][0-9]*$ ]] || { echo "batch must be a positive integer" >&2; exit 2; }
[[ "$K" =~ ^[1-9][0-9]*$ ]] || { [[ "$METHOD" == ar && "$K" == 0 ]] || { echo "draft-k must be positive for EAGLE3" >&2; exit 2; }; }
mkdir -p "$OUT"
[[ "$METHOD" == ar ]] && K=0
if [[ "$METHOD" == eagle3 ]]; then
  [[ -r /models/eagle3/config.json ]] || { echo "Missing /models/eagle3 drafter" >&2; exit 2; }
fi
export PROFILE_STAGE_HOOKS=1 PROFILE_LAYERWISE_NVTX=1 PROFILE_STEP_TIMING=1
export PROFILE_LOG_SPEC_METRICS=1 PROFILE_TIMING_MARKERS=1 PROFILE_MEASURED_REPEATS=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export PROFILE_WARMUP_TOKENS=8 PROFILE_BATCHES="$BATCH" PROFILE_CONCURRENCY="$BATCH"
export PROFILE_MAX_NUM_SEQS="$BATCH" PROFILE_MAX_TOKENS=48 PROFILE_MAX_BATCHED_TOKENS=128
export PROFILE_GPU_UTIL=0.86 PROFILE_MAX_LEN=256 PROFILE_ENFORCE_EAGER=1
export PROFILE_MAX_TRACE_SAMPLES="$BATCH" PROFILE_CYCLE_PROMPTS=0 PROFILE_ROTATE_PROMPTS=0
export PROFILE_METHOD="$METHOD" PROFILE_K="$K" PROFILE_TRACE="$TRACE" PROFILE_OUT="$OUT"
if [[ -z "${PROFILE_SPEC_MODEL:-}" ]]; then PROFILE_SPEC_MODEL=/models/eagle3; fi
export PROFILE_SPEC_MODEL
printf '{"method":"%s","k":%s,"B":%s,"trace":"%s","prompt_policy":"first B rows of trace; same fixed prefix for paired methods","max_tokens":48,"max_model_len":256,"max_num_batched_tokens":128,"multiprocessing":false}\n' \
  "$METHOD" "$K" "$BATCH" "$TRACE" > "$OUT/case_manifest.json"
nsys profile --force-overwrite=true --trace=cuda,nvtx,osrt --sample=none \
  --output="$OUT/$METHOD" python "$RUNNER" > "$OUT/nsys.log" 2>&1
nsys stats --report nvtx_gpu_proj_sum "$OUT/$METHOD.nsys-rep" > "$OUT/layer_gpu_projection.txt" 2>&1
nsys stats --report nvtx_kern_sum "$OUT/$METHOD.nsys-rep" > "$OUT/nvtx_kernel_summary.txt" 2>&1
nsys stats --report cuda_gpu_kern_sum "$OUT/$METHOD.nsys-rep" > "$OUT/gpu_kernel_summary.txt" 2>&1
python /case/analysis/export_nsys_reports.py "$METHOD" "$OUT"
echo "NSYS_CASE_OK method=$METHOD output=$OUT/$METHOD.nsys-rep"
