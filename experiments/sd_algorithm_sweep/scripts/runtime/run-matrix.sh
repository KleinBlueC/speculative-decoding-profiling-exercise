#!/usr/bin/env bash
set -uo pipefail
RESULTS_ROOT="${PROFILE_RESULTS_ROOT:-/results}"
TRACE_DIR="${PROFILE_TRACE_DIR:-/data/prompt_traces}"
source "$(dirname "${BASH_SOURCE[0]}")/workload_profiles.sh"
BATCHES="${PROFILE_MATRIX_BATCHES:-1 2 4 6 8}"
DATASETS="${PROFILE_MATRIX_DATASETS:-sharegpt instructcoder}"
DRAFT_LENGTHS="${PROFILE_MATRIX_DRAFT_LENGTHS:-1 2 4 6 8}"
SD_KEY="${PROFILE_MATRIX_SD_KEY:-eagle3}"
SD_LABEL="${PROFILE_MATRIX_SD_LABEL:-EAGLE3}"
RUN_MODE="${PROFILE_RUN_MODE:-benchmark}"
case "$RUN_MODE" in
  benchmark) ;;
  nsys) ;;
  *) echo "PROFILE_RUN_MODE must be benchmark or nsys" >&2; exit 2 ;;
esac
case "$SD_KEY" in
  eagle3) SD_METHOD=eagle3; RESULTS_SUBDIR=eagle3 ;;
  ngram_gpu) SD_METHOD=ngram_gpu; RESULTS_SUBDIR=ngram; SD_LABEL="${PROFILE_MATRIX_SD_LABEL:-Ngram}" ;;
  *) echo "PROFILE_MATRIX_SD_KEY must be eagle3 or ngram_gpu" >&2; exit 2 ;;
esac
ROOT="$RESULTS_ROOT/$RUN_MODE/$RESULTS_SUBDIR"
RUNS_ROOT="$ROOT/runs"
AR_REFERENCE_ROOT="$RESULTS_ROOT/$RUN_MODE/ar/runs/${RESULTS_SUBDIR}_reference"
SMOKE=0
case "${1:-}" in
  "") ;;
  --smoke)
    ROOT="$RESULTS_ROOT/$RUN_MODE/$RESULTS_SUBDIR/smoke"
    RUNS_ROOT="$ROOT/runs"
    AR_REFERENCE_ROOT="$RESULTS_ROOT/$RUN_MODE/ar/smoke/${RESULTS_SUBDIR}_reference"
    BATCHES=1; DATASETS=instructcoder; DRAFT_LENGTHS=2; SMOKE=1 ;;
  *) echo "Usage: run-matrix.sh [--smoke]" >&2; exit 2 ;;
esac
MODEL_FILES=(/models/config.json)
if [[ "$SD_KEY" == eagle3 ]]; then MODEL_FILES+=(/models/eagle3/config.json); fi
for f in "${MODEL_FILES[@]}"; do
  [[ -r "$f" ]] || { echo "Missing model file: $f" >&2; exit 2; }
done
for dataset in $DATASETS; do
  f="$TRACE_DIR/${dataset}_30.jsonl"
  [[ -s "$f" ]] || { echo "Missing prompt trace: $f" >&2; exit 2; }
done
mkdir -p "$ROOT"
RUNNER="${PROFILE_RUNNER:-/opt/experiment/offline_profile_eagle3_matrix.py}"
REPEATS=5
if [[ "$SMOKE" == 1 ]]; then REPEATS=1; fi
FAILURES=0
run_cell() {
  local dataset="$1" batch="$2" method="$3" k="$4"
  local trace="$TRACE_DIR/${dataset}_30.jsonl"
  local out
  if [[ "$method" == ar ]]; then
    out="$AR_REFERENCE_ROOT/$dataset/b$batch/${method}_k$k"
  else
    out="$RUNS_ROOT/$dataset/b$batch/${method}_k$k"
  fi
  mkdir -p "$out"
  if [[ -f "$out/execution_status.json" ]] && grep -q '"status":"completed"' "$out/execution_status.json"; then
    echo "SKIP_COMPLETED dataset=$dataset B$batch $method k=$k"
    return
  fi
  local started
  started="$(date -Is)"
  printf '{"dataset":"%s","concurrency":%s,"method":"%s","k":%s,"status":"running","started":"%s","repeats_expected":%s}\n' \
    "$dataset" "$batch" "$method" "$k" "$started" "$REPEATS" > "$out/execution_status.json"
  export VLLM_ENABLE_V1_MULTIPROCESSING=0
  export PROFILE_RUN_MODE="$RUN_MODE" PROFILE_MEASURED_REPEATS="$REPEATS"
  if [[ "$RUN_MODE" == benchmark ]]; then
    export PROFILE_STAGE_HOOKS=0 PROFILE_LOG_SPEC_METRICS=0 PROFILE_STEP_TIMING=0 PROFILE_NVTX=0 PROFILE_LAYERWISE_NVTX=0
    export PROFILE_TIMING_MARKERS=0
  else
    export PROFILE_STAGE_HOOKS=1 PROFILE_LOG_SPEC_METRICS=0 PROFILE_STEP_TIMING=0 PROFILE_NVTX=1
    export PROFILE_LAYERWISE_NVTX="${PROFILE_LAYERWISE_NVTX:-0}" PROFILE_TIMING_MARKERS=1
  fi
  export PROFILE_WARMUP_TOKENS=32 PROFILE_BATCHES="$batch" PROFILE_CONCURRENCY="$batch"
  configure_workload_profile "$dataset"
  export PROFILE_MAX_NUM_SEQS="$batch" PROFILE_MAX_TOKENS="$WORKLOAD_MAX_TOKENS"
  export PROFILE_MAX_BATCHED_TOKENS="$WORKLOAD_MAX_BATCHED_TOKENS" PROFILE_GPU_UTIL="${PROFILE_GPU_UTIL:-0.86}"
  export PROFILE_MAX_LEN="$WORKLOAD_MAX_LEN" PROFILE_IGNORE_EOS="$WORKLOAD_IGNORE_EOS"
  export PROFILE_ENABLE_THINKING="$WORKLOAD_ENABLE_THINKING"
  if [[ "$method" != ar && "$SD_KEY" == eagle3 ]]; then export PROFILE_SPEC_MODEL=/models/eagle3; fi
  export PROFILE_ENFORCE_EAGER=1 PROFILE_METHOD="$method" PROFILE_K="$k"
  export PROFILE_CYCLE_PROMPTS=0 PROFILE_MAX_TRACE_SAMPLES=30 PROFILE_ROTATE_PROMPTS=0
  export PROFILE_RANDOM_SEED="${PROFILE_RANDOM_SEED:-1729}"
  export PROFILE_OUT="$out" PROFILE_TRACE="$trace"
  echo "START dataset=$dataset B$batch method=$method k=$k repeats=$REPEATS $(date -Is)"
  local rc=0
  if [[ "$RUN_MODE" == nsys ]]; then
    nsys profile --trace=cuda,nvtx,osrt --sample=none --force-overwrite=true \
      --output="$out/nsys" python "$RUNNER" > "$out/run.log" 2>&1 || rc=$?
  else
    python "$RUNNER" > "$out/run.log" 2>&1 || rc=$?
  fi
  echo "$rc" > "$out/exitcode"
  if [[ "$rc" -eq 0 ]]; then
    printf '{"dataset":"%s","concurrency":%s,"method":"%s","k":%s,"status":"completed","started":"%s","finished":"%s","repeats_expected":%s}\n' \
      "$dataset" "$batch" "$method" "$k" "$started" "$(date -Is)" "$REPEATS" > "$out/execution_status.json"
    echo "DONE dataset=$dataset B$batch method=$method k=$k $(date -Is)"
  else
    FAILURES=$((FAILURES + 1))
    printf '{"dataset":"%s","concurrency":%s,"method":"%s","k":%s,"status":"failed","started":"%s","finished":"%s","repeats_expected":%s,"exit_code":%s}\n' \
      "$dataset" "$batch" "$method" "$k" "$started" "$(date -Is)" "$REPEATS" "$rc" > "$out/execution_status.json"
    echo "FAILED dataset=$dataset B$batch method=$method k=$k rc=$rc"
    tail -25 "$out/run.log"
  fi
}
for batch in $BATCHES; do
  for dataset in $DATASETS; do
    echo "=== dataset=$dataset B$batch: paired AR and $SD_LABEL ==="
    run_cell "$dataset" "$batch" ar 0
    for k in $DRAFT_LENGTHS; do run_cell "$dataset" "$batch" "$SD_KEY" "$k"; done
  done
done
if [ "$SMOKE" -eq 0 ]; then
  REPEAT_IDS="$(seq 1 "$REPEATS" | tr "\n" " ")"
  PROFILE_RESULTS_DIR="$ROOT" PROFILE_RUNS_DIR="$RUNS_ROOT" \
    PROFILE_AR_RESULTS_DIR="$AR_REFERENCE_ROOT" \
    PROFILE_MATRIX_SD_KEY="$SD_KEY" PROFILE_MATRIX_SD_LABEL="$SD_LABEL" \
    PROFILE_MATRIX_DATASETS="$DATASETS" PROFILE_MATRIX_BATCHES="$BATCHES" \
    PROFILE_MATRIX_DRAFT_LENGTHS="$DRAFT_LENGTHS" PROFILE_MATRIX_REPEATS="$REPEAT_IDS" \
    python "${PROFILE_ANALYZER:-/opt/experiment/analyze_expansion_v3.py}" > "$ROOT/analysis.log" 2>&1 || exit $?
  cat "$ROOT/matrix_status.json"
fi
echo "CORE_MATRIX_FAILURES=$FAILURES"
[ "$FAILURES" -eq 0 ]
