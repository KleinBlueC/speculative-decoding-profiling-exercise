#!/usr/bin/env bash
set -uo pipefail
# 1. Load centralized defaults, then apply any per-run environment overrides.
source "$(dirname "${BASH_SOURCE[0]}")/experiment_defaults.sh"
RESULTS_ROOT="${PROFILE_RESULTS_ROOT:-$DEFAULT_RESULTS_ROOT}"
TRACE_DIR="${PROFILE_TRACE_DIR:-$DEFAULT_TRACE_DIR}"
BATCHES="${PROFILE_MATRIX_BATCHES:-$DEFAULT_BATCHES}"
DATASETS="${PROFILE_MATRIX_DATASETS:-$DEFAULT_DATASETS}"
DRAFT_LENGTHS="${PROFILE_MATRIX_DRAFT_LENGTHS:-$DEFAULT_DRAFT_LENGTHS}"
SD_KEY="${PROFILE_MATRIX_SD_KEY:-$DEFAULT_SD_KEY}"
SD_LABEL="${PROFILE_MATRIX_SD_LABEL:-$DEFAULT_SD_LABEL}"
RUN_MODE="${PROFILE_RUN_MODE:-$DEFAULT_RUN_MODE}"

# 2. Validate the run mode and algorithm, then choose the corresponding result directory.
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

# 3. Keep the full matrix by default; --smoke narrows it to a quick sanity run.
SMOKE=0
case "${1:-}" in
  "") ;;
  --smoke)
    ROOT="$RESULTS_ROOT/$RUN_MODE/$RESULTS_SUBDIR/smoke"
    RUNS_ROOT="$ROOT/runs"
    AR_REFERENCE_ROOT="$RESULTS_ROOT/$RUN_MODE/ar/smoke/${RESULTS_SUBDIR}_reference"
    BATCHES="$DEFAULT_SMOKE_BATCHES"
    DATASETS="$DEFAULT_SMOKE_DATASETS"
    DRAFT_LENGTHS="$DEFAULT_SMOKE_DRAFT_LENGTHS"
    SMOKE=1
    ;;
  *) echo "Usage: run_matrix.sh [--smoke]" >&2; exit 2 ;;
esac

MODEL_FILES=("$DEFAULT_TARGET_MODEL/config.json")
# 4. Check that required model files and prompt traces are readable before launching runs.
if [[ "$SD_KEY" == eagle3 ]]; then MODEL_FILES+=("$DEFAULT_EAGLE3_MODEL/config.json"); fi
for f in "${MODEL_FILES[@]}"; do
  [[ -r "$f" ]] || { echo "Missing model file: $f" >&2; exit 2; }
done
for dataset in $DATASETS; do
  f="$TRACE_DIR/${dataset}_30.jsonl"
  [[ -s "$f" ]] || { echo "Missing prompt trace: $f" >&2; exit 2; }
done

mkdir -p "$ROOT"
RUNNER="${PROFILE_RUNNER:-$DEFAULT_RUNNER}"
ANALYZER="${PROFILE_ANALYZER:-$DEFAULT_ANALYZER}"

# 5. Set the repeat count and initialize the matrix failure counter.
REPEATS="$DEFAULT_REPEATS"
if [[ "$SMOKE" == 1 ]]; then REPEATS="$DEFAULT_SMOKE_REPEATS"; fi
FAILURES=0

run_cell() {
  # 6. Run one cell: resolve its paths and skip it if a completed status already exists.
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

  # 7. Export this cell's profiling flags, workload limits, model settings, and I/O paths.
  export VLLM_ENABLE_V1_MULTIPROCESSING=0
  export PROFILE_RUN_MODE="$RUN_MODE" PROFILE_MEASURED_REPEATS="$REPEATS"
  if [[ "$RUN_MODE" == benchmark ]]; then
    export PROFILE_STAGE_HOOKS="$DEFAULT_BENCHMARK_STAGE_HOOKS"
    export PROFILE_LOG_SPEC_METRICS="$DEFAULT_BENCHMARK_SPEC_METRICS"
    export PROFILE_STEP_TIMING="$DEFAULT_BENCHMARK_STEP_TIMING"
    export PROFILE_NVTX="$DEFAULT_BENCHMARK_NVTX"
    export PROFILE_LAYERWISE_NVTX="$DEFAULT_BENCHMARK_LAYERWISE_NVTX"
    export PROFILE_TIMING_MARKERS="$DEFAULT_BENCHMARK_TIMING_MARKERS"
  else
    export PROFILE_STAGE_HOOKS="$DEFAULT_NSYS_STAGE_HOOKS"
    export PROFILE_LOG_SPEC_METRICS="$DEFAULT_NSYS_SPEC_METRICS"
    export PROFILE_STEP_TIMING="$DEFAULT_NSYS_STEP_TIMING"
    export PROFILE_NVTX="$DEFAULT_NSYS_NVTX"
    export PROFILE_LAYERWISE_NVTX="${PROFILE_LAYERWISE_NVTX:-$DEFAULT_NSYS_LAYERWISE_NVTX}"
    export PROFILE_TIMING_MARKERS="$DEFAULT_NSYS_TIMING_MARKERS"
  fi
  export PROFILE_WARMUP_TOKENS="$DEFAULT_WARMUP_TOKENS" PROFILE_CONCURRENCY="$batch"
  configure_workload_profile "$dataset"
  export PROFILE_MODEL="$DEFAULT_TARGET_MODEL"
  export PROFILE_MAX_NUM_SEQS="$batch" PROFILE_MAX_TOKENS="$WORKLOAD_MAX_TOKENS"
  export PROFILE_MAX_BATCHED_TOKENS="$WORKLOAD_MAX_BATCHED_TOKENS" PROFILE_GPU_UTIL="${PROFILE_GPU_UTIL:-$DEFAULT_GPU_UTIL}"
  export PROFILE_MAX_LEN="$WORKLOAD_MAX_LEN" PROFILE_IGNORE_EOS="$WORKLOAD_IGNORE_EOS"
  export PROFILE_ENABLE_THINKING="$WORKLOAD_ENABLE_THINKING"
  if [[ "$method" != ar && "$SD_KEY" == eagle3 ]]; then export PROFILE_SPEC_MODEL="$DEFAULT_EAGLE3_MODEL"; fi
  export PROFILE_ENFORCE_EAGER="$DEFAULT_ENFORCE_EAGER" PROFILE_METHOD="$method" PROFILE_K="$k"
  export PROFILE_CYCLE_PROMPTS="$DEFAULT_CYCLE_PROMPTS" PROFILE_MAX_TRACE_SAMPLES="$DEFAULT_MAX_TRACE_SAMPLES" PROFILE_ROTATE_PROMPTS="$DEFAULT_ROTATE_PROMPTS"
  export PROFILE_RANDOM_SEED="${PROFILE_RANDOM_SEED:-$DEFAULT_RANDOM_SEED}"
  export PROFILE_OUT="$out" PROFILE_TRACE="$trace"
  echo "START dataset=$dataset B$batch method=$method k=$k repeats=$REPEATS $(date -Is)"
  local rc=0

  # 8. Run the Python runner directly in benchmark mode, or under Nsight Systems in nsys mode.
  if [[ "$RUN_MODE" == nsys ]]; then
    nsys profile --trace=cuda,nvtx,osrt --sample=none --force-overwrite=true \
      --output="$out/nsys" python "$RUNNER" > "$out/run.log" 2>&1 || rc=$?
  else
    python "$RUNNER" > "$out/run.log" 2>&1 || rc=$?
  fi

  # 9. Save the exit code and mark the cell as completed or failed.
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

# 10. Expand the matrix: run paired AR, then each draft length for every dataset and batch size.
for batch in $BATCHES; do
  for dataset in $DATASETS; do
    echo "=== dataset=$dataset B$batch: paired AR and $SD_LABEL ==="
    run_cell "$dataset" "$batch" ar 0
    for k in $DRAFT_LENGTHS; do 
      run_cell "$dataset" "$batch" "$SD_KEY" "$k"
    done
  done
done

# 11. For a full run, analyze the collected runs and report matrix status and failures.
if [ "$SMOKE" -eq 0 ]; then
  REPEAT_IDS="$(seq 1 "$REPEATS" | tr "\n" " ")"
  PROFILE_RESULTS_DIR="$ROOT" PROFILE_RUNS_DIR="$RUNS_ROOT" \
    PROFILE_AR_RESULTS_DIR="$AR_REFERENCE_ROOT" \
    PROFILE_MATRIX_SD_KEY="$SD_KEY" PROFILE_MATRIX_SD_LABEL="$SD_LABEL" \
    PROFILE_MATRIX_DATASETS="$DATASETS" PROFILE_MATRIX_BATCHES="$BATCHES" \
    PROFILE_MATRIX_DRAFT_LENGTHS="$DRAFT_LENGTHS" PROFILE_MATRIX_REPEATS="$REPEAT_IDS" \
    python "$ANALYZER" > "$ROOT/analysis.log" 2>&1 || exit $?
  cat "$ROOT/matrix_status.json"
fi
echo "CORE_MATRIX_FAILURES=$FAILURES"
[ "$FAILURES" -eq 0 ]
