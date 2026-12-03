#!/usr/bin/env bash
set -u

RESULT_ROOT="${PROFILE_RESULTS_ROOT:-/results}"
RUNNER="${PROFILE_RUNNER:-/workspace/runtime/offline_profile_eagle3_matrix.py}"
TRACE_ROOT="${PROFILE_TRACE_ROOT:-/data/prompt_traces}"
SOURCE_CSV="${PROFILE_CELL_SOURCES:-/benchmark/CELL_SOURCES.csv}"
REPEATS="${PROFILE_MEASURED_REPEATS:-5}"
BATCHES=(1 2 4 6 8)
K_VALUES=(1 2 4 6 8)
FAILURES=0

gpu_util_for() {
  local dataset="$1" batch="$2" label="$3" k="$4"
  local value=""
  if [[ -f "$SOURCE_CSV" ]]; then
    value="$(python - "$SOURCE_CSV" "$dataset" "$batch" "$label" "$k" <<'PY'
import csv
import sys
path, dataset, batch, method, k = sys.argv[1:]
with open(path, newline="", encoding="utf-8") as stream:
    for row in csv.DictReader(stream):
        if (row["dataset"] == dataset and row["concurrency"] == batch
                and row["method"] == method and row["k"] == k):
            print(row["gpu_memory_utilization"])
            break
PY
    )"
  fi
  printf '%s' "${value:-0.86}"
}

run_case() {
  local dataset="$1" trace="$2" max_len="$3" max_tokens="$4" ignore_eos="$5"
  local batch="$6" method="$7" k="$8" method_label="$9"
  local util out cell status_file started rc
  util="$(gpu_util_for "$dataset" "$batch" "$method_label" "$k")"
  out="$RESULT_ROOT/$dataset/b$batch/${method}_k$k"
  cell="${dataset}_b${batch}_${method}_k${k}"
  status_file="$out/execution_status.json"
  mkdir -p "$out"

  if [[ -f "$status_file" ]] && grep -q '"status":"completed"' "$status_file"; then
    local complete=1 r
    for ((r=1; r<=REPEATS; r++)); do
      [[ -s "$out/${method}_k${k}_offline_b${batch}_r${r}.json" && \
         -s "$out/${method}_k${k}_step_timings_b${batch}_r${r}.json" ]] || complete=0
    done
    if [[ "$complete" == 1 ]]; then
      printf '%s\t%s\t%s\t%s\t%s\t%s\tcompleted\t0\n' \
        "$dataset" "$batch" "$method" "$k" "$util" "$REPEATS" >> "$RESULT_ROOT/matrix_status.tsv"
      echo "SKIP_COMPLETED $cell"
      return 0
    fi
  fi

  started="$(date -Is)"
  printf '{"dataset":"%s","B":%s,"method":"%s","k":%s,"gpu_memory_utilization":%s,"status":"running","started":"%s","repeats_expected":%s}\n' \
    "$dataset" "$batch" "$method" "$k" "$util" "$started" "$REPEATS" > "$status_file"

  export VLLM_ENABLE_V1_MULTIPROCESSING=0
  export PROFILE_RUN_MODE=phase PROFILE_MEASURED_REPEATS="$REPEATS"
  export PROFILE_STAGE_HOOKS=1 PROFILE_LOG_SPEC_METRICS=1 PROFILE_STEP_TIMING=1
  export PROFILE_NVTX=1 PROFILE_LAYERWISE_NVTX=0 PROFILE_TIMING_MARKERS=1
  export PROFILE_WARMUP_TOKENS=32 PROFILE_RANDOM_SEED=1729
  export PROFILE_BATCHES="$batch" PROFILE_CONCURRENCY="$batch" PROFILE_MAX_NUM_SEQS="$batch"
  export PROFILE_MAX_TRACE_SAMPLES=30 PROFILE_MAX_TOKENS="$max_tokens" PROFILE_MAX_LEN="$max_len"
  export PROFILE_MAX_BATCHED_TOKENS=128 PROFILE_GPU_UTIL="$util" PROFILE_IGNORE_EOS="$ignore_eos"
  export PROFILE_ENABLE_THINKING=0 PROFILE_ENFORCE_EAGER=1
  export PROFILE_METHOD="$method" PROFILE_K="$k" PROFILE_TRACE="$trace" PROFILE_OUT="$out"
  if [[ -z "${PROFILE_SPEC_MODEL:-}" ]]; then PROFILE_SPEC_MODEL=/models/eagle3; fi
  export PROFILE_SPEC_MODEL

  echo "CASE_START $cell util=$util repeats=$REPEATS $(date -Is)"
  python "$RUNNER" > "$out/run.log" 2>&1
  rc=$?
  if [[ "$rc" == 0 ]]; then
    local complete=1 r
    for ((r=1; r<=REPEATS; r++)); do
      [[ -s "$out/${method}_k${k}_offline_b${batch}_r${r}.json" && \
         -s "$out/${method}_k${k}_step_timings_b${batch}_r${r}.json" ]] || complete=0
    done
    if [[ "$complete" == 1 ]]; then
      printf '{"dataset":"%s","B":%s,"method":"%s","k":%s,"gpu_memory_utilization":%s,"status":"completed","started":"%s","finished":"%s","repeats_expected":%s}\n' \
        "$dataset" "$batch" "$method" "$k" "$util" "$started" "$(date -Is)" "$REPEATS" > "$status_file"
      printf '%s\t%s\t%s\t%s\t%s\t%s\tcompleted\t0\n' \
        "$dataset" "$batch" "$method" "$k" "$util" "$REPEATS" >> "$RESULT_ROOT/matrix_status.tsv"
      echo "CASE_END $cell status=completed rc=0 $(date -Is)"
      return 0
    fi
    rc=90
  fi

  FAILURES=$((FAILURES + 1))
  printf '{"dataset":"%s","B":%s,"method":"%s","k":%s,"gpu_memory_utilization":%s,"status":"failed","started":"%s","finished":"%s","repeats_expected":%s,"exit_code":%s}\n' \
    "$dataset" "$batch" "$method" "$k" "$util" "$started" "$(date -Is)" "$REPEATS" "$rc" > "$status_file"
  printf '%s\t%s\t%s\t%s\t%s\t%s\tfailed\t%s\n' \
    "$dataset" "$batch" "$method" "$k" "$util" "$REPEATS" "$rc" >> "$RESULT_ROOT/matrix_status.tsv"
  echo "CASE_ERROR $cell rc=$rc"
  tail -50 "$out/run.log"
  return 0
}

printf 'dataset\tB\tmethod\tk\tgpu_memory_utilization\trepeats\tstatus\texit_code\n' \
  > "$RESULT_ROOT/matrix_status.tsv"

for dataset in instructcoder sharegpt; do
  trace="$TRACE_ROOT/${dataset}_30.jsonl"
  if [[ "$dataset" == instructcoder ]]; then
    max_len=256; max_tokens=48; ignore_eos=1
  else
    max_len=1216; max_tokens=1024; ignore_eos=0
  fi
  if [[ ! -s "$trace" ]]; then
    echo "Missing prompt trace: $trace" >&2
    exit 2
  fi
  for batch in "${BATCHES[@]}"; do
    run_case "$dataset" "$trace" "$max_len" "$max_tokens" "$ignore_eos" "$batch" ar 0 AR
    for k in "${K_VALUES[@]}"; do
      run_case "$dataset" "$trace" "$max_len" "$max_tokens" "$ignore_eos" "$batch" eagle3 "$k" EAGLE3
    done
    for k in "${K_VALUES[@]}"; do
      run_case "$dataset" "$trace" "$max_len" "$max_tokens" "$ignore_eos" "$batch" ngram_gpu "$k" Ngram
    done
  done
done

if [[ "$FAILURES" != 0 ]]; then
  echo "PHASE_MATRIX_FINISHED_WITH_FAILURES=$FAILURES"
  exit 1
fi
echo "PHASE_MATRIX_FINISHED_OK"
