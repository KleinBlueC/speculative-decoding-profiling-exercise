#!/usr/bin/env bash
set -u

STAGE="${1:?usage: run_matrix_stage.sh benchmark|step|phase}"
case "$STAGE" in benchmark|step|phase) ;; *) echo "unknown stage: $STAGE" >&2; exit 2 ;; esac
ROOT="${PROFILE_STAGE_ROOT:-/results/matrix_runs/$STAGE}"
TRACE="${PROFILE_TRACE:-/data/prompt_traces/instructcoder_30.jsonl}"
RUNNER="${PROFILE_RUNNER:-/workspace/runtime/offline_profile_eagle3_matrix.py}"
mkdir -p "$ROOT"
STATUS="$ROOT/matrix_status.tsv"
printf 'cell\tB\tmethod\tk\tstatus\texit_code\trepeats\n' > "$STATUS"

case "$STAGE" in
  benchmark) HOOKS=0; SPEC=0; TIMING=0; NVTX=0; REPEATS="${PROFILE_MEASURED_REPEATS:-5}" ;;
  step) HOOKS=1; SPEC=1; TIMING=1; NVTX=1; REPEATS="${PROFILE_MEASURED_REPEATS:-5}" ;;
  phase) HOOKS=1; SPEC=0; TIMING=1; NVTX=1; REPEATS="${PROFILE_MEASURED_REPEATS:-5}" ;;
esac

for batch in 1 4 6 8; do
  for spec in 'ar 0' 'eagle3 2' 'eagle3 8'; do
    read -r method k <<< "$spec"
    cell="B${batch}_${method}_k${k}"
    out="$ROOT/instructcoder/b${batch}/${method}_k${k}"
    mkdir -p "$out"
    status_file="$out/execution_status.json"
    if [[ "${PROFILE_FORCE:-0}" != "1" && -f "$status_file" ]] && grep -q '"status":"completed"' "$status_file"; then
      echo "SKIP_COMPLETED $cell"
      printf '%s\t%s\t%s\t%s\tcompleted\t0\t%s\n' "$cell" "$batch" "$method" "$k" "$REPEATS" >> "$STATUS"
      continue
    fi
    started="$(date -Is)"
    printf '{"cell":"%s","B":%s,"method":"%s","k":%s,"status":"running","started":"%s","repeats_expected":%s}\n' \
      "$cell" "$batch" "$method" "$k" "$started" "$REPEATS" > "$status_file"

    export VLLM_ENABLE_V1_MULTIPROCESSING=0
    export PROFILE_RUN_MODE="$STAGE" PROFILE_MEASURED_REPEATS="$REPEATS"
    export PROFILE_STAGE_HOOKS="$HOOKS" PROFILE_LOG_SPEC_METRICS="$SPEC" PROFILE_STEP_TIMING="$TIMING"
    export PROFILE_NVTX="$NVTX" PROFILE_LAYERWISE_NVTX=0 PROFILE_TIMING_MARKERS=1
    export PROFILE_WARMUP_TOKENS="${PROFILE_WARMUP_TOKENS:-32}"
    export PROFILE_BATCHES="$batch" PROFILE_CONCURRENCY="$batch" PROFILE_MAX_NUM_SEQS="$batch"
    export PROFILE_MAX_TRACE_SAMPLES="$batch" PROFILE_MAX_TOKENS=48 PROFILE_MAX_LEN=256
    export PROFILE_MAX_BATCHED_TOKENS=128 PROFILE_GPU_UTIL=0.86 PROFILE_IGNORE_EOS=1
    export PROFILE_ENABLE_THINKING=0 PROFILE_ENFORCE_EAGER=1
    export PROFILE_METHOD="$method" PROFILE_K="$k" PROFILE_TRACE="$TRACE" PROFILE_OUT="$out"
    export PROFILE_RANDOM_SEED="${PROFILE_RANDOM_SEED:-1729}"
    export PROFILE_SPEC_MODEL=/models/eagle3

    echo "CASE_START stage=$STAGE cell=$cell repeats=$REPEATS $(date -Is)"
    python "$RUNNER" > "$out/run.log" 2>&1
    rc=$?
    if [[ $rc -eq 0 ]]; then
      printf '{"cell":"%s","B":%s,"method":"%s","k":%s,"status":"completed","started":"%s","finished":"%s","repeats_expected":%s}\n' \
        "$cell" "$batch" "$method" "$k" "$started" "$(date -Is)" "$REPEATS" > "$status_file"
      status=completed
    else
      printf '{"cell":"%s","B":%s,"method":"%s","k":%s,"status":"failed","started":"%s","finished":"%s","repeats_expected":%s,"exit_code":%s}\n' \
        "$cell" "$batch" "$method" "$k" "$started" "$(date -Is)" "$REPEATS" "$rc" > "$status_file"
      status=failed
      echo "CASE_ERROR cell=$cell rc=$rc"
      tail -40 "$out/run.log"
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$cell" "$batch" "$method" "$k" "$status" "$rc" "$REPEATS" >> "$STATUS"
    echo "CASE_END stage=$STAGE cell=$cell status=$status rc=$rc $(date -Is)"
  done
done
