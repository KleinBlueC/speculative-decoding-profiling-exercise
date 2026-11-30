#!/usr/bin/env bash
set -euo pipefail

# Run each workload with its own concurrency sweep while sharing one matrix runner.
BASE_RESULTS="${PROFILE_LONG_RESULTS_ROOT:-/results/long_workload_sweep}"
RUN_MATRIX="${PROFILE_RUN_MATRIX:-/workspace/runtime/run-matrix.sh}"

run_workload() {
  local dataset="$1"
  local batches="$2"
  PROFILE_RESULTS_ROOT="$BASE_RESULTS/$dataset" \
  PROFILE_MATRIX_DATASETS="$dataset" \
  PROFILE_MATRIX_BATCHES="$batches" \
    bash "$RUN_MATRIX"
}

run_workload sharegpt "${PROFILE_SHAREGPT_BATCHES:-1 2 4 6 8}"
run_workload cnn_dailymail "${PROFILE_CNN_BATCHES:-1 2 4 6 8}"
run_workload gsm8k "${PROFILE_GSM8K_BATCHES:-1 2 4 6 8}"
