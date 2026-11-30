#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RESULTS="${1:-$ROOT/results/ngram}"
AR_RESULTS="${PROFILE_AR_RESULTS_DIR:-$ROOT/results/ar/runs/ngram_reference}"
PYTHON="${PYTHON:-python3}"
PROFILE_RESULTS_DIR="$RESULTS" PROFILE_RUNS_DIR="$RESULTS/runs" \
  PROFILE_AR_RESULTS_DIR="$AR_RESULTS" PROFILE_MATRIX_SD_KEY=ngram_gpu PROFILE_MATRIX_SD_LABEL=Ngram \
  "$PYTHON" "$ROOT/scripts/analysis/analyze_expansion_v3.py"
"$PYTHON" "$ROOT/scripts/analysis/plot_ngram_trends.py" "$RESULTS"
"$PYTHON" - "$RESULTS/matrix_status.json" <<'PY'
import json, sys
status = json.load(open(sys.argv[1], encoding="utf-8"))
assert status["expected_cells"] == 90
assert status["run_repeats_found"] == 450
assert status["correctness_checks"] == 375
assert status["token_exact_checks"] == 375
assert status["all_completed_sd_outputs_token_exact"]
assert status["cell_status_counts"] == {"completed": 90}
print("Ngram matrix and paired correctness audit passed.")
PY
