#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RESULTS="${1:-$ROOT/results/unified_30prompt_matrix/benchmark/ngram}"
AR_RESULTS="${PROFILE_AR_RESULTS_DIR:-$ROOT/results/unified_30prompt_matrix/benchmark/ar/runs/ngram_reference}"
PYTHON="${PYTHON:-python3}"
PROFILE_RESULTS_DIR="$RESULTS" PROFILE_RUNS_DIR="$RESULTS/runs" \
  PROFILE_AR_RESULTS_DIR="$AR_RESULTS" PROFILE_MATRIX_SD_KEY=ngram_gpu PROFILE_MATRIX_SD_LABEL=Ngram \
  "$PYTHON" "$ROOT/scripts/analysis/analyze_expansion_v3.py"
"$PYTHON" "$ROOT/scripts/analysis/plot_ngram_trends.py" "$RESULTS"
"$PYTHON" - "$RESULTS/matrix_status.json" <<'PY'
import json, sys
status = json.load(open(sys.argv[1], encoding="utf-8"))
assert status["expected_cells"] == 60
assert status["run_repeats_found"] == 300
assert status["correctness_checks"] == 250
assert status["cell_status_counts"] == {"completed": 60}
assert 0 <= status["token_exact_checks"] <= status["correctness_checks"]
print("Ngram matrix complete; output-token equality is reported but is not a required pass criterion.")
PY
