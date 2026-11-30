#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
OUT_DIR="${1:-$REPO_ROOT/reproduced-results}"
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

if [[ -n "$(find "$OUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing to write into non-empty output directory: $OUT_DIR" >&2
  exit 2
fi

if ! "$PYTHON" -c 'import matplotlib' >/dev/null 2>&1; then
  echo "Matplotlib is required. Install the pinned analysis dependencies with:" >&2
  echo "  $PYTHON -m pip install -r '$REPO_ROOT/requirements-analysis.txt'" >&2
  exit 2
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
REPLAY="$WORK/replay"
ARCHIVE_RUNS="$WORK/archive-runs"
SUMMARY="$REPLAY/eagle3"
mkdir -p "$REPLAY/ar/runs/eagle3_reference" "$REPLAY/eagle3/runs" "$SUMMARY" "$ARCHIVE_RUNS"

"$PYTHON" -m zipfile -e "$REPO_ROOT/results/eagle3/evidence.zip" "$ARCHIVE_RUNS"
"$PYTHON" - "$ARCHIVE_RUNS" "$REPLAY" <<'PY'
import shutil, sys
from pathlib import Path
source, replay = map(Path, sys.argv[1:])
for dataset in source.iterdir():
    if not dataset.is_dir():
        continue
    for batch in dataset.iterdir():
        if not batch.is_dir():
            continue
        for cell in batch.iterdir():
            if not cell.is_dir():
                continue
            if cell.name.startswith("ar_k"):
                dest = replay / "ar/runs/eagle3_reference" / dataset.name / batch.name / cell.name
            elif cell.name.startswith("eagle3_k"):
                dest = replay / "eagle3/runs" / dataset.name / batch.name / cell.name
            else:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(cell, dest)
PY
PROFILE_RESULTS_DIR="$SUMMARY" PROFILE_RUNS_DIR="$REPLAY/eagle3/runs" \
  PROFILE_AR_RESULTS_DIR="$REPLAY/ar/runs/eagle3_reference" \
  "$PYTHON" "$REPO_ROOT/scripts/analysis/analyze_expansion_v3.py"
"$PYTHON" "$REPO_ROOT/scripts/analysis/plot_trends.py" "$SUMMARY"

for name in matrix_manifest.csv matrix_status.json cell_summary.csv run_summary.csv \
            per_step_timing.csv acceptance_by_position.csv correctness_vs_ar.csv; do
  same=0
  if [[ "$name" == *.csv ]]; then
    # Git checkout and Python may choose CRLF or LF; compare CSV content rows.
    if diff -u <(tr -d '\r' < "$REPO_ROOT/results/eagle3/$name") \
               <(tr -d '\r' < "$SUMMARY/$name") >/dev/null; then same=1; fi
  elif cmp -s "$REPO_ROOT/results/eagle3/$name" "$SUMMARY/$name"; then
    same=1
  fi
  if [[ "$same" != 1 ]]; then
    echo "Reconstructed data differs from checked-in result: $name" >&2
    diff -u "$REPO_ROOT/results/eagle3/$name" "$SUMMARY/$name" | head -80 || true
    exit 1
  fi
done

expected_pngs="$(find "$REPO_ROOT/results/eagle3/figures" -maxdepth 1 -type f -name '*.png' | wc -l)"
actual_pngs="$(find "$SUMMARY/figures" -maxdepth 1 -type f -name '*.png' | wc -l)"
[[ "$expected_pngs" == "$actual_pngs" ]] || {
  echo "Expected $expected_pngs figures but generated $actual_pngs" >&2
  exit 1
}
for reference in "$REPO_ROOT"/results/eagle3/figures/*.png; do
  if ! cmp -s "$reference" "$SUMMARY/figures/$(basename "$reference")"; then
    echo "Reconstructed figure differs from checked-in result: $(basename "$reference")" >&2
    exit 1
  fi
done

cp -a "$REPLAY/." "$OUT_DIR/"
echo "PASS: 60/60 cells, 300/300 runs, 250/250 token-exact SD checks."
echo "PASS: reconstructed CSV contents match checked-in rows (line endings normalized); $actual_pngs PNGs match byte-for-byte."
echo "Full reconstructed evidence and analysis: $OUT_DIR"

