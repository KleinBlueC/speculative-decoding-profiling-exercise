#!/usr/bin/env bash
set -u

ROOT="${PROFILE_NSYS_ROOT:-/results/matrix_runs/nsys_final}"
STATUS="$ROOT/matrix_status.tsv"
mkdir -p "$ROOT"
printf 'case\tmethod\tB\tk\tstatus\texit_code\n' > "$STATUS"

cases=(
  'N01_ar_b1_k0 ar 1 0'
  'N02_eagle3_b1_k2 eagle3 1 2'
  'N03_eagle3_b1_k8 eagle3 1 8'
  'N04_ar_b8_k0 ar 8 0'
  'N05_eagle3_b8_k2 eagle3 8 2'
  'N06_eagle3_b8_k8 eagle3 8 8'
)

for spec in "${cases[@]}"; do
  read -r id method batch k <<< "$spec"
  echo "CASE_START $id $(date -Is)"
  bash /case/capture/nsys/run_nsys_case.sh "$method" "$ROOT/$id" "$batch" "$k"
  rc=$?
  if [[ $rc -eq 0 ]]; then status=completed; else status=failed; fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$id" "$method" "$batch" "$k" "$status" "$rc" >> "$STATUS"
  echo "CASE_END $id status=$status rc=$rc $(date -Is)"
done
