#!/usr/bin/env bash
set -u
ROOT="${PROFILE_NCU_ROOT:-/results/matrix_runs/ncu_selected}"
mkdir -p "$ROOT"
STATUS="$ROOT/matrix_status.tsv"
printf 'case\tmethod\tB\tk\tfamily\tstatus\texit_code\n' > "$STATUS"
cases=(
  'N01_ar_b1_k0 ar 1 0 Marlin'
  'N01_ar_b1_k0 ar 1 0 flash_fwd_splitkv_kernel'
  'N02_eagle3_b1_k2 eagle3 1 2 Marlin'
  'N02_eagle3_b1_k2 eagle3 1 2 flash_fwd_splitkv_kernel'
  'N04_ar_b8_k0 ar 8 0 Marlin'
  'N04_ar_b8_k0 ar 8 0 flash_fwd_splitkv_kernel'
  'N05_eagle3_b8_k2 eagle3 8 2 Marlin'
  'N05_eagle3_b8_k2 eagle3 8 2 flash_fwd_splitkv_kernel'
  'N06_eagle3_b8_k8 eagle3 8 8 Marlin'
  'N06_eagle3_b8_k8 eagle3 8 8 flash_fwd_splitkv_kernel'
  'N02_eagle3_b1_k2 eagle3 1 2 Kernel2'
  'N05_eagle3_b8_k2 eagle3 8 2 Kernel2'
  'N06_eagle3_b8_k8 eagle3 8 8 Kernel2'
)
for spec in "${cases[@]}"; do
  read -r id method batch k family <<< "$spec"
  family_dir="${family,,}"
  out="$ROOT/$id/$family_dir"
  mkdir -p "$out"
  if [[ -s "$out/hot_kernel.ncu-rep" ]]; then
    echo "SKIP_COMPLETED $id $family"
    printf '%s\t%s\t%s\t%s\t%s\tcompleted\t0\n' "$id" "$method" "$batch" "$k" "$family" >> "$STATUS"
    continue
  fi
  echo "NCU_START $id family=$family $(date -Is)"
  bash /case/capture/ncu/run_ncu_matrix_case.sh "$method" "$batch" "$k" "$family" "$out" 3
  rc=$?
  if [[ $rc -eq 0 ]]; then status=completed; else status=failed; fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$id" "$method" "$batch" "$k" "$family" "$status" "$rc" >> "$STATUS"
  echo "NCU_END $id family=$family status=$status rc=$rc $(date -Is)"
done
