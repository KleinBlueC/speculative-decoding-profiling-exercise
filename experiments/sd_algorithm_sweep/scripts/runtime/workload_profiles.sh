#!/usr/bin/env bash
# Shared generation/runtime profiles for every dataset and speculative method.
configure_workload_profile() {
  local dataset="$1"
  WORKLOAD_MAX_TOKENS=48
  WORKLOAD_MAX_BATCHED_TOKENS="${PROFILE_INSTRUCTCODER_MAX_BATCHED_TOKENS:-128}"
  WORKLOAD_MAX_LEN=256
  WORKLOAD_IGNORE_EOS=1
  WORKLOAD_ENABLE_THINKING=0

  case "$dataset" in
    sharegpt)
      WORKLOAD_MAX_TOKENS="${PROFILE_SHAREGPT_MAX_TOKENS:-1024}"
      WORKLOAD_MAX_BATCHED_TOKENS="${PROFILE_SHAREGPT_MAX_BATCHED_TOKENS:-128}"
      WORKLOAD_MAX_LEN="${PROFILE_SHAREGPT_MAX_LEN:-1216}"
      WORKLOAD_IGNORE_EOS="${PROFILE_SHAREGPT_IGNORE_EOS:-0}" ;;
    instructcoder) ;;
    *) echo "Unknown workload profile: $dataset" >&2; return 2 ;;
  esac
}
