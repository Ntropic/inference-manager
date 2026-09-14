#!/usr/bin/env bash
set -euo pipefail
trap 'exit 130' INT

inference_manager=${INFERENCE_MANAGER_BIN:-inference-manager}

run_root=${1:-/models/benchmarks/profiles/$(date +%Y%m%d-%H%M%S)-native-profile-matrix}
gpu_utils=(0.90 0.925 0.95)
models=(
  qwen3.8:27b
  qwen3.8:27b-pruned
  qwen3.8:27b-quasar
  qwen3.8:27b-quasar-pruned
)

mkdir -p "$run_root"
printf 'results: %s\n' "$run_root"
status=0

run_profile() {
  local code=0
  printf '\n[%s] %s\n' "$(date '+%F %T')" "$1"
  "$inference_manager" profile "$@" || code=$?
  if (( code >= 128 )); then
    exit "$code"
  fi
  if (( code != 0 )); then
    status=1
  fi
}

for workload in speed capacity; do
  if [[ "$workload" == speed ]]; then
    profile_args=(
      --measure kv-gib kv-tokens gpu-gib acceptance
      --pp 2048
      --tg 128
      --runs 8
      --concurrent 1 4 8 16
      --gpu-memory-utilization 0.90
    )
  else
    profile_args=(
      --measure kv-gib kv-tokens gpu-gib
      --concurrent 4
      --gpu-memory-utilization "${gpu_utils[@]}"
      --stop-on-failure gpu-memory-utilization
    )
  fi

  for model in "${models[@]}"; do
    slug=${model//[:@]/_}

    run_profile "$model" \
      "${profile_args[@]}" \
      --output "$run_root/$slug/$workload/plain"

    run_profile "$model@mtp3" \
      "${profile_args[@]}" \
      --output "$run_root/$slug/$workload/mtp" \
      --speculative-config.num_speculative_tokens 1 2 3 4 5

    run_profile "$model@dflash2" \
      "${profile_args[@]}" \
      --output "$run_root/$slug/$workload/dflash2" \
      --speculative-config.num_speculative_tokens 4 5 6 7 8 9 10
  done
done

printf '\n[%s] complete (status %s): %s\n' "$(date '+%F %T')" "$status" "$run_root"
exit "$status"
