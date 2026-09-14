#!/usr/bin/env bash
set -euo pipefail

control() {
  if [[ -n "${INFERENCE_MANAGER_PYTHON:-}" ]]; then
    exec "$INFERENCE_MANAGER_PYTHON" -m inference_manager.cli.main "$@"
  elif command -v inference-manager >/dev/null 2>&1; then
    exec inference-manager "$@"
  fi
  local launcher
  launcher="$(dirname "${BASH_SOURCE[0]}")/../../../inference-manager"
  if [[ -x "$launcher" ]]; then
    exec "$launcher" "$@"
  fi
  printf '%s\n' 'inference-manager is not on PATH; set INFERENCE_MANAGER_PYTHON to the manager interpreter.' >&2
  exit 127
}

case "${1:-}" in
  -h|--help)
    cat <<'EOF'
Usage: install-vllm [--rebuild | --rollback]

Install and verify an isolated vLLM runtime before activating it.
Select the optional NVFP4 recipe with INFERENCE_MANAGER_VLLM_RECIPE=sm120.
Previous runtime generations are retained for rollback.
EOF
    exit 0
    ;;
  --rollback)
    shift
    control rollback vllm "$@"
    ;;
  --accept-upgrade)
    printf '%s\n' 'Verified runtimes activate automatically; previous generations are retained.'
    exit 0
    ;;
esac
control install vllm "$@"
