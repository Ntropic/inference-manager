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
    printf '%s\n' 'Usage: install-llama-cpp [--rebuild | --rollback]' \
      'Build and verify an isolated llama.cpp runtime before activating it.'
    exit 0
    ;;
  --rollback)
    shift
    control rollback llama.cpp "$@"
    ;;
esac
control install llama.cpp "$@"
