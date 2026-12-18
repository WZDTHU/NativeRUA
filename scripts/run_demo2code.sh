#!/usr/bin/env bash
set -euo pipefail

# Generic Demo2Code CLI wrapper (supports libero / robotwin / robodojo synthesis & qwen-check).
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
if [[ $# -gt 0 && ( "$1" == "libero" || "$1" == "robotwin" || "$1" == "robodojo" ) ]]; then
  BENCHMARK="$1"
  shift
else
  BENCHMARK="${BENCHMARK:-libero}"
fi

export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON_BIN" -m "projects.d2c.demo2code.${BENCHMARK}" "$@"
