#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UCM_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEEP_ROOT="${DEEPINFER_REPO_ROOT:-$(cd "${UCM_ROOT}/../DeepInfer" && pwd)}"

export PYTHONPATH="${UCM_ROOT}:${DEEP_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export DEEPINFER_BATCH_INVARIANT=1
export DEEPINFER_ENABLE_MTP_VARLEN=0

python3 "${SCRIPT_DIR}/run_local_validation.py" "$@"
