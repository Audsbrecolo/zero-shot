#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export V7_JUDGE=evidence
if [[ "${1:-}" == test ]]; then unset V7_JUDGE; fi
exec bash ./run_v7_main.sh "$@"
