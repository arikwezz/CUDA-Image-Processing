#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

mkdir -p artifacts
make build

./image_processing "${1:-100000}" "${2:-1000}" \
    | tee artifacts/execution_log.txt
