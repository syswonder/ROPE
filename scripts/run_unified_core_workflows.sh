#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_DIR="$PROJECT_ROOT/outputs"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "$OUTPUT_DIR"
cd "$PROJECT_ROOT"

run_workflow() {
    local dataset="$1"
    local config="$2"
    local log_path="$OUTPUT_DIR/${dataset}_workflow.log"
    local time_path="$OUTPUT_DIR/${dataset}_workflow.time.txt"

    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] Starting $dataset"
    /usr/bin/time -v -o "$time_path" \
        "$PYTHON_BIN" scripts/run_workflow.py --config "$config" \
        2>&1 | tee "$log_path"
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] Finished $dataset"
}

total_start="$SECONDS"

run_workflow "hotpotqa" "configs/hotpotqa_unified_core_workflow.json"
run_workflow "2wikimultihopqa" "configs/2wikimultihopqa_unified_core_workflow.json"
run_workflow "musique" "configs/musique_unified_core_workflow.json"

total_seconds=$((SECONDS - total_start))
printf 'All workflows finished in %02d:%02d:%02d\n' \
    "$((total_seconds / 3600))" \
    "$(((total_seconds % 3600) / 60))" \
    "$((total_seconds % 60))"
