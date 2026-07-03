#!/bin/bash
# run_tests.sh
# ============
# Run the registration pipeline on:
#   Replica : office0 (seq01→seq02), office1 (seq01→seq02)
#   7-Scenes: chess   (seq01→seq02)
#
# Usage: bash run_tests.sh

set -e
REPO="$(cd "$(dirname "$0")" && pwd)"
PIPE="$REPO/run_pipeline.sh"
LOG_DIR="$REPO/test_results"
mkdir -p "$LOG_DIR"

run_scene() {
    local label="$1"
    local dataset="$2"
    local seq01="$3"
    local seq02="$4"
    local log="$LOG_DIR/${label}.log"

    echo ""
    echo "################################################################"
    echo "  $label"
    echo "################################################################"
    bash "$PIPE" --dataset "$dataset" "$seq01" "$seq02" 2>&1 | tee "$log"
    echo ""
    echo ">>> Log saved: $log"
}

# ── Replica ───────────────────────────────────────────────────────────────────
run_scene "replica_office0" replica \
    "$REPO/test_data/replica/office0/seq01" \
    "$REPO/test_data/replica/office0/seq02"

run_scene "replica_office1" replica \
    "$REPO/test_data/replica/office1/seq01" \
    "$REPO/test_data/replica/office1/seq02"

# ── 7-Scenes ──────────────────────────────────────────────────────────────────
run_scene "7scenes_chess" 7scenes \
    "$REPO/test_data/7scenes/chess/seq01" \
    "$REPO/test_data/7scenes/chess/seq02"

echo ""
echo "################################################################"
echo "  All tests complete.  Logs in $LOG_DIR/"
echo "################################################################"
