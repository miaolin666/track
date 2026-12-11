#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT=/root/autodl-tmp
STUDY=$(cd "$(dirname "$0")" && pwd)
PY=/root/miniconda3/bin/python
export PYTHONPATH="$ROOT/results/pre_occlusion_motion_20261204:$ROOT/results/residual_gate_20261204_replay"
cd "$STUDY"

if [[ -e val || -e test-dev ]]; then
    printf '%s\n' 'Use a fresh output directory to replay the experiment.' >&2
    exit 2
fi
trap 'printf "%s\n" "$?" > "$STUDY/exit_status"' EXIT
patch --batch --fuzz=0 -o "$STUDY/byte_tracker_bridge.py" \
    "$ROOT/code/ultralytics/trackers/byte_tracker.py" "$STUDY/byte_tracker_bridge.patch"
"$PY" -u "$STUDY/audit_breaks.py" > "$STUDY/break_diagnostics.log" 2>&1

run_split() {
    local split=$1 cache=$2 reference=$3 jobs=$4
    "$PY" -u "$STUDY/validate_bridge.py" --repo "$ROOT/code" \
        --data "$ROOT/VisDrone2019-MOT-$split" --cache "$ROOT/results/$cache" \
        --reference "$ROOT/results/$reference/bytetrack_gmc" --out "$STUDY/$split" --jobs "$jobs" \
        --bridge-module "$STUDY/byte_tracker_bridge.py" > "$STUDY/$split.log" 2>&1
}

run_split val val_960_aps_person_e20 val_960_bytetrack_gmc 4 &
val_pid=$!
run_split test-dev testdev_960_baseline testdev_960_bytetrack_gmc 5 &
test_pid=$!
val_status=0
test_status=0
wait "$val_pid" || val_status=$?
wait "$test_pid" || test_status=$?
printf 'val=%s\ntest-dev=%s\n' "$val_status" "$test_status" > "$STUDY/status_by_split"
(( val_status == 0 && test_status == 0 ))
