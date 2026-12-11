#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT=/root/autodl-tmp
STUDY=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$ROOT/results/pre_occlusion_motion_20261204:$ROOT/results/residual_gate_20261204_replay"
cd "$STUDY"
if [[ -e test-dev ]]; then
    printf '%s\n' 'Use a fresh output directory to replay the intermediate buffer experiment.' >&2
    exit 2
fi
trap 'printf "%s\n" "$?" > "$STUDY/exit_status"' EXIT
/root/miniconda3/bin/python -u "$ROOT/results/paper_module_tuning_20261204/validate_modules.py" --repo "$ROOT/code" \
    --data "$ROOT/VisDrone2019-MOT-test-dev" --cache "$ROOT/results/testdev_960_baseline" \
    --reference "$ROOT/results/testdev_960_bytetrack_gmc/bytetrack_gmc" --out "$STUDY/test-dev" \
    --jobs 8 --profiles "$STUDY/intermediate_profiles.json" > "$STUDY/test-dev.log" 2>&1
