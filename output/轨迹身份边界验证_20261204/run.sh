#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT=/root/autodl-tmp
STUDY=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$ROOT/results/pre_occlusion_motion_20261204"
cd "$STUDY"
trap 'printf "%s\n" "$?" > "$STUDY/exit_status"' EXIT
/root/miniconda3/bin/python -u "$STUDY/audit_identity_boundary.py" --root "$ROOT" \
    --out "$STUDY/results" > "$STUDY/boundary.log" 2>&1
