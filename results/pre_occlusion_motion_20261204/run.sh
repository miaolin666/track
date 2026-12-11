#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
ROOT=/root/autodl-tmp
STUDY="$ROOT/results/pre_occlusion_motion_20261204"
trap 'printf "%s\n" "$?" > "$STUDY/exit_status"' EXIT
cd "$ROOT"
PYTHON=/root/miniconda3/bin/python
for split in val test-dev; do
    if [[ "$split" == val ]]; then
        CACHE="$ROOT/results/val_960_aps_person_e20"
        REFERENCE="$ROOT/results/val_960_bytetrack_gmc/bytetrack_gmc"
    else
        CACHE="$ROOT/results/testdev_960_baseline"
        REFERENCE="$ROOT/results/testdev_960_bytetrack_gmc/bytetrack_gmc"
    fi
    "$PYTHON" -u "$STUDY/validate_motion.py" --repo "$ROOT/code" \
        --data "$ROOT/VisDrone2019-MOT-$split" --cache "$CACHE" \
        --reference "$REFERENCE" --out "$STUDY/$split" > "$STUDY/$split.log" 2>&1
done
