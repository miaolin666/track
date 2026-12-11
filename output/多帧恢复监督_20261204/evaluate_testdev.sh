#!/bin/bash
set -eu
cd /root/autodl-tmp
study="$PWD/results/recovery_supervision_20261204"
data="$PWD/VisDrone2019-MOT-test-dev"
cache="$PWD/results/testdev_960_baseline"
py=/root/miniconda3/bin/python
export PYTHONPATH="$PWD"
test -f "$study/gates/models.json"
/usr/bin/timeout 45m "$py" -B -u "$study/scripts/evaluate_visdrone_recovery_gate.py" \
    --repo code --data "$data" --cache "$cache" --h3 results/testdev_960_h3 \
    --models "$study/gates/models.json" --out "$study/testdev_tracking"
for mode in frame_supervision future_supervision; do
    /usr/bin/timeout 5m "$py" -B -u diagnose_visdrone_occlusion.py \
        --data "$data" --cache "$cache" --tracks "$study/testdev_tracking/$mode" \
        --out "$study/testdev_occlusion_$mode"
done
