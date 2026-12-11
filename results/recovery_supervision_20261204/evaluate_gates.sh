#!/bin/bash
set -eu
cd /root/autodl-tmp
study="$PWD/results/recovery_supervision_20261204"
data="$PWD/VisDrone2019-MOT-val"
cache="$PWD/results/val_960_aps_person_e20"
py=/root/miniconda3/bin/python
export PYTHONPATH="$PWD"
for i in {1..260}; do
    test -f "$study/fit.exit" && break
    sleep 10
done
test "$(cat "$study/fit.exit")" = 0
if ! test -f "$study/gates/models.json"; then
    echo "No gate was fit; see gates/summary.json"
    exit 2
fi
/usr/bin/timeout 25m "$py" -B -u "$study/scripts/evaluate_visdrone_recovery_gate.py" \
    --repo code --data "$data" --cache "$cache" --h3 results/short_lost_recovery_960_h3 \
    --models "$study/gates/models.json" --out "$study/val_tracking"
for mode in frame_supervision future_supervision; do
    /usr/bin/timeout 5m "$py" -B -u diagnose_visdrone_occlusion.py \
        --data "$data" --cache "$cache" --tracks "$study/val_tracking/$mode" \
        --out "$study/val_occlusion_$mode"
done
