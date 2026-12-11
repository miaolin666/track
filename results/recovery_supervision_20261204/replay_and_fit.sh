#!/bin/bash
set -eu
cd /root/autodl-tmp
study="$PWD/results/recovery_supervision_20261204"
py=/root/miniconda3/bin/python
export PYTHONPATH="$PWD"
/usr/bin/timeout 40m "$py" -B -u "$study/scripts/replay_visdrone_recovery.py" \
  --repo code --data VisDrone2019-MOT-train --cache "$study/train_960_cache" \
  --h3 results/short_lost_recovery_960_h3 --out "$study/train_pairs"
"$py" -B -u "$study/scripts/fit_visdrone_recovery_gate.py" \
  --events "$study/train_pairs/paired_events.csv" --split "$study/video_split.json" --out "$study/gates"
