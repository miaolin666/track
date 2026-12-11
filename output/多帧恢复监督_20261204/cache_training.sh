#!/bin/bash
set -eu
cd /root/autodl-tmp
study="$PWD/results/recovery_supervision_20261204"
py=/root/miniconda3/bin/python
mapfile -t keys < <("$py" -c 'import json,sys; d=json.load(open(sys.argv[1])); print("\n".join(d["fit"]+d["holdout"]))' "$study/video_split.json")
test "${#keys[@]}" -eq 13
flags=()
for sequence in "${keys[@]}"; do flags+=(--sequence "$sequence"); done
/usr/bin/timeout 55m "$py" -B -u "$study/scripts/run_visdrone_baseline.py" \
  --repo "$PWD/code" --data "$PWD/VisDrone2019-MOT-train" \
  --weights "$PWD/results/train/aps_person_640_e20/weights/best.pt" \
  --imgsz 960 --device 0 "${flags[@]}" --out "$study/train_960_cache"
