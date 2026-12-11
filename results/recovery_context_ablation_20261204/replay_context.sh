#!/bin/bash
set -eu
cd /root/autodl-tmp
study="$PWD/results/recovery_context_ablation_20261204"
previous="$PWD/results/recovery_supervision_20261204"
py=/root/miniconda3/bin/python
export PYTHONPATH="$PWD"
/usr/bin/timeout 45m "$py" -B -u "$study/scripts/replay_visdrone_recovery.py" \
  --repo code --data VisDrone2019-MOT-train --cache "$previous/train_960_cache" \
  --h3 results/short_lost_recovery_960_h3 --context-features --out "$study/train_pairs"
"$py" - "$previous/train_pairs/paired_events.csv" "$study/train_pairs/paired_events.csv" <<\PY
import csv, math, sys
def load(path):
    with open(path,encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
old,new=map(load,sys.argv[1:3])
assert len(old)==len(new), (len(old),len(new))
for i,(a,b) in enumerate(zip(old,new,strict=True)):
    assert a=={key:b.get(key) for key in a}, (i,a,b)
for key in ("recent_motion_residual","recent_motion_samples","detection_margin","track_margin"):
    values=[float(row[key]) for row in new]
    assert all(map(math.isfinite,values)) and min(values)<max(values), key
    print(key,min(values),max(values))
print("Unchanged old features and labels for all",len(new),"rows")
PY
