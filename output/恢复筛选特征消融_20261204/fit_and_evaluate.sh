#!/bin/bash
set -eu
cd /root/autodl-tmp
study="$PWD/results/recovery_context_ablation_20261204"
previous="$PWD/results/recovery_supervision_20261204"
py=/root/miniconda3/bin/python
export PYTHONPATH="$PWD"
for i in {1..280}; do
    test -f "$study/replay.exit" && break
    sleep 10
done
test "$(cat "$study/replay.exit")" = 0
cp "$previous/video_split.json" "$study/video_split.json"
for features in base context; do
    if [[ "$features" == context ]]; then
        flag=(--context-features)
    else
        flag=()
    fi
    "$py" -B -u "$study/scripts/fit_visdrone_recovery_gate.py" \
      --events "$study/train_pairs/paired_events.csv" --split "$study/video_split.json" \
      --out "$study/gates_$features" "${flag[@]}"
done
cmp "$previous/gates/models.json" "$study/gates_base/models.json"
run_split() {
    local name="$1" data="$2" cache="$3" h3="$4"
    /usr/bin/timeout 35m "$py" -B -u "$study/scripts/evaluate_visdrone_recovery_gate.py" \
      --repo code --data "$data" --cache "$cache" --h3 "$h3" \
      --models "$study/gates_base/models.json" --context-models "$study/gates_context/models.json" \
      --out "$study/${name}_tracking" || return
    for label in frame_supervision future_supervision; do
        /usr/bin/timeout 5m "$py" -B -u diagnose_visdrone_occlusion.py \
          --data "$data" --cache "$cache" --tracks "$study/${name}_tracking/context_$label" \
          --out "$study/${name}_occlusion_context_$label" || return
    done
}
run_split val VisDrone2019-MOT-val results/val_960_aps_person_e20 results/short_lost_recovery_960_h3 > "$study/val.log" 2>&1 &
val_pid=$!
run_split testdev VisDrone2019-MOT-test-dev results/testdev_960_baseline results/testdev_960_h3 > "$study/testdev.log" 2>&1 &
test_pid=$!
val_status=0; wait "$val_pid" || val_status=$?
test_status=0; wait "$test_pid" || test_status=$?
printf "%s\n" "$val_status" > "$study/val.exit"
printf "%s\n" "$test_status" > "$study/testdev.exit"
test "$val_status" = 0 && test "$test_status" = 0
