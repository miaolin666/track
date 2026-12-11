"""Identify what the competing baseline ID tracked before the recovery frame."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from diagnose_visdrone_occlusion import matched_indices, read_tracks
from run_visdrone_baseline import load_annotations


def analyze(study, split, data, reference):
    directory = study / split
    with (directory / "events.csv").open(encoding="utf-8-sig", newline="") as input_file:
        events = list(csv.DictReader(input_file))
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    threshold = metrics["tracker"]["match_thresh"]
    occupied = defaultdict(list)
    for row in events:
        if (row["gmc_outcome"] != "same_id" and row["old_lost"] == "True"
                and float(row["base_cost"]) > threshold and row["ordinary_detection_assigned"] == "True"):
            occupied[row["sequence"]].append(row)

    labels = Counter()
    detailed = []
    for sequence, rows in occupied.items():
        targets, _ = load_annotations(data / "annotations" / f"{sequence}.txt")
        count = max(int(path.stem) for path in (data / "sequences" / sequence).iterdir()
                    if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
        output_tracks = read_tracks(reference / f"{sequence}.tracks.txt", count)
        queries = defaultdict(list)
        for row in rows:
            queries[int(row["first_detection_after_frame"])].append(row)
        last_seen = {}
        seen_same_target = {}
        for frame in range(1, max(queries) + 1):
            gt = np.asarray(targets[frame], dtype=float).reshape(-1, 6)
            tracks = np.asarray(output_tracks[frame], dtype=float).reshape(-1, 5)
            pairs = matched_indices(gt, tracks)
            current = {int(tracks[c, 4]): int(gt[r, 4]) for r, c in zip(*pairs)}
            for row in queries.get(frame, ()):
                identity = int(row["ordinary_matched_track_id"])
                target = int(row["gt_id"])
                start, end = int(row["occlusion_start"]), int(row["occlusion_end"])
                last_gt, last_frame = last_seen.get(identity, (None, None))
                if last_gt is None:
                    result = "no_prior_gt_match"
                else:
                    result = "same_person" if last_gt == target else "different_person"
                labels[result] += 1
                detailed.append({
                    "sequence": sequence, "frame": frame, "gt_id": target,
                    "occlusion_start": start, "occlusion_end": end,
                    "original_id": int(row["before_track_id"]), "competing_id": identity,
                    "competing_previous_gt": last_gt, "competing_previous_gt_frame": last_frame,
                    "competing_previous_match_to_target_frame": seen_same_target.get((identity, target)),
                    "competing_current_gt": current.get(identity), "outcome": result,
                })
            last_seen.update({identity: (gt_id, frame) for identity, gt_id in current.items()})
            seen_same_target.update({(identity, gt_id): frame for identity, gt_id in current.items()})
    return {
        "prior_competing_gt": dict(labels),
        "last_gt_match_same_person_during_occlusion": sum(
            row["outcome"] == "same_person" and
            row["occlusion_start"] <= row["competing_previous_gt_frame"] <= row["occlusion_end"]
            for row in detailed
        ),
        "current_gt_matches_target": sum(row["competing_current_gt"] == row["gt_id"] for row in detailed),
        "events": detailed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    output = {}
    for split, reference in (("val", "val_960_bytetrack_gmc"), ("test-dev", "testdev_960_bytetrack_gmc")):
        output[split] = analyze(args.study, split, args.root / f"VisDrone2019-MOT-{split}",
                                args.root / "results" / reference / "bytetrack_gmc")
    (args.study / "competing_tracks.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
