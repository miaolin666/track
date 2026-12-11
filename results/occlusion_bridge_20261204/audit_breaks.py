"""Locate the baseline ID break and audit detector support at that time."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from diagnose_visdrone_occlusion import matched_indices, read_tracks
from run_visdrone_baseline import load_annotations


def detection_bands(gt, boxes, low, high):
    result = {}
    for label, selected in (
        ("high", boxes[:, 4] >= high),
        ("low_only", (boxes[:, 4] > low) & (boxes[:, 4] < high)),
        ("below_tracker_threshold", boxes[:, 4] <= low),
    ):
        dr, _ = matched_indices(gt, boxes[selected])
        for row in dr:
            result.setdefault(int(gt[row, 4]), label)
    return result


def summarize_breaks(events):
    return {
        "events": len(events),
        "first_loss_frame_detection": dict(Counter(r["first_loss_score_band"] for r in events)),
        "switch_frame_detection": dict(Counter(r["switch_score_band"] for r in events)),
        "with_low_only_between_old_and_switch": sum(r["low_only_gap_frames"] > 0 for r in events),
        "with_low_only_within_five_frames_after_old_match": sum(r["early_low_only_gap_frames"] > 0 for r in events),
        "with_any_in_threshold_before_switch": sum(r["low_only_gap_frames"] + r["high_gap_frames"] > 0 for r in events),
        "consecutive_direct_switches": sum(r["gap_frames"] == 0 for r in events),
        "switch_during_occlusion": sum(r["switch_during_occlusion"] for r in events),
    }


def audit_breaks(sequence, count, annotation, cache_dir, reference, events, low, high):
    targets, _ = load_annotations(annotation)
    tracks = read_tracks(reference, count)
    with np.load(cache_dir / f"{sequence}.detections.npz", allow_pickle=False) as cache:
        boxes, offsets = cache["boxes"], cache["frame_offsets"]
    watched = {int(row["gt_id"]) for row in events}
    if not watched:
        return []
    assignments, bands = defaultdict(dict), defaultdict(dict)
    for frame in range(1, count + 1):
        gt = np.asarray(targets[frame], dtype=float).reshape(-1, 6)
        output = np.asarray(tracks[frame], dtype=float).reshape(-1, 5)
        match_rows, match_cols = matched_indices(gt, output)
        for r, c in zip(match_rows, match_cols):
            identity = int(gt[r, 4])
            if identity in watched:
                assignments[identity][frame] = int(output[c, 4])
        for identity, band in detection_bands(gt, boxes[offsets[frame - 1]:offsets[frame]], low, high).items():
            if identity in watched:
                bands[identity][frame] = band
    results = []
    for event in events:
        target = int(event["gt_id"])
        old, after = int(event["before_track_id"]), int(event["after_track_id"])
        start, end = int(event["occlusion_start"]), int(event["occlusion_end"])
        previous, recovered = int(event["before_track_frame"]), int(event["after_track_frame"])
        if assignments[target].get(previous) != old or assignments[target].get(recovered) != after:
            raise ValueError(f"Cannot reproduce the ID break at {sequence} frame {recovered}")
        # Use the first non-old identity match after the last old-ID match before recovery.
        last_old = max(t for t in range(previous, recovered) if assignments[target].get(t) == old)
        switch = next(t for t in range(last_old + 1, recovered + 1) if t in assignments[target])
        earlier = [bands[target].get(t, "none") for t in range(last_old + 1, switch)]
        results.append({
            "sequence": sequence, "gt_id": target, "occlusion_start": start, "occlusion_end": end,
            "old_id": old, "last_old_match": last_old, "first_new_match": switch,
            "first_new_id": assignments[target][switch], "after_id": after, "after_track_frame": recovered,
            "gap_frames": len(earlier),
            "first_loss_score_band": bands[target].get(last_old + 1, "none"),
            "switch_score_band": bands[target].get(switch, "none"),
            "low_only_gap_frames": earlier.count("low_only"), "high_gap_frames": earlier.count("high"),
            "early_low_only_gap_frames": earlier[:5].count("low_only"),
            "switch_during_occlusion": start <= switch <= end,
        })
    return results


def load_switches(path):
    sequences = defaultdict(list)
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["detector_supported"] == "True" and row["gmc_outcome"] == "switched_id":
                sequences[row["sequence"]].append(row)
    return sequences


def main():
    root = Path("/root/autodl-tmp")
    prior = root / "results/residual_gate_20261204_replay"
    output = {}
    for split, cache, ref in (
        ("val", "val_960_aps_person_e20", "val_960_bytetrack_gmc"),
        ("test-dev", "testdev_960_baseline", "testdev_960_bytetrack_gmc"),
    ):
        dataset = root / f"VisDrone2019-MOT-{split}"
        cache_dir = root / "results" / cache
        reference = root / "results" / ref / "bytetrack_gmc"
        meta = json.loads((cache_dir / "metrics.json").read_text(encoding="utf-8"))
        events = []
        for seq, rows in load_switches(prior / split / "events.csv").items():
            events.extend(audit_breaks(seq, meta["sequences"][seq]["frames"], dataset / "annotations" / f"{seq}.txt",
                                      cache_dir, reference / f"{seq}.tracks.txt", rows,
                                      meta["tracker"]["track_low_thresh"], meta["tracker"]["track_high_thresh"]))
        output[split] = {"summary": summarize_breaks(events), "events": events}
    print(json.dumps({split: value["summary"] for split, value in output.items()}, indent=2))
    Path("break_diagnostics.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
