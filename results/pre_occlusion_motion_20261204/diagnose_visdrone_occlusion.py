"""Identify annotated pedestrian occlusion events and classify track recovery."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from run_visdrone_baseline import load_annotations, overlap


OUTCOMES = ("same_id", "switched_id", "no_track_after", "no_track_before")
FIELDS = (
    "sequence", "gt_id", "occlusion_start", "occlusion_end", "occlusion_frames",
    "max_occlusion", "before_start", "after_end", "detections_before",
    "detections_during", "detections_after", "detector_supported",
    "before_track_frame", "before_track_id", "after_track_frame", "after_track_id", "outcome",
    "first_detection_after_frame", "first_detection_after_score", "first_detection_after_score_band",
    "last_original_id_match_before_first_detection", "original_id_unmatched_frames",
)
SWITCH_FIELDS = (
    "original_id_at_switch", "original_id_matched_gt_at_switch", "last_original_id_output_before_switch",
)


def read_tracks(path, frame_count):
    trajectories = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as source:
        for frame, identity, x, y, width, height, *_ in csv.reader(source):
            number = int(frame)
            if not 1 <= number <= frame_count:
                raise ValueError(f"Unexpected frame {number} in {path}")
            x, y, width, height = map(float, (x, y, width, height))
            trajectories[number].append((x, y, x + width, y + height, int(identity)))
    return trajectories


def matched_indices(gt, pred):
    """Maximize match count at IoU >= 0.50, breaking ties by total IoU."""
    similarity = overlap(gt, pred)
    eligible = similarity >= 0.5
    weight = np.where(eligible, min(similarity.shape) + 1 + similarity, 0)
    rows, cols = linear_sum_assignment(-weight)
    accepted = eligible[rows, cols]
    return rows[accepted], cols[accepted]


def occlusion_events(timeline, min_gap, before_window, after_window):
    # Split at missing annotations before looking for visible/occluded/visible runs.
    for _, consecutive in groupby(enumerate(timeline), key=lambda row: row[1][0] - row[0]):
        runs = [(flag, [frame for frame, _ in block])
                for flag, block in groupby((item for _, item in consecutive), key=lambda row: row[1] in (1, 2))]
        for (a, before), (b, during), (c, after) in zip(runs, runs[1:], runs[2:]):
            if not a and b and not c and len(during) >= min_gap:
                yield before[-before_window:], during, after[:after_window]


def diagnose_switch(event, output_tracks, linked_ids):
    frame = event["after_track_frame"]
    original_id = event["before_track_id"]
    other_gt = next((gt_id for gt_id, ids in linked_ids.items() if ids.get(frame) == original_id), None)
    if other_gt is not None:
        status = "matched_other_pedestrian"
    elif any(row[4] == original_id for row in output_tracks[frame]):
        status = "emitted_without_pedestrian_match"
    else:
        status = "not_emitted"
    last_output = next(
        prior for prior in range(frame - 1, event["before_track_frame"] - 1, -1)
        if any(row[4] == original_id for row in output_tracks[prior])
    )
    return dict(zip(SWITCH_FIELDS, (status, other_gt, last_output)))


def evaluate_sequence(seq, frame_count, annotation_path, detection_path, track_path, args, confidence, high, low,
                      *, diagnose_switches=False):
    annotations, _ = load_annotations(annotation_path)
    output_tracks = read_tracks(track_path, frame_count)
    with np.load(detection_path, allow_pickle=False) as cache:
        boxes, offsets = cache["boxes"], cache["frame_offsets"]
    if (boxes.ndim != 2 or boxes.shape[1] != 6 or len(offsets) != frame_count + 1
            or offsets[0] != 0 or offsets[-1] != len(boxes) or np.any(np.diff(offsets) < 0)):
        raise ValueError(f"Invalid cache: {detection_path}")
    detections, linked_ids = defaultdict(dict), defaultdict(dict)
    appearances, levels = defaultdict(list), {}
    for frame, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:]), 1):
        gt = np.asarray(annotations[frame], dtype=float).reshape(-1, 6)
        pred = boxes[start:stop]
        tracks = np.asarray(output_tracks[frame], dtype=float).reshape(-1, 5)
        evaluated_detections = pred[pred[:, 4] >= confidence]
        dr, dc = matched_indices(gt, evaluated_detections)
        tr, tc = matched_indices(gt, tracks)
        for identity, occlusion in gt[:, 4:6]:
            identity, occlusion = int(identity), int(occlusion)
            appearances[identity].append((frame, occlusion))
            levels[identity, frame] = occlusion
        for row, col in zip(dr, dc):
            detections[int(gt[row, 4])][frame] = float(evaluated_detections[col, 4])
        for row, col in zip(tr, tc):
            linked_ids[int(gt[row, 4])][frame] = int(tracks[col, 4])

    events = []
    for identity, timeline in appearances.items():
        hits = detections[identity]
        ids = linked_ids[identity]
        for before, during, after in occlusion_events(timeline, args.min_occlusion, args.before, args.after):
            previous = next((frame for frame in reversed(before) if frame in ids), None)
            recovered = next((frame for frame in after if frame in ids), None)
            id_before, id_after = ids.get(previous), ids.get(recovered)
            if previous is None:
                outcome = "no_track_before"
            elif recovered is None:
                outcome = "no_track_after"
            else:
                outcome = "same_id" if id_before == id_after else "switched_id"
            n_before, n_after = sum(t in hits for t in before), sum(t in hits for t in after)
            first_detection = next((frame for frame in after if frame in hits), None)
            score = hits.get(first_detection)
            score_band = None
            last_old_match = None
            unmatched_frames = None
            if score is not None:
                score_band = "high" if score >= high else "low" if score > low else "below_tracker_low"
                if id_before is not None:
                    last_old_match = max(frame for frame, assignment in ids.items()
                                         if assignment == id_before and frame < first_detection)
                    unmatched_frames = first_detection - last_old_match - 1
            event = {
                "sequence": seq, "gt_id": identity, "occlusion_start": during[0], "occlusion_end": during[-1],
                "occlusion_frames": len(during), "max_occlusion": max(levels[identity, t] for t in during),
                "before_start": before[0], "after_end": after[-1], "detections_before": n_before,
                "detections_during": sum(t in hits for t in during), "detections_after": n_after,
                "detector_supported": bool(n_before and n_after),
                "before_track_frame": previous, "before_track_id": id_before,
                "after_track_frame": recovered, "after_track_id": id_after, "outcome": outcome,
                "first_detection_after_frame": first_detection,
                "first_detection_after_score": round(score, 5) if score is not None else None,
                "first_detection_after_score_band": score_band,
                "last_original_id_match_before_first_detection": last_old_match,
                "original_id_unmatched_frames": unmatched_frames,
            }
            if diagnose_switches and event["detector_supported"] and outcome == "switched_id":
                event.update(diagnose_switch(event, output_tracks, linked_ids))
            events.append(event)
    return events


def summarize(events):
    counts = Counter(event["outcome"] for event in events)
    return {
        "events": len(events),
        **{key: counts[key] for key in OUTCOMES},
        "same_id_pct": round(100 * counts["same_id"] / len(events), 3) if events else None,
    }


def summarize_recovery_failures(events):
    result = {}
    for outcome in ("switched_id", "no_track_after"):
        failures = [event for event in events if event["outcome"] == outcome]
        result[outcome] = {
            "events": len(failures),
            "first_detection_score_band": dict(Counter(e["first_detection_after_score_band"] for e in failures)),
            "original_id_unmatched_frames": dict(Counter(e["original_id_unmatched_frames"] for e in failures)),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Original VisDrone directory")
    parser.add_argument("--cache", required=True, type=Path, help="Baseline directory with metrics and detection caches")
    parser.add_argument("--tracks", type=Path, help="Directory with sequence.tracks.txt files; defaults to the cache directory")
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    parser.add_argument("--min-occlusion", type=int, default=2)
    parser.add_argument("--before", type=int, default=3)
    parser.add_argument("--after", type=int, default=5)
    parser.add_argument("--diagnose-switches", action="store_true",
                        help="Report where the original ID was assigned when a supported event first switches IDs")
    args = parser.parse_args()
    if any(value < 1 for value in (args.min_occlusion, args.before, args.after)):
        parser.error("Frame counts must be positive")
    if args.out.exists():
        raise FileExistsError(f"Choose a new --out directory: {args.out}")
    tracks = args.tracks or args.cache
    report = json.loads((args.cache / "metrics.json").read_text(encoding="utf-8"))
    if args.data.resolve() != Path(report["dataset"]).resolve():
        raise ValueError("The dataset must match the original detection cache")
    confidence = report["detector"]["eval_conf"]
    high, low = (report["tracker"][key] for key in ("track_high_thresh", "track_low_thresh"))
    events = []
    for seq, row in report["sequences"].items():
        groups = evaluate_sequence(seq, row["frames"], args.data / "annotations" / f"{seq}.txt",
                                   args.cache / f"{seq}.detections.npz", tracks / f"{seq}.tracks.txt",
                                   args, confidence, high, low, diagnose_switches=args.diagnose_switches)
        print(f"{seq}: {len(groups)} occlusion events", flush=True)
        events.extend(groups)
    supported = [event for event in events if event["detector_supported"]]
    summary = {
        "protocol": {"min_occlusion_frames": args.min_occlusion, "before_max_clear_frames": args.before,
                     "after_max_clear_frames": args.after, "match_iou": 0.5, "detection_conf": confidence,
                     "track_high_thresh": high, "track_low_thresh": low,
                     "tracks": str(tracks.resolve())},
        "all_events": summarize(events),
        "detected_before_and_after": summarize(supported),
        "detected_before_and_after_with_heavy_occlusion": summarize([e for e in supported if e["max_occlusion"] == 2]),
        "events_without_matched_detection_after": sum(e["detections_after"] == 0 for e in events),
        "recovery_failures_with_detections": summarize_recovery_failures(supported),
    }
    # Largest occlusions first so the CSV is convenient for inspecting recovery cases.
    events.sort(key=lambda row: (row["outcome"] == "same_id", not row["detector_supported"],
                                 -row["max_occlusion"], -row["occlusion_frames"], row["sequence"], row["occlusion_start"]))
    if args.diagnose_switches:
        case_fields = ("sequence", "gt_id", "after_track_frame", "before_track_id", "after_track_id", *SWITCH_FIELDS)
        cases = [{field: row[field] for field in case_fields} for row in events if SWITCH_FIELDS[0] in row]
        summary["id_switch_diagnosis"] = {
            "counts": dict(Counter(case["original_id_at_switch"] for case in cases)),
            "cases": cases,
        }
    args.out.mkdir(parents=True)
    with (args.out / "events.csv").open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS + SWITCH_FIELDS if args.diagnose_switches else FIELDS)
        writer.writeheader()
        writer.writerows(events)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved: {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
