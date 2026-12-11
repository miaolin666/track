"""Measure the subsequent effects of blocking individual H3 recovery edges."""

import argparse
import csv
import json
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from compare_visdrone_botsort import TrackerWithFrames, load_sequence
from diagnose_visdrone_occlusion import matched_indices, read_tracks
from run_visdrone_baseline import keep_for_evaluation, load_annotations
from sweep_visdrone_bytetrack import RECOVERY_CONTEXT_FEATURES, RECOVERY_FEATURES, with_short_gap_recovery


WINDOWS = (5, 15, 30)


def evaluated_frame(output, annotations, ignored, number):
    gt = np.asarray(annotations[number], dtype=float).reshape(-1, 6)
    ignore = np.asarray(ignored[number], dtype=float).reshape(-1, 5)
    valid = output[keep_for_evaluation(output, gt, ignore)]
    rows, cols = matched_indices(gt, valid)
    matches = {int(valid[col, 4]): int(gt[row, 4]) for row, col in zip(rows, cols)}
    return matches, len(valid) - len(cols), set(valid[:, 4].astype(int)), set(gt[:, 4].astype(int))


def match_reference(outputs, path):
    reference = read_tracks(path, len(outputs))
    for frame, output in enumerate(outputs, 1):
        expected = np.asarray(reference[frame], dtype=float).reshape(-1, 5)
        actual = output[:, :5]
        if actual.shape != expected.shape:
            raise ValueError(f"Reference track count differs at {path.stem} frame {frame}")
        if not np.allclose(actual, expected, rtol=0, atol=1e-5):
            raise ValueError(f"Reference track output differs at {path.stem} frame {frame}")


def evaluate_candidate(candidate, baseline_frames, rejected_frames):
    frame, old_id, detection_index, anchor_gt, anchor_frame, *features = candidate
    fields = (RECOVERY_FEATURES + RECOVERY_CONTEXT_FEATURES if len(features) > len(RECOVERY_FEATURES)
              else RECOVERY_FEATURES)
    recovery_features = dict(zip(fields, features, strict=True))
    immediate_matches, _, visible_ids, _ = baseline_frames[frame - 1]
    immediate_gt = immediate_matches.get(old_id)
    if anchor_gt is None:
        current_quality = "unknown_anchor"
    elif old_id not in visible_ids:
        current_quality = "ignored_or_not_emitted"
    elif immediate_gt is None:
        current_quality = "no_pedestrian_match"
    elif immediate_gt == anchor_gt:
        current_quality = "same_pedestrian"
    else:
        current_quality = "other_pedestrian"

    rows = []
    for horizon in WINDOWS:
        after_a = baseline_frames[frame:frame + horizon]
        after_b = rejected_frames[:horizon]
        anchor_frames = sum(anchor_gt in state[3] for state in after_a)
        same_a = sum(anchor_gt is not None and state[0].get(old_id) == anchor_gt for state in after_a)
        same_b = sum(anchor_gt is not None and state[0].get(old_id) == anchor_gt for state in after_b)
        wrong_a = sum(anchor_gt is not None and old_id in state[0] and state[0][old_id] != anchor_gt for state in after_a)
        wrong_b = sum(anchor_gt is not None and old_id in state[0] and state[0][old_id] != anchor_gt for state in after_b)
        fp_a = sum(state[1] for state in after_a)
        fp_b = sum(state[1] for state in after_b)
        gain = (same_a - same_b, wrong_b - wrong_a, fp_b - fp_a)
        if anchor_frames < 3 or len(after_a) != horizon or current_quality == "ignored_or_not_emitted":
            outcome = "insufficient_followup"
        elif min(gain) >= 0 and max(gain) > 0:
            outcome = "accept_better"
        elif max(gain) <= 0 and min(gain) < 0:
            outcome = "reject_better"
        elif max(gain) > 0 and min(gain) < 0:
            outcome = "tradeoff"
        else:
            outcome = "equal"
        rows.append({
            "frame": frame, "track_id": old_id, "detection_index": detection_index,
            "anchor_gt_id": anchor_gt, "anchor_frame": anchor_frame, **recovery_features,
            "current_quality": current_quality, "immediate_gt_id": immediate_gt,
            "horizon": horizon, "available_frames": len(after_a), "anchor_gt_frames": anchor_frames,
            "accept_same_id": same_a, "reject_same_id": same_b,
            "accept_wrong_id": wrong_a, "reject_wrong_id": wrong_b,
            "accept_fp": fp_a, "reject_fp": fp_b, "outcome": outcome,
        })
    return rows


def replay_sequence(args, name, metadata, tracker_class, boxes_class, gmc_class, identity_counter):
    paths, shape, boxes, offsets = load_sequence(args.data, args.cache, name, metadata["sequences"][name]["frames"])
    annotations, ignored = load_annotations(args.data / "annotations" / f"{name}.txt")
    config = {key: value for key, value in metadata["tracker"].items() if key not in ("implementation", "frame_rate_arg")}
    frame_rate = metadata["tracker"]["frame_rate_arg"]
    frames = [boxes_class(boxes[start:stop], shape) for start, stop in zip(offsets[:-1], offsets[1:])]

    tracker = tracker_class(SimpleNamespace(**config), frame_rate=frame_rate)
    tracker.gmc = gmc_class(method="sparseOptFlow")
    track_with_frames = TrackerWithFrames(tracker, paths, translation_only=True)
    calculate_warp = tracker.gmc.apply
    warps = []

    def record_warp(image, detections):
        warp = calculate_warp(image, detections)
        warps.append(warp.copy())
        return warp

    tracker.gmc.apply = record_warp
    tracker.audit_enabled = True
    last_matches = {}
    candidates = []
    outputs, baseline_frames = [], []
    for number, frame_boxes in enumerate(frames, 1):
        output = np.asarray(track_with_frames.update(frame_boxes)).reshape(-1, 8)
        outputs.append(output)
        state = evaluated_frame(output, annotations, ignored, number)
        baseline_frames.append(state)
        for (track, age, history, *features), edge in zip(
            tracker.recovery_attempts, tracker.allowed_edges, strict=True,
        ):
            if track.end_frame == number:
                previous_gt, previous_frame = last_matches.get(track.track_id, (None, None))
                candidates.append((number, track.track_id, edge[2], previous_gt, previous_frame, age, history,
                                   *(float(value) for value in features)))
        last_matches.update({identity: (gt_id, number) for identity, gt_id in state[0].items()})

    if len(warps) != len(frames) or track_with_frames.motion_errors:
        raise ValueError(f"Failed to record a clean run of camera warps for {name}")
    if args.reference is not None:
        match_reference(outputs, args.reference / f"{name}.tracks.txt")
    print(f"{name}: {len(frames)} frames, {len(candidates)} activated recovery edges", flush=True)
    by_frame = {}
    for candidate in candidates:
        by_frame.setdefault(candidate[0], []).append(candidate)

    rows = []
    dummy_image = np.empty((1, 1, 3), dtype=np.uint8)
    accepted = tracker_class(SimpleNamespace(**config), frame_rate=frame_rate)
    accepted.gmc = SimpleNamespace(apply=lambda image, detections: warps[accepted.frame_id - 1])
    for number, frame_boxes in enumerate(frames, 1):
        for candidate in by_frame.get(number, ()):
            rejection = deepcopy(accepted)
            rejection.blocked_edge = candidate[:3]
            rejection.gmc = SimpleNamespace(apply=lambda image, detections: warps[rejection.frame_id - 1])
            original_counter = identity_counter._count
            rejected_frames = []
            try:
                for frame in range(number, min(len(frames), number + max(WINDOWS)) + 1):
                    output = np.asarray(rejection.update(frames[frame - 1], img=dummy_image)).reshape(-1, 8)
                    if frame > number:
                        rejected_frames.append(evaluated_frame(output, annotations, ignored, frame))
            finally:
                identity_counter._count = original_counter
            if rejection.blocked_count != 1:
                raise ValueError(f"Expected one blocked edge in {name}: {rejection.blocked_edge}")
            rows.extend({"sequence": name, **row} for row in evaluate_candidate(candidate, baseline_frames, rejected_frames))
        replayed = np.asarray(accepted.update(frame_boxes, img=dummy_image)).reshape(-1, 8)
        if not np.array_equal(replayed, outputs[number - 1]):
            raise ValueError(f"Cached-motion branch A differs for {name} at frame {number}")
    print(f"{name}: verified cached-motion A, {len(candidates)} counterfactuals complete", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Existing h3_gmc tracker output, when available")
    parser.add_argument("--h3", type=Path, required=True, help="H3 rule report to reproduce")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sequence", action="append", help="Replay one sequence, repeat to select additional sequences")
    parser.add_argument("--context-features", action="store_true", help="Record motion residuals and alternative associations")
    args = parser.parse_args()
    metadata = json.loads((args.cache / "metrics.json").read_text(encoding="utf-8"))
    if Path(metadata["dataset"]).resolve() != args.data.resolve():
        parser.error("--data must match the detection cache")
    sequences = args.sequence or list(metadata["sequences"])
    if len(set(sequences)) != len(sequences) or set(sequences) - metadata["sequences"].keys():
        parser.error("Choose distinct sequence names from the detection cache")
    rule = json.loads((args.h3 / "metrics.json").read_text(encoding="utf-8"))["short_lost_recovery"]["recovery_rule"]

    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    import ultralytics
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.basetrack import BaseTrack, TrackState
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.utils.gmc import GMC

    if Path(ultralytics.__file__).resolve() != repo / "ultralytics" / "__init__.py":
        raise RuntimeError("Loaded a different Ultralytics project")

    H3 = with_short_gap_recovery(
        BYTETracker, TrackState.Lost, rule["max_normalized_center_distance"], rule["min_observations_in_previous_segment"],
        context=args.context_features,
    )

    class ReplayTracker(H3):
        blocked_edge = None
        blocked_count = 0

        def update(self, results, img=None, feats=None):
            self.allowed_edges = []
            return super().update(results, img=img, feats=feats)

        def allow_recovery(self, track, detection, features):
            edge = (self.frame_id, track.track_id, int(detection.idx))
            if edge == self.blocked_edge:
                self.blocked_count += 1
                return False
            if self.audit_enabled:
                self.allowed_edges.append(edge)
            return True

    args.out.mkdir(parents=True)
    rows = [row for name in sequences for row in replay_sequence(args, name, metadata, ReplayTracker, Boxes, GMC, BaseTrack)]
    if rows:
        with (args.out / "paired_events.csv").open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report = {
        "dataset": str(args.data.resolve()), "reference": str(args.reference.resolve()) if args.reference else None,
        "sequences": sequences, "verified_reference": args.reference is not None, "verified_cached_replay": True,
        "context_features": args.context_features,
        "minimum_observable_anchor_frames": 3,
        "windows_exclude_decision_frame": True, "counterfactuals": len(rows) // len(WINDOWS), "by_horizon": {},
    }
    for horizon in WINDOWS:
        group = [row for row in rows if row["horizon"] == horizon]
        report["by_horizon"][horizon] = {
            "outcomes": Counter(row["outcome"] for row in group),
            "by_current_quality": {
                quality: Counter(row["outcome"] for row in group if row["current_quality"] == quality)
                for quality in sorted({row["current_quality"] for row in group})
            },
            "by_sequence": {
                name: Counter(row["outcome"] for row in group if row["sequence"] == name) for name in sequences
            },
        }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
