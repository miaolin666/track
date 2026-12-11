"""Replay VisDrone detections to compare ByteTrack settings or short-gap recovery."""

import argparse
import csv
import json
import sys
from collections import Counter, deque
from pathlib import Path

import numpy as np
from PIL import Image

from run_visdrone_baseline import (
    keep_for_evaluation,
    load_annotations,
    overlap,
    summarize_tracking,
    trackeval_data,
)


RECOVERY_CENTER_LIMIT = 0.75
RECOVERY_SIZE_RATIO = 1.5
RECOVERY_FEATURES = ("lost_age", "history", "score", "original_cost", "center_distance", "size_ratio")
RECOVERY_CONTEXT_FEATURES = ("recent_motion_residual", "recent_motion_samples", "detection_margin", "track_margin")


def normalized_center_distance(box, others):
    size = (box[2:] - box[:2] + others[:, 2:] - others[:, :2]) / 2
    centers = (box[:2] + box[2:] - others[:, :2] - others[:, 2:]) / 2
    distances = np.linalg.norm(centers / np.maximum(size, 1e-6), axis=1)
    valid = (box[2:] > box[:2]).all() & (others[:, 2:] > others[:, :2]).all(axis=1)
    return np.where(valid, distances, np.inf)


def alternative_margin(box, alternatives, selected, distance):
    costs = normalized_center_distance(box, alternatives)
    costs[selected] = np.inf
    return float(costs.min(initial=3.0) - distance)


def with_short_gap_recovery(
    base_tracker, lost_state, center_limit=RECOVERY_CENTER_LIMIT, min_history=1, *, max_lost_age=None, context=False,
):
    if max_lost_age is not None and max_lost_age < 1:
        raise ValueError("max_lost_age must be at least 1")

    class ShortGapByteTrack(base_tracker):
        recovery_edges = 0
        audit_enabled = False

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.motion_residuals = {}

        def reset(self):
            super().reset()
            self.motion_residuals.clear()

        def update(self, results, img=None, feats=None):
            self.recovery_attempts = []
            self.frame_predictions = None
            output = super().update(results, img=img, feats=feats)
            if context:
                self.record_motion_residuals(results)
            return output

        def record_motion_residuals(self, results):
            scores = results.conf
            high = scores >= self.args.track_high_thresh
            high_boxes = results.xyxy[high]
            low_boxes = results.xyxy[(scores > self.args.track_low_thresh) & ~high]
            for track in self.tracked_stracks:
                identity = track.track_id
                if track.frame_id != self.frame_id:
                    continue
                if track.tracklet_len == 0:
                    self.motion_residuals.pop(identity, None)
                    continue
                predicted = self.frame_predictions.get(identity)
                if predicted is None:
                    continue
                boxes = high_boxes if track.score >= self.args.track_high_thresh else low_boxes
                index = int(track.idx)
                if index < 0 or index >= len(boxes):
                    raise ValueError(f"Invalid detection index {index} for track {identity} on frame {self.frame_id}")
                distance = normalized_center_distance(predicted, boxes[index:index + 1])[0]
                if np.isfinite(distance):
                    self.motion_residuals.setdefault(identity, deque(maxlen=3)).append(float(distance))
            retained = {track.track_id for track in (*self.tracked_stracks, *self.lost_stracks)}
            self.motion_residuals = {key: residuals for key, residuals in self.motion_residuals.items() if key in retained}

        def allow_recovery(self, track, detection, features):
            return True

        def get_dists(self, tracks, detections):
            if context and self.frame_predictions is None:
                # The first association runs after Kalman prediction and camera compensation.
                self.frame_predictions = {track.track_id: track.xyxy.copy() for track in tracks}
            original = super().get_dists(tracks, detections)
            if original.size == 0:
                return original
            threshold = self.args.match_thresh
            ordinary = original <= threshold
            age_limit = self.max_time_lost
            if max_lost_age is not None:
                age_limit = min(age_limit, max_lost_age)
            # Work only with lost tracks and detections excluded from ordinary high-score matching.
            rows = [i for i, track in enumerate(tracks)
                    if track.state == lost_state and self.frame_id - track.end_frame <= age_limit
                    and track.tracklet_len + 1 >= min_history
                    and not ordinary[i].any()]
            cols = [j for j, det in enumerate(detections)
                    if det.score >= self.args.track_high_thresh and not ordinary[:, j].any()]
            if not rows or not cols:
                return original

            predicted = np.stack([tracks[i].xyxy for i in rows])
            observed = np.stack([detections[j].xyxy for j in cols])
            raw_pred_size = predicted[:, None, 2:4] - predicted[:, None, :2]
            raw_det_size = observed[None, :, 2:4] - observed[None, :, :2]
            valid = (raw_pred_size > 0).all(axis=2) & (raw_det_size > 0).all(axis=2)
            pred_size = np.maximum(raw_pred_size, 1e-6)
            det_size = np.maximum(raw_det_size, 1e-6)
            predicted_centers = (predicted[:, :2] + predicted[:, 2:4]) / 2
            observed_centers = (observed[:, :2] + observed[:, 2:4]) / 2
            mean_size = (pred_size + det_size) / 2
            center_offset = predicted_centers[:, None] - observed_centers[None, :]
            displacement = np.linalg.norm(center_offset / mean_size, axis=2)
            size_ratio = np.maximum(pred_size / det_size, det_size / pred_size).max(axis=2)
            candidates = valid & (displacement <= center_limit) & (size_ratio <= RECOVERY_SIZE_RATIO)
            unique = candidates & (candidates.sum(axis=1, keepdims=True) == 1) & (candidates.sum(axis=0, keepdims=True) == 1)
            ri, ci = np.nonzero(unique)
            if context and len(ri):
                all_predicted = np.stack([track.xyxy for track in tracks])
                all_observed = np.stack([det.xyxy for det in detections])
            for r, c in zip(ri, ci):
                row, col = rows[r], cols[c]
                track, detection = tracks[row], detections[col]
                features = (self.frame_id - track.end_frame, track.tracklet_len + 1, detection.score,
                            original[row, col], displacement[r, c], size_ratio[r, c])
                if context:
                    residuals = self.motion_residuals.get(track.track_id, ())
                    features += (
                        float(np.median(residuals)) if residuals else 0.0, len(residuals),
                        alternative_margin(predicted[r], all_observed, col, displacement[r, c]),
                        alternative_margin(observed[c], all_predicted, row, displacement[r, c]),
                    )
                if self.allow_recovery(track, detection, features):
                    if self.audit_enabled:
                        self.recovery_attempts.append((track, *features))
                    original[row, col] = np.nextafter(np.float32(threshold), np.float32(0))
                    self.recovery_edges += 1
            return original

    return ShortGapByteTrack


AUDIT_FIELDS = (
    "sequence", "frame", "track_id", "lost_age", "previous_segment_hits", "score", "original_cost", "normalized_center_distance",
    "max_size_ratio", "previous_gt_id", "previous_gt_match_frame", "current_gt_id", "outcome",
)


def audit_recoveries(tracker, sequence, frame, gt, tracks, track_eval, last_matches, audit):
    from diagnose_visdrone_occlusion import matched_indices

    rows, cols = matched_indices(gt, track_eval)
    current = {int(track_eval[c, 4]): int(gt[r, 4]) for r, c in zip(rows, cols)}
    emitted = set(tracks[:, 4].astype(int))
    evaluated = set(track_eval[:, 4].astype(int))
    for track, age, history, score, cost, distance, ratio, *_ in tracker.recovery_attempts:
        identity = int(track.track_id)
        prev_gt, prev_frame = last_matches.get(identity, (None, None))
        new_gt = current.get(identity)
        if track.end_frame != frame:
            outcome = "not_activated"
        elif identity not in emitted:
            outcome = "not_emitted"
        elif identity not in evaluated:
            outcome = "ignored_in_evaluation"
        elif new_gt is None:
            outcome = "unmatched_to_gt"
        elif prev_gt is None:
            outcome = "unknown_previous_gt"
        else:
            outcome = "same_gt" if prev_gt == new_gt else "different_gt"
        audit.append({
            "sequence": sequence, "frame": frame, "track_id": identity, "lost_age": age, "previous_segment_hits": history,
            "score": round(float(score), 5), "original_cost": round(float(cost), 5),
            "normalized_center_distance": round(float(distance), 5), "max_size_ratio": round(float(ratio), 5),
            "previous_gt_id": prev_gt, "previous_gt_match_frame": prev_frame, "current_gt_id": new_gt,
            "outcome": outcome,
        })
    last_matches.update({identity: (gt_id, frame) for identity, gt_id in current.items()})


def evaluate_sequence(boxes, offsets, shape, annotations, tracker, boxes_type, metrics, tracks_path=None, audit=None):
    targets, ignored = load_annotations(annotations)
    gt_ids, track_ids, similarities, tracks_rows = [], [], [], []
    last_matches = {}
    for number, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:]), 1):
        tracks = np.asarray(tracker.update(boxes_type(boxes[start:stop], shape))).reshape(-1, 8)
        if tracks_path is not None:
            for x1, y1, x2, y2, identity, score, _, _ in tracks:
                tracks_rows.append((number, int(identity), float(x1), float(y1), float(x2 - x1),
                                    float(y2 - y1), float(score), 1, -1, -1))
        gt = np.asarray(targets[number], dtype=float).reshape(-1, 6)
        ignore = np.asarray(ignored[number], dtype=float).reshape(-1, 5)
        track_eval = tracks[keep_for_evaluation(tracks, gt, ignore)]
        if audit is not None:
            audit_recoveries(tracker, annotations.stem, number, gt, tracks, track_eval, last_matches, audit)
        gt_ids.append(gt[:, 4].astype(int))
        track_ids.append(track_eval[:, 4].astype(int))
        similarities.append(overlap(gt, track_eval))
    data = trackeval_data(gt_ids, track_ids, similarities)
    if tracks_path is not None:
        with tracks_path.open("w", encoding="utf-8", newline="") as output:
            csv.writer(output).writerows(tracks_rows)
    return [metric.eval_sequence(data) for metric in metrics]


def summarize(scores):
    result = summarize_tracking(scores)
    result["MOTP"] = round(float(scores[2]["MOTP"]) * 100, 3)
    result["TP"] = int(scores[2]["CLR_TP"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path, help="Original baseline output directory")
    parser.add_argument("--recovery-out", type=Path, help="Compare the default tracker with short-gap recovery and save tracks")
    parser.add_argument("--recovery-center-limit", type=float, default=RECOVERY_CENTER_LIMIT,
                        help="Maximum center displacement normalized by mean box size (default: 0.75)")
    parser.add_argument("--recovery-min-history", type=int, default=1,
                        help="Minimum consecutive observations in the last segment of a lost track (default: 1)")
    parser.add_argument("--audit-recovery", action="store_true", help="Save a ground-truth audit of added recovery matches")
    args = parser.parse_args()
    if not np.isfinite(args.recovery_center_limit) or args.recovery_center_limit <= 0:
        parser.error("--recovery-center-limit must be a positive, finite value")
    if args.recovery_out is None and args.recovery_center_limit != RECOVERY_CENTER_LIMIT:
        parser.error("--recovery-center-limit requires --recovery-out")
    if args.recovery_min_history < 1:
        parser.error("--recovery-min-history must be at least 1")
    if args.recovery_out is None and args.recovery_min_history != 1:
        parser.error("--recovery-min-history requires --recovery-out")
    if args.audit_recovery and args.recovery_out is None:
        parser.error("--audit-recovery requires --recovery-out")
    if args.recovery_out is not None and args.recovery_out.exists():
        raise FileExistsError(f"Choose a new --recovery-out directory: {args.recovery_out}")
    repo = args.repo.resolve()
    if not (repo / "ultralytics" / "__init__.py").is_file():
        raise FileNotFoundError(repo / "ultralytics" / "__init__.py")
    report = json.loads((args.cache / "metrics.json").read_text(encoding="utf-8"))
    if args.data.resolve() != Path(report["dataset"]).resolve():
        raise ValueError("The dataset path must match the original cache report")
    metadata = report["tracker"]
    config = {key: value for key, value in metadata.items() if key not in ("implementation", "frame_rate_arg")}
    if args.recovery_out is None and report["detector"]["cache_conf"] > 0.05:
        raise ValueError("The low-threshold variant requires a cache saved with conf <= 0.05")

    sys.path.insert(0, str(repo))
    import ultralytics
    from trackeval.metrics import CLEAR, HOTA, Identity
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.basetrack import TrackState
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    if Path(ultralytics.__file__).resolve() != repo / "ultralytics" / "__init__.py":
        raise RuntimeError(f"Wrong Ultralytics imported: {ultralytics.__file__}")
    metrics = [HOTA(), Identity({"PRINT_CONFIG": False}), CLEAR({"PRINT_CONFIG": False})]
    experiments = {
        "baseline": {},
        "high_new_020": {"track_high_thresh": 0.20, "new_track_thresh": 0.20},
        "high_new_015": {"track_high_thresh": 0.15, "new_track_thresh": 0.15},
        "low_005": {"track_low_thresh": 0.05},
    }
    trackers = {name: BYTETracker for name in experiments}
    recovery_name = "short_lost_recovery"
    if args.recovery_out is not None:
        args.recovery_out.mkdir(parents=True)
        experiments = {"baseline": {}, recovery_name: {}}
        trackers[recovery_name] = with_short_gap_recovery(
            BYTETracker, TrackState.Lost, args.recovery_center_limit, args.recovery_min_history,
        )
    totals = {name: [{} for _ in metrics] for name in experiments}
    sequence_scores = {name: {} for name in experiments}
    recovery_edges = {}
    audit = [] if args.audit_recovery else None
    for seq, row in report["sequences"].items():
        annotation_path = args.data / "annotations" / f"{seq}.txt"
        first_image = args.data / "sequences" / seq / "0000001.jpg"
        with Image.open(first_image) as image:
            shape = (image.height, image.width)
        with np.load(args.cache / f"{seq}.detections.npz", allow_pickle=False) as cache:
            boxes, offsets = cache["boxes"], cache["frame_offsets"]
        if (boxes.ndim != 2 or boxes.shape[1] != 6 or len(offsets) != row["frames"] + 1
                or offsets[0] != 0 or offsets[-1] != len(boxes) or np.any(np.diff(offsets) < 0)):
            raise ValueError(f"Invalid detection cache for {seq}")

        print(f"{seq}: {row['frames']} frames", flush=True)
        for name, changes in experiments.items():
            tracker = trackers[name](IterableSimpleNamespace(**(config | changes)), frame_rate=metadata["frame_rate_arg"])
            tracks_path = args.recovery_out / f"{seq}.tracks.txt" if name == recovery_name else None
            sequence_audit = audit if name == recovery_name else None
            if sequence_audit is not None:
                tracker.audit_enabled = True
            scores = evaluate_sequence(boxes, offsets, shape, annotation_path, tracker, Boxes, metrics,
                                       tracks_path, sequence_audit)
            if name == recovery_name:
                recovery_edges[seq] = tracker.recovery_edges
            sequence_scores[name][seq] = summarize(scores)
            for collection, score in zip(totals[name], scores):
                collection[seq] = score

    result = {}
    for name, changes in experiments.items():
        combined = [metric.combine_sequences(values) for metric, values in zip(metrics, totals[name])]
        result[name] = {
            "tracker": config | changes,
            "combined": summarize(combined),
            "sequences": sequence_scores[name],
        }
    original = report["combined"]["tracking"]
    replayed = result["baseline"]["combined"]
    if any(replayed[key] != original[key] for key in ("MOTA", "HOTA", "IDF1", "IDSW", "FP", "FN")):
        raise RuntimeError(f"Baseline replay differs from stored metrics: {original} vs {replayed}")

    if args.recovery_out is not None:
        result[recovery_name]["recovery_rule"] = {
            "max_normalized_center_distance": args.recovery_center_limit,
            "max_width_and_height_ratio": RECOVERY_SIZE_RATIO,
            "min_observations_in_previous_segment": args.recovery_min_history,
            "uses_original_lost_track_age_limit": True,
            "edges_by_sequence": recovery_edges,
        }
    if audit is not None:
        with (args.recovery_out / "recovery_audit.csv").open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=AUDIT_FIELDS)
            writer.writeheader()
            writer.writerows(audit)
        audit_counts = dict(Counter(row["outcome"] for row in audit))
        result[recovery_name]["recovery_audit"] = audit_counts
        print(f"Recovery audit: {json.dumps(audit_counts, sort_keys=True)}")
    out = args.recovery_out / "metrics.json" if args.recovery_out is not None else args.cache / "bytetrack_sweep.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("setting                 MOTA   MOTP   HOTA   IDF1   IDSW     FP     FN")
    for name, row in result.items():
        t = row["combined"]
        print(f"{name:22} {t['MOTA']:6.2f} {t['MOTP']:6.2f} {t['HOTA']:6.2f} {t['IDF1']:6.2f} "
              f"{t['IDSW']:6d} {t['FP']:6d} {t['FN']:6d}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
