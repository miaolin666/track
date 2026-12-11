"""Replay cached detections and isolate lost-track center estimates."""

import argparse
from collections import defaultdict, deque
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

from compare_visdrone_botsort import TrackerWithFrames, load_sequence
from diagnose_visdrone_occlusion import evaluate_sequence as find_events, matched_indices, read_tracks
from run_visdrone_baseline import load_annotations, keep_for_evaluation
from sweep_visdrone_bytetrack import evaluate_sequence, summarize


VARIANTS = ("kf", "ols", "robust", "quality")
METRICS = ("MOTA", "HOTA", "AssA", "IDF1", "IDSW", "FP", "FN")
MAX_AGE = 20
HISTORY_SPAN = 14


def predict_centers(history, frame, shift):
    samples = [item for item in history if history[-1][0] - item[0] <= HISTORY_SPAN]
    if len(samples) < 4 or frame - samples[-1][0] > MAX_AGE:
        return {}
    times = np.array([item[0] - frame for item in samples], dtype=float)
    centers = np.array([item[1] for item in samples])
    sizes = np.array([item[2] for item in samples])
    scores = np.array([item[3] for item in samples])
    design = np.column_stack((np.ones(len(times)), times))
    left, right = np.triu_indices(len(times), k=1)
    slopes = (centers[right] - centers[left]) / (times[right] - times[left])[:, None]
    robust_slope = np.median(slopes, axis=0)
    robust_center = np.median(centers - times[:, None] * robust_slope, axis=0)

    # The preceding observations define a causal size and score reference.
    # Use both terms continuously so a single low score does not discard a measurement.
    reference_size = np.median(sizes[: max(3, len(samples) // 2)], axis=0)
    reference_score = np.median(scores[: max(3, len(samples) // 2)])
    size_deviation = np.abs(np.log(np.maximum(sizes, 1e-3) / np.maximum(reference_size, 1e-3))).sum(axis=1)
    score_drop = np.maximum(reference_score - scores, 0)
    weights = np.sqrt(np.exp(-2.0 * size_deviation - 3.0 * score_drop))
    return {
        "ols": np.linalg.lstsq(design, centers, rcond=None)[0][0] + shift,
        "robust": robust_center + shift,
        "quality": np.linalg.lstsq(design * weights[:, None], centers * weights[:, None], rcond=None)[0][0] + shift,
    }


def tracker_class(base, strack, lost, matching):
    class ObservedTrack(strack):
        def remember(self, frame, detection):
            history = getattr(self, "observed", None)
            if history is None:
                history = self.observed = deque(maxlen=8)
            box = detection._tlwh
            history.append((frame, box[:2] + box[2:] / 2 - self.owner.shift, box[2:].copy(), float(detection.score)))

        def activate(self, kalman_filter, frame_id):
            super().activate(kalman_filter, frame_id)
            self.remember(frame_id, self)

        def update(self, new_track, frame_id):
            super().update(new_track, frame_id)
            self.remember(frame_id, new_track)

        def re_activate(self, new_track, frame_id, new_id=False):
            super().re_activate(new_track, frame_id, new_id)
            self.remember(frame_id, new_track)

    class Tracker(base):
        def __init__(self, config, frame_rate, variant, audits):
            super().__init__(config, frame_rate)
            self.variant = variant
            self.audits = audits
            self.shift = np.zeros(2)
            self.modified = 0

        def init_track(self, results, img=None):
            tracks = []
            for i, (xywh, score, cls) in enumerate(zip(results.xywh, results.conf, results.cls)):
                track = ObservedTrack(np.append(xywh, i), score, cls)
                track.owner = self
                tracks.append(track)
            return tracks

        def update(self, results, img=None, feats=None):
            self.first_association = True
            self.previous_tracked = {t.track_id for t in self.tracked_stracks}
            self.previous_lost = {t.track_id for t in self.lost_stracks}
            return super().update(results, img, feats)

        def get_dists(self, tracks, detections):
            if not self.first_association:
                return super().get_dists(tracks, detections)
            self.first_association = False
            if not detections:
                return super().get_dists(tracks, detections)
            requested = self.audits.get(self.frame_id, ())
            wanted = {row["before_track_id"] for row in requested}
            original_centers, estimates = {}, {}
            for idx, track in enumerate(tracks):
                if track.state != lost or (self.variant == "kf" and track.track_id not in wanted):
                    continue
                original_centers[idx] = track.mean[:2].copy()
                estimates[idx] = predict_centers(track.observed, self.frame_id, self.shift)
            if self.variant == "kf":
                costs = super().get_dists(tracks, detections)
                if requested:
                    self.audit(requested, tracks, detections, costs, estimates, matching)
                return costs
            changed = []
            for idx, candidate in estimates.items():
                if self.variant in candidate:
                    tracks[idx].mean[:2] = candidate[self.variant]
                    changed.append(idx)
            self.modified += len(changed)
            try:
                return super().get_dists(tracks, detections)
            finally:
                for idx in changed:
                    tracks[idx].mean[:2] = original_centers[idx]

        def audit(self, events, tracks, detections, costs, estimates, matching):
            lookup = {track.track_id: i for i, track in enumerate(tracks)}
            detection_ids = {int(d.idx): i for i, d in enumerate(detections)}
            for row in events:
                old_id = row["before_track_id"]
                idx = lookup.get(old_id)
                col = detection_ids.get(row["high_detection_index"])
                row["old_in_first_pool"] = idx is not None
                row["old_pool"] = "lost" if old_id in self.previous_lost else (
                    "tracked" if old_id in self.previous_tracked else "absent"
                )
                if idx is None or col is None:
                    continue
                track = tracks[idx]
                row["lost_age"] = self.frame_id - track.end_frame
                row["original_iou"] = float(1 - matching.iou_distance([track], [detections[col]])[0, 0])
                row["competing_tracks"] = int(np.sum(costs[:, col] <= self.args.match_thresh)) - int(
                    costs[idx, col] <= self.args.match_thresh
                )
                positions = {"kf": track.mean[:2].copy(), **estimates.get(idx, {})}
                initial = track.mean[:2].copy()
                target = np.array(row["gt_box"])
                target_center = (target[:2] + target[2:]) / 2
                target_size = target[2:] - target[:2]
                for name, center in positions.items():
                    track.mean[:2] = center
                    try:
                        values = super().get_dists([track], detections)[0]
                    finally:
                        track.mean[:2] = initial
                    row[f"{name}_error"] = float(np.linalg.norm((center - target_center) / target_size))
                    row[f"{name}_cost"] = float(values[col])
                    row[f"{name}_eligible"] = bool(values[col] <= self.args.match_thresh)
                    row[f"{name}_other_candidates"] = int(np.sum(values <= self.args.match_thresh)) - int(
                        row[f"{name}_eligible"]
                    )
                historical = []
                for number, center, size, score in track.observed:
                    gt = row["_history_gt"].get(number)
                    if gt is None:
                        continue
                    gt_size = gt[2:4] - gt[:2]
                    measured = center + row["_camera_shifts"][number]
                    err = float(np.linalg.norm((measured - (gt[:2] + gt[2:4]) / 2) / gt_size))
                    historical.append((number, int(gt[5]), err))
                for label, obscured in (("clear", False), ("occluded", True)):
                    errors = [err for _, level, err in historical if (level > 0) == obscured]
                    row[f"history_{label}_n"] = len(errors)
                    row[f"history_{label}_error"] = float(np.mean(errors)) if errors else None

    return Tracker


def prepare_events(seq, count, cache, annotation, reference, boxes, offsets, high, low, confidence):
    conditions = SimpleNamespace(min_occlusion=2, before=3, after=5)
    events = find_events(seq, count, annotation, cache / f"{seq}.detections.npz", reference, conditions,
                         confidence, high, low)
    annotations, ignored = load_annotations(annotation)
    annotations_by_id = defaultdict(dict)
    for number, items in annotations.items():
        for item in items:
            annotations_by_id[item[4]][number] = np.asarray(item, dtype=float)
    requested = defaultdict(list)
    for row in events:
        frame = row["first_detection_after_frame"]
        if not row["detector_supported"] or row["before_track_id"] is None:
            continue
        row["old_pool"] = "unobserved"
        row["high_detection_index"] = -1
        if frame is None:
            continue
        gt = np.asarray(annotations[frame], dtype=float).reshape(-1, 6)
        preds = boxes[offsets[frame-1]:offsets[frame]]
        preds = preds[preds[:, 4] >= confidence]
        a, b = matched_indices(gt, preds)
        for g, p in zip(a, b):
            if int(gt[g, 4]) != row["gt_id"]:
                continue
            row["gt_box"] = gt[g, :4].tolist()
            row["_history_gt"] = annotations_by_id[row["gt_id"]]
            if preds[p, 4] >= high:
                row["high_detection_index"] = int(np.count_nonzero(preds[:p, 4] >= high))
                requested[frame].append(row)
            break
    return events, requested


def verify_reference(path, reference, count):
    actual, expected = read_tracks(path, count), read_tracks(reference, count)
    for frame in range(1, count + 1):
        a = np.asarray(actual[frame], dtype=float).reshape(-1, 5)
        b = np.asarray(expected[frame], dtype=float).reshape(-1, 5)
        if a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=1e-5):
            raise ValueError(f"Baseline track mismatch: {reference.stem}, frame {frame}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "data", "cache", "reference", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.cache / "metrics.json").read_text())
    if args.data.resolve() != Path(meta["dataset"]).resolve():
        parser.error("Dataset differs from saved cache metadata")
    sys.path.insert(0, str(args.repo.resolve()))
    import ultralytics
    from trackeval.metrics import CLEAR, HOTA, Identity
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.basetrack import TrackState
    from ultralytics.trackers.byte_tracker import BYTETracker, STrack
    from ultralytics.trackers.utils import matching
    from ultralytics.trackers.utils.gmc import GMC
    if Path(ultralytics.__file__).resolve() != args.repo.resolve() / "ultralytics/__init__.py":
        raise ValueError("Wrong Ultralytics source")

    args.out.mkdir(parents=True)
    config = SimpleNamespace(**{k: v for k, v in meta["tracker"].items()
                               if k not in ("implementation", "frame_rate_arg")})
    cls = tracker_class(BYTETracker, STrack, TrackState.Lost, matching)
    metrics = [HOTA(), Identity({"PRINT_CONFIG": False}), CLEAR({"PRINT_CONFIG": False})]
    totals = {v: [{} for _ in metrics] for v in VARIANTS}
    report = {
        "cache": str(args.cache.resolve()), "dataset": str(args.data.resolve()),
        "reference": str(args.reference.resolve()), "tracker": meta["tracker"],
        "weights_sha256": meta["weights_sha256"],
        "settings": {"observations": 8, "history_span": HISTORY_SPAN, "min_observations": 4, "max_lost_age": MAX_AGE,
                     "quality_exponent": {"log_size_deviation": -2, "confidence_drop": -3}},
        "variants": {v: {"sequences": {}} for v in VARIANTS},
    }
    for variant in VARIANTS:
        (args.out / variant).mkdir()
    all_events = []
    for seq, row in meta["sequences"].items():
        count = row["frames"]
        frames, shape, boxes, offsets = load_sequence(args.data, args.cache, seq, count)
        annotation = args.data / "annotations" / f"{seq}.txt"
        reference = args.reference / f"{seq}.tracks.txt"
        events, requested = prepare_events(seq, count, args.cache, annotation, reference, boxes, offsets,
                                           config.track_high_thresh, config.track_low_thresh,
                                           meta["detector"]["eval_conf"])
        warps, shifts = [], [np.zeros(2)]
        for group in requested.values():
            for event in group:
                event["_camera_shifts"] = shifts
        for variant in VARIANTS:
            core = cls(config, meta["tracker"]["frame_rate_arg"], variant, requested if variant == "kf" else {})
            if variant == "kf":
                core.gmc = GMC(method="sparseOptFlow")
                wrapper = TrackerWithFrames(core, frames, translation_only=True)
                measure = core.gmc.apply

                def capture(img, detections):
                    warp = measure(img, detections)
                    warps.append(warp.copy())
                    core.shift += warp[:, 2]
                    shifts.append(core.shift.copy())
                    return warp

                core.gmc.apply = capture
            else:
                def saved_warp(img, detections):
                    core.shift = shifts[core.frame_id]
                    return warps[core.frame_id - 1]

                core.gmc = SimpleNamespace(apply=saved_warp)
                image = np.empty((1, 1, 3), dtype=np.uint8)
                wrapper = SimpleNamespace(update=lambda b: core.update(b, img=image))
            path = args.out / variant / f"{seq}.tracks.txt"
            scores = evaluate_sequence(boxes, offsets, shape, annotation, wrapper, Boxes, metrics, tracks_path=path)
            if variant == "kf":
                if len(warps) != count or wrapper.motion_errors:
                    raise RuntimeError(f"Incomplete GMC replay: {seq}")
                verify_reference(path, reference, count)
            summary = summarize(scores)
            summary["changed_lost_track_predictions"] = core.modified
            report["variants"][variant]["sequences"][seq] = summary
            for total, score in zip(totals[variant], scores):
                total[seq] = score
            variant_events = find_events(seq, count, annotation, args.cache / f"{seq}.detections.npz", path,
                                         SimpleNamespace(min_occlusion=2, before=3, after=5),
                                         meta["detector"]["eval_conf"], config.track_high_thresh, config.track_low_thresh)
            outcomes = {(e["gt_id"], e["occlusion_start"]): e["outcome"] for e in variant_events}
            for event in events:
                event[f"{variant}_outcome"] = outcomes[(event["gt_id"], event["occlusion_start"])]
        all_events.extend({k: v for k, v in event.items() if not k.startswith("_")} for event in events)
        print(f"{seq}: {count} frames, {len(events)} events, baseline reproduced", flush=True)
    for variant, per_metric in totals.items():
        combined = summarize([m.combine_sequences(s) for m, s in zip(metrics, per_metric)])
        report["variants"][variant]["combined"] = combined
        print(variant, " ".join(f"{m}={combined[m]}" for m in METRICS), flush=True)
    fields = list(dict.fromkeys(k for row in all_events for k in row))
    with (args.out / "events.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_events)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
