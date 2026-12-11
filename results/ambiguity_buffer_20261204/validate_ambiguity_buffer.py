"""Test bidirectional competition on newly admitted buffered-IoU edges."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

from compare_visdrone_botsort import TrackerWithFrames, load_sequence
from diagnose_visdrone_occlusion import evaluate_sequence as find_events
from sweep_visdrone_bytetrack import evaluate_sequence, summarize
from validate_modules import buffer_boxes
from validate_motion import verify_reference
from validate_residual_gate import TrackerWithSavedWarps, make_metrics, write_csv


VARIANTS = ("gmc", "B010", "B020", "shared", "cascade", "col_margin", "both_margin", "pair_adaptive")
SETTINGS = {"small_buffer": 0.10, "large_buffer": 0.20, "gap": 0.04}
AUDITED = {"B020", "cascade", "col_margin", "both_margin", "pair_adaptive"}


def alternative_cost(cost):
    """Best competing cost on each row, excluding the edge itself."""
    if cost.shape[1] < 2:
        return np.full_like(cost, np.inf)
    first = np.argmin(cost, axis=1)
    top = np.sort(cost, axis=1)[:, :2]
    alternatives = np.broadcast_to(top[:, :1], cost.shape).copy()
    alternatives[np.arange(len(first)), first] = top[:, 1]
    return alternatives


def margins(large, allowed):
    competitor = np.where(allowed, large, np.inf)
    return alternative_cost(competitor) - large, alternative_cost(competitor.T).T - large


def buffered_distance(tracks, detections, scale, scores, matching):
    a, b = buffer_boxes(tracks, scale), buffer_boxes(detections, scale)
    distance = matching.iou_distance(list(a), list(b))
    return matching.fuse_score(distance, scores) if scores is not None else distance


def decision(mode, small, large, threshold, matching):
    common = small <= threshold
    expanded = large <= threshold
    added = expanded & ~common
    if mode == "B010":
        return small, added, None
    if mode == "B020":
        return large, added, margins(large, expanded) if added.any() else None
    if mode == "shared":
        return np.where(common, large, 2.0), added, None
    if mode == "cascade":
        ordinary, rows, cols = matching.linear_assignment(small, threshold)
        if len(rows) and len(cols):
            extra, _, _ = matching.linear_assignment(large[np.ix_(rows, cols)], threshold)
        else:
            extra = ()
        result = np.full_like(large, 2.0)
        for i, j in ordinary:
            result[i, j] = 0
        for a, b in extra:
            result[rows[a], cols[b]] = 0
        return result, added, margins(large, expanded) if added.any() else None
    row_gap, col_gap = margins(large, expanded)
    clear = expanded & (col_gap >= SETTINGS["gap"])
    if mode != "col_margin":
        clear &= row_gap >= SETTINGS["gap"]
    if mode == "pair_adaptive":
        result = np.where(clear, large, small)
    else:
        result = np.where(~added | clear, large, 2.0)
    return result, added, (row_gap, col_gap)


def tracker_class(base, matching):
    class BufferTracker(base):
        def __init__(self, config, frame_rate, mode):
            super().__init__(config, frame_rate)
            self.mode = mode
            self.counts = Counter()
            self.extra_edges = {}

        def update(self, results, img=None, feats=None):
            self.first_association = True
            self.recovery_attempts = []
            return super().update(results, img, feats)

        def get_dists(self, tracks, detections):
            if not self.first_association:
                return super().get_dists(tracks, detections)
            self.first_association = False
            if self.mode == "gmc" or not tracks or not detections:
                return super().get_dists(tracks, detections)
            track_boxes = np.asarray([t.xyxy for t in tracks])
            det_boxes = np.asarray([d.xyxy for d in detections])
            scores = detections if self.args.fuse_score else None
            small = buffered_distance(track_boxes, det_boxes, SETTINGS["small_buffer"], scores, matching)
            if self.mode == "B010":
                return small
            large = buffered_distance(track_boxes, det_boxes, SETTINGS["large_buffer"], scores, matching)
            gate = self.args.match_thresh
            result, added, gaps = decision(self.mode, small, large, gate, matching)
            self.counts["new_edges_at_large_buffer"] += int(added.sum())
            allowed_new = added & (result <= gate)
            self.counts["admitted_new_edges"] += int(allowed_new.sum())
            if self.mode not in AUDITED or not allowed_new.any():
                return result
            row_gap, col_gap = gaps
            selected, _, _ = matching.linear_assignment(result, gate)
            for i, j in selected:
                if not allowed_new[i, j]:
                    continue
                track, detection = tracks[i], detections[j]
                identity = int(track.track_id)
                age = self.frame_id - track.end_frame
                self.recovery_attempts.append((track, age, track.tracklet_len + 1, detection.score,
                                               small[i, j], 0.0, 0.0))
                self.extra_edges[self.frame_id, identity] = {
                    "cost_B010": round(float(small[i, j]), 6), "cost_B020": round(float(large[i, j]), 6),
                    "row_gap": round(float(row_gap[i, j]), 6) if np.isfinite(row_gap[i, j]) else None,
                    "column_gap": round(float(col_gap[i, j]), 6) if np.isfinite(col_gap[i, j]) else None,
                    "track_state": int(track.state),
                }
            return result

    return BufferTracker


def replay(args, sequence, frame_count, meta):
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.utils import matching
    from ultralytics.trackers.utils.gmc import GMC

    cv2.setNumThreads(1)
    frames, shape, boxes, offsets = load_sequence(args.data, args.cache, sequence, frame_count)
    annotation = args.data / "annotations" / f"{sequence}.txt"
    reference = args.reference / f"{sequence}.tracks.txt"
    cached = args.cache / f"{sequence}.detections.npz"
    config = SimpleNamespace(**{k: v for k, v in meta["tracker"].items()
                               if k not in ("implementation", "frame_rate_arg")})
    frame_rate = meta["tracker"]["frame_rate_arg"]
    cls = tracker_class(BYTETracker, matching)
    settings = SimpleNamespace(min_occlusion=2, before=3, after=5)
    motion, results, audits, events = [], {}, {}, {}
    for mode in VARIANTS:
        tracker = cls(config, frame_rate, mode)
        if mode == "gmc":
            tracker.gmc = GMC(method="sparseOptFlow")
            wrapper = TrackerWithFrames(tracker, frames, translation_only=True)
            measurement = tracker.gmc.apply

            def capture(img, det):
                warp = measurement(img, det)
                motion.append(warp.copy())
                return warp

            tracker.gmc.apply = capture
        else:
            wrapper = TrackerWithSavedWarps(tracker, motion)
        path = args.out / mode / f"{sequence}.tracks.txt"
        audit = [] if mode in AUDITED else None
        scores = evaluate_sequence(boxes, offsets, shape, annotation, wrapper, Boxes, make_metrics(), tracks_path=path,
                                   audit=audit)
        if mode == "gmc":
            if len(motion) != frame_count or wrapper.motion_errors:
                raise RuntimeError(f"Incomplete GMC in {sequence}")
            verify_reference(path, reference, frame_count)
        if audit is not None:
            if len(audit) != len(tracker.extra_edges) or any(r["outcome"] == "not_activated" for r in audit):
                raise RuntimeError(f"New-edge audit disagrees with assignment in {sequence}, {mode}")
            for item in audit:
                item.pop("normalized_center_distance")
                item.pop("max_size_ratio")
                item.update(tracker.extra_edges[item["frame"], item["track_id"]])
            audits[mode] = audit
        found = find_events(sequence, frame_count, annotation, cached, path, settings, meta["detector"]["eval_conf"],
                            config.track_high_thresh, config.track_low_thresh)
        if mode == "gmc":
            events = {(r["gt_id"], r["occlusion_start"]): r for r in found}
        for row in found:
            events[row["gt_id"], row["occlusion_start"]][f"{mode}_outcome"] = row["outcome"]
        results[mode] = (scores, dict(tracker.counts))
    print(f"{sequence}: {frame_count} frames, {len(events)} events, baseline reproduced", flush=True)
    return sequence, results, list(events.values()), audits


def report(args, meta, completed):
    metrics = make_metrics()
    events = [r for _, _, rows, _ in completed for r in rows]
    if events:
        write_csv(args.out / "events.csv", events)
    supported = [r for r in events if r["detector_supported"]]
    output = {"dataset": meta["dataset"], "tracker": meta["tracker"], "settings": SETTINGS,
              "supported_events": len(supported), "variants": {}}
    for mode in VARIANTS:
        scores = [{name: results[mode][0][i] for name, results, _, _ in completed} for i in range(len(metrics))]
        measures = summarize([metric.combine_sequences(s) for metric, s in zip(metrics, scores)])
        video_scores, edges = {}, Counter()
        for seq, results, _, _ in completed:
            video_scores[seq] = summarize(results[mode][0])
            edges.update(results[mode][1])
        audit = [edge for _, _, _, audits in completed for edge in audits.get(mode, ())]
        if audit:
            write_csv(args.out / f"{mode}_edges.csv", audit)
        counts = dict(Counter(r["outcome"] for r in audit))
        key = f"{mode}_outcome"
        outcomes = dict(Counter(r[key] for r in supported))
        output["variants"][mode] = {
            "combined": measures, "per_sequence": video_scores, "candidate_edge_counts": dict(edges),
            "expanded_assignment_outcomes": counts, "supported_event_outcomes": outcomes,
            "new_same_id": sum(r["gmc_outcome"] != "same_id" and r[key] == "same_id" for r in supported),
            "lost_same_id": sum(r["gmc_outcome"] == "same_id" and r[key] != "same_id" for r in supported),
        }
        print(mode, {k: measures[k] for k in ("HOTA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN")},
              "same_id", outcomes.get("same_id", 0), "expanded_assignments", counts, flush=True)
    (args.out / "metrics.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "data", "cache", "reference", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--sequences", nargs="+")
    args = parser.parse_args()
    meta = json.loads((args.cache / "metrics.json").read_text(encoding="utf-8"))
    if args.data.resolve() != Path(meta["dataset"]).resolve():
        parser.error("Dataset differs from detector cache")
    sys.path.insert(0, str(args.repo.resolve()))
    import ultralytics
    if Path(ultralytics.__file__).resolve() != args.repo.resolve() / "ultralytics/__init__.py":
        raise ValueError("Wrong Ultralytics source")
    args.out.mkdir(parents=True)
    for mode in VARIANTS:
        (args.out / mode).mkdir()
    selected = args.sequences or list(meta["sequences"])
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(replay, args, seq, meta["sequences"][seq]["frames"], meta) for seq in selected]
        report(args, meta, [future.result() for future in futures])


if __name__ == "__main__":
    main()
