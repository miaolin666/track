"""Validate lost-track recovery after protecting the ordinary assignment."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

from compare_visdrone_botsort import TrackerWithFrames, load_sequence
from diagnose_visdrone_occlusion import evaluate_sequence as find_events
from sweep_visdrone_bytetrack import evaluate_sequence, summarize, with_short_gap_recovery
from validate_motion import prepare_events, verify_reference


VARIANTS = ("gmc", "h3", "raw_iou", "geometry", "geometry_margin")
ADDITIONS = VARIANTS[2:]
SETTINGS = {"max_age": 20, "min_history": 3, "size_ratio": 1.5,
            "geometry_limit": 1.15, "margin": 0.12}
METRICS = ("HOTA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN")


def candidate_matrices(predicted, observed, iou, threshold):
    pred_size = predicted[:, None, 2:] - predicted[:, None, :2]
    obs_size = observed[None, :, 2:] - observed[None, :, :2]
    valid = (pred_size > 0).all(axis=2) & (obs_size > 0).all(axis=2)
    pred_size = np.maximum(pred_size, 1e-6)
    obs_size = np.maximum(obs_size, 1e-6)
    displacement = (
        predicted[:, None, :2] + predicted[:, None, 2:] - observed[None, :, :2] - observed[None, :, 2:]
    ) / (pred_size + obs_size)
    distance = np.linalg.norm(displacement, axis=2)
    ratio = np.maximum(pred_size / obs_size, obs_size / pred_size).max(axis=2)
    similar = valid & (ratio <= SETTINGS["size_ratio"])
    raw = similar & (1 - iou <= threshold)
    geometry = raw | (similar & (distance <= SETTINGS["geometry_limit"]))

    # Both directions must prefer the recovery by the same geometric score.
    geometry_cost = distance + 0.25 * np.log(ratio)
    available_cost = np.where(geometry, geometry_cost, np.inf)
    clear = np.zeros_like(geometry)
    row_minimum = available_cost.min(axis=1)
    col_minimum = available_cost.min(axis=0)
    best_rows, best_cols = np.nonzero(geometry & (available_cost == row_minimum[:, None])
                                            & (available_cost == col_minimum[None, :]))
    for row, col in zip(best_rows, best_cols):
        score = available_cost[row, col]
        row_alternative = min(available_cost[row, :col].min(initial=np.inf),
                              available_cost[row, col + 1:].min(initial=np.inf))
        col_alternative = min(available_cost[:row, col].min(initial=np.inf),
                              available_cost[row + 1:, col].min(initial=np.inf))
        clear[row, col] = min(row_alternative, col_alternative) - score >= SETTINGS["margin"]
    return {"raw_iou": raw, "geometry": geometry, "geometry_margin": clear}, distance, ratio, geometry_cost


def with_residual_matching(base, lost_state, matching):
    class ResidualMatcher(base):
        def __init__(self, config, frame_rate, variant, events):
            super().__init__(config, frame_rate)
            self.variant = variant
            self.events = events
            self.counts = Counter()

        def update(self, results, img=None, feats=None):
            self.first_association = True
            self.recovery_attempts = []
            return super().update(results, img, feats)

        def get_dists(self, tracks, detections):
            original = super().get_dists(tracks, detections)
            if not self.first_association:
                return original
            self.first_association = False
            events = self.events.get(self.frame_id, ())
            if not original.size or (self.variant == "gmc" and not events):
                return original

            threshold = self.args.match_thresh
            ordinary, free_rows, free_cols = matching.linear_assignment(original, threshold)
            rows = [i for i in free_rows if tracks[i].state == lost_state
                    and 1 <= self.frame_id - tracks[i].end_frame <= min(SETTINGS["max_age"], self.max_time_lost)
                    and tracks[i].tracklet_len + 1 >= SETTINGS["min_history"]]
            iou = 1 - matching.iou_distance(tracks, detections) if events else None
            picks = {}
            if rows and len(free_cols):
                lost_tracks = [tracks[i] for i in rows]
                unused = [detections[j] for j in free_cols]
                raw_iou = (iou[np.ix_(rows, free_cols)] if iou is not None
                           else 1 - matching.iou_distance(lost_tracks, unused))
                masks, distances, ratios, geometry_cost = candidate_matrices(
                    np.stack([t.xyxy for t in lost_tracks]), np.stack([d.xyxy for d in unused]),
                    raw_iou, threshold,
                )
                for name in ADDITIONS if events else (self.variant,):
                    ranks = 1 - raw_iou if name == "raw_iou" else geometry_cost
                    # Monotone bounded costs keep every admitted edge below the threshold.
                    weights = np.where(masks[name], threshold * (0.5 + 0.2 * ranks / (1 + ranks)), 2.0)
                    pairs, _, _ = matching.linear_assignment(weights, threshold)
                    picks[name] = [(rows[i], free_cols[j], distances[i, j], ratios[i, j]) for i, j in pairs]
                    if events:
                        for row, col, *_ in picks[name]:
                            assert row in free_rows and col in free_cols
                if self.variant != "gmc":
                    self.counts["candidate_edges"] += int(masks[self.variant].sum())
            if events:
                row_map = {i: r for r, i in enumerate(rows)}
                col_map = {j: c for c, j in enumerate(free_cols)}
                track_ids = {t.track_id: i for i, t in enumerate(tracks)}
                detection_ids = {int(d.idx): j for j, d in enumerate(detections)}
                ordinary_by_row = dict(ordinary)
                ordinary_by_col = {j: i for i, j in ordinary}
                selected = {name: {(i, j) for i, j, *_ in pairs} for name, pairs in picks.items()}
                for event in events:
                    i = track_ids.get(event["before_track_id"])
                    j = detection_ids.get(event["high_detection_index"])
                    if i is None or j is None:
                        continue
                    t = tracks[i]
                    event["ordinary_detections_on_track"] = int((original[i] <= threshold).sum())
                    event["ordinary_tracks_on_detection"] = int((original[:, j] <= threshold).sum())
                    event["ordinary_track_assigned"] = i in ordinary_by_row
                    event["ordinary_detection_assigned"] = j in ordinary_by_col
                    event["ordinary_same_pair"] = ordinary_by_row.get(i) == j
                    event["ordinary_matched_track_id"] = tracks[ordinary_by_col[j]].track_id if j in ordinary_by_col else None
                    event["old_lost"] = t.state == lost_state
                    event["lost_age"] = self.frame_id - t.end_frame
                    event["previous_segment_hits"] = t.tracklet_len + 1
                    event["base_iou"] = float(iou[i, j])
                    event["base_cost"] = float(original[i, j])
                    event["residual_eligible"] = i in row_map and j in col_map
                    for name in ADDITIONS:
                        event[f"{name}_candidate"] = (
                            bool(masks[name][row_map[i], col_map[j]]) if event["residual_eligible"] else False
                        )
                        event[f"{name}_selected"] = (i, j) in selected.get(name, ())

            added = picks.get(self.variant, ())
            if not added:
                return original
            # All chosen edges are disjoint, so the normal ByteTrack solver
            # reproduces the two assignments and retains its normal state updates.
            locked = np.full(original.shape, 2.0, dtype=original.dtype)
            for i, j in ordinary:
                locked[i, j] = 0
            for i, j, distance, ratio in added:
                locked[i, j] = 0
                track, det = tracks[i], detections[j]
                self.recovery_attempts.append((track, self.frame_id - track.end_frame, track.tracklet_len + 1,
                                               det.score, original[i, j], distance, ratio))
            self.counts["selected_edges"] += len(added)
            return locked

    return ResidualMatcher


def make_metrics():
    from trackeval.metrics import CLEAR, HOTA, Identity
    return [HOTA(), Identity({"PRINT_CONFIG": False}), CLEAR({"PRINT_CONFIG": False})]


class TrackerWithSavedWarps:
    def __init__(self, tracker, warps):
        self.tracker = tracker
        self.image = np.empty((1, 1, 3), dtype=np.uint8)
        tracker.gmc = SimpleNamespace(apply=lambda img, detections: warps[tracker.frame_id - 1])

    def update(self, boxes):
        return self.tracker.update(boxes, img=self.image)

    @property
    def recovery_attempts(self):
        return self.tracker.recovery_attempts


def replay_sequence(args, sequence, count, meta):
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.basetrack import TrackState
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.utils import matching
    from ultralytics.trackers.utils.gmc import GMC

    cv2.setNumThreads(1)
    frames, shape, boxes, offsets = load_sequence(args.data, args.cache, sequence, count)
    annotation = args.data / "annotations" / f"{sequence}.txt"
    reference = args.reference / f"{sequence}.tracks.txt"
    config = SimpleNamespace(**{k: v for k, v in meta["tracker"].items()
                               if k not in ("implementation", "frame_rate_arg")})
    frame_rate = meta["tracker"]["frame_rate_arg"]
    confidence = meta["detector"]["eval_conf"]
    events, requested = prepare_events(sequence, count, args.cache, annotation, reference, boxes, offsets,
                                       config.track_high_thresh, config.track_low_thresh, confidence)
    residual_class = with_residual_matching(BYTETracker, TrackState.Lost, matching)
    h3_class = with_short_gap_recovery(BYTETracker, TrackState.Lost, center_limit=0.75, min_history=3)
    warps, results, audits = [], {}, {}
    for name in VARIANTS:
        if name == "h3":
            core = h3_class(config, frame_rate)
            core.audit_enabled = True
        else:
            core = residual_class(config, frame_rate, name, requested if name == "gmc" else {})
        if name == "gmc":
            core.gmc = GMC(method="sparseOptFlow")
            wrapper = TrackerWithFrames(core, frames, translation_only=True)
            measure = core.gmc.apply

            def capture(img, detections):
                warp = measure(img, detections)
                warps.append(warp.copy())
                return warp

            core.gmc.apply = capture
        else:
            wrapper = TrackerWithSavedWarps(core, warps)
        path = args.out / name / f"{sequence}.tracks.txt"
        audit = None if name == "gmc" else []
        results[name] = evaluate_sequence(boxes, offsets, shape, annotation, wrapper, Boxes, make_metrics(),
                                          tracks_path=path, audit=audit)
        if name == "gmc":
            if len(warps) != count or wrapper.motion_errors:
                raise RuntimeError(f"Incomplete GMC replay for {sequence}")
            verify_reference(path, reference, count)
        else:
            audits[name] = audit
        outcomes = find_events(sequence, count, annotation, args.cache / f"{sequence}.detections.npz", path,
                               SimpleNamespace(min_occlusion=2, before=3, after=5),
                               confidence, config.track_high_thresh, config.track_low_thresh)
        by_event = {(e["gt_id"], e["occlusion_start"]): e["outcome"] for e in outcomes}
        for event in events:
            event[f"{name}_outcome"] = by_event[(event["gt_id"], event["occlusion_start"])]
        if name == "h3":
            event_counts = {"candidate_edges": core.recovery_edges, "selected_edges": core.recovery_edges}
        else:
            event_counts = {"candidate_edges": core.counts["candidate_edges"],
                            "selected_edges": core.counts["selected_edges"]}
        if audit is not None and event_counts["selected_edges"] != len(audit):
            raise ValueError(f"Unlogged recovery edges for {sequence}, {name}")
        results[name] = (results[name], event_counts)

    print(f"{sequence}: {count} frames, {len(events)} events, baseline reproduced", flush=True)
    return sequence, results, [{k: v for k, v in e.items() if not k.startswith("_")} for e in events], audits


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report_results(args, meta, replayed):
    metrics = make_metrics()
    split = {
        "dataset": meta["dataset"], "detector": meta["detector"], "tracker": meta["tracker"],
        "weights_sha256": meta["weights_sha256"], "settings": SETTINGS, "variants": {},
    }
    write_csv(args.out / "events.csv", [row for _, _, events, _ in replayed for row in events])
    for name in VARIANTS:
        scores = [{seq: results[name][0][i] for seq, results, _, _ in replayed} for i in range(len(metrics))]
        combined = summarize([metric.combine_sequences(s) for metric, s in zip(metrics, scores)])
        per_sequence = {seq: summarize(results[name][0]) | results[name][1] for seq, results, _, _ in replayed}
        counts = {key: sum(row[key] for row in per_sequence.values())
                  for key in ("candidate_edges", "selected_edges")}
        audit = [row for _, _, _, audits in replayed for row in audits.get(name, [])]
        if audit:
            write_csv(args.out / f"{name}_edges.csv", audit)
        split["variants"][name] = {"combined": combined, "sequences": per_sequence,
                                   "edge_outcomes": dict(Counter(row["outcome"] for row in audit)), **counts}
        print(name, " ".join(f"{k}={combined[k]}" for k in METRICS), counts, flush=True)
    (args.out / "metrics.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("repo", "data", "cache", "reference", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--sequences", nargs="+")
    args = parser.parse_args()
    meta = json.loads((args.cache / "metrics.json").read_text(encoding="utf-8"))
    if args.data.resolve() != Path(meta["dataset"]).resolve():
        parser.error("Dataset differs from the detector cache")
    sequences = args.sequences or list(meta["sequences"])
    if not set(sequences).issubset(meta["sequences"]):
        parser.error("Requested sequence missing from the cache")
    sys.path.insert(0, str(args.repo.resolve()))
    import ultralytics
    if Path(ultralytics.__file__).resolve() != args.repo.resolve() / "ultralytics/__init__.py":
        raise ValueError("Wrong Ultralytics source")
    args.out.mkdir(parents=True)
    for name in VARIANTS:
        (args.out / name).mkdir()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        work = [pool.submit(replay_sequence, args, seq, meta["sequences"][seq]["frames"], meta) for seq in sequences]
        replayed = [future.result() for future in work]
    report_results(args, meta, replayed)


if __name__ == "__main__":
    main()
