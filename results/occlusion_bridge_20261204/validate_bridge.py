"""Compare guarded online low-score continuation and offline tracklet linking."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

from compare_visdrone_botsort import TrackerWithFrames, load_sequence
from diagnose_visdrone_occlusion import evaluate_sequence as find_events, matched_indices, read_tracks
from run_visdrone_baseline import keep_for_evaluation, load_annotations, overlap, trackeval_data
from sweep_visdrone_bytetrack import evaluate_sequence, summarize
from validate_motion import verify_reference
from validate_residual_gate import TrackerWithSavedWarps, make_metrics, write_csv


VARIANTS = ("gmc", "low_bridge", "stitch", "low_bridge_stitch")
LOW = {"max_age": 5, "min_history": 3, "min_iou": 0.5, "margin": 0.10}
STITCH = {"max_gap": 12, "endpoint_hits": 3, "endpoint_span": 5,
          "max_distance": 0.65, "max_ratio": 1.5, "margin": 0.15}


def load_bridge_base(path):
    spec = importlib.util.spec_from_file_location("ultralytics.trackers._experimental_bridge", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BYTETracker, module.matching


def clear_edges(edges, margin):
    """Return edges that are the clear best match for both endpoints."""
    rows, cols = defaultdict(list), defaultdict(list)
    for edge in edges:
        cost, row, col = edge[:3]
        rows[row].append((cost, col))
        cols[col].append((cost, row))
    for group in (*rows.values(), *cols.values()):
        group.sort()

    def wins(ordered, option):
        return ordered[0][1] == option and (len(ordered) == 1 or ordered[1][0] - ordered[0][0] >= margin)

    return [edge for edge in edges if wins(rows[edge[1]], edge[2]) and wins(cols[edge[2]], edge[1])]


def with_low_bridge(base, matching):
    class BridgeTracker(base):
        def update(self, results, img=None, feats=None):
            self.recovery_attempts = []
            return super().update(results, img, feats)

        def bridge_low_score(self, tracks, detections):
            eligible = [t for t in tracks if 1 <= self.frame_id - t.end_frame <= min(LOW["max_age"], self.max_time_lost)
                        and t.tracklet_len + 1 >= LOW["min_history"]]
            if not eligible:
                return []
            costs = matching.iou_distance(eligible, detections)
            ri, ci = np.where(costs <= 1 - LOW["min_iou"])
            edges = [(float(costs[r, c]), int(r), int(c)) for r, c in zip(ri, ci)]
            pairs = []
            for cost, row, col in clear_edges(edges, LOW["margin"]):
                track, detection = eligible[row], detections[col]
                # The shared audit records prior/current GT for the actual extra update.
                self.recovery_attempts.append((track, self.frame_id - track.end_frame, track.tracklet_len + 1,
                                               detection.score, cost, 0.0, 0.0))
                pairs.append((track, detection))
            return pairs

    return BridgeTracker


def read_tracklets(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    by_id = defaultdict(list)
    for row in rows:
        by_id[int(row[1])].append(row)
    return rows, by_id


def endpoint(rows, head, translations):
    hits = STITCH["endpoint_hits"]
    if len(rows) < hits:
        return None
    subset = rows[:hits] if head else rows[-hits:]
    frames = np.array([int(r[0]) for r in subset])
    if frames[-1] - frames[0] >= STITCH["endpoint_span"]:
        return None
    xywh = np.array([r[2:6] for r in subset], dtype=float)
    if np.any(xywh[:, 2:] <= 0):
        return None
    centers = xywh[:, :2] + xywh[:, 2:] / 2 - translations[frames]
    return int(frames[0] if head else frames[-1]), np.median(centers, axis=0), np.median(xywh[:, 2:], axis=0)


def stitch_tracklets(source, output, translations, labels, sequence):
    rows, tracklets = read_tracklets(source)
    tails = defaultdict(list)
    for identity, samples in tracklets.items():
        tail = endpoint(samples, False, translations)
        if tail is not None:
            end, center, size = tail
            tails[end].append((identity, center, size))
    edges = []
    for new, samples in tracklets.items():
        head = endpoint(samples, True, translations)
        if head is None:
            continue
        start, center, size = head
        for gap in range(1, STITCH["max_gap"] + 1):
            for old, old_center, old_size in tails.get(start - gap, ()):
                ratio = np.maximum(size / old_size, old_size / size).max()
                if ratio > STITCH["max_ratio"]:
                    continue
                distance = np.linalg.norm((center - old_center) / ((old_size + size) / 2))
                if distance <= STITCH["max_distance"]:
                    cost = distance + 0.25 * np.log(ratio) + 0.25 * (gap - 1) / (STITCH["max_gap"] - 1)
                    edges.append((float(cost), old, new, start, gap, float(distance), float(ratio)))

    links = clear_edges(edges, STITCH["margin"])
    predecessor = {new: old for _, old, new, *_ in links}
    roots = {}
    order = sorted(tracklets, key=lambda identity: int(tracklets[identity][0][0]))
    for identity in order:
        roots[identity] = roots[predecessor[identity]] if identity in predecessor else identity
    keys = [(row[0], roots[int(row[1])]) for row in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError(f"Duplicate output ID after tracklet stitching in {sequence}")
    with output.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([[row[0], roots[int(row[1])], *row[2:]] for row in rows])

    def endpoint_gt(identity, samples):
        counts = Counter(labels[identity][int(row[0])] for row in samples if int(row[0]) in labels[identity])
        return next((gt for gt, n in counts.items() if n >= 2), None)

    audit = []
    hits = STITCH["endpoint_hits"]
    for cost, old, new, start, gap, distance, ratio in links:
        old_gt = endpoint_gt(old, tracklets[old][-hits:])
        new_gt = endpoint_gt(new, tracklets[new][:hits])
        if old_gt is None or new_gt is None:
            outcome = "unknown_endpoint_gt"
        else:
            outcome = "same_gt" if old_gt == new_gt else "different_gt"
        audit.append({"sequence": sequence, "old_id": old, "new_id": new, "root_id": roots[new],
                      "new_start_frame": start, "frame_gap": gap, "distance": distance, "size_ratio": ratio,
                      "cost": cost, "old_gt": old_gt, "new_gt": new_gt, "outcome": outcome})
    return audit, len(edges)


def score_saved(path, count, annotation):
    targets, ignored = load_annotations(annotation)
    output = read_tracks(path, count)
    gt_by_frame, ids_by_frame, similarity = [], [], []
    ids_by_gt, labels = defaultdict(set), defaultdict(dict)
    for frame in range(1, count + 1):
        gt = np.asarray(targets[frame], dtype=float).reshape(-1, 6)
        pred = np.asarray(output[frame], dtype=float).reshape(-1, 5)
        ignore = np.asarray(ignored[frame], dtype=float).reshape(-1, 5)
        pred = pred[keep_for_evaluation(pred, gt, ignore)]
        gt_by_frame.append(gt[:, 4].astype(int))
        ids_by_frame.append(pred[:, 4].astype(int))
        similarity.append(overlap(gt, pred))
        match_rows, match_cols = matched_indices(gt, pred)
        for r, c in zip(match_rows, match_cols):
            gt_id, track_id = int(gt[r, 4]), int(pred[c, 4])
            ids_by_gt[gt_id].add(track_id)
            labels[track_id][frame] = gt_id
    data = trackeval_data(gt_by_frame, ids_by_frame, similarity)
    metrics = [metric.eval_sequence(data) for metric in make_metrics()]
    extras = {"extra_ids_per_matched_gt_sum": sum(len(ids) - 1 for ids in ids_by_gt.values()),
              "gt_with_multiple_ids": sum(len(ids) > 1 for ids in ids_by_gt.values()),
              "gt_matched_at_least_once": len(ids_by_gt)}
    return metrics, labels, extras


def replay_sequence(args, sequence, count, meta):
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.utils.gmc import GMC

    cv2.setNumThreads(1)
    base, matching = load_bridge_base(args.bridge_module)
    bridge = with_low_bridge(base, matching)
    frames, shape, boxes, offsets = load_sequence(args.data, args.cache, sequence, count)
    annotation = args.data / "annotations" / f"{sequence}.txt"
    reference = args.reference / f"{sequence}.tracks.txt"
    detections = args.cache / f"{sequence}.detections.npz"
    config = SimpleNamespace(**{k: v for k, v in meta["tracker"].items()
                               if k not in ("implementation", "frame_rate_arg")})
    frame_rate = meta["tracker"]["frame_rate_arg"]
    paths = {name: args.out / name / f"{sequence}.tracks.txt" for name in VARIANTS}
    warps = []
    baseline = base(config, frame_rate)
    baseline.gmc = GMC(method="sparseOptFlow")
    wrapper = TrackerWithFrames(baseline, frames, translation_only=True)
    measure = baseline.gmc.apply

    def capture(img, det):
        warp = measure(img, det)
        warps.append(warp.copy())
        return warp

    baseline.gmc.apply = capture
    evaluate_sequence(boxes, offsets, shape, annotation, wrapper, Boxes, make_metrics(), tracks_path=paths["gmc"])
    if len(warps) != count or wrapper.motion_errors:
        raise RuntimeError(f"Incomplete camera compensation for {sequence}")
    verify_reference(paths["gmc"], reference, count)
    translations = np.vstack((np.zeros(2), np.cumsum([warp[:, 2] for warp in warps], axis=0)))

    wrapper = TrackerWithSavedWarps(bridge(config, frame_rate), warps)
    low_audit = []
    evaluate_sequence(boxes, offsets, shape, annotation, wrapper, Boxes, make_metrics(), tracks_path=paths["low_bridge"],
                      audit=low_audit)
    for row in low_audit:
        row.pop("normalized_center_distance")
        row.pop("max_size_ratio")
        row["raw_iou"] = round(1 - row.pop("original_cost"), 5)
    audits = {"low_bridge": low_audit}
    settings = SimpleNamespace(min_occlusion=2, before=3, after=5)
    results = {}
    event_rows = None
    for name in VARIANTS:
        metrics, labels, extras = score_saved(paths[name], count, annotation)
        results[name] = (metrics, extras)
        if name in ("gmc", "low_bridge"):
            destination = "stitch" if name == "gmc" else "low_bridge_stitch"
            audit, candidates = stitch_tracklets(paths[name], paths[destination], translations, labels, sequence)
            audits[destination] = audit
            extras["stitch_candidates_from_this_output"] = candidates
        events = find_events(sequence, count, annotation, detections, paths[name], settings,
                             meta["detector"]["eval_conf"], config.track_high_thresh, config.track_low_thresh)
        if event_rows is None:
            event_rows = {(e["gt_id"], e["occlusion_start"]): e for e in events}
        for event in events:
            event_rows[(event["gt_id"], event["occlusion_start"])][f"{name}_outcome"] = event["outcome"]
    print(f"{sequence}: {count} frames, baseline reproduced, low edges={len(low_audit)}, "
          f"stitch edges={len(audits['stitch'])}/{len(audits['low_bridge_stitch'])}", flush=True)
    return sequence, results, list(event_rows.values()), audits


def report(args, meta, completed):
    metrics = make_metrics()
    events = [row for _, _, seq_events, _ in completed for row in seq_events]
    if events:
        write_csv(args.out / "events.csv", events)
    supported = [row for row in events if row["detector_supported"]]
    protocol = {"dataset": meta["dataset"], "tracker": meta["tracker"], "weights_sha256": meta["weights_sha256"],
                "settings": {"low": LOW, "stitch": STITCH}, "variants": {}, "supported_events": len(supported)}
    for name in VARIANTS:
        scores = [{seq: r[name][0][i] for seq, r, _, _ in completed} for i in range(len(metrics))]
        combined = summarize([m.combine_sequences(s) for m, s in zip(metrics, scores)])
        audits = [row for _, _, _, audit in completed for row in audit.get(name, ())]
        if audits:
            write_csv(args.out / f"{name}_edges.csv", audits)
        outcome = f"{name}_outcome"
        counts = dict(Counter(row[outcome] for row in supported))
        keys = ("extra_ids_per_matched_gt_sum", "gt_with_multiple_ids", "gt_matched_at_least_once")
        extras = {key: sum(r[name][1][key] for _, r, _, _ in completed) for key in keys}
        per_sequence = {seq: summarize(r[name][0]) | r[name][1] for seq, r, _, _ in completed}
        protocol["variants"][name] = {
            "combined": combined, "per_sequence": per_sequence, **extras, "edge_outcomes": dict(
                Counter(row["outcome"] for row in audits)),
            "supported_event_outcomes": counts,
            "new_same_id": sum(row["gmc_outcome"] != "same_id" and row[outcome] == "same_id" for row in supported),
            "lost_same_id": sum(row["gmc_outcome"] == "same_id" and row[outcome] != "same_id" for row in supported),
        }
        print(name, combined, "same_id", counts.get("same_id", 0), "extra_ids", extras[keys[0]],
              "edges", protocol["variants"][name]["edge_outcomes"], flush=True)
    (args.out / "metrics.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("repo", "data", "cache", "reference", "out", "bridge-module"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--sequences", nargs="+")
    args = parser.parse_args()
    meta = json.loads((args.cache / "metrics.json").read_text(encoding="utf-8"))
    if args.data.resolve() != Path(meta["dataset"]).resolve():
        parser.error("Dataset differs from the detector cache")
    sys.path.insert(0, str(args.repo.resolve()))
    import ultralytics
    if Path(ultralytics.__file__).resolve() != args.repo.resolve() / "ultralytics/__init__.py":
        raise ValueError("Wrong Ultralytics source")
    args.out.mkdir(parents=True)
    for name in VARIANTS:
        (args.out / name).mkdir()
    sequences = args.sequences or list(meta["sequences"])
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(replay_sequence, args, seq, meta["sequences"][seq]["frames"], meta) for seq in sequences]
        completed = [future.result() for future in futures]
    report(args, meta, completed)


if __name__ == "__main__":
    main()
