"""Probe whether motion, box size, and appearance locate ID changes inside a track."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.stats import rankdata

from compare_visdrone_botsort import TrackerWithFrames, load_sequence
from diagnose_visdrone_occlusion import matched_indices, read_tracks
from run_visdrone_baseline import load_annotations


METRICS = ("motion_error", "size_change", "appearance_change", "geometry", "geometry_appearance")


def stable_identity(samples, labels):
    votes = Counter(labels[frame] for frame, _ in samples if frame in labels)
    return next((identity for identity, count in votes.items() if count >= 2), None)


def stable_junctions(frames, targets):
    rows = defaultdict(list)
    labels = defaultdict(dict)
    for frame in sorted(frames):
        gt = np.asarray(targets[frame], dtype=float).reshape(-1, 6)
        tracks = np.asarray(frames[frame], dtype=float).reshape(-1, 5)
        for box in tracks:
            rows[int(box[4])].append((frame, box[:4].copy()))
        for r, c in zip(*matched_indices(gt, tracks)):
            labels[int(tracks[c, 4])][frame] = int(gt[r, 4])
    for raw_id, samples in rows.items():
        matched = labels[raw_id]
        for index in range(3, len(samples) - 2):
            old, new = samples[index - 3:index], samples[index:index + 3]
            t1, t2 = old[-1][0], new[0][0]
            if t2 - t1 > 4 or t1 - old[0][0] > 4 or new[-1][0] - t2 > 4:
                continue
            old_gt, new_gt = stable_identity(old, matched), stable_identity(new, matched)
            if old_gt is None or new_gt is None or matched.get(t1) != old_gt or matched.get(t2) != new_gt:
                continue
            yield raw_id, old, new, old_gt, new_gt


def descriptor(image, box):
    left, top, right, bottom = box
    inset = np.array([(right - left) * 0.10, (bottom - top) * 0.10])
    x1, y1 = np.maximum(np.floor(box[:2] + inset).astype(int), 0)
    x2, y2 = np.minimum(np.ceil(box[2:] - inset).astype(int), (image.shape[1], image.shape[0]))
    if x2 - x1 < 4 or y2 - y1 < 5:
        return None
    patch = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hs = cv2.calcHist([patch], [0, 1], None, [8, 4], [0, 180, 0, 256]).ravel()
    value = cv2.calcHist([patch], [2], None, [8], [0, 256]).ravel()
    return np.concatenate((0.65 * hs / hs.sum(), 0.35 * value / value.sum()))


def endpoint_appearance(samples, histograms, raw_id):
    useful = [histograms[(raw_id, frame)] for frame, _ in samples if (raw_id, frame) in histograms]
    return np.mean(useful, axis=0) if len(useful) >= 2 else None


def probe(args, split, sequence, count, high, cache, data, reference):
    from ultralytics.trackers.utils.gmc import GMC

    cv2.setNumThreads(1)
    frames = read_tracks(reference / f"{sequence}.tracks.txt", count)
    targets, _ = load_annotations(data / "annotations" / f"{sequence}.txt")
    junctions = list(stable_junctions(frames, targets))
    if not junctions:
        return []
    requested = defaultdict(dict)
    for raw_id, old, new, _, _ in junctions:
        for frame, box in old + new:
            requested[frame][raw_id] = box
    paths, _, detections, offsets = load_sequence(data, cache, sequence, count)
    core = SimpleNamespace(gmc=GMC(method="sparseOptFlow"))
    camera = TrackerWithFrames(core, paths, translation_only=True)
    shifts, histograms = [np.zeros(2)], {}
    for frame, (path, lo, hi) in enumerate(zip(paths, offsets[:-1], offsets[1:]), 1):
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unreadable frame: {path}")
        selected = detections[lo:hi]
        warp = camera.measure_motion(image, selected[selected[:, 4] >= high, :4])
        shifts.append(shifts[-1] + warp[:, 2])
        for raw_id, box in requested.get(frame, {}).items():
            features = descriptor(image, box)
            if features is not None:
                histograms[raw_id, frame] = features
    if camera.motion_errors:
        raise RuntimeError(f"Incomplete camera motion for {sequence}")
    result = []
    for raw_id, old, new, old_gt, new_gt in junctions:
        times = np.array([frame for frame, _ in old])
        previous = np.asarray([box for _, box in old])
        next_frame, next_box = new[0]
        previous_sizes = previous[:, 2:] - previous[:, :2]
        next_size = next_box[2:] - next_box[:2]
        if (previous_sizes <= 0).any() or (next_size <= 0).any():
            continue
        centers = (previous[:, :2] + previous[:, 2:]) / 2 - np.array([shifts[t] for t in times])
        velocity = np.median(np.diff(centers, axis=0) / np.diff(times)[:, None], axis=0)
        prediction = centers[-1] + velocity * (next_frame - times[-1])
        representative_size = np.median(previous_sizes, axis=0)
        center = (next_box[:2] + next_box[2:]) / 2 - shifts[next_frame]
        motion_error = float(np.linalg.norm((center - prediction) / ((representative_size + next_size) / 2)))
        size_change = float(np.abs(np.log(next_size / representative_size)).max())
        earlier_color = endpoint_appearance(old, histograms, raw_id)
        later_color = endpoint_appearance(new, histograms, raw_id)
        appearance = None
        if earlier_color is not None and later_color is not None:
            appearance = float(max(0, 1 - np.sqrt(earlier_color * later_color).sum()))
        result.append({"split": split, "sequence": sequence, "track_id": raw_id, "frame": next_frame,
                       "last_old_frame": int(times[-1]), "old_gt": old_gt, "new_gt": new_gt,
                       "changed_identity": old_gt != new_gt, "motion_error": motion_error,
                       "size_change": size_change, "appearance_change": appearance})
    print(f"{split} {sequence}: {len(result)} labeled boundaries, "
          f"{sum(r['changed_identity'] for r in result)} different GT", flush=True)
    return result


def auc(scores, labels):
    positive, negative = sum(labels), len(labels) - sum(labels)
    if not positive or not negative:
        return None
    return float((rankdata(scores)[labels].sum() - positive * (positive + 1) / 2) / (positive * negative))


def evaluate(rows, break_diagnostics):
    complete = {split: [r for r in rows if r["split"] == split and r["appearance_change"] is not None]
                for split in ("val", "test-dev")}
    normalizers = {}
    for name in METRICS[:3]:
        normal = [r[name] for r in complete["val"] if not r["changed_identity"]]
        normalizers[name] = max(float(np.quantile(normal, 0.95)), 1e-6)
    for r in rows:
        r["geometry"] = max(r["motion_error"] / normalizers["motion_error"], r["size_change"] / normalizers["size_change"])
        r["geometry_appearance"] = (max(r["geometry"], r["appearance_change"] / normalizers["appearance_change"])
                                    if r["appearance_change"] is not None else None)
    summary = {"normalizers_from_val_negatives": normalizers, "nominal_val_fpr": 0.005, "splits": {}}
    thresholds = {name: float(np.quantile([r[name] for r in complete["val"] if not r["changed_identity"]], 0.995,
                                         method="higher")) for name in METRICS}
    summary["thresholds_from_val_negatives"] = thresholds
    for split, candidates in complete.items():
        labels = np.array([r["changed_identity"] for r in candidates], dtype=bool)
        metrics = {}
        for name in METRICS:
            values = np.array([r[name] for r in candidates])
            selected = values > thresholds[name]
            tp, fp = int((selected & labels).sum()), int((selected & ~labels).sum())
            metrics[name] = {"auc": auc(values, labels), "true_positives": tp, "false_positives": fp,
                             "recall": tp / int(labels.sum()) if labels.any() else None,
                             "precision": tp / (tp + fp) if tp + fp else None,
                             "false_positive_rate": fp / int((~labels).sum()) if (~labels).any() else None}
        boundaries = defaultdict(list)
        for r in rows:
            if r["split"] == split and r["changed_identity"]:
                boundaries[r["sequence"], r["track_id"]].append(r)
        cases = []
        for event in break_diagnostics[split]["events"]:
            sequence, target, switch = event["sequence"], event["gt_id"], event["first_new_match"]
            old_bounds = [r for r in boundaries[sequence, event["old_id"]]
                          if r["old_gt"] == target and abs(r["frame"] - switch) <= 6]
            new_bounds = [r for r in boundaries[sequence, event["first_new_id"]]
                          if r["new_gt"] == target and abs(r["frame"] - switch) <= 6]
            cases.append({"sequence": sequence, "gt_id": target, "first_switch_frame": switch,
                          "old_track_to_different_gt": [r["frame"] for r in old_bounds],
                          "other_gt_to_new_track": [r["frame"] for r in new_bounds]})
        summary["splits"][split] = {
            "comparable_boundaries": len(labels), "different_gt": int(labels.sum()),
            "all_labeled_different_gt": sum(r["split"] == split and r["changed_identity"] for r in rows),
            "metrics": metrics, "target_switches": len(cases),
            "target_switches_with_nearby_confirmed_cross_person_boundary": sum(
                bool(r["old_track_to_different_gt"] or r["other_gt_to_new_track"]) for r in cases),
            "target_switch_details": cases,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    sys.path.insert(0, str(args.root / "code"))
    import ultralytics
    if Path(ultralytics.__file__).resolve() != (args.root / "code/ultralytics/__init__.py").resolve():
        raise ValueError("Wrong Ultralytics source")
    args.out.mkdir(parents=True)
    task_args = []
    for split, cache_name, reference_name in (
        ("val", "val_960_aps_person_e20", "val_960_bytetrack_gmc"),
        ("test-dev", "testdev_960_baseline", "testdev_960_bytetrack_gmc"),
    ):
        data = args.root / f"VisDrone2019-MOT-{split}"
        cache = args.root / "results" / cache_name
        reference = args.root / "results" / reference_name / "bytetrack_gmc"
        meta = json.loads((cache / "metrics.json").read_text())
        for seq, spec in meta["sequences"].items():
            task_args.append((args, split, seq, spec["frames"], meta["tracker"]["track_high_thresh"],
                              cache, data, reference))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(probe, *task) for task in task_args]
        rows = [r for future in futures for r in future.result()]
    source = args.root / "results/occlusion_bridge_20261204/break_diagnostics.json"
    result = evaluate(rows, json.loads(source.read_text()))
    with (args.out / "boundaries.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
