"""Run APS-YOLO and the bundled ByteTrack on VisDrone pedestrian sequences."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


GROUPS = {0: "none", 1: "partial", 2: "heavy"}
GT_CLASS = 1


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Directory containing ultralytics/")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path, help="Directory containing sequences/ and annotations/")
    parser.add_argument("--out", required=True, type=Path, help="New directory for this run")
    selected = parser.add_mutually_exclusive_group(required=True)
    selected.add_argument("--sequence", action="append", help="A sequence directory name (repeat to select multiple)")
    selected.add_argument("--all", action="store_true", help="Run all annotated sequences")
    parser.add_argument("--max-frames", type=int, help="Process only this many initial frames per sequence")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0", help="0 for the first GPU or cpu")
    parser.add_argument("--eval-conf", type=float, default=0.10, help="Confidence for detector-only recall/FP")
    parser.add_argument("--video", action="store_true", help="Write a GT / detection / tracking video per sequence")
    args = parser.parse_args()
    if args.imgsz < 32 or args.imgsz % 32:
        parser.error("--imgsz must be a multiple of 32")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if not 0.05 <= args.eval_conf <= 1.0:
        parser.error("--eval-conf must be between 0.05 and 1")
    return args


def load_annotations(path):
    targets, ignored = defaultdict(list), defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.reader(source):
            if not row:
                continue
            frame, identity, x, y, w, h, valid, cls, _, occlusion = map(int, row[:10])
            if w <= 0 or h <= 0:
                continue
            if cls == GT_CLASS and valid == 1 and identity >= 0:
                targets[frame].append((x, y, x + w, y + h, identity, occlusion))
            elif cls in (0, 2) or cls == GT_CLASS:
                ignored[frame].append((x, y, x + w, y + h, cls))
    return targets, ignored


def overlap(a, b, divide_by_a=False):
    # Rows of a and b hold original-image xyxy boxes.
    intersection_size = np.maximum(
        np.minimum(a[:, None, 2:4], b[None, :, 2:4]) -
        np.maximum(a[:, None, 0:2], b[None, :, 0:2]), 0,
    )
    intersection = intersection_size.prod(axis=2)
    area_a = np.maximum(a[:, 2:4] - a[:, 0:2], 0).prod(axis=1)
    denominator = area_a[:, None]
    if not divide_by_a:
        area_b = np.maximum(b[:, 2:4] - b[:, 0:2], 0).prod(axis=1)
        denominator = denominator + area_b[None, :] - intersection
    return intersection / np.maximum(denominator, 1e-9)


def keep_for_evaluation(pred, gt, ignored):
    # Preserve predictions that could match an evaluated pedestrian at IoU .50.
    possible_match = (overlap(pred, gt) >= 0.5).any(axis=1)
    regions = ignored[ignored[:, 4] == 0]
    other_people = ignored[ignored[:, 4] != 0]
    bundled_in_region = (overlap(pred, regions, divide_by_a=True) > 0.5).any(axis=1)
    matches_ignored_person = (overlap(pred, other_people) >= 0.5).any(axis=1)
    return possible_match | ~(bundled_in_region | matches_ignored_person)


def detection_counts(similarity, occlusion):
    eligible = similarity >= 0.5
    # Prioritize the number of matches, then the summed IoU.
    bonus = min(similarity.shape) + 1
    rows, cols = linear_sum_assignment(-np.where(eligible, bonus + similarity, 0))
    matched_rows = rows[eligible[rows, cols]]
    result = Counter(gt=len(occlusion), tp=len(matched_rows), fp=similarity.shape[1] - len(matched_rows))
    for value, label in GROUPS.items():
        result[f"gt_{label}"] = int(np.count_nonzero(occlusion == value))
        result[f"tp_{label}"] = int(np.count_nonzero(occlusion[matched_rows] == value))
    return result


def summarize_detection(counts):
    summary = {}
    for name in ("all", *GROUPS.values()):
        suffix = "" if name == "all" else f"_{name}"
        gt, tp = counts[f"gt{suffix}"], counts[f"tp{suffix}"]
        summary[name] = {"gt": int(gt), "matched": int(tp), "recall_pct": round(100 * tp / gt, 3) if gt else None}
    summary["false_positives"] = int(counts["fp"])
    return summary


def remap_ids(frames):
    unique = sorted({int(identity) for ids in frames for identity in ids})
    mapping = {identity: index for index, identity in enumerate(unique)}
    return [np.array([mapping[int(identity)] for identity in frame], dtype=int) for frame in frames], len(unique)


def trackeval_data(gt_ids, track_ids, similarities):
    gt, gt_count = remap_ids(gt_ids)
    pred, track_count = remap_ids(track_ids)
    return {
        "num_timesteps": len(gt),
        "num_gt_ids": gt_count,
        "num_tracker_ids": track_count,
        "num_gt_dets": sum(map(len, gt)),
        "num_tracker_dets": sum(map(len, pred)),
        "gt_ids": gt,
        "tracker_ids": pred,
        "similarity_scores": similarities,
    }


def summarize_tracking(scores):
    hota, identity, clear = scores
    return {
        "HOTA": round(float(hota["HOTA"].mean()) * 100, 3),
        "DetA": round(float(hota["DetA"].mean()) * 100, 3),
        "AssA": round(float(hota["AssA"].mean()) * 100, 3),
        "IDF1": round(float(identity["IDF1"]) * 100, 3),
        "MOTA": round(float(clear["MOTA"]) * 100, 3),
        "IDSW": int(clear["IDSW"]),
        "FP": int(clear["CLR_FP"]),
        "FN": int(clear["CLR_FN"]),
    }


def overlay(frame, number, title, rows, color, label=None):
    # Maintain original-image box coordinates for scoring and scale only for visualization.
    height, width = frame.shape[:2]
    preview_width = 640
    preview_height = max(2, round(height * preview_width / width / 2) * 2)
    preview = cv2.resize(frame, (preview_width, preview_height), interpolation=cv2.INTER_AREA)
    scale = np.array([preview_width / width, preview_height / height] * 2)
    for row in rows:
        x1, y1, x2, y2 = np.rint(row[:4] * scale).astype(int)
        cv2.rectangle(preview, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        if label is not None:
            name = label(row)
            cv2.putText(preview, name, (max(0, x1), max(13, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38, (10, 10, 10), 3, cv2.LINE_AA)
            cv2.putText(preview, name, (max(0, x1), max(13, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38, color, 1, cv2.LINE_AA)
    banner = np.full((32, preview_width, 3), (25, 25, 25), dtype=np.uint8)
    cv2.putText(banner, f"{title}  |  frame {number}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack((banner, preview))


def run_sequence(args, seq, model, person, tracker, metrics):
    frames = sorted((p for p in (args.data / "sequences" / seq).iterdir()
                     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}), key=lambda p: int(p.stem))
    frames = frames[:args.max_frames]
    if not frames or [int(p.stem) for p in frames] != list(range(1, len(frames) + 1)):
        raise ValueError(f"{seq}: expected contiguous images numbered from frame 1")
    gt_by_frame, ignore_by_frame = load_annotations(args.data / "annotations" / f"{seq}.txt")
    print(f"{seq}: {len(frames)} frames", flush=True)
    detection_counts_total, frame_stats = Counter(), []
    cached, tracked_rows, gt_ids, track_ids, similarities = [], [], [], [], []
    video = None
    try:
        for frame_number, path in enumerate(frames, start=1):
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Unreadable frame: {path}")
            pred = model.predict(
                source=image, device=args.device, imgsz=args.imgsz, conf=0.05, iou=0.70,
                max_det=1000, classes=[person], verbose=False, save=False,
            )[0]
            detections = pred.boxes.cpu().numpy()
            cached.append(detections.data)
            # Call update even on empty frames, so a lost track ages by the real frame count.
            tracks = np.asarray(tracker.update(detections)).reshape(-1, 8)
            for x1, y1, x2, y2, identity, score, _, _ in tracks:
                tracked_rows.append((frame_number, int(identity), float(x1), float(y1), float(x2 - x1),
                                     float(y2 - y1), float(score), GT_CLASS, -1, -1))
            gt = np.asarray(gt_by_frame[frame_number], dtype=float).reshape(-1, 6)
            ignored = np.asarray(ignore_by_frame[frame_number], dtype=float).reshape(-1, 5)
            visible_dets = detections.data[detections.conf >= args.eval_conf]
            det_eval = visible_dets[keep_for_evaluation(visible_dets, gt, ignored)]
            count = detection_counts(overlap(gt, det_eval), gt[:, 5])
            detection_counts_total.update(count)
            frame_stats.append({"frame": frame_number, **count})
            track_eval = tracks[keep_for_evaluation(tracks, gt, ignored)]
            gt_ids.append(gt[:, 4].astype(int))
            track_ids.append(track_eval[:, 4].astype(int))
            similarities.append(overlap(gt, track_eval))
            if len(np.unique(track_ids[-1])) != len(track_ids[-1]):
                raise ValueError(f"{seq} frame {frame_number}: duplicate predicted track IDs")
            if args.video:
                panels = (
                    overlay(image, frame_number, "GT pedestrian", gt, (70, 235, 80), lambda r: str(int(r[4]))),
                    overlay(image, frame_number, f"APS-YOLO conf >= {args.eval_conf:.2f}",
                            visible_dets, (0, 215, 255), lambda r: f"{r[4]:.2f}"),
                    overlay(image, frame_number, "ByteTrack", tracks, (255, 195, 60), lambda r: str(int(r[4]))),
                )
                view = np.hstack(panels)
                if video is None:
                    video = cv2.VideoWriter(str(args.out / f"{seq}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                            30, (view.shape[1], view.shape[0]))
                    if not video.isOpened():
                        raise RuntimeError("OpenCV could not open the MP4 writer. Retry in a new output folder without --video.")
                video.write(view)
            if frame_number in (1, len(frames)) or frame_number % 50 == 0:
                print(f"  {frame_number}/{len(frames)}  boxes={len(detections)}  tracks={len(tracks)}", flush=True)
    finally:
        if video is not None:
            video.release()

    counts = np.array([len(rows) for rows in cached])
    np.savez_compressed(args.out / f"{seq}.detections.npz", boxes=np.concatenate(cached, axis=0),
                        frame_offsets=np.concatenate(([0], counts.cumsum())))
    with (args.out / f"{seq}.tracks.txt").open("w", encoding="utf-8", newline="") as target:
        csv.writer(target).writerows(tracked_rows)
    with (args.out / f"{seq}.frames.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(frame_stats[0]))
        writer.writeheader()
        writer.writerows(frame_stats)

    data = trackeval_data(gt_ids, track_ids, similarities)
    scores = [metric.eval_sequence(data) for metric in metrics]
    return detection_counts_total, scores, len(frames)


def main():
    args = parse_args()
    args.repo, args.weights, args.data, args.out = [
        path.expanduser().resolve() for path in (args.repo, args.weights, args.data, args.out)
    ]
    for path in (args.repo / "ultralytics" / "__init__.py", args.weights):
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in (args.data / "sequences", args.data / "annotations"):
        if not path.is_dir():
            raise FileNotFoundError(path)
    if args.out.exists():
        raise FileExistsError(f"Choose a new --out directory: {args.out}")
    sequences = sorted(p.stem for p in (args.data / "annotations").glob("*.txt")) if args.all else args.sequence
    if not sequences:
        raise ValueError("No annotations found")
    if len(set(sequences)) != len(sequences):
        raise ValueError("Sequence names must be distinct")
    for seq in sequences:
        if not (args.data / "annotations" / f"{seq}.txt").is_file() or not (args.data / "sequences" / seq).is_dir():
            raise FileNotFoundError(f"Missing images or annotations for {seq}")

    sys.path.insert(0, str(args.repo))
    import torch
    import ultralytics
    from trackeval.metrics import CLEAR, HOTA, Identity
    from ultralytics import YOLO
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace, YAML

    source = Path(ultralytics.__file__).resolve()
    if source != args.repo / "ultralytics" / "__init__.py":
        raise RuntimeError(f"Wrong Ultralytics imported: {source}")
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    config_path = args.repo / "ultralytics" / "cfg" / "trackers" / "bytetrack.yaml"
    config = YAML.load(config_path)
    if config["track_low_thresh"] < 0.05:
        raise ValueError("The cache confidence of 0.05 is higher than track_low_thresh")
    model = YOLO(str(args.weights))
    person = next((cid for cid, name in model.names.items() if name == "person"), None)
    if person is None:
        raise ValueError(f"The detector has no person class: {model.names}")
    print(f"Ultralytics: {source}\nWeights: {args.weights}\nModel person ID: {person}, VisDrone pedestrian ID: {GT_CLASS}",
          flush=True)

    args.out.mkdir(parents=True)
    metrics = [HOTA(), Identity({"PRINT_CONFIG": False}), CLEAR({"PRINT_CONFIG": False})]
    result = {
        "protocol": "VisDrone pedestrian-only local evaluation using TrackEval metrics",
        "ignore_policy": "Keep possible pedestrian matches (IoU >= .50); otherwise ignore regions with prediction IoA > .50 and class-2 people or invalid pedestrian annotations at IoU >= .50.",
        "weights": str(args.weights),
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "dataset": str(args.data),
        "model_person_id": int(person),
        "gt_class_id": GT_CLASS,
        "detector": {"imgsz": args.imgsz, "device": args.device, "cache_conf": 0.05, "eval_conf": args.eval_conf,
                     "match_iou": 0.5, "nms_iou": 0.70, "max_det": 1000},
        "tracker": {"implementation": str(source.parent / "trackers" / "byte_tracker.py"), "frame_rate_arg": 30, **config},
        "versions": {"ultralytics": ultralytics.__version__, "torch": torch.__version__, "trackeval": version("trackeval")},
        "sequences": {},
    }
    detector_totals = Counter()
    by_metric = [{} for _ in metrics]
    for seq in sequences:
        tracker = BYTETracker(args=IterableSimpleNamespace(**config), frame_rate=30)
        counts, scores, frame_count = run_sequence(args, seq, model, person, tracker, metrics)
        detector_totals.update(counts)
        for collection, score in zip(by_metric, scores):
            collection[seq] = score
        result["sequences"][seq] = {"frames": frame_count, "detection": summarize_detection(counts),
                                    "tracking": summarize_tracking(scores)}
    combined = [metric.combine_sequences(values) for metric, values in zip(metrics, by_metric)]
    result["combined"] = {"frames": sum(entry["frames"] for entry in result["sequences"].values()),
                          "detection": summarize_detection(detector_totals), "tracking": summarize_tracking(combined)}
    (args.out / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["combined"], indent=2), flush=True)
    print(f"Saved: {args.out}", flush=True)


if __name__ == "__main__":
    main()
