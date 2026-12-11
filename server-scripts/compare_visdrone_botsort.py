"""Compare motion compensation variants on an existing VisDrone detection cache."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from sweep_visdrone_bytetrack import evaluate_sequence, summarize, with_short_gap_recovery


class TrackerWithFrames:
    """Supply original images to the tracker's camera motion compensation."""

    def __init__(self, tracker, frames, translation_only=False):
        self.tracker = tracker
        self.frames = iter(frames)
        self.motion = tracker.gmc.apply
        self.non_identity_warps = 0
        self.motion_errors = 0
        self.translation_only = translation_only
        tracker.gmc.apply = self.measure_motion

    def measure_motion(self, image, detections):
        try:
            warp = np.asarray(self.motion(image, detections), dtype=float)
        except (TypeError, ValueError, RuntimeError, cv2.error):
            self.motion_errors += 1
            raise
        if warp.shape != (2, 3) or not np.isfinite(warp).all():
            self.motion_errors += 1
            return np.eye(2, 3)
        if self.translation_only:
            # XYAH stores aspect and height together, so only shift the image-plane center.
            warp = np.column_stack((np.eye(2), warp[:, 2]))
        if not np.allclose(warp, np.eye(2, 3)):
            self.non_identity_warps += 1
        return warp

    def update(self, boxes):
        path = next(self.frames)
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unreadable frame: {path}")
        if image.shape[:2] != boxes.orig_shape:
            raise ValueError(f"Unexpected frame size: {path}")
        return self.tracker.update(boxes, img=image)


def load_sequence(dataset, cache_dir, name, frame_count):
    directory = dataset / "sequences" / name
    paths = sorted(
        (p for p in directory.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}),
        key=lambda p: int(p.stem),
    )[:frame_count]
    if [int(p.stem) for p in paths] != list(range(1, frame_count + 1)):
        raise ValueError(f"Expected consecutive frames numbered from 1: {directory}")
    image = cv2.imdecode(np.fromfile(paths[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable frame: {paths[0]}")
    with np.load(cache_dir / f"{name}.detections.npz", allow_pickle=False) as cache:
        boxes, offsets = cache["boxes"], cache["frame_offsets"]
    if (boxes.ndim != 2 or boxes.shape[1] != 6 or len(offsets) != frame_count + 1
            or offsets[0] != 0 or offsets[-1] != len(boxes) or np.any(np.diff(offsets) < 0)):
        raise ValueError(f"Invalid detection cache: {name}")
    return paths, image.shape[:2], boxes, offsets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Original VisDrone directory")
    parser.add_argument("--cache", type=Path, required=True, help="Baseline output and detection caches")
    parser.add_argument("--h3", type=Path, required=True, help="Existing recovery comparison directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bytetrack-translation", action="store_true",
                        help="Measure translation-only GMC in ByteTrack and h3 instead of the BoT-SORT comparison")
    args = parser.parse_args()
    repo = args.repo.resolve()
    source = repo / "ultralytics" / "__init__.py"
    if not source.is_file():
        raise FileNotFoundError(source)
    if args.out.exists():
        raise FileExistsError(f"Choose a new --out directory: {args.out}")
    baseline = json.loads((args.cache / "metrics.json").read_text(encoding="utf-8"))
    h3 = json.loads((args.h3 / "metrics.json").read_text(encoding="utf-8"))
    if args.data.resolve() != Path(baseline["dataset"]).resolve():
        raise ValueError("The dataset must match the detection cache report")
    baseline_scores = baseline["combined"]["tracking"]
    for sequence, row in baseline["sequences"].items():
        cached_scores = h3["baseline"]["sequences"][sequence]
        if any(value != cached_scores[key] for key, value in row["tracking"].items()):
            raise ValueError(f"The recovery comparison used a different baseline for {sequence}")
    h3_run = h3["short_lost_recovery"]

    sys.path.insert(0, str(repo))
    import ultralytics
    from trackeval.metrics import CLEAR, HOTA, Identity
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.basetrack import TrackState
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.utils.gmc import GMC
    from ultralytics.utils import IterableSimpleNamespace, YAML

    if Path(ultralytics.__file__).resolve() != source:
        raise RuntimeError(f"Wrong Ultralytics imported: {ultralytics.__file__}")
    shared = {key: value for key, value in baseline["tracker"].items()
              if key not in ("implementation", "frame_rate_arg", "tracker_type")}
    metrics = [HOTA(), Identity({"PRINT_CONFIG": False}), CLEAR({"PRINT_CONFIG": False})]

    if args.bytetrack_translation:
        config = shared | {"tracker_type": "bytetrack"}
        rule = h3_run["recovery_rule"]
        recovery_tracker = with_short_gap_recovery(
            BYTETracker, TrackState.Lost, rule["max_normalized_center_distance"],
            rule["min_observations_in_previous_segment"],
        )
        variants = {"bytetrack_gmc": "sparseOptFlow", "h3_gmc": "sparseOptFlow"}
        tracker_classes = {"bytetrack_gmc": BYTETracker, "h3_gmc": recovery_tracker}
    else:
        config = YAML.load(repo / "ultralytics" / "cfg" / "trackers" / "botsort.yaml")
        config.update(shared)
        config["with_reid"] = False
        variants = {"botsort_no_gmc": "none", "botsort_gmc": "sparseOptFlow"}
        tracker_classes = {key: BOTSORT for key in variants}
    scores_by_variant = {key: [{} for _ in metrics] for key in variants}
    report = {
        "dataset": str(args.data.resolve()),
        "cache": str(args.cache.resolve()),
        "detector": baseline["detector"],
        "weights_sha256": baseline["weights_sha256"],
        "baseline": {"combined": baseline_scores | {"MOTP": h3["baseline"]["combined"]["MOTP"]},
                     "source": str(args.cache.resolve())},
        "h3": h3_run,
    }
    for key, gmc_method in variants.items():
        (args.out / key).mkdir(parents=True)
        report[key] = {"tracker": config | {"gmc_method": gmc_method}, "sequences": {}}
        if args.bytetrack_translation:
            report[key]["camera_transform"] = "translation_only"
            if key == "h3_gmc":
                report[key]["recovery_rule"] = {field: value for field, value in rule.items() if field != "edges_by_sequence"}
    for name, row in baseline["sequences"].items():
        paths, shape, boxes, offsets = load_sequence(args.data, args.cache, name, row["frames"])
        annotations = args.data / "annotations" / f"{name}.txt"
        print(f"{name}: {row['frames']} frames", flush=True)
        for key, gmc_method in variants.items():
            tracker = tracker_classes[key](IterableSimpleNamespace(**report[key]["tracker"]),
                                           frame_rate=baseline["tracker"]["frame_rate_arg"])
            if args.bytetrack_translation:
                tracker.gmc = GMC(method=gmc_method)
            if gmc_method != "none":
                tracker = TrackerWithFrames(tracker, paths, translation_only=args.bytetrack_translation)
            scores = evaluate_sequence(
                boxes, offsets, shape, annotations, tracker, Boxes, metrics,
                tracks_path=args.out / key / f"{name}.tracks.txt",
            )
            for pooled, score in zip(scores_by_variant[key], scores):
                pooled[name] = score
            result = summarize(scores)
            if gmc_method != "none":
                result.update(non_identity_warps=tracker.non_identity_warps, motion_errors=tracker.motion_errors)
            if key == "h3_gmc":
                result["recovery_edges"] = tracker.tracker.recovery_edges
            report[key]["sequences"][name] = result
    for key in variants:
        report[key]["combined"] = summarize(
            [metric.combine_sequences(values) for metric, values in zip(metrics, scores_by_variant[key])]
        )
    for key, gmc_method in variants.items():
        if gmc_method != "none":
            report[key]["motion"] = {
                field: sum(row[field] for row in report[key]["sequences"].values())
                for field in ("non_identity_warps", "motion_errors")
            }
    out = args.out / "metrics.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("setting            MOTA   MOTP   HOTA   IDF1   IDSW     FP     FN")
    for key in ("baseline", "h3", *variants):
        row = report[key]["combined"]
        print(f"{key:16} {row['MOTA']:6.2f} {row['MOTP']:6.2f} {row['HOTA']:6.2f} {row['IDF1']:6.2f} "
              f"{row['IDSW']:6d} {row['FP']:6d} {row['FN']:6d}")
    for key, gmc_method in variants.items():
        if gmc_method != "none":
            print(f"GMC {key}", json.dumps(report[key]["motion"]))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
