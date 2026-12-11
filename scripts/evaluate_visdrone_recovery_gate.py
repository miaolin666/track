"""Compare learned H3 gates with GMC and existing recovery controls."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from compare_visdrone_botsort import TrackerWithFrames, load_sequence
from sweep_visdrone_bytetrack import (
    RECOVERY_CONTEXT_FEATURES, RECOVERY_FEATURES, evaluate_sequence, summarize, with_short_gap_recovery,
)


METRICS = ("MOTA", "HOTA", "AssA", "IDF1", "IDSW", "FP", "FN")


class RecordedMotion:
    def __init__(self, tracker, warps):
        self.tracker = tracker
        self.image = np.empty((1, 1, 3), dtype=np.uint8)
        tracker.gmc = SimpleNamespace(apply=lambda image, detections: warps[tracker.frame_id - 1])

    def update(self, boxes):
        return self.tracker.update(boxes, img=self.image)


def with_gate(recovery_tracker, gate, *, feature_order=RECOVERY_FEATURES):
    scale = np.asarray(gate["scale"], dtype=float)
    mean = np.asarray(gate["mean"], dtype=float)
    weights = np.asarray(gate["weights"], dtype=float)
    if not (scale.shape == mean.shape == weights.shape == (len(feature_order),)):
        raise ValueError("Unexpected recovery gate feature dimensions")
    if not np.isfinite(np.concatenate((scale, mean, weights))).all() or (scale <= 0).any():
        raise ValueError("Invalid recovery gate normalization")
    coeff = weights / scale
    threshold = gate["threshold"] - gate["intercept"] + float(mean @ coeff)
    if not np.isfinite(threshold):
        raise ValueError("Invalid recovery gate threshold")

    class GatedTracker(recovery_tracker):
        rejected_recovery_edges = 0

        def allow_recovery(self, track, detection, features):
            decision = float(np.asarray(features) @ coeff) >= threshold
            self.rejected_recovery_edges += int(not decision)
            return decision

    return GatedTracker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "data", "cache", "h3", "models", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--context-models", type=Path, help="Add both context-augmented gates to the same evaluation")
    args = parser.parse_args()
    cache = json.loads((args.cache / "metrics.json").read_text(encoding="utf-8"))
    if Path(cache["dataset"]).resolve() != args.data.resolve():
        parser.error("--data must match the detection cache")
    weights = json.loads(args.models.read_text(encoding="utf-8"))
    if tuple(weights["feature_order"]) != RECOVERY_FEATURES:
        parser.error("The model feature order does not match the tracker")
    context_order = RECOVERY_FEATURES + RECOVERY_CONTEXT_FEATURES
    context_weights = None
    if args.context_models is not None:
        context_weights = json.loads(args.context_models.read_text(encoding="utf-8"))
        if tuple(context_weights["feature_order"]) != context_order:
            parser.error("The context model feature order does not match the tracker")
        if any(context_weights[key] != weights[key] for key in ("split", "threshold_calibration")):
            parser.error("Both model bundles must use the same split and threshold calibration")
    shared = {key: value for key, value in cache["tracker"].items() if key not in ("implementation", "frame_rate_arg")}
    rule = json.loads((args.h3 / "metrics.json").read_text(encoding="utf-8"))["short_lost_recovery"]["recovery_rule"]
    config = SimpleNamespace(**shared)
    frame_rate = cache["tracker"]["frame_rate_arg"]

    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    import ultralytics
    from trackeval.metrics import CLEAR, HOTA, Identity
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.basetrack import TrackState
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.utils.gmc import GMC

    if Path(ultralytics.__file__).resolve() != repo / "ultralytics" / "__init__.py":
        raise RuntimeError("Loaded a different Ultralytics project")

    center_limit = rule["max_normalized_center_distance"]
    min_history = rule["min_observations_in_previous_segment"]
    h3 = with_short_gap_recovery(BYTETracker, TrackState.Lost, center_limit, min_history)
    variants = {
        "bytetrack_gmc": BYTETracker,
        "h3_gmc": h3,
        "h3_gmc_age5": with_short_gap_recovery(BYTETracker, TrackState.Lost, center_limit, min_history,
                                               max_lost_age=5),
        **{name: with_gate(h3, weights["models"][name]) for name in ("frame_supervision", "future_supervision")},
    }
    if context_weights is not None:
        context_h3 = with_short_gap_recovery(BYTETracker, TrackState.Lost, center_limit, min_history, context=True)
        for name in ("frame_supervision", "future_supervision"):
            variants[f"context_{name}"] = with_gate(context_h3, context_weights["models"][name],
                                                      feature_order=context_order)
    args.out.mkdir(parents=True)
    for name in variants:
        (args.out / name).mkdir()
    metrics = [HOTA(), Identity({"PRINT_CONFIG": False}), CLEAR({"PRINT_CONFIG": False})]
    totals = {name: [{} for _ in metrics] for name in variants}
    report = {
        "dataset": str(args.data.resolve()), "cache": str(args.cache.resolve()),
        "weights_sha256": cache["weights_sha256"], "detector": cache["detector"],
        "tracker": cache["tracker"], "gate_file": str(args.models.resolve()),
        "camera_transform": "translation_only_shared_replay",
        "recovery_rule": rule, "variants": {name: {"sequences": {}} for name in variants},
    }
    if args.context_models is not None:
        report["context_gate_file"] = str(args.context_models.resolve())
    for seq, row in cache["sequences"].items():
        paths, shape, boxes, offsets = load_sequence(args.data, args.cache, seq, row["frames"])
        annotation_file = args.data / "annotations" / f"{seq}.txt"
        warps = []
        print(f"{seq}: {row['frames']} frames", flush=True)
        for name, tracker_class in variants.items():
            core = tracker_class(config, frame_rate=frame_rate)
            if name == "bytetrack_gmc":
                core.gmc = GMC(method="sparseOptFlow")
                tracker = TrackerWithFrames(core, paths, translation_only=True)
                calculate_warp = core.gmc.apply

                def record(image, detections):
                    warp = calculate_warp(image, detections)
                    warps.append(warp.copy())
                    return warp

                core.gmc.apply = record
            else:
                tracker = RecordedMotion(core, warps)
            results = evaluate_sequence(
                boxes, offsets, shape, annotation_file, tracker, Boxes, metrics,
                tracks_path=args.out / name / f"{seq}.tracks.txt",
            )
            if name == "bytetrack_gmc" and (len(warps) != row["frames"] or tracker.motion_errors):
                raise ValueError(f"Failed to record camera motion for {seq}")
            scores = summarize(results)
            scores["recovery_accepted"] = getattr(core, "recovery_edges", 0)
            scores["recovery_rejected"] = getattr(core, "rejected_recovery_edges", 0)
            report["variants"][name]["sequences"][seq] = scores
            for group, result in zip(totals[name], results):
                group[seq] = result

    for name, entry in report["variants"].items():
        entry["combined"] = summarize(
            [metric.combine_sequences(group) for metric, group in zip(metrics, totals[name])]
        )
        for key in ("recovery_accepted", "recovery_rejected"):
            entry["combined"][key] = sum(row[key] for row in entry["sequences"].values())
        print(name, " ".join(f"{key}={entry['combined'][key]}" for key in METRICS), flush=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
