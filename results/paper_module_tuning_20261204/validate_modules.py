"""Factorial ablation of three published association cues in ByteTrack."""

import argparse
from collections import Counter, deque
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
from validate_motion import verify_reference
from validate_residual_gate import TrackerWithSavedWarps, make_metrics, write_csv


VARIANTS = ("gmc", "A", "B", "C", "AB", "AC", "BC", "ABC")
SETTINGS = {"ocm_delta_t": 3, "ocm_weight": 0.2, "buffer": 0.10, "lost_buffer": None}


def buffer_boxes(boxes, scale):
    margin = scale * (boxes[:, 2:] - boxes[:, :2])
    return np.column_stack((boxes[:, :2] - margin, boxes[:, 2:] + margin))


def height_factor(predicted, detected):
    top = np.maximum(predicted[:, None, 1], detected[None, :, 1])
    bottom = np.minimum(predicted[:, None, 3], detected[None, :, 3])
    span = np.maximum(predicted[:, None, 3], detected[None, :, 3]) - np.minimum(
        predicted[:, None, 1], detected[None, :, 1])
    return np.maximum(bottom - top, 0.0) / np.maximum(span, 1e-6)


def previous_center(history, frame, delta):
    samples = dict(history)
    for lag in range(delta, 0, -1):
        if frame - lag in samples:
            return samples[frame - lag]
    return history[-1][1]


def ocm_bonus(tracks, detection_centers, detection_scores, frame, shift, delta, weight):
    bonus = np.zeros((len(tracks), len(detection_centers)), dtype=np.float32)
    eligible = [i for i, track in enumerate(tracks) if track.velocity_direction is not None]
    if not eligible:
        return bonus
    anchors = np.asarray([previous_center(tracks[i].observations, frame, delta) for i in eligible])
    velocity = np.asarray([tracks[i].velocity_direction for i in eligible])
    vectors = detection_centers[None, :, :] - shift - anchors[:, None, :]
    norm = np.linalg.norm(vectors, axis=2)
    direction = vectors / np.maximum(norm[:, :, None], 1e-6)
    cosine = np.einsum("rci,ri->rc", direction, velocity)
    agreement = 0.5 - np.arccos(np.clip(cosine, -1, 1)) / np.pi
    bonus[eligible] = weight * agreement * detection_scores[None, :]
    return bonus


def tracker_class(base, strack, matching, lost_state):
    class DirectionTrack(strack):
        def observe(self, frame, detection):
            box = detection._tlwh
            center = box[:2] + box[2:] * 0.5 - self.owner.camera_shift
            if self.observations:
                delta = self.owner.settings["ocm_delta_t"]
                motion = center - previous_center(self.observations, frame, delta)
                norm = np.linalg.norm(motion)
                self.velocity_direction = motion / norm if norm > 1e-6 else None
            self.observations.append((frame, center))

        def activate(self, kalman_filter, frame_id):
            super().activate(kalman_filter, frame_id)
            self.observe(frame_id, self)

        def update(self, new_track, frame_id):
            super().update(new_track, frame_id)
            self.observe(frame_id, new_track)

        def re_activate(self, new_track, frame_id, new_id=False):
            super().re_activate(new_track, frame_id, new_id)
            self.observe(frame_id, new_track)

    class ModuleTracker(base):
        def __init__(self, args, frame_rate, variant, settings):
            super().__init__(args, frame_rate)
            self.use_direction = "A" in variant
            self.use_buffer = "B" in variant
            self.use_height = "C" in variant
            self.settings = settings
            self.camera_shift = np.zeros(2, dtype=float)
            self.association_counts = Counter()

        def init_track(self, results, img=None):
            if not self.use_direction:
                return super().init_track(results, img)
            tracks = []
            for i, (xywh, score, cls) in enumerate(zip(results.xywh, results.conf, results.cls)):
                track = DirectionTrack(np.append(xywh, i), score, cls)
                track.owner = self
                track.observations = deque(maxlen=6)
                track.velocity_direction = None
                tracks.append(track)
            return tracks

        def update(self, results, img=None, feats=None):
            self.first_association = True
            return super().update(results, img, feats)

        def geometric_similarity(self, trk_boxes, det_boxes, buffer):
            if self.use_buffer:
                trk_boxes, det_boxes = buffer_boxes(trk_boxes, buffer), buffer_boxes(det_boxes, buffer)
            similarity = 1 - matching.iou_distance(list(trk_boxes), list(det_boxes))
            if self.use_height:
                similarity *= height_factor(trk_boxes, det_boxes)
            return similarity

        def get_dists(self, tracks, detections):
            original = super().get_dists(tracks, detections)
            if not self.first_association:
                return original
            self.first_association = False
            if not original.size or not (self.use_direction or self.use_buffer or self.use_height):
                return original
            det_boxes = np.asarray([d.xyxy for d in detections])
            if self.use_buffer or self.use_height:
                trk_boxes = np.asarray([t.xyxy for t in tracks])
                scale = self.settings["buffer"]
                lost_scale = self.settings["lost_buffer"]
                if self.use_buffer and lost_scale is not None and lost_scale != scale:
                    lost = np.array([t.state == lost_state for t in tracks])
                    similarity = np.empty_like(original)
                    for rows, buffer in ((~lost, scale), (lost, lost_scale)):
                        if rows.any():
                            similarity[rows] = self.geometric_similarity(trk_boxes[rows], det_boxes, buffer)
                else:
                    similarity = self.geometric_similarity(trk_boxes, det_boxes, scale)
                distance = 1 - similarity
                if self.args.fuse_score:
                    distance = matching.fuse_score(distance, detections)
            else:
                distance = original
            gate = self.args.match_thresh
            admissible = distance <= gate
            baseline_allowed = original <= gate
            self.association_counts["added_geometric_edges"] += int((admissible & ~baseline_allowed).sum())
            self.association_counts["removed_geometric_edges"] += int((~admissible & baseline_allowed).sum())
            if self.use_direction and admissible.any():
                angle_boxes = buffer_boxes(det_boxes, self.settings["buffer"]) if self.use_buffer else det_boxes
                centers = (angle_boxes[:, :2] + angle_boxes[:, 2:]) / 2
                scores = np.asarray([d.score for d in detections])
                bonus = ocm_bonus(tracks, centers, scores, self.frame_id, self.camera_shift,
                                  self.settings["ocm_delta_t"], self.settings["ocm_weight"])
                upper = np.nextafter(np.float32(gate), np.float32(0))
                refined = np.clip(distance - bonus, 0, upper)
                self.association_counts["direction_changed_edges"] += int((admissible & (bonus != 0)).sum())
                distance = np.where(admissible, refined, distance)
            return distance

    return ModuleTracker


def replay(args, sequence, count, meta):
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.basetrack import TrackState
    from ultralytics.trackers.byte_tracker import BYTETracker, STrack
    from ultralytics.trackers.utils import matching
    from ultralytics.trackers.utils.gmc import GMC

    cv2.setNumThreads(1)
    frames, shape, boxes, offsets = load_sequence(args.data, args.cache, sequence, count)
    annotation = args.data / "annotations" / f"{sequence}.txt"
    reference = args.reference / f"{sequence}.tracks.txt"
    cache = args.cache / f"{sequence}.detections.npz"
    config = SimpleNamespace(**{k: v for k, v in meta["tracker"].items()
                               if k not in ("implementation", "frame_rate_arg")})
    frame_rate = meta["tracker"]["frame_rate_arg"]
    score_settings = SimpleNamespace(min_occlusion=2, before=3, after=5)
    cls = tracker_class(BYTETracker, STrack, matching, TrackState.Lost)
    warps = []
    results = {}
    events = {}
    for name in args.variants:
        profile = args.profiles[name]
        core = cls(config, frame_rate, profile["modules"], profile["settings"])
        if name == "gmc":
            core.gmc = GMC(method="sparseOptFlow")
            wrapper = TrackerWithFrames(core, frames, translation_only=True)
            measured = core.gmc.apply

            def capture(image, detections):
                warp = measured(image, detections)
                warps.append(warp.copy())
                return warp

            core.gmc.apply = capture
        else:
            wrapper = TrackerWithSavedWarps(core, warps)
            applied = core.gmc.apply

            def advance(img, det):
                warp = applied(img, det)
                core.camera_shift += warp[:, 2]
                return warp

            core.gmc.apply = advance
        path = args.out / name / f"{sequence}.tracks.txt"
        metrics = evaluate_sequence(boxes, offsets, shape, annotation, wrapper, Boxes, make_metrics(), tracks_path=path)
        if name == "gmc":
            if len(warps) != count or wrapper.motion_errors:
                raise RuntimeError(f"Missing camera compensation in {sequence}")
            verify_reference(path, reference, count)
        cases = find_events(sequence, count, annotation, cache, path, score_settings,
                            meta["detector"]["eval_conf"], config.track_high_thresh, config.track_low_thresh)
        if name == "gmc":
            events = {(row["gt_id"], row["occlusion_start"]): row for row in cases}
        for row in cases:
            key = row["gt_id"], row["occlusion_start"]
            events[key][f"{name}_outcome"] = row["outcome"]
        results[name] = metrics, dict(core.association_counts)
    print(f"{sequence}: {count} frames, {len(events)} events, baseline reproduced", flush=True)
    return sequence, results, list(events.values())


def report(args, meta, finished):
    metrics = make_metrics()
    events = [row for _, _, video_events in finished for row in video_events]
    if events:
        write_csv(args.out / "events.csv", events)
    supported = [row for row in events if row["detector_supported"]]
    report = {"dataset": meta["dataset"], "tracker": meta["tracker"], "weights_sha256": meta["weights_sha256"],
              "settings": args.settings, "profiles": args.profiles,
              "supported_events": len(supported), "variants": {}}
    for name in args.variants:
        scores = [{seq: results[name][0][i] for seq, results, _ in finished} for i in range(len(metrics))]
        combined = summarize([metric.combine_sequences(s) for metric, s in zip(metrics, scores)])
        per_sequence = {}
        edge_counts = Counter()
        outcome = f"{name}_outcome"
        for seq, results, _ in finished:
            per_sequence[seq] = summarize(results[name][0]) | {"same_frame_edge_changes": results[name][1]}
            edge_counts.update(results[name][1])
        event_outcomes = Counter(r[outcome] for r in supported)
        report["variants"][name] = {
            "combined": combined, "per_sequence": per_sequence, "same_frame_edge_changes": dict(edge_counts),
            "supported_event_outcomes": dict(event_outcomes),
            "new_same_id": sum(r["gmc_outcome"] != "same_id" and r[outcome] == "same_id" for r in supported),
            "lost_same_id": sum(r["gmc_outcome"] == "same_id" and r[outcome] != "same_id" for r in supported),
        }
        print(name, {k: combined[k] for k in ("HOTA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN")},
              "same_id", event_outcomes["same_id"], dict(edge_counts), flush=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("repo", "data", "cache", "reference", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--sequences", nargs="+")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--buffer", type=float, default=SETTINGS["buffer"])
    parser.add_argument("--ocm-weight", type=float, default=SETTINGS["ocm_weight"])
    parser.add_argument("--profiles", type=Path, help="Ordered JSON object with named module and parameter overrides")
    args = parser.parse_args()
    if not args.variants or args.variants[0] != "gmc" or len(set(args.variants)) != len(args.variants):
        parser.error("Variants must start with gmc and be unique")
    if not (0 <= args.buffer <= 1 and 0 <= args.ocm_weight <= 1):
        parser.error("Buffer and OCM weight must be within [0, 1]")
    args.settings = SETTINGS | {"buffer": args.buffer, "ocm_weight": args.ocm_weight}
    if args.profiles is None:
        configurations = {name: {"modules": name} for name in args.variants}
    else:
        configurations = json.loads(args.profiles.read_text(encoding="utf-8"))
        if not configurations or next(iter(configurations)) != "gmc" or configurations["gmc"] != {"modules": "gmc"}:
            parser.error("Profiles must start with an unchanged gmc")
        args.variants = tuple(configurations)
    profiles = {}
    for name, configuration in configurations.items():
        if not name.replace("_", "").isalnum() or configuration["modules"] not in VARIANTS:
            parser.error(f"Invalid profile: {name}")
        tuning = configuration.get("settings", {})
        if set(tuning) - {"buffer", "lost_buffer", "ocm_weight"}:
            parser.error(f"Unknown setting in profile: {name}")
        if any((key != "lost_buffer" or value is not None) and (value is None or not 0 <= value <= 1)
               for key, value in tuning.items()):
            parser.error(f"Profile setting out of range: {name}")
        profiles[name] = {"modules": configuration["modules"], "settings": args.settings | tuning}
    args.profiles = profiles
    meta = json.loads((args.cache / "metrics.json").read_text())
    if args.data.resolve() != Path(meta["dataset"]).resolve():
        parser.error("Dataset differs from the detector cache")
    sys.path.insert(0, str(args.repo.resolve()))
    import ultralytics
    if Path(ultralytics.__file__).resolve() != args.repo.resolve() / "ultralytics/__init__.py":
        raise ValueError("Wrong Ultralytics source")
    args.out.mkdir(parents=True)
    for name in args.variants:
        (args.out / name).mkdir()
    sequences = args.sequences or list(meta["sequences"])
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(replay, args, seq, meta["sequences"][seq]["frames"], meta) for seq in sequences]
        report(args, meta, [future.result() for future in futures])


if __name__ == "__main__":
    main()
