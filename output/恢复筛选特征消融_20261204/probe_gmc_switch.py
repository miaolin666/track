"""Record the old track state at previously identified validation ID switches."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from compare_visdrone_botsort import TrackerWithFrames, load_sequence
from replay_visdrone_recovery import match_reference

study = Path(__file__).resolve().parents[1]
root = Path("/root/autodl-tmp")
repo = root / "code"
sys.path.insert(0, str(repo))
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.trackers.utils.gmc import GMC

data = root / "VisDrone2019-MOT-val"
cache = root / "results/val_960_aps_person_e20"
reference = root / "results/val_960_bytetrack_gmc/bytetrack_gmc"
meta = json.loads((cache / "metrics.json").read_text())
diagnostic = json.loads((study / "gmc_switch_diagnosis/summary.json").read_text())
events = defaultdict(lambda: defaultdict(list))
for case in diagnostic["id_switch_diagnosis"]["cases"]:
    events[case["sequence"]][case["after_track_frame"]].append(case)

class ProbedByteTrack(BYTETracker):
    watched = False
    first = None

    def get_dists(self, tracks, detections):
        costs = super().get_dists(tracks, detections)
        if self.watched and self.first is None:
            self.first = ({track.track_id: i for i, track in enumerate(tracks)}, costs.copy())
        return costs

config = SimpleNamespace(**{k: v for k, v in meta["tracker"].items()
                           if k not in ("implementation", "frame_rate_arg")})
rows = []
for seq, requested in events.items():
    paths, shape, boxes, offsets = load_sequence(data, cache, seq, meta["sequences"][seq]["frames"])
    tracker = ProbedByteTrack(config, frame_rate=meta["tracker"]["frame_rate_arg"])
    tracker.gmc = GMC(method="sparseOptFlow")
    wrapper = TrackerWithFrames(tracker, paths, translation_only=True)
    outputs = []
    for frame, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:]), 1):
        tracker.watched = frame in requested
        tracker.first = None
        status = {}
        if tracker.watched:
            for label, pool in (("removed", tracker.removed_stracks), ("lost", tracker.lost_stracks),
                                ("tracked", tracker.tracked_stracks)):
                status.update({track.track_id: (label, frame - track.end_frame) for track in pool})
        output = np.asarray(wrapper.update(Boxes(boxes[start:stop], shape))).reshape(-1, 8)
        outputs.append(output)
        for case in requested.get(frame, ()):
            old_id, new_id = case["before_track_id"], case["after_track_id"]
            location, age = status.get(old_id, ("not_in_state_lists", None))
            lookup, costs = tracker.first
            idx = lookup.get(old_id)
            recovered = next(item for item in output if int(item[4]) == new_id)
            col = int(recovered[7])
            candidate_cost = None
            competitors = None
            if idx is not None and recovered[5] >= config.track_high_thresh and col < costs.shape[1]:
                candidate_cost = float(costs[idx, col])
                competitors = int((costs[:, col] <= config.match_thresh).sum())
            rows.append({**case, "old_state_before_update": location, "old_age_before_update": age,
                         "old_in_first_association_pool": idx is not None, "new_detection_score": float(recovered[5]),
                         "old_cost_for_new_detection": candidate_cost, "eligible_tracks_for_new_detection": competitors})
    match_reference(outputs, reference / f"{seq}.tracks.txt")
assert len(rows) == len(diagnostic["id_switch_diagnosis"]["cases"])
report = {"original_tracks_verified": True, "cases": rows,
          "before_state_counts": dict(Counter(row["old_state_before_update"] for row in rows))}
(study / "gmc_switch_states.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2), flush=True)
