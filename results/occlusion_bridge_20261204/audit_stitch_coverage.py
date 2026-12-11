"""Measure which baseline ID switches a whole-tracklet link can reach."""

from collections import Counter
import json
from pathlib import Path
import sys

from validate_bridge import STITCH, read_tracklets


def contiguous_segment(samples, frame):
    frames = [int(row[0]) for row in samples]
    index = frames.index(frame)
    start = end = index
    while start > 0 and frames[start] - frames[start - 1] <= 2:
        start -= 1
    while end + 1 < len(frames) and frames[end + 1] - frames[end] <= 2:
        end += 1
    return samples[start:end + 1]


def timing_stage(old_samples, new_samples):
    gap = int(new_samples[0][0]) - int(old_samples[-1][0])
    hits = STITCH["endpoint_hits"]
    if gap <= 0:
        return "time_intervals_overlap_or_out_of_order"
    if gap > STITCH["max_gap"]:
        return "gap_exceeds_limit"
    if (len(old_samples) < hits or len(new_samples) < hits
            or int(old_samples[-1][0]) - int(old_samples[-hits][0]) >= STITCH["endpoint_span"]
            or int(new_samples[hits - 1][0]) - int(new_samples[0][0]) >= STITCH["endpoint_span"]):
        return "insufficient_endpoint_observations"
    return "eligible_for_geometry_comparison"


def audit_cover(study, split, events):
    known = {}
    reviewed = []
    for event in events:
        sequence = event["sequence"]
        if sequence not in known:
            source = study / split / "gmc" / f"{sequence}.tracks.txt"
            combined = study / split / "stitch" / f"{sequence}.tracks.txt"
            previous, records = read_tracklets(source)
            current, _ = read_tracklets(combined)
            if len(previous) != len(current):
                raise ValueError(f"Stitch changed row count for {sequence}")
            remap = {}
            for before, after in zip(previous, current):
                if before[:1] + before[2:] != after[:1] + after[2:]:
                    raise ValueError(f"Stitch changed anything other than ID in {sequence}")
                source_id, dest_id = int(before[1]), int(after[1])
                if remap.setdefault(source_id, dest_id) != dest_id:
                    raise ValueError(f"Stitch separated an original ID in {sequence}")
            known[sequence] = (records, remap)
        records, remap = known[sequence]
        original, new = event["old_id"], event["after_id"]
        old_samples, new_samples = records[original], records[new]
        old_end, new_start = int(old_samples[-1][0]), int(new_samples[0][0])
        gap = new_start - old_end
        exclusion = timing_stage(old_samples, new_samples)
        local_new_start = (event["first_new_match"] if event["first_new_id"] == new
                           else event["after_track_frame"])
        local_old = contiguous_segment(old_samples, event["last_old_match"])
        local_new = contiguous_segment(new_samples, local_new_start)
        reviewed.append({
            "sequence": sequence, "gt_id": event["gt_id"], "occlusion_start": event["occlusion_start"],
            "old_id": original, "after_id": new, "old_full_track_last": old_end, "new_full_track_first": new_start,
            "endpoint_gap": gap, "stage": exclusion, "direct_or_chain_same_output_id": remap[original] == remap[new],
            "stage_after_splitting_at_missing_runs": timing_stage(local_old, local_new),
            "at_least_one_frame_coemitted": bool({r[0] for r in old_samples} & {r[0] for r in new_samples}),
            "gt_local_gap": (event["first_new_match"] - event["last_old_match"]
                             if event["first_new_id"] == new else None),
        })
    return {
        "events": len(reviewed), "classifications": dict(Counter(row["stage"] for row in reviewed)),
        "classifications_after_splitting_at_missing_runs": dict(
            Counter(row["stage_after_splitting_at_missing_runs"] for row in reviewed)),
        "old_and_after_coalesced": sum(row["direct_or_chain_same_output_id"] for row in reviewed),
        "at_least_one_frame_coemitted": sum(row["at_least_one_frame_coemitted"] for row in reviewed),
        "local_gap_in_range_among_whole_id_time_exclusions": sum(
            row["gt_local_gap"] is not None and 1 <= row["gt_local_gap"] <= STITCH["max_gap"]
            and row["stage"] in ("time_intervals_overlap_or_out_of_order", "gap_exceeds_limit")
            for row in reviewed
        ),
        "details": reviewed,
    }


def main():
    study = Path(sys.argv[1])
    diagnostics = json.loads((study / "break_diagnostics.json").read_text(encoding="utf-8"))
    result = {split: audit_cover(study, split, data["events"]) for split, data in diagnostics.items()}
    (study / "stitch_coverage.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({split: {k: v for k, v in data.items() if k != "details"}
                      for split, data in result.items()}, indent=2))


if __name__ == "__main__":
    main()
