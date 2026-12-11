"""Summarize fixed-state candidate diagnostics and live replay results."""

from collections import Counter
import csv
import json
from pathlib import Path
import statistics
import sys


VARIANTS = ("kf", "ols", "robust", "quality")


def mean(values):
    return round(statistics.mean(values), 4) if values else None


def summarize_candidates(rows):
    return {
        "n": len(rows),
        "sequences": dict(Counter(r["sequence"] for r in rows)),
        **{mode: {
            "mean_normalized_gt_center_error": mean([float(r[f"{mode}_error"]) for r in rows]),
            "median_normalized_gt_center_error": round(statistics.median(float(r[f"{mode}_error"]) for r in rows), 4)
            if rows else None,
            "correct_pass": sum(r[f"{mode}_eligible"] == "True" for r in rows),
            "other_boxes_passing": sum(int(r[f"{mode}_other_candidates"]) for r in rows),
            "new_pass": sum(r["kf_eligible"] == "False" and r[f"{mode}_eligible"] == "True" for r in rows),
            "lost_pass": sum(r["kf_eligible"] == "True" and r[f"{mode}_eligible"] == "False" for r in rows),
        } for mode in VARIANTS},
    }


def summarize_split(folder):
    with (folder / "events.csv").open(encoding="utf-8-sig", newline="") as f:
        events = list(csv.DictReader(f))
    metrics = json.loads((folder / "metrics.json").read_text())
    detector_supported = [r for r in events if r["detector_supported"] == "True"]
    with_old = [r for r in detector_supported if r["before_track_id"]]
    failures = [r for r in with_old if r["outcome"] != "same_id"]
    high_failures = [r for r in failures if int(r["high_detection_index"]) >= 0]
    high_lost = [r for r in high_failures if r["old_pool"] == "lost" and r["kf_cost"]]
    paired = [r for r in with_old if all(r[f"{mode}_error"] for mode in VARIANTS)]
    paired_failed = [r for r in paired if r["outcome"] != "same_id"]
    outside = [r for r in high_lost if r["kf_eligible"] == "False"]
    threshold = metrics["tracker"]["match_thresh"]
    history_paired = [
        r for r in with_old if r["history_clear_error"] and r["history_occluded_error"]
    ]
    result = {
        "events": len(events),
        "detector_supported": len(detector_supported),
        "supported_with_old_id": len(with_old),
        "failed_with_old_id": len(failures),
        "failed_score_bands": dict(Counter(r["first_detection_after_score_band"] for r in failures)),
        "failed_high_by_old_pool": dict(Counter(r["old_pool"] for r in high_failures)),
        "failed_high_lost": len(high_lost),
        "failed_high_lost_outside_gate": sum(r["kf_eligible"] == "False" for r in high_lost),
        "outside_gate_passes_raw_iou": sum(1 - float(r["original_iou"]) <= threshold for r in outside),
        "outside_gate_with_zero_iou": sum(float(r["original_iou"]) <= 1e-7 for r in outside),
        "outside_gate_with_competing_track": sum(int(r["competing_tracks"]) > 0 for r in outside),
        "failed_high_lost_outside_gate_by_seq": dict(Counter(
            r["sequence"] for r in high_lost if r["kf_eligible"] == "False"
        )),
        "history_matched_both_statuses": {
            "events": len(history_paired),
            "sequences": dict(Counter(r["sequence"] for r in history_paired)),
            "mean_event_clear_error": mean([float(r["history_clear_error"]) for r in history_paired]),
            "mean_event_occluded_error": mean([float(r["history_occluded_error"]) for r in history_paired]),
            "occluded_error_higher": sum(float(r["history_occluded_error"]) > float(r["history_clear_error"])
                                         for r in history_paired),
            "failed_events": sum(r["outcome"] != "same_id" for r in history_paired),
        },
        "candidate_audit_all": summarize_candidates(paired),
        "candidate_audit_failures": summarize_candidates(paired_failed),
        "candidate_audit_successes": summarize_candidates([r for r in paired if r["outcome"] == "same_id"]),
        "complete_sequence": {},
    }
    baseline = metrics["variants"]["kf"]
    for mode, score in metrics["variants"].items():
        per_seq_delta = {
            seq: round(values["IDF1"] - baseline["sequences"][seq]["IDF1"], 3)
            for seq, values in score["sequences"].items()
        }
        result["complete_sequence"][mode] = score["combined"] | {
            "supported_event_outcomes": dict(Counter(r[f"{mode}_outcome"] for r in detector_supported)),
            "new_same_id": sum(r["kf_outcome"] != "same_id" and r[f"{mode}_outcome"] == "same_id"
                               for r in detector_supported),
            "lost_same_id": sum(r["kf_outcome"] == "same_id" and r[f"{mode}_outcome"] != "same_id"
                                for r in detector_supported),
            "per_sequence_idf1_delta": per_seq_delta,
            "changed_lost_track_predictions": sum(v["changed_lost_track_predictions"] for v in score["sequences"].values()),
        }
    return result


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    payload = {split: summarize_split(directory / split) for split in ("val", "test-dev")}
    (directory / "diagnostic_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
