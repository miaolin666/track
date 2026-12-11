"""Summarize the candidate bottleneck and full-sequence recovery trade-offs."""

from collections import Counter
import csv
import json
from pathlib import Path
import sys


ADDITIONS = ("raw_iou", "geometry", "geometry_margin")


def counts(rows, conditions):
    return {name: sum(condition(row) for row in rows) for name, condition in conditions.items()}


def summarize(path):
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    with (path / "events.csv").open(encoding="utf-8-sig", newline="") as f:
        events = list(csv.DictReader(f))
    supported = [r for r in events if r["detector_supported"] == "True"]
    failures = [r for r in supported if r["before_track_id"] and r["gmc_outcome"] != "same_id"]
    high_lost = [r for r in failures if r["old_lost"] == "True"]
    blocked = [r for r in high_lost if float(r["base_cost"]) > metrics["tracker"]["match_thresh"]]
    out = {
        "occlusion_events": len(events),
        "detector_supported_events": len(supported),
        "baseline_failed_with_old_id": len(failures),
        "baseline_failed_high_lost": len(high_lost),
        "baseline_failed_high_lost_over_cost_threshold": {
            "events": len(blocked),
            "sequence_counts": dict(Counter(r["sequence"] for r in blocked)),
            **counts(blocked, {
                "zero_iou": lambda r: float(r["base_iou"]) <= 1e-7,
                "other_ordinary_edge_on_detection": lambda r: int(r["ordinary_tracks_on_detection"]) > 0,
                "detection_taken_by_other_track": lambda r: r["ordinary_detection_assigned"] == "True",
                "old_track_assigned_elsewhere": lambda r: r["ordinary_track_assigned"] == "True",
                "both_unassigned": lambda r: r["ordinary_detection_assigned"] == r["ordinary_track_assigned"] == "False",
                "both_unassigned_and_old_track_eligible": lambda r: r["residual_eligible"] == "True",
            }),
            "frozen_candidate": {name: counts(blocked, {
                "passed": lambda r: r[f"{name}_candidate"] == "True",
                "selected": lambda r: r[f"{name}_selected"] == "True",
                "selected_zero_iou": lambda r: r[f"{name}_selected"] == "True" and float(r["base_iou"]) <= 1e-7,
            }) for name in ADDITIONS},
        },
        "variants": {},
    }
    baseline = metrics["variants"]["gmc"]
    for name, results in metrics["variants"].items():
        outcome = f"{name}_outcome"
        same, different = (results["edge_outcomes"].get(label, 0) for label in ("same_gt", "different_gt"))
        by_sequence = {
            seq: round(s["IDF1"] - baseline["sequences"][seq]["IDF1"], 3)
            for seq, s in results["sequences"].items()
        }
        out["variants"][name] = {
            **results["combined"], "candidate_edges": results["candidate_edges"], "selected_edges": results["selected_edges"],
            "edge_outcomes": results["edge_outcomes"],
            "local_gt_agreement_among_classifiable_edges": round(same / (same + different), 4) if same + different else None,
            "supported_event_outcomes": dict(Counter(r[outcome] for r in supported)),
            "new_same_id": sum(r["gmc_outcome"] != "same_id" and r[outcome] == "same_id" for r in supported),
            "lost_same_id": sum(r["gmc_outcome"] == "same_id" and r[outcome] != "same_id" for r in supported),
            "same_id_in_baseline_failed_over_threshold": sum(r[outcome] == "same_id" for r in blocked),
            "per_sequence_idf1_delta": by_sequence,
        }
    return out


if __name__ == "__main__":
    study = Path(sys.argv[1])
    result = {name: summarize(study / name) for name in ("val", "test-dev")}
    (study / "diagnostic_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
