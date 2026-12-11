"""Verify replay controls and summarize the assigned-edge diagnostics."""

from collections import Counter
import csv
import json
from pathlib import Path
import sys


METRICS = ("HOTA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN")
CONTROLS = ("gmc", "B010", "B020")
GAP = 0.04


def assigned_edges(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    groups = Counter()
    for r in rows:
        good_row = not r["row_gap"] or float(r["row_gap"]) >= GAP
        good_col = not r["column_gap"] or float(r["column_gap"]) >= GAP
        groups[("passes_both" if good_row and good_col else "fails_either", r["outcome"])] += 1
    return {
        "count": len(rows),
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "by_margin": {label: {name: count for (group, name), count in groups.items() if group == label}
                      for label in ("passes_both", "fails_either")},
    }


def measure(study, old, split, n):
    root = study / split
    current = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    prior = json.loads((old / split / "metrics.json").read_text(encoding="utf-8"))
    assert (study / (split + ".log")).read_text().count("baseline reproduced") == n
    variants = current["variants"]
    for mode in CONTROLS:
        assert variants[mode]["combined"] == prior["variants"][mode]["combined"]
        assert all(count == prior["variants"][mode]["per_sequence"][sequence][key]
                   for sequence, metrics in variants[mode]["per_sequence"].items()
                   for key, count in metrics.items())
    with (root / "events.csv").open(encoding="utf-8-sig", newline="") as f:
        events = [r for r in csv.DictReader(f) if r["detector_supported"] == "True"]
    baseline = variants["gmc"]
    result = {}
    for mode, row in variants.items():
        outcome = mode + "_outcome"
        assert Counter(e[outcome] for e in events) == row["supported_event_outcomes"]
        delta_seq = {}
        for seq, metrics in row["per_sequence"].items():
            delta_seq[seq] = round(metrics["IDF1"] - baseline["per_sequence"][seq]["IDF1"], 3)
        audit_file = root / f"{mode}_edges.csv"
        audit = assigned_edges(audit_file) if audit_file.exists() else {}
        assert audit.get("outcomes", {}) == row["expanded_assignment_outcomes"]
        correct = audit.get("outcomes", {}).get("same_gt", 0)
        wrong = audit.get("outcomes", {}).get("different_gt", 0)
        based_on = variants["B020"]["combined"]
        result[mode] = {
            "scores": {k: row["combined"][k] for k in METRICS},
            "delta_vs_B020": {k: round(row["combined"][k] - based_on[k], 3) for k in METRICS},
            "same_id": row["supported_event_outcomes"].get("same_id", 0), "new_same_id": row["new_same_id"],
            "lost_same_id": row["lost_same_id"], "sequences_IDF1_up_down_tied": [
                sum(v > 0 for v in delta_seq.values()), sum(v < 0 for v in delta_seq.values()),
                sum(v == 0 for v in delta_seq.values()),
            ],
            "expanded_edge_precision_where_classified": round(correct / (correct + wrong), 4)
            if correct + wrong else None,
            "candidate_edge_counts": row["candidate_edge_counts"], "expanded_assignments": audit,
        }
    return {"supported_events": len(events), "variants": result}


if __name__ == "__main__":
    study, old = map(Path, sys.argv[1:3])
    assert (study / "exit_status").read_text().strip() == "0"
    summary = {name: measure(study, old, name, count) for name, count in (("val", 7), ("test-dev", 17))}
    (study / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
