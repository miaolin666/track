"""Compare margin selection against simple equal-count filters on fixed assignments."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys


GAP = 0.04


def qualifies(row):
    return all(not row[name] or float(row[name]) >= GAP for name in ("row_gap", "column_gap"))


def summarize(outcomes):
    same = outcomes["same_gt"]
    different = outcomes["different_gt"]
    total = sum(outcomes.values())
    return {
        "same_gt": same, "different_gt": different, "unclassified": total - same - different,
        "count": total, "precision_where_known": round(same / (same + different), 4) if same + different else None,
    }


def compare(root):
    by_sequence = defaultdict(list)
    with (root / "B020_edges.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            by_sequence[row["sequence"]].append(row)
    totals = {name: Counter() for name in ("all_B020", "both_margins", "lowest_cost", "highest_score", "random_expected")}
    for rows in by_sequence.values():
        margins = [r for r in rows if qualifies(r)]
        budget = len(margins)
        by_cost = sorted(rows, key=lambda r: (float(r["cost_B020"]), int(r["frame"]), int(r["track_id"])))
        by_score = sorted(rows, key=lambda r: (-float(r["score"]), int(r["frame"]), int(r["track_id"])))
        for name, selected in (("all_B020", rows), ("both_margins", margins), ("lowest_cost", by_cost[:budget]),
                               ("highest_score", by_score[:budget])):
            totals[name].update(r["outcome"] for r in selected)
        all_outcomes = Counter(r["outcome"] for r in rows)
        totals["random_expected"].update({key: count * budget / len(rows) for key, count in all_outcomes.items()})
    return {name: summarize(outcomes) for name, outcomes in totals.items()}


if __name__ == "__main__":
    study = Path(sys.argv[1])
    payload = {split: compare(study / split) for split in ("val", "test-dev")}
    (study / "equal_budget.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
