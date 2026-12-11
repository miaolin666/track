"""Compare module combinations with baseline and their constituent modules."""

import json
from pathlib import Path
import sys


METRICS = ("HOTA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN")


def summarize_group(path):
    document = json.loads(path.read_text(encoding="utf-8"))
    variants = document["variants"]
    baseline = variants["gmc"]

    def delta(first, second):
        return {metric: round(first["combined"][metric] - second["combined"][metric], 3) for metric in METRICS}

    rows = {}
    for name, result in variants.items():
        if name == "gmc":
            continue
        counts = {}
        for metric in ("HOTA", "AssA", "IDF1", "IDSW"):
            # ID switches are the only count here for which lower is better.
            sign = -1 if metric == "IDSW" else 1
            changes = [sign * round(current[metric] - baseline["per_sequence"][seq][metric], 3)
                       for seq, current in result["per_sequence"].items()]
            counts[metric] = [sum(x > 0 for x in changes), sum(x < 0 for x in changes), sum(x == 0 for x in changes)]
        constituents = [
            part for part in variants if part != "gmc" and set(part) < set(name)
        ]
        rows[name] = {
            "delta_vs_gmc": delta(result, baseline),
            "delta_vs_subsets": {part: delta(result, variants[part]) for part in constituents},
            "same_id": result["supported_event_outcomes"].get("same_id", 0),
            "new_same_id": result["new_same_id"],
            "lost_same_id": result["lost_same_id"],
            "video_counts_improved_worse_tied": counts,
            "same_frame_edge_changes": result["same_frame_edge_changes"],
        }
    return rows


if __name__ == "__main__":
    study = Path(sys.argv[1])
    result = {split: summarize_group(study / split / "metrics.json") for split in ("val", "test-dev")}
    (study / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
