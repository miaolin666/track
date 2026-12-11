"""Freeze one validation configuration per module family for the test replay."""

import json
from pathlib import Path
import sys


directory = Path(sys.argv[1])
document = json.loads((directory / "val/metrics.json").read_text(encoding="utf-8"))
profiles = json.loads((directory / "tune_profiles.json").read_text(encoding="utf-8"))
variants = document["variants"]
baseline = variants["gmc"]["combined"]
baseline_recovery = variants["gmc"]["supported_event_outcomes"]["same_id"]


def rank(name):
    row = variants[name]["combined"]
    recovery = variants[name]["supported_event_outcomes"].get("same_id", 0)
    satisfies = (row["HOTA"] >= baseline["HOTA"] and row["IDF1"] >= baseline["IDF1"]
                 and row["IDSW"] <= baseline["IDSW"] and recovery >= baseline_recovery)
    return satisfies, row["HOTA"], row["IDF1"], -row["IDSW"], recovery


chosen = {"gmc": profiles["gmc"], "B010": profiles["B010"]}
decisions = {}
for family in ("B", "AB"):
    names = sorted((name for name, profile in profiles.items() if profile["modules"] == family),
                   key=rank, reverse=True)
    best = names[0]
    chosen[best] = profiles[best]
    decisions[family] = {"selected": best, "passed_validation_criteria": rank(best)[0], "ranking": names}
(directory / "test_profiles.json").write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")
(directory / "validation_selection.json").write_text(json.dumps(decisions, indent=2) + "\n", encoding="utf-8")
print(json.dumps(decisions), flush=True)
