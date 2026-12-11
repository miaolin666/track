"""Fit equal-capacity gates for single-frame and paired-replay supervision."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from sweep_visdrone_bytetrack import RECOVERY_CONTEXT_FEATURES, RECOVERY_FEATURES


def linear_score(features, gate):
    features = (np.asarray(features) - gate["mean"]) / gate["scale"]
    return features @ gate["weights"] + gate["intercept"]


def fit_gate(x, target, l2=0.05):
    mean = x.mean(axis=0)
    scale = np.where(x.std(axis=0) < 1e-12, 1.0, x.std(axis=0))
    inputs = (x - mean) / scale

    def objective(parameters):
        coeff, intercept = parameters[:-1], parameters[-1]
        logits = inputs @ coeff + intercept
        loss = np.mean(np.logaddexp(0, logits) - target * logits) + l2 * (coeff @ coeff) / 2
        error = expit(logits) - target
        grad = np.append(inputs.T @ error / len(target) + l2 * coeff, error.mean())
        return loss, grad

    result = minimize(objective, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"Logistic fit did not converge: {result.message}")
    return {"mean": mean.tolist(), "scale": scale.tolist(),
            "weights": result.x[:-1].tolist(), "intercept": float(result.x[-1]), "l2": l2}


def outcome_counts(kept, beneficial):
    return {"accepted": int(kept.sum()), "beneficial_accepted": int((kept & beneficial).sum()),
            "harmful_accepted": int((kept & ~beneficial).sum())}


def rank_metrics(scores, beneficial):
    positives, negatives = int(beneficial.sum()), int((~beneficial).sum())
    if not positives or not negatives:
        return {"roc_auc": None, "at_80pct_benefit": None}
    rank_sum = rankdata(scores)[beneficial].sum()
    auc = (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
    target = int(np.ceil(0.8 * positives))
    threshold = np.sort(scores[beneficial])[-target]
    return {"roc_auc": round(float(auc), 4), "at_80pct_benefit": outcome_counts(scores >= threshold, beneficial)}


def eligible_rows(path, sequences):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = [row for row in csv.DictReader(source) if row["horizon"] == "15"]
    if set(row["sequence"] for row in rows) - sequences:
        raise ValueError("Event CSV includes unknown or excluded sequences")
    eligible = [row for row in rows if row["outcome"] in ("accept_better", "reject_better")
                and row["current_quality"] in ("same_pedestrian", "other_pedestrian", "no_pedestrian_match")]
    return rows, eligible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--context-features", action="store_true", help="Include motion history and competition features")
    args = parser.parse_args()
    split = json.loads(args.split.read_text(encoding="utf-8"))
    fit, holdout = set(split["fit"]), set(split["holdout"])
    if not fit or not holdout or fit & holdout:
        raise ValueError("Fitting and holdout videos must be nonempty and disjoint")
    rows, eligible = eligible_rows(args.events, fit | holdout)

    features = RECOVERY_FEATURES + RECOVERY_CONTEXT_FEATURES if args.context_features else RECOVERY_FEATURES
    report = {"split": split, "features": features, "horizon": 15, "training_sample": "shared_pareto_events",
              "threshold_calibration": "match_age5_acceptance_count_on_fit",
              "rank_comparison": "holdout ranking only, with expected retention at least 80%"}
    subsets = {}
    for name, sequences in (("fit", fit), ("holdout", holdout)):
        subset = [row for row in eligible if row["sequence"] in sequences]
        x = np.asarray([[float(row[field]) for field in features] for row in subset]).reshape(-1, len(features))
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite features in {name} set")
        current = np.asarray([row["current_quality"] == "same_pedestrian" for row in subset], dtype=bool)
        beneficial = np.asarray([row["outcome"] == "accept_better" for row in subset], dtype=bool)
        age5 = x[:, 0] <= 5
        subsets[name] = (x, current, beneficial, age5)
        report[name] = {"candidates": sum(row["sequence"] in sequences for row in rows), "eligible": len(subset),
                        "current_positive": int(current.sum()), "future_positive": int(beneficial.sum()),
                        "eligible_by_video": Counter(row["sequence"] for row in subset)}

    x_fit, current_fit, future_fit, age5_fit = subsets["fit"]
    x_test, _, future_test, age5_test = subsets["holdout"]
    keep_count = int(age5_fit.sum())
    models = {}
    comparisons = {
        "all_h3": outcome_counts(np.ones(len(future_test), dtype=bool), future_test),
        "age5": outcome_counts(age5_test, future_test),
    }
    if 0 < keep_count < len(x_fit) and len(np.unique(current_fit)) == len(np.unique(future_fit)) == 2:
        for name, target in (("frame_supervision", current_fit), ("future_supervision", future_fit)):
            model = fit_gate(x_fit, target)
            model["threshold"] = float(np.sort(linear_score(x_fit, model))[-keep_count])
            models[name] = model
            scores = linear_score(x_test, model)
            comparisons[name] = outcome_counts(scores >= model["threshold"], future_test) | rank_metrics(scores, future_test)
    else:
        report["fit_status"] = "insufficient fitting labels or degenerate age-five acceptance budget"

    args.out.mkdir(parents=True)
    report["fit_age5_keep_count"] = keep_count
    report["holdout_comparison"] = comparisons
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if models:
        payload = {"feature_order": features, "threshold_calibration": report["threshold_calibration"],
                   "split": split, "models": models}
        (args.out / "models.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
