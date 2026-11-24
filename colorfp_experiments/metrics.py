"""Multiclass F1 with abstentions counted as false negatives, no oracle routing."""
from __future__ import annotations

from collections import Counter


def predict(scores, fingerprints, threshold):
    """Consider every candidate model's tokenizer; never use the true label."""
    matches = []
    insufficient = False
    for candidate, target in fingerprints.items():
        result = scores[candidate]
        if not result["sufficient_evidence"]:
            insufficient = True
            continue
        recovered = "".join("1" if z > threshold else "0" for z in result["z_scores"])
        if recovered == target:
            matches.append(candidate)
    if len(matches) > 1:
        return "__ambiguous__"
    if insufficient:
        return "__insufficient_evidence__"
    return matches[0] if matches else "__unattributed__"


def classification_metrics(truth, predicted, labels):
    if len(truth) != len(predicted) or not truth:
        raise ValueError("Metrics require nonempty, aligned truth/prediction lists")
    if set(truth) - set(labels):
        raise ValueError("Unexpected true class")
    columns = list(labels) + ["__unattributed__", "__ambiguous__", "__insufficient_evidence__"]
    if set(predicted) - set(columns):
        raise ValueError("Unexpected prediction")
    confusion = {label: dict.fromkeys(columns, 0) for label in labels}
    for actual, prediction in zip(truth, predicted):
        confusion[actual][prediction] += 1
    classes = {}
    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in labels if other != label)
        fn = sum(confusion[label].values()) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        classes[label] = {"precision": precision, "recall": recall,
                          "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                          "support": tp + fn, "tp": tp, "fp": fp, "fn": fn}
    reject_counts = Counter(p for p in predicted if p.startswith("__"))
    return {"classes": classes, "macro_f1": sum(c["f1"] for c in classes.values()) / len(labels),
            "accuracy": sum(a == p for a, p in zip(truth, predicted)) / len(truth),
            "coverage": sum(p in labels for p in predicted) / len(truth),
            "num_samples": len(truth), "rejections": dict(reject_counts),
            "confusion_matrix": confusion}


def evaluate_records(records, fingerprints, threshold):
    truth = [r["model_id"] for r in records]
    predicted = [predict(r["scores"], fingerprints, threshold) for r in records]
    return classification_metrics(truth, predicted, list(fingerprints)), predicted


def calibrate(validation_records, fingerprints, grid):
    """Validation only: deterministic tie break near the documented initial tau=4."""
    curve = []
    for threshold in grid:
        metrics, _ = evaluate_records(validation_records, fingerprints, threshold)
        curve.append({"threshold": threshold, "macro_f1": metrics["macro_f1"],
                      "coverage": metrics["coverage"]})
    best = max(curve, key=lambda r: (r["macro_f1"], r["coverage"],
                                    -abs(r["threshold"] - 4.0), -r["threshold"]))
    return best["threshold"], curve
