"""Evaluation metrics, confusion matrix, baseline comparison, and uncertainty gating."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

from src.config import CLASSIFIER_UNCERTAIN_THRESHOLD

UNCALIBRATED_PROBABILITY_NOTE = (
    "Class probabilities reflect Random Forest vote proportions, not calibrated "
    "physical certainty. Predictions below the confidence threshold are marked 'uncertain'."
)


def apply_uncertainty_gate(
    predictions: Sequence[str],
    confidences: Sequence[float],
    *,
    threshold: float = CLASSIFIER_UNCERTAIN_THRESHOLD,
) -> list[str]:
    """Return 'uncertain' for any prediction whose max probability < threshold."""
    if len(predictions) != len(confidences):
        raise ValueError("predictions and confidences must have identical length.")
    return [
        str(pred) if float(conf) >= threshold else "uncertain"
        for pred, conf in zip(predictions, confidences, strict=True)
    ]


def evaluate_fault_classification(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    y_proba: np.ndarray | None = None,
    *,
    labels: Sequence[str] | None = None,
    confidence_threshold: float = CLASSIFIER_UNCERTAIN_THRESHOLD,
) -> dict[str, Any]:
    """Compute macro metrics, per-class metrics, confusion matrix, and baseline."""
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and equal length.")

    true_list = [str(v) for v in y_true]
    pred_list = [str(v) for v in y_pred]
    ordered_labels = (
        [str(lbl) for lbl in labels]
        if labels is not None
        else sorted(set(true_list) | set(pred_list))
    )

    acc = float(accuracy_score(true_list, pred_list))
    macro_p = float(
        precision_score(true_list, pred_list, average="macro", zero_division=0)
    )
    macro_r = float(
        recall_score(true_list, pred_list, average="macro", zero_division=0)
    )
    macro_f1 = float(
        f1_score(true_list, pred_list, average="macro", zero_division=0)
    )

    prec, rec, f1_vals, supports = precision_recall_fscore_support(
        true_list,
        pred_list,
        labels=ordered_labels,
        zero_division=0,
    )
    per_class = [
        {
            "class_name": cls_name,
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f1_v), 4),
            "support": int(sup),
        }
        for cls_name, p, r, f1_v, sup in zip(
            ordered_labels, prec, rec, f1_vals, supports, strict=True
        )
    ]

    cm = confusion_matrix(true_list, pred_list, labels=ordered_labels).tolist()

    # Compare against trivial always-normal baseline
    always_normal = ["normal"] * len(true_list)
    baseline_acc = float(accuracy_score(true_list, always_normal))
    baseline_macro_f1 = float(
        f1_score(true_list, always_normal, average="macro", zero_division=0)
    )

    uncertain_count = 0
    uncertain_pct = 0.0
    mean_confidence = None
    gated_predictions = list(pred_list)
    if y_proba is not None and len(y_proba) == len(pred_list):
        confidences = np.asarray(y_proba).max(axis=1)
        gated_predictions = apply_uncertainty_gate(
            pred_list, confidences.tolist(), threshold=confidence_threshold
        )
        uncertain_count = sum(1 for g in gated_predictions if g == "uncertain")
        uncertain_pct = round(100.0 * uncertain_count / len(pred_list), 2)
        mean_confidence = round(float(confidences.mean()), 4)

    return {
        "labels": ordered_labels,
        "sample_count": len(true_list),
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class_metrics": per_class,
        "confusion_matrix": cm,
        "always_normal_baseline": {
            "accuracy": round(baseline_acc, 4),
            "macro_f1": round(baseline_macro_f1, 4),
        },
        "confidence_threshold": confidence_threshold,
        "uncertain_count": uncertain_count,
        "uncertain_pct": uncertain_pct,
        "mean_confidence": mean_confidence,
        "gated_predictions": gated_predictions,
        "confidence_note": UNCALIBRATED_PROBABILITY_NOTE,
    }
