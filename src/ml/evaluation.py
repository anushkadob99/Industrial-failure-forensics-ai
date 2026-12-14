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
    roc_auc_score,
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


def compute_binary_error_rates(
    y_true_bin: Sequence[int | bool],
    y_pred_bin: Sequence[int | bool],
) -> dict[str, Any]:
    """Compute binary confusion counts plus FPR, FNR, precision, recall, F1, specificity."""
    if len(y_true_bin) == 0 or len(y_true_bin) != len(y_pred_bin):
        raise ValueError("y_true_bin and y_pred_bin must be non-empty and equal length.")

    yt = np.asarray([1 if bool(v) else 0 for v in y_true_bin], dtype=int)
    yp = np.asarray([1 if bool(v) else 0 for v in y_pred_bin], dtype=int)

    cm = confusion_matrix(yt, yp, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    total = len(yt)
    accuracy = float((tp + tn) / total) if total > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "sample_count": int(total),
        "support_positive": int(tp + fn),
        "support_negative": int(tn + fp),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "specificity": round(specificity, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def evaluate_fault_classification(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    y_proba: np.ndarray | None = None,
    *,
    labels: Sequence[str] | None = None,
    confidence_threshold: float = CLASSIFIER_UNCERTAIN_THRESHOLD,
) -> dict[str, Any]:
    """Compute macro metrics, per-class metrics (incl. FPR/FNR), confusion matrix, and baseline."""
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
    cm_arr = confusion_matrix(true_list, pred_list, labels=ordered_labels)
    cm = cm_arr.tolist()
    total_samples = int(cm_arr.sum())

    per_class: list[dict[str, Any]] = []
    fpr_values: list[float] = []
    fnr_values: list[float] = []
    for idx, (cls_name, p, r, f1_v, sup) in enumerate(
        zip(ordered_labels, prec, rec, f1_vals, supports, strict=True)
    ):
        tp = int(cm_arr[idx, idx])
        fn = int(cm_arr[idx, :].sum() - tp)
        fp = int(cm_arr[:, idx].sum() - tp)
        tn = int(total_samples - tp - fp - fn)
        cls_fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        cls_fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        cls_spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        fpr_values.append(cls_fpr)
        fnr_values.append(cls_fnr)
        per_class.append(
            {
                "class_name": cls_name,
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "f1": round(float(f1_v), 4),
                "fpr": round(cls_fpr, 4),
                "fnr": round(cls_fnr, 4),
                "specificity": round(cls_spec, 4),
                "support": int(sup),
            }
        )

    macro_fpr = round(float(sum(fpr_values) / len(fpr_values)), 4) if fpr_values else 0.0
    macro_fnr = round(float(sum(fnr_values) / len(fnr_values)), 4) if fnr_values else 0.0

    binary_fault_detection: dict[str, Any] | None = None
    if "normal" in ordered_labels or "normal" in set(true_list) | set(pred_list):
        y_true_fault = [lbl != "normal" for lbl in true_list]
        y_pred_fault = [lbl != "normal" for lbl in pred_list]
        binary_fault_detection = compute_binary_error_rates(y_true_fault, y_pred_fault)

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
        "macro_fpr": macro_fpr,
        "macro_fnr": macro_fnr,
        "per_class_metrics": per_class,
        "confusion_matrix": cm,
        "binary_fault_detection": binary_fault_detection,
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


def evaluate_unsupervised_anomaly_detection(
    y_true_is_fault: Sequence[int | bool],
    y_pred_is_anomaly: Sequence[int | bool],
    *,
    scores: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Evaluate unsupervised anomaly flags & continuous scores post-hoc against ground-truth labels."""
    rates = compute_binary_error_rates(y_true_is_fault, y_pred_is_anomaly)
    yt = np.asarray([1 if bool(v) else 0 for v in y_true_is_fault], dtype=int)
    yp = np.asarray([1 if bool(v) else 0 for v in y_pred_is_anomaly], dtype=int)

    roc_auc: float | None = None
    mean_score_normal: float | None = None
    mean_score_fault: float | None = None
    score_separation: float | None = None

    if scores is not None and len(scores) == len(yt):
        score_arr = np.asarray(scores, dtype=float)
        if np.any(yt == 0):
            mean_score_normal = round(float(score_arr[yt == 0].mean()), 4)
        if np.any(yt == 1):
            mean_score_fault = round(float(score_arr[yt == 1].mean()), 4)
        if mean_score_normal is not None and mean_score_fault is not None:
            # Isolation Forest assigns higher scores to normal points, lower to anomalies
            score_separation = round(mean_score_normal - mean_score_fault, 4)
        if len(np.unique(yt)) == 2:
            roc_auc = round(float(roc_auc_score(yt, -score_arr)), 4)

    return {
        **rates,
        "actual_fault_rate": round(float(yt.mean()), 4),
        "predicted_anomaly_rate": round(float(yp.mean()), 4),
        "mean_score_normal": mean_score_normal,
        "mean_score_fault": mean_score_fault,
        "score_separation": score_separation,
        "roc_auc": roc_auc,
    }
