"""Leak-free evaluation metrics shared by every benchmarked system."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def classification_metrics(
    y_true,
    predictions,
    probabilities=None,
    *,
    classes=None,
) -> dict[str, Any]:
    labels = list(classes if classes is not None else np.unique(y_true))
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "class_count": len(labels),
    }
    if probabilities is not None:
        probabilities = np.asarray(probabilities)
        metrics["log_loss"] = float(log_loss(y_true, probabilities, labels=labels))
        try:
            if len(labels) == 2:
                encoded = np.asarray(y_true) == labels[1]
                metrics["roc_auc"] = float(roc_auc_score(encoded, probabilities[:, 1]))
            else:
                metrics["roc_auc_ovo_weighted"] = float(roc_auc_score(
                    y_true,
                    probabilities,
                    labels=labels,
                    multi_class="ovo",
                    average="weighted",
                ))
        except ValueError:
            # Some official folds can omit a rare class. Accuracy/log-loss remain available,
            # and the absent AUC is represented explicitly instead of being fabricated.
            pass

    if len(labels) == 2 and "roc_auc" in metrics:
        metrics["benchmark_metric"] = "roc_auc"
        metrics["benchmark_score"] = metrics["roc_auc"]
    elif "log_loss" in metrics:
        metrics["benchmark_metric"] = "log_loss"
        metrics["benchmark_score"] = -metrics["log_loss"]
    else:
        metrics["benchmark_metric"] = "balanced_accuracy"
        metrics["benchmark_score"] = metrics["balanced_accuracy"]
    return metrics


def regression_metrics(y_true, predictions) -> dict[str, Any]:
    rmse = float(math.sqrt(mean_squared_error(y_true, predictions)))
    return {
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, predictions)),
        "r2": float(r2_score(y_true, predictions)),
        "benchmark_metric": "r2",
        "benchmark_score": float(r2_score(y_true, predictions)),
    }


__all__ = ["classification_metrics", "regression_metrics"]

