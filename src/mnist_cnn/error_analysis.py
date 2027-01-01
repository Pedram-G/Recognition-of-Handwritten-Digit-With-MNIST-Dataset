"""Error analysis helpers: top confusions and per-class error counts."""

from collections import Counter

import numpy as np


def top_confusions(y_true, y_pred, limit=10):
    """Most frequent (true, predicted) mistakes, descending."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mistakes = Counter(
        (int(t), int(p)) for t, p in zip(y_true, y_pred, strict=True) if t != p
    )
    return [
        {"true": t, "predicted": p, "count": c}
        for (t, p), c in mistakes.most_common(limit)
    ]


def summarize_errors(y_true, y_pred, probabilities=None):
    """Overall and per-class error summary as plain JSON-able data."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    errors = y_true != y_pred
    summary = {
        "n": int(len(y_true)),
        "errors": int(errors.sum()),
        "error_rate": round(float(errors.mean()), 6),
        "top_confusions": top_confusions(y_true, y_pred),
        "errors_by_true_class": {
            str(d): int(errors[y_true == d].sum()) for d in range(10)
        },
    }
    if probabilities is not None:
        confidence = np.max(np.asarray(probabilities), axis=1)
        summary["mean_confidence_correct"] = round(float(confidence[~errors].mean()), 6)
        summary["mean_confidence_errors"] = round(float(confidence[errors].mean()), 6)
    return summary
