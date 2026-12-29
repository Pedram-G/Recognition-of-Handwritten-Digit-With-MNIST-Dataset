"""Evaluation metrics for the digit classifier.

Implemented with NumPy/Matplotlib only, so the project does not need
scikit-learn just for a confusion matrix and a per-class report.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe: figures are saved, not shown
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NUM_CLASSES = 10


def confusion_matrix(y_true, y_pred, num_classes=NUM_CLASSES):
    """Return the (num_classes, num_classes) confusion matrix.

    Rows are true labels, columns are predicted labels, so entry [i, j]
    counts samples of class i predicted as class j.
    """
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_pred = np.asarray(y_pred, dtype=int).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape, "
            f"got {y_true.shape} and {y_pred.shape}."
        )
    if y_true.size and (
        y_true.min() < 0
        or y_pred.min() < 0
        or y_true.max() >= num_classes
        or y_pred.max() >= num_classes
    ):
        raise ValueError(f"Labels must be in [0, {num_classes}).")
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix


def classification_report(y_true, y_pred, num_classes=NUM_CLASSES):
    """Return per-class precision/recall/F1/support plus overall accuracy."""
    matrix = confusion_matrix(y_true, y_pred, num_classes)
    per_class = {}
    for label in range(num_classes):
        true_positive = int(matrix[label, label])
        predicted = int(matrix[:, label].sum())
        support = int(matrix[label, :].sum())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        per_class[str(label)] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "support": support,
        }
    total = int(matrix.sum())
    accuracy = float(np.trace(matrix) / total) if total else 0.0
    macro = {
        metric: round(
            float(np.mean([stats[metric] for stats in per_class.values()])), 4
        )
        for metric in ("precision", "recall", "f1_score")
    }
    return {
        "accuracy": round(accuracy, 4),
        "per_class": per_class,
        "macro_average": macro,
        "confusion_matrix": matrix.tolist(),
    }


def save_classification_report(report, output_path):
    """Write a classification report dict to JSON; return the path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return output_path


def plot_confusion_matrix(matrix, output_path, class_names=None):
    """Save an annotated confusion-matrix heatmap; return the path."""
    matrix = np.asarray(matrix)
    num_classes = matrix.shape[0]
    labels = class_names or [str(i) for i in range(num_classes)]
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(range(num_classes), labels=labels)
    ax.set_yticks(range(num_classes), labels=labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion matrix (test set)")
    threshold = matrix.max() / 2 if matrix.size else 0
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > threshold else "black",
                fontsize=8,
            )
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
