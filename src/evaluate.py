"""Evaluation utilities.

Kept separate from train.py so the metric definitions are importable by the
test suite without dragging in MLflow or triggering a training run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # no display in CI
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

_SCORERS = {
    "accuracy": lambda y, p, s: accuracy_score(y, p),
    "precision": lambda y, p, s: precision_score(y, p, zero_division=0),
    "recall": lambda y, p, s: recall_score(y, p, zero_division=0),
    "f1": lambda y, p, s: f1_score(y, p, zero_division=0),
    "roc_auc": lambda y, p, s: roc_auc_score(y, s),
}


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    metrics: list[str] | None = None,
    prefix: str = "",
) -> dict[str, float]:
    """Compute the configured metrics.

    y_score is the positive-class probability, required for roc_auc. Passing
    hard labels there silently produces a degraded AUC rather than an error,
    which is why the two are separate arguments.
    """
    metrics = metrics or list(_SCORERS)
    out: dict[str, float] = {}
    for name in metrics:
        if name not in _SCORERS:
            raise KeyError(f"unknown metric {name!r}; known: {sorted(_SCORERS)}")
        out[f"{prefix}{name}"] = float(_SCORERS[name](y_true, y_pred, y_score))
    return out


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, path: Path | str, title: str = ""
) -> Path:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    labels = ["<=50K", ">50K"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    if title:
        ax.set_title(title, fontsize=10)
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{cm[i, j]:,}\n{cm[i, j] / total:.1%}",
                ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
                fontsize=9,
            )
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_roc_curve(
    y_true: np.ndarray, y_score: np.ndarray, path: Path | str, title: str = ""
) -> Path:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    if title:
        ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def write_classification_report(
    y_true: np.ndarray, y_pred: np.ndarray, path: Path | str
) -> Path:
    path = Path(path)
    path.write_text(
        classification_report(
            y_true, y_pred, target_names=["<=50K", ">50K"], zero_division=0
        )
    )
    return path


def baseline_metrics(y_true: np.ndarray) -> dict[str, float]:
    """Majority-class baseline.

    On this dataset it scores ~76% accuracy while never predicting >50K.
    Logging it makes the case for judging on AUC and recall instead.
    """
    majority = np.zeros_like(y_true)
    return {
        "baseline_accuracy": float(accuracy_score(y_true, majority)),
        "baseline_recall": 0.0,
        "baseline_roc_auc": 0.5,
    }


def summarize(metrics: dict[str, Any], prefix: str = "") -> str:
    keys = [k for k in metrics if k.startswith(prefix)]
    return "  ".join(f"{k.removeprefix(prefix)}={metrics[k]:.4f}" for k in keys)
