"""Shared evaluation helpers (used by baseline and transformer training)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

NEG_CLASS = "not_cyberbullying"


def bullying_probability(proba: np.ndarray, classes: list[str]) -> np.ndarray:
    """P(any form of cyberbullying) = 1 - P(not_cyberbullying)."""
    return 1.0 - proba[:, classes.index(NEG_CLASS)]


def tune_threshold(y_true_bin: np.ndarray, score: np.ndarray) -> float:
    """Pick the decision threshold maximising F1 on the VALIDATION set."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        f1 = f1_score(y_true_bin, score >= t)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def evaluate(y_true, proba: np.ndarray, classes: list[str], threshold: float,
             out_dir: Path, tag: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(classes)[proba.argmax(1)]

    y_bin = (y_true != NEG_CLASS).astype(int)
    score = bullying_probability(proba, classes)
    p, r, f, _ = precision_recall_fscore_support(y_bin, score >= threshold, average="binary")

    metrics = {
        "model": tag,
        "multiclass": {
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
            "per_class": classification_report(y_true, y_pred, output_dict=True, digits=4),
        },
        "binary_bullying_vs_not": {
            "threshold": round(threshold, 3),
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "roc_auc": round(roc_auc_score(y_bin, score), 4),
        },
    }

    cm = confusion_matrix(y_true, y_pred, labels=classes)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(cmn, annot=cm, fmt="d", cmap="Blues", xticklabels=classes,
                yticklabels=classes, cbar_kws={"label": "row-normalised"}, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix - {tag}")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    fig.savefig(out_dir / f"confusion_matrix_{tag}.png", dpi=140)
    plt.close(fig)

    (out_dir / f"metrics_{tag}.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def challenge_metrics(predict_proba, classes: list[str], threshold: float,
                      benign: list[str], abusive: list[str]) -> dict:
    """Out-of-distribution robustness probe (see challenge_set.py)."""
    sb = bullying_probability(predict_proba(benign), classes)
    sa = bullying_probability(predict_proba(abusive), classes)
    return {"n_benign": len(benign), "n_abusive": len(abusive),
            "false_positive_rate": round(float((sb >= threshold).mean()), 3),
            "recall": round(float((sa >= threshold).mean()), 3)}
