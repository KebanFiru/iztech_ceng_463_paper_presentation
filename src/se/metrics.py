"""AUROC / AUPR / FPR@95TPR, matching the authors' notebook."""
import numpy as np
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

from .scoring import evaluate_arrays


def compute_metrics(labels, scores) -> dict:
    n = len(labels)
    out = {"n": n, "positive_rate": float(np.mean(labels)) if n else float("nan"),
           "auroc": float("nan"), "aupr": float("nan"), "fpr95": float("nan")}
    if n and 0 < np.sum(labels) < n:
        fpr, tpr, _ = roc_curve(labels, scores)
        out.update(auroc=float(roc_auc_score(labels, scores)),
                   aupr=float(average_precision_score(labels, scores)),
                   fpr95=float(fpr[np.argmax(tpr >= 0.95)]))
    return out


def evaluate(records, method, **kw) -> dict:
    labels, scores, _ = evaluate_arrays(records, method, **kw)
    return compute_metrics(labels, scores)


def curves(labels, scores) -> dict:
    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    return {"fpr": fpr, "tpr": tpr, "precision": precision, "recall": recall}
