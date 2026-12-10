"""Interface 3: evaluate(records) -> {metric name: float}. records format: see interfaces.py.

This is a minimal version so the training loop can pick checkpoints. Stream C extends
evaluate() with the full set (F1, frame AUROC/AP, sensitivity at fixed specificity,
patch hit rate, small-polyp breakdown, cost); keep "video_auroc" since train.py uses it.
"""
import numpy as np


def auroc(labels, scores):
    """Rank-based (Mann-Whitney) AUROC with ties counted as half; nan if only one class."""
    y = np.asarray(labels, dtype=float)
    s = np.asarray(scores, dtype=float)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = s.argsort()
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):                      # average ranks over ties
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def balanced_accuracy(labels, preds):
    y, p = np.asarray(labels).astype(int), np.asarray(preds).astype(int)
    rates = [np.mean(p[y == c] == c) for c in (0, 1) if np.any(y == c)]
    return float(np.mean(rates)) if rates else float("nan")


def evaluate(records, threshold=0.5):
    labels = [r["label"] for r in records]
    probs = [r["video_prob"] for r in records]
    return {
        "video_auroc": auroc(labels, probs),
        "video_balanced_acc": balanced_accuracy(labels, [p >= threshold for p in probs]),
        "n_videos": float(len(records)),
    }
