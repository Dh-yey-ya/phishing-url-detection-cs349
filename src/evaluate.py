"""Metrics implemented directly, so the reported numbers are unambiguous.

Positive class is ALWAYS phishing (y=1). Recall on this class is the headline
number: a missed phishing URL costs far more than a false alarm.
"""
from __future__ import annotations

import numpy as np


def confusion(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def roc_auc(y_true, scores):
    """AUC via the rank (Mann-Whitney U) identity, with tie correction."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=float)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0   # average rank for ties
        i = j + 1
    sum_pos = ranks[y == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def metrics(y_true, y_pred, scores=None) -> dict:
    c = confusion(y_true, y_pred)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    out = {
        "accuracy": (tp + tn) / max(1, tp + tn + fp + fn),
        "precision": prec, "recall": rec, "f1": f1,
        "specificity": spec,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        **c,
    }
    if scores is not None:
        out["roc_auc"] = roc_auc(y_true, scores)
    return out


def roc_curve(y_true, scores, n_points=200):
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    thr = np.unique(np.quantile(s, np.linspace(0, 1, n_points)))
    fpr, tpr = [], []
    P = max(1, (y == 1).sum())
    N = max(1, (y == 0).sum())
    for t in np.r_[-np.inf, thr, np.inf]:
        pred = s >= t
        tpr.append(((pred) & (y == 1)).sum() / P)
        fpr.append(((pred) & (y == 0)).sum() / N)
    o = np.argsort(fpr)
    return np.asarray(fpr)[o], np.asarray(tpr)[o]


def threshold_for_recall(y_true, scores, target_recall=0.95):
    """Lowest threshold achieving at least `target_recall` on the phishing class."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    pos = np.sort(s[y == 1])
    if pos.size == 0:
        return 0.5
    k = int(np.floor((1 - target_recall) * pos.size))
    k = min(max(k, 0), pos.size - 1)
    return float(pos[k])


def format_row(name, m) -> str:
    return (f"{name:<28s} {m['accuracy']*100:7.2f} {m['precision']*100:9.2f} "
            f"{m['recall']*100:7.2f} {m['f1']*100:7.2f} "
            f"{m.get('roc_auc', float('nan'))*100:8.2f} {m['fp']:7d} {m['fn']:7d}")


HEADER = (f"{'model':<28s} {'acc%':>7s} {'prec%':>9s} {'rec%':>7s} "
          f"{'F1%':>7s} {'AUC%':>8s} {'FP':>7s} {'FN':>7s}")


def best_f1_threshold(y_true, scores):
    """Threshold maximising F1 on the phishing class, chosen on validation data.

    With an imbalanced track a default cut of 0.5 can leave recall near 30%
    even when the ranking (AUC) is good, so the operating point is tuned
    explicitly rather than inherited from the library default.
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    fn = ys.sum() - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(denom, dtype=float),
                   where=denom > 0)
    j = int(np.argmax(f1))
    s_sorted = s[order]
    # midpoint between the chosen score and the next distinct lower score
    if j + 1 < len(s_sorted) and s_sorted[j + 1] < s_sorted[j]:
        return float((s_sorted[j] + s_sorted[j + 1]) / 2.0), float(f1[j])
    return float(s_sorted[j]), float(f1[j])
