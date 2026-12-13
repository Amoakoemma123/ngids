"""S6 metrics (PIPELINE.md). Closed-set, operating-point and open-set metrics.

Open-set convention: `novelty` is a score where HIGHER means MORE LIKELY UNKNOWN; `is_unknown` marks test flows of
held-out families. Known-class predictions `pred_known` are the closed-set argmax over known classes.
"""
import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score, recall_score,
                             roc_auc_score)


def closed_set(y_true, y_pred, benign=0, labels=None) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ben = y_true == benign
    out = {"macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
           "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
           "accuracy": float((y_true == y_pred).mean()),
           "benign_fpr": float((y_pred[ben] != benign).mean()) if ben.any() else float("nan"),
           "attack_detection_rate": float((y_pred[~ben] != benign).mean()) if (~ben).any() else float("nan")}
    rec = recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    out["per_class_recall"] = {str(c): float(r) for c, r in zip(labels if labels is not None else np.unique(y_true), rec)}
    return out


def binary_scores(is_attack, attack_score) -> dict:
    """Threshold-free detection metrics for an attack-vs-benign score."""
    is_attack = np.asarray(is_attack).astype(int)
    return {"roc_auc": float(roc_auc_score(is_attack, attack_score)),
            "pr_auc": float(average_precision_score(is_attack, attack_score))}


def recall_at_fpr(is_attack, attack_score, fpr, threshold_scores=None) -> dict:
    """Attack recall at a benign false-positive rate. The threshold is the (1 - fpr) quantile of
    `threshold_scores` (benign VALIDATION scores) when given; using test benign scores is only for reference."""
    is_attack = np.asarray(is_attack).astype(bool)
    s = np.asarray(attack_score)
    ref = s[~is_attack] if threshold_scores is None else np.asarray(threshold_scores)
    thr = np.quantile(ref, 1 - fpr, method="higher")
    flag = s > thr
    return {"threshold": float(thr), "recall": float(flag[is_attack].mean()), "test_fpr": float(flag[~is_attack].mean()),
            "threshold_from": "validation" if threshold_scores is not None else "test (reference only)"}


def fpr_at_tpr(novelty, is_unknown, tpr=0.95) -> float:
    """Share of UNKNOWN flows accepted as known when the threshold accepts `tpr` of the known flows."""
    novelty, is_unknown = np.asarray(novelty), np.asarray(is_unknown).astype(bool)
    thr = np.quantile(novelty[~is_unknown], tpr, method="higher")
    return float((novelty[is_unknown] <= thr).mean())


def oscr(novelty, is_unknown, correct_known) -> float:
    """Open-Set Classification Rate (Dhamija et al., 2018): area under correct-classification rate of knowns vs
    false-positive rate of unknowns, as the acceptance threshold on the novelty score varies."""
    novelty = np.asarray(novelty, float)
    is_unknown = np.asarray(is_unknown).astype(bool)
    correct_known = np.asarray(correct_known).astype(bool)
    conf = -novelty                                   # acceptance score: higher = more confidently known
    order = np.argsort(-conf, kind="stable")
    conf, unk, corr = conf[order], is_unknown[order], correct_known[order]
    n_k, n_u = (~unk).sum(), unk.sum()
    if n_k == 0 or n_u == 0:
        return float("nan")
    ccr = np.cumsum(corr & ~unk) / n_k
    fpr = np.cumsum(unk) / n_u
    last = np.r_[conf[1:] != conf[:-1], True]         # evaluate only at distinct thresholds
    ccr, fpr = np.r_[0.0, ccr[last]], np.r_[0.0, fpr[last]]
    return float(getattr(np, "trapezoid", getattr(np, "trapz", None))(ccr, fpr))


def open_set(novelty, is_unknown, pred_known, y_true_known, threshold, unknown_label=-1, tpr=0.95) -> dict:
    """All open-set metrics for one held-out family. `threshold` must come from known-only validation data."""
    novelty, is_unknown = np.asarray(novelty, float), np.asarray(is_unknown).astype(bool)
    pred_known, y_true_known = np.asarray(pred_known), np.asarray(y_true_known)
    rejected = novelty > threshold
    pred_open = np.where(rejected, unknown_label, pred_known)
    y_open = np.where(is_unknown, unknown_label, y_true_known)
    known = ~is_unknown
    return {"auroc": float(roc_auc_score(is_unknown, novelty)),
            "aupr_unknown": float(average_precision_score(is_unknown, novelty)),
            "fpr_at_95tpr": fpr_at_tpr(novelty, is_unknown, tpr),
            "unknown_detection_rate": float(rejected[is_unknown].mean()),
            "known_rejected_rate": float(rejected[known].mean()),
            "known_accuracy_closed": float((pred_known[known] == y_true_known[known]).mean()),
            "known_accuracy_open": float((pred_open[known] == y_true_known[known]).mean()),
            "open_set_macro_f1": float(f1_score(y_open, pred_open, average="macro", zero_division=0)),
            "oscr": oscr(novelty, is_unknown, known & (pred_known == y_true_known))}
