"""Evaluation: the operating point and every metric, computed the same way for every detector (spec Seam 3)."""

import math

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import average_precision_score, roc_auc_score

# Q5c, Q5d: the operating point is chosen on the validation set for this false positive rate.
TARGET_FPR = 0.001
# Q5b: the share of DGA domains assumed in real traffic.
BASE_RATES = (0.01, 0.001)


def prevalence_adjusted_precision(tpr: float, fpr: float, base_rate: float) -> float | None:
    """Share of alerts that would be real if DGA domains made up `base_rate` of traffic (Q5b).

    precision(pi) = TPR*pi / (TPR*pi + FPR*(1 - pi)). With no alerts at all it is undefined: None.
    """
    true_alerts = tpr * base_rate
    false_alerts = fpr * (1 - base_rate)
    if true_alerts + false_alerts == 0:
        return None
    return true_alerts / (true_alerts + false_alerts)


def choose_operating_point(scores: ArrayLike, classes: ArrayLike, target_fpr: float) -> float:
    """The highest-recall score threshold whose FPR on these (validation) scores is at most `target_fpr` (Q5d).

    A domain is flagged when its score is above the threshold. With n legitimate domains, at most
    floor(target_fpr * n) of them may be flagged, so the threshold is the legitimate score just below
    that many. Tied legitimate scores are flagged together or not at all, so ties can push the FPR
    below the target, never above it.
    """
    scores, classes = np.asarray(scores, dtype=float), np.asarray(classes)
    legit = np.sort(scores[classes == 0])[::-1]
    if len(legit) == 0:
        raise ValueError("choosing an operating point needs legitimate domains")
    allowed = math.floor(target_fpr * len(legit) + 1e-9)
    if allowed >= len(legit):
        return -math.inf
    return float(legit[allowed])


def is_flagged(scores: ArrayLike, threshold: float) -> np.ndarray:
    """Which scores are flagged as DGA domains at an operating point: those above the threshold."""
    return np.asarray(scores, dtype=float) > threshold


def evaluate(scores: ArrayLike, classes: ArrayLike, families: ArrayLike, threshold: float) -> dict:
    """Every metric for one set of scores, at a frozen operating point chosen elsewhere (Q5b, Q5c).

    `families` gives each DGA domain's DGA family (ignored for legitimate domains). Recall, FPR,
    prevalence-adjusted precision, F1, accuracy and per-family recall are measured at the operating
    point; ROC-AUC and PR-AUC use the scores alone. F1 and accuracy depend on this set's class mix,
    which is not the real one; accuracy especially is reported only to show why it is not trusted.
    """
    scores, classes, families = np.asarray(scores, dtype=float), np.asarray(classes), np.asarray(families)
    flagged = is_flagged(scores, threshold)
    is_dga, is_legit = classes == 1, classes == 0
    recall = float(flagged[is_dga].mean())
    fpr = float(flagged[is_legit].mean())
    true_positives = int((flagged & is_dga).sum())
    f1 = 2 * true_positives / (int(flagged.sum()) + int(is_dga.sum()))
    return {
        "legit_domains": int(is_legit.sum()),
        "dga_domains": int(is_dga.sum()),
        "recall": recall,
        "fpr": fpr,
        "prevalence_adjusted_precision": {
            str(rate): prevalence_adjusted_precision(recall, fpr, rate) for rate in BASE_RATES
        },
        "roc_auc": float(roc_auc_score(classes, scores)),
        "pr_auc": float(average_precision_score(classes, scores)),
        "f1": f1,
        "accuracy_misleading": float((flagged == is_dga).mean()),
        "recall_per_family": {
            str(family): {
                "recall": float(flagged[is_dga & (families == family)].mean()),
                "dga_domains": int((is_dga & (families == family)).sum()),
            }
            for family in sorted(set(families[is_dga]))
        },
    }
