"""Evaluation, tested on hand-built score/class arrays whose answers are worked out by hand (spec Seam 3)."""

import numpy as np
import pytest

from dga.evaluation import choose_operating_point, evaluate, prevalence_adjusted_precision


def test_prevalence_adjusted_precision_reproduces_the_worked_example():
    # TPR 95%, FPR 1%, base rate 1%: 0.0095 / (0.0095 + 0.0099) = 0.4897 (the spec's "≈ 48.7%").
    assert prevalence_adjusted_precision(tpr=0.95, fpr=0.01, base_rate=0.01) == pytest.approx(0.4897, abs=1e-4)


def flagged_share(scores, threshold):
    """A domain is flagged when its score is above the operating point (GLOSSARY)."""
    return float(np.mean(np.asarray(scores) > threshold))


def test_operating_point_hits_the_target_fpr_on_validation():
    # 1,000 legitimate domains with distinct scores 0.000..0.999: FPR 1% means exactly the top 10 are flagged.
    legit = np.arange(1000) / 1000
    dga = np.full(50, 0.5)
    scores = np.concatenate([legit, dga])
    classes = np.array([0] * 1000 + [1] * 50)

    threshold = choose_operating_point(scores, classes, target_fpr=0.01)

    assert flagged_share(legit, threshold) == 0.01


def test_operating_point_never_exceeds_the_target_fpr_when_scores_tie():
    # 20 legitimate domains tie at the top score: flagging any of them would mean FPR 2% > 1%.
    legit = np.array([0.1] * 980 + [0.9] * 20)
    classes = np.zeros(1000, dtype=int)

    threshold = choose_operating_point(legit, classes, target_fpr=0.01)

    assert flagged_share(legit, threshold) == 0.0


# A hand-built test set. At operating point 0.5:
#   legitimate  0.1 0.2 0.3 0.9      -> 1 of 4 flagged (FPR 0.25)
#   family a    0.8 0.6 0.4          -> 2 of 3 flagged
#   family b    0.7 0.2              -> 1 of 2 flagged  (recall 3 of 5 = 0.6)
SCORES = [0.1, 0.2, 0.3, 0.9, 0.8, 0.6, 0.4, 0.7, 0.2]
CLASSES = [0, 0, 0, 0, 1, 1, 1, 1, 1]
FAMILIES = ["", "", "", "", "a", "a", "a", "b", "b"]


@pytest.fixture
def result():
    return evaluate(SCORES, CLASSES, FAMILIES, threshold=0.5)


def test_recall_and_fpr_at_the_operating_point(result):
    assert result["recall"] == pytest.approx(0.6)
    assert result["fpr"] == pytest.approx(0.25)


def test_recall_per_dga_family(result):
    assert result["recall_per_family"] == {
        "a": {"recall": pytest.approx(2 / 3), "dga_domains": 3},
        "b": {"recall": pytest.approx(0.5), "dga_domains": 2},
    }


def test_prevalence_adjusted_precision_at_base_rates_1_and_0_1_percent(result):
    # Recall 0.6 and FPR 0.25: 0.006 / (0.006 + 0.2475) and 0.0006 / (0.0006 + 0.24975).
    assert result["prevalence_adjusted_precision"] == {
        "0.01": pytest.approx(0.023669, abs=1e-6),
        "0.001": pytest.approx(0.0023967, abs=1e-7),
    }


def test_threshold_free_and_class_mix_metrics(result):
    # ROC-AUC: of the 20 (DGA, legitimate) pairs, the DGA domain scores higher in 13 and ties in 1.
    assert result["roc_auc"] == pytest.approx(13.5 / 20)
    # PR-AUC (average precision): recall steps of 1/5 at precisions 1/2, 2/3, 3/4, 4/5 and 5/8.
    assert result["pr_auc"] == pytest.approx((1 / 2 + 2 / 3 + 3 / 4 + 4 / 5 + 5 / 8) / 5)
    # At the operating point: 3 TP, 1 FP, 3 TN, 2 FN. Precision 0.75, recall 0.6.
    assert result["f1"] == pytest.approx(2 * 0.75 * 0.6 / (0.75 + 0.6))
    assert result["accuracy_misleading"] == pytest.approx(6 / 9)
