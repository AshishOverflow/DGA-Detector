"""The feature step: eight named engineered features per domain label, checked on hand-computed examples (spec Seam 2, Q16)."""

import math

import pytest

from dga.features import FEATURE_NAMES, FeatureStep

LEGITIMATE = ["google", "amazon", "facebook"]


def fitted(labels=LEGITIMATE, classes=None):
    return FeatureStep().fit(labels, [0] * len(labels) if classes is None else classes)


def test_google_has_entropy_of_about_1_92():
    # g, o twice each and l, e once in six characters: -2(1/3 log2 1/3) - 2(1/6 log2 1/6) = 1.918
    assert fitted().features("google")["entropy"] == pytest.approx(1.918, abs=1e-3)


def test_lexical_features_of_a_hyphenated_label_with_digits():
    # "strength-42": 11 characters, 8 letters of which 1 vowel (e), 2 digits, 1 hyphen,
    # consonant runs "str" and "ngth", 10 distinct characters (t appears twice).
    features = fitted().features("strength-42")

    assert features["length"] == 11
    assert features["vowel_share"] == pytest.approx(1 / 8)
    assert features["digit_share"] == pytest.approx(2 / 11)
    assert features["longest_consonant_run"] == 4
    assert features["distinct_char_share"] == pytest.approx(10 / 11)
    assert features["hyphen_count"] == 1


def test_bigram_score_is_mean_log_probability_under_add_one_smoothing():
    # Fitted on the single legitimate label "ab", padded as ^ab$: bigrams ^a, ab, b$ seen once each.
    # Each start character is followed by one of 38 symbols (a-z, 0-9, hyphen, end), so with add-one
    # smoothing a seen bigram gets (1 + 1) / (1 + 38) and an unseen one 1 / (1 + 38).
    step = fitted(["ab"])

    assert step.features("ab")["bigram_score"] == pytest.approx(math.log(2 / 39))
    assert step.features("ba")["bigram_score"] == pytest.approx(math.log(1 / 39))


PROBES = ["google", "qzxkvbnm", "a0109fb4", "news-24", "x"]


def bigram_scores(step):
    return [step.features(label)["bigram_score"] for label in PROBES]


def test_bigram_score_ignores_dga_domain_labels_in_the_fitting_data():
    legitimate_only = fitted(LEGITIMATE)
    with_dga = fitted(LEGITIMATE + ["qzxkvbnm", "a0109fb4"], classes=[0, 0, 0, 1, 1])

    assert bigram_scores(with_dga) == bigram_scores(legitimate_only)


def test_scoring_labels_from_other_splits_never_changes_the_bigram_model():
    # The only way labels reach the bigram model is fit(); computing features is read-only,
    # so test-split labels seen at evaluation time cannot leak into it.
    step = fitted()
    before = bigram_scores(step)

    for test_label in ["qzxkvbnm", "qzxkvbnm", "a0109fb4"] * 100:
        step.features(test_label)

    assert bigram_scores(step) == before


def test_every_label_gets_all_eight_features_by_name():
    assert len(FEATURE_NAMES) == 8
    for label in ["google", "12345", "x", "a-b-c"]:
        assert list(fitted().features(label)) == list(FEATURE_NAMES)


def test_all_digit_label():
    features = fitted().features("12345")

    assert features["entropy"] == pytest.approx(math.log2(5))
    assert features["digit_share"] == 1
    assert features["vowel_share"] == 0
    assert features["longest_consonant_run"] == 0
    assert features["distinct_char_share"] == 1


def test_label_with_no_letters_has_zero_vowel_share_instead_of_dividing_by_zero():
    features = fitted().features("4-2")

    assert features["vowel_share"] == 0
    assert features["digit_share"] == pytest.approx(2 / 3)
    assert features["hyphen_count"] == 1


def test_single_character_label():
    features = fitted().features("x")

    assert features["length"] == 1
    assert features["entropy"] == 0
    assert features["longest_consonant_run"] == 1
    assert features["distinct_char_share"] == 1
    # The 3 fitted labels give ^ three bigrams, none of them ^x, so ^x gets 1 / (3 + 38);
    # x never appears in them, so x$ gets 1 / (0 + 38).
    assert features["bigram_score"] == pytest.approx((math.log(1 / 41) + math.log(1 / 38)) / 2)


def test_empty_label_gets_zero_features_and_a_finite_bigram_score():
    features = fitted().features("")

    assert [features[name] for name in FEATURE_NAMES[:-1]] == [0] * 7
    # Only the bigram ^$, never seen (^ starts 3 bigrams): log(1 / (3 + 38)).
    assert features["bigram_score"] == pytest.approx(math.log(1 / 41))


def test_features_before_fitting_is_a_clear_error():
    with pytest.raises(RuntimeError, match="fitted"):
        FeatureStep().features("google")
