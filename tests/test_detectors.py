"""Every detector through the one detector interface: fit, score, save, load (spec Seam 2)."""

import numpy as np
import pytest

from dga.detectors import DETECTORS, load_detector, make_detector
from dga.features import FEATURE_NAMES

# Short legitimate domain labels and long DGA domain labels, with some overlap in length.
LABELS = ["google", "amazon", "bbc", "wikipedia", "github", "qzxkvbnmwrtplkjh", "a0109fb40be0cd83", "hasdeprivingabsolute", "imobaiuabuxwiyll", "news"]
CLASSES = [0, 0, 0, 0, 0, 1, 1, 1, 1, 0]
UNSEEN = ["openai", "x7f9kq2zzvbnmqwe", "", "thisisaverylongbutlegitimatelabel"]


def fitted(name, seed=1):
    detector = make_detector(name, seed=seed)
    detector.fit(LABELS, CLASSES)
    return detector


@pytest.mark.parametrize("name", DETECTORS)
def test_scores_are_probabilities_one_per_input(name):
    scores = fitted(name).score(UNSEEN)

    assert scores.shape == (len(UNSEEN),)
    assert np.all((scores >= 0) & (scores <= 1))


@pytest.mark.parametrize("name", DETECTORS)
def test_scores_are_deterministic_for_a_fixed_seed(name):
    np.testing.assert_array_equal(fitted(name, seed=3).score(UNSEEN), fitted(name, seed=3).score(UNSEEN))


@pytest.mark.parametrize("name", DETECTORS)
def test_save_and_load_round_trip_to_identical_scores(name, tmp_path):
    detector = fitted(name)
    detector.save(tmp_path / "model.joblib")

    loaded = load_detector(tmp_path / "model.joblib")

    np.testing.assert_array_equal(loaded.score(UNSEEN), detector.score(UNSEEN))
    assert loaded.hyperparameters == detector.hyperparameters


def test_length_baseline_scores_longer_labels_as_more_likely_dga():
    # The training labels make DGA domains the long ones, so the score must rise with length alone.
    scores = fitted("len").score(["abc", "abcdefgh", "abcdefghijklmnopqrst"])

    assert scores[0] < scores[1] < scores[2]


def test_length_baseline_gives_labels_of_equal_length_equal_scores():
    scores = fitted("len").score(["google", "zzzzzz"])

    assert scores[0] == scores[1]


def test_entropy_baseline_scores_higher_entropy_labels_as_more_likely_dga():
    # The training DGA domains have the spread-out characters, so the score must rise with entropy alone.
    scores = fitted("ent").score(["aaaa", "aabb", "abcd", "abcdefghijklmnop"])

    assert scores[0] < scores[1] < scores[2] < scores[3]


def test_entropy_baseline_gives_labels_of_equal_entropy_equal_scores():
    # Both are two characters in equal shares (1 bit), with different length and characters.
    scores = fitted("ent").score(["abab", "xyyxxyyxxy"])

    assert scores[0] == scores[1]


def test_entropy_baseline_shows_all_eight_feature_values_by_name():
    features = fitted("ent").feature_step.features("google")

    assert list(features) == list(FEATURE_NAMES)


def test_validation_labels_never_reach_the_bigram_model():
    # Legitimate validation labels are passed to fit for early stopping; the bigram score must not learn from them.
    without = fitted("ent").feature_step
    with_validation = make_detector("ent", seed=1).fit(
        LABELS, CLASSES, validation=(["qzxkvbnm", "zzzzqqqq"], [0, 0])
    ).feature_step

    for label in ["qzxkvbnm", "google", "zzzz"]:
        assert with_validation.features(label)["bigram_score"] == without.features(label)["bigram_score"]


@pytest.mark.parametrize("name", ["rf", "xgb"])
def test_feature_based_models_show_all_eight_feature_values_by_name(name):
    features = fitted(name).feature_step.features("google")

    assert list(features) == list(FEATURE_NAMES)


@pytest.mark.parametrize("name", ["rf", "xgb"])
def test_feature_based_models_score_a_random_label_above_a_legitimate_one(name):
    scores = fitted(name).score(["facebook", "qxkzvbnmwrtpljhg"])

    assert scores[0] < scores[1]


@pytest.mark.parametrize(
    ("name", "tuned"),
    [("rf", {"n_estimators", "max_depth"}), ("xgb", {"n_estimators", "max_depth", "learning_rate"})],
)
def test_feature_based_models_search_tree_count_and_depth(name, tuned):
    space = DETECTORS[name].search_space
    detector = make_detector(name, seed=1, **{h: sample(np.random.default_rng(0)) for h, sample in space.items()})

    assert set(space) == tuned
    assert set(detector.hyperparameters) == tuned
