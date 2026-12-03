"""Every detector through the one detector interface: fit, score, save, load (spec Seam 2)."""

import numpy as np
import pytest

from dga.detectors import DETECTORS, load_detector, make_detector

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
