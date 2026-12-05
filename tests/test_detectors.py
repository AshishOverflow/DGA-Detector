"""Every detector through the one detector interface: fit, score, save, load (spec Seam 2)."""

import os

import numpy as np
import pytest
from sklearn.metrics import log_loss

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


@pytest.mark.parametrize("name", ["lstm", "cnn"])
def test_character_level_score_does_not_depend_on_the_rest_of_the_batch(name):
    # Padding is skipped (LSTM: packed sequences; CNN: windows starting in padding are left out of the max pool),
    # so a short label scores the same next to long labels as on its own.
    detector = fitted(name)
    alone = detector.score(["bbc"])[0]

    for batch in (["bbc", "thisisaverylongbutlegitimatelabel"], ["a" * 63, "x7f9", "bbc"]):
        scores = detector.score(batch)
        assert scores[batch.index("bbc")] == pytest.approx(alone, abs=1e-6)


def test_lstm_stops_early_on_validation_loss_and_keeps_the_best_epoch():
    # The validation classes are the training classes flipped, so learning the training split makes validation
    # loss worse: training must stop PATIENCE epochs after the best one and keep that epoch's weights.
    flipped = [1 - c for c in CLASSES]
    detector = make_detector("lstm", seed=1, learning_rate=0.01).fit(LABELS, CLASSES, validation=(LABELS, flipped))
    history = detector.training_history

    assert history["epochs"] == history["best_epoch"] + 3 < 20
    assert history["stopped_early"]
    assert len(history["validation_losses"]) == history["epochs"]
    assert history["best_validation_loss"] == min(history["validation_losses"])
    assert log_loss(flipped, detector.score(LABELS)) == pytest.approx(history["best_validation_loss"], rel=1e-5)


def test_lstm_trains_the_full_epoch_budget_when_validation_loss_keeps_improving():
    detector = make_detector("lstm", seed=1).fit(LABELS, CLASSES, validation=(LABELS, CLASSES))

    assert detector.training_history["epochs"] == 20
    assert not detector.training_history["stopped_early"]


def test_lstm_records_its_parameter_count():
    # 38x32 embedding + LSTM 4x(64x32 + 64x64 + 2x64) + linear 64 + 1, worked out from Q17's sizes.
    assert fitted("lstm").parameter_count == 1216 + 25088 + 65


def test_cnn_records_its_parameter_count():
    # 38x32 embedding + convolutions 64x32x(2+3+4+5) weights + 4x64 biases + linear 4x64 + 1, from Q17's sizes.
    assert fitted("cnn").parameter_count == 1216 + 28672 + 256 + 257


def test_cnn_tuning_keeps_every_core_busy():
    # Trials at training_threads each, enough of them to cover every core: the last may share a core.
    cnn = DETECTORS["cnn"]
    cores = os.cpu_count() or 1

    assert cnn.tuning_jobs * cnn.training_threads >= cores
    assert (cnn.tuning_jobs - 1) * cnn.training_threads < cores


def test_cnn_searches_learning_rate_dropout_and_filter_count():
    space = DETECTORS["cnn"].search_space
    detector = make_detector("cnn", seed=1, **{h: sample(np.random.default_rng(0)) for h, sample in space.items()})

    assert set(space) == {"learning_rate", "dropout", "filters"}
    assert set(detector.hyperparameters) == set(space)
    assert detector.hyperparameters["filters"] in {32, 64, 96, 128}
