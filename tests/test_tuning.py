"""The tuning harness: random search judged on the validation set only (spec "Tuning", Q12)."""

import numpy as np

from dga.detectors import Detector
from dga.tuning import choice, int_range, log_uniform, tune, uniform

# Training is half DGA domains, the validation set a quarter, so the best constant score differs between them.
TRAINING = (["aa", "bb", "cc", "dd"], [1, 1, 0, 0])
VALIDATION = (["ee", "ff", "gg", "hh"], [1, 0, 0, 0])


class ConstantDetector(Detector):
    """Scores every domain label `p`, whatever it learnt. Records every label it is fitted on or scores."""

    name = "constant"
    seen: list[str] = []

    def __init__(self, seed: int, p: float = 0.5):
        super().__init__(seed, p=p)
        self.p = p

    def fit(self, domain_labels, classes, validation=None):
        ConstantDetector.seen += list(domain_labels)
        if validation is not None:
            ConstantDetector.seen += list(validation[0])
        return self

    def score(self, domain_labels):
        ConstantDetector.seen += list(domain_labels)
        return np.full(len(domain_labels), self.p)


def run(trials=20, seed=1, space=None):
    return tune(
        lambda **h: ConstantDetector(seed=seed, **h),
        space or {"p": choice([0.25, 0.5])},
        trials=trials,
        training=TRAINING,
        validation=VALIDATION,
        seed=seed,
    )


def test_chooses_the_hyperparameters_with_the_lowest_validation_log_loss():
    # 0.25 is the best constant score for the validation set (1 DGA domain in 4); 0.5 would be best for training.
    detector = run()

    assert detector.hyperparameters == {"p": 0.25}
    assert detector.tuning["chosen"] == {"p": 0.25}


def test_runs_and_records_exactly_the_trial_budget():
    tuning = run(trials=7).tuning

    assert tuning["trials"] == 7
    assert len(tuning["results"]) == 7


def test_only_training_and_validation_labels_are_ever_seen():
    ConstantDetector.seen = []

    run()

    assert set(ConstantDetector.seen) <= set(TRAINING[0]) | set(VALIDATION[0])
    assert set(VALIDATION[0]) <= set(ConstantDetector.seen)


def test_the_same_seed_tries_the_same_hyperparameters():
    space = {"p": uniform(0.05, 0.95)}

    first, again, other = run(seed=4, space=space), run(seed=4, space=space), run(seed=5, space=space)

    assert first.tuning["results"] == again.tuning["results"]
    assert first.tuning["results"] != other.tuning["results"]


def test_samplers_stay_within_their_ranges():
    space = {"n": int_range(3, 5), "lr": log_uniform(0.01, 0.3)}
    rng = np.random.default_rng(0)

    draws = [{name: sample(rng) for name, sample in space.items()} for _ in range(200)]

    assert {d["n"] for d in draws} == {3, 4, 5}
    assert all(isinstance(d["n"], int) for d in draws)
    assert all(0.01 <= d["lr"] <= 0.3 for d in draws)


def test_trials_run_in_parallel_give_the_same_outcome_as_run_one_by_one():
    space = {"p": uniform(0.05, 0.95)}
    serial = run(trials=6, space=space).tuning
    parallel = tune(
        lambda **h: ConstantDetector(seed=1, **h), space, trials=6, training=TRAINING, validation=VALIDATION,
        seed=1, jobs=2,
    ).tuning

    assert parallel == serial
