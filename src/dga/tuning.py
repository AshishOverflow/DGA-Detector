"""The tuning harness: random search over a detector's hyperparameters, judged on the validation set only (Q12).

    detector = tune(lambda **h: make_detector("rf", seed=1, **h), RandomForestModel.search_space,
                    trials=20, training=(labels, classes), validation=(labels, classes), seed=1)
    detector             # fitted on training with the chosen hyperparameters
    detector.tuning      # chosen hyperparameters, trial budget and every trial's validation log loss

It only ever sees the training split and the validation set, so neither the random test set nor the
family-held-out test set can leak into tuning.
"""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import log_loss

if TYPE_CHECKING:  # detectors import the samplers below, so only import Detector for type hints
    from dga.detectors import Detector

Split = tuple[Sequence[str], Sequence[int]]
Sampler = Callable[[np.random.Generator], object]


def choice(values: Sequence) -> Sampler:
    """One of `values`, each equally likely."""
    return lambda rng: values[int(rng.integers(len(values)))]


def int_range(low: int, high: int) -> Sampler:
    """A whole number from `low` to `high`, both included, each equally likely."""
    return lambda rng: int(rng.integers(low, high + 1))


def uniform(low: float, high: float) -> Sampler:
    """A number between `low` and `high`, evenly spread."""
    return lambda rng: float(rng.uniform(low, high))


def log_uniform(low: float, high: float) -> Sampler:
    """A number between `low` and `high`, evenly spread on a log scale (for learning rates)."""
    return lambda rng: float(np.exp(rng.uniform(np.log(low), np.log(high))))


def tune(
    make_detector: Callable[..., "Detector"],
    search_space: dict[str, Sampler],
    trials: int,
    training: Split,
    validation: Split,
    seed: int,
    jobs: int = 1,
) -> "Detector":
    """Fit one detector per trial on `training`; return the one with the lowest log loss on `validation`.

    That trial's detector is the final model: it was built with the run's seed and fitted on the training split.
    Its `tuning` attribute holds the tuning record.

    `jobs` trials run at once, each in its own process (-1: one per core). Every trial is seeded on its own, so
    the outcome is the same for any `jobs`. Only worth it for detectors that train on few threads.
    """
    rng = np.random.default_rng(seed)
    trial_hyperparameters = [{name: sample(rng) for name, sample in search_space.items()} for _ in range(trials)]
    outcomes = Parallel(n_jobs=jobs, return_as="generator")(
        delayed(_trial)(make_detector, hyperparameters, training, validation) for hyperparameters in trial_hyperparameters
    )

    best: tuple[float, "Detector"] | None = None
    results = []
    for hyperparameters, (loss, detector) in zip(trial_hyperparameters, outcomes):  # in trial order; only the best is kept
        results.append({"hyperparameters": hyperparameters, "validation_log_loss": loss})
        if best is None or loss < best[0]:
            best = (loss, detector)
    best_loss, detector = best
    detector.tuning = {
        "method": "random search",
        "trials": trials,
        "objective": "validation log loss",
        "chosen": detector.hyperparameters,
        "best_validation_log_loss": best_loss,
        "results": results,
    }
    return detector


def _trial(make_detector, hyperparameters, training, validation) -> tuple[float, "Detector"]:
    detector = make_detector(**hyperparameters).fit(*training, validation=validation)
    return float(log_loss(validation[1], detector.score(validation[0]), labels=[0, 1])), detector
