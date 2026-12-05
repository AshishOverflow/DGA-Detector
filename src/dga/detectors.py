"""Detectors: every model behind one interface, so training, evaluation and the demo treat them alike (spec Seam 2).

    detector = make_detector("len", seed=1)
    detector.fit(domain_labels, classes)           # classes: 1 = DGA domain, 0 = legitimate domain
    detector.score(domain_labels)                  # -> probability of being a DGA domain, one per label
    detector.save(path); load_detector(path)
"""

import math
import os
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from dga.characters import CNNNetwork, LSTMNetwork, encode, encode_split, parameter_count, predict_logits, train_network
from dga.features import FeatureStep
from dga.tuning import Sampler, choice, int_range, log_uniform, uniform


class Detector:
    """Shared by all detectors. Subclasses set `name` and implement `fit` and `score`.

    A tunable detector also sets `search_space`: hyperparameter name -> sampler, searched by `dga.tuning.tune`,
    and `tuning_jobs`, how many trials run at once (-1: one per core, for detectors that train on one thread).
    `tuning` is the tuning record of a tuned detector (None if it was not tuned); the train command sets
    `training_seconds`, the wall-clock time of tuning plus training. Character-level models also record
    `training_history` (epochs run, validation loss per epoch) and `parameter_count`.
    """

    name: str
    search_space: dict[str, Sampler] = {}
    tuning_jobs: int = 1
    tuning: dict | None = None
    training_seconds: float | None = None
    training_history: dict | None = None
    parameter_count: int | None = None

    def __init__(self, seed: int, **hyperparameters):
        self.seed = seed
        self.hyperparameters = hyperparameters

    def fit(
        self,
        domain_labels: Sequence[str],
        classes: Sequence[int],
        validation: tuple[Sequence[str], Sequence[int]] | None = None,
    ) -> "Detector":
        """Learn from training domain labels. `validation` is there for models that stop early on it."""
        raise NotImplementedError

    def score(self, domain_labels: Sequence[str]) -> np.ndarray:
        """Probability of being a DGA domain for each domain label, as a 1-D array."""
        raise NotImplementedError

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)


class LengthBaseline(Detector):
    """Baseline model: logistic regression on the domain label's length alone (Q9)."""

    name = "len"

    def __init__(self, seed: int, C: float = 1.0):
        super().__init__(seed, C=C)
        self._model = LogisticRegression(C=C, random_state=seed)

    def fit(self, domain_labels, classes, validation=None):
        self._model.fit(_lengths(domain_labels), np.asarray(classes))
        return self

    def score(self, domain_labels):
        return self._model.predict_proba(_lengths(domain_labels))[:, 1]


class EntropyBaseline(Detector):
    """Baseline model: logistic regression on the domain label's Shannon entropy alone (Q9).

    `feature_step` is the fitted feature step, so all eight feature values can be shown next to the score.
    """

    name = "ent"

    def __init__(self, seed: int, C: float = 1.0):
        super().__init__(seed, C=C)
        self.feature_step = FeatureStep()
        self._model = LogisticRegression(C=C, random_state=seed)

    def fit(self, domain_labels, classes, validation=None):
        self.feature_step.fit(domain_labels, classes)
        self._model.fit(self._entropies(domain_labels), np.asarray(classes))
        return self

    def score(self, domain_labels):
        return self._model.predict_proba(self._entropies(domain_labels))[:, 1]

    def _entropies(self, domain_labels):
        return self.feature_step.transform(domain_labels, names=["entropy"])


class FeatureModel(Detector):
    """Feature-based model: a tree ensemble on all eight engineered features, unscaled (Q16).

    `feature_step` is the fitted feature step, so all eight feature values can be shown next to the score.
    """

    def __init__(self, seed: int, **hyperparameters):
        super().__init__(seed, **hyperparameters)
        self.feature_step = FeatureStep()
        self._model = self._classifier(seed, **hyperparameters)

    def _classifier(self, seed, **hyperparameters):
        raise NotImplementedError

    def fit(self, domain_labels, classes, validation=None):
        self.feature_step.fit(domain_labels, classes)
        self._model.fit(self.feature_step.transform(domain_labels), np.asarray(classes))
        # Train on every core, score on one, like the other detectors: a thread pool per call would dominate the
        # single-domain latency and make the speed comparison unfair.
        self._model.set_params(n_jobs=1)
        return self

    def score(self, domain_labels):
        return self._model.predict_proba(self.feature_step.transform(domain_labels))[:, 1]


class RandomForestModel(FeatureModel):
    """Random Forest: bagged decision trees (story 42). Tuned: tree count and depth (Q12)."""

    name = "rf"
    search_space = {"n_estimators": int_range(50, 400), "max_depth": int_range(4, 30)}

    def __init__(self, seed: int, n_estimators: int = 200, max_depth: int = 20):
        super().__init__(seed, n_estimators=n_estimators, max_depth=max_depth)

    def _classifier(self, seed, **hyperparameters):
        return RandomForestClassifier(random_state=seed, n_jobs=-1, **hyperparameters)


class XGBoostModel(FeatureModel):
    """XGBoost: boosted decision trees (story 43). Tuned: tree count, depth and learning rate (Q12)."""

    name = "xgb"
    search_space = {
        "n_estimators": int_range(50, 500),
        "max_depth": int_range(2, 10),
        "learning_rate": log_uniform(0.01, 0.3),
    }

    def __init__(self, seed: int, n_estimators: int = 200, max_depth: int = 6, learning_rate: float = 0.1):
        super().__init__(seed, n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate)

    def _classifier(self, seed, **hyperparameters):
        return XGBClassifier(random_state=seed, n_jobs=-1, tree_method="hist", **hyperparameters)


class CharacterModel(Detector):
    """Character-level model: a neural network over the encoded characters of the domain label (dga.characters).

    Trained by the shared loop: early stopping on the validation set's loss when `fit` is given one, keeping the
    best epoch's weights. Subclasses build the network in `_network`. Training is seeded and runs on a fixed number
    of threads, `training_threads`, never on as many as the machine has: so a seed gives the same model every time
    on a machine, whether or not tuning trials run in parallel (summing in a different thread order changes the
    last digits of the weights).

    Tuning trials run side by side at `training_threads` each, enough of them to keep every core busy.
    """

    training_threads = 1
    tuning_jobs = -1

    def __init__(self, seed: int, learning_rate: float, **hyperparameters):
        super().__init__(seed, learning_rate=learning_rate, **hyperparameters)
        self.network = None

    def _network(self) -> torch.nn.Module:
        raise NotImplementedError

    def fit(self, domain_labels, classes, validation=None):
        threads = torch.get_num_threads()
        torch.set_num_threads(self.training_threads)
        try:
            with torch.random.fork_rng():  # seed weights and dropout without touching the caller's random state
                torch.manual_seed(self.seed)
                self.network = self._network()
                self.training_history = train_network(
                    self.network,
                    encode_split(domain_labels, classes),
                    None if validation is None else encode_split(*validation),
                    learning_rate=self.hyperparameters["learning_rate"],
                    seed=self.seed,
                )
        finally:
            torch.set_num_threads(threads)
        self.parameter_count = parameter_count(self.network)
        return self

    def score(self, domain_labels):
        # In float64: a float32 sigmoid rounds every logit above ~17 to exactly 1.0, tying the top scores.
        return torch.sigmoid(predict_logits(self.network, *encode(domain_labels)).double()).numpy()


class LSTMModel(CharacterModel):
    """LSTM: reads the domain label one character at a time (story 44). Tuned: learning rate, dropout, hidden size."""

    name = "lstm"
    search_space = {
        "learning_rate": log_uniform(3e-4, 1e-2),
        "dropout": uniform(0.0, 0.5),
        "hidden_size": choice([32, 64, 96, 128]),
    }

    def __init__(self, seed: int, learning_rate: float = 1e-3, dropout: float = 0.2, hidden_size: int = 64):
        super().__init__(seed, learning_rate=learning_rate, dropout=dropout, hidden_size=hidden_size)

    def _network(self):
        return LSTMNetwork(hidden_size=self.hyperparameters["hidden_size"], dropout=self.hyperparameters["dropout"])


class CNNModel(CharacterModel):
    """1D-CNN: finds character n-gram patterns anywhere in the domain label (story 45). Tuned: learning rate,
    dropout, filter count (per kernel width)."""

    name = "cnn"
    # Unlike the LSTM, convolutions split across threads: an epoch takes ~3x less time on 4 threads than on 1,
    # and more time beyond 4. Trials then run 4 threads each, enough of them to keep every core busy (see
    # docs/design-decisions.md, ticket 07).
    training_threads = 4
    tuning_jobs = math.ceil((os.cpu_count() or 1) / training_threads)
    search_space = {
        "learning_rate": log_uniform(3e-4, 1e-2),
        "dropout": uniform(0.0, 0.5),
        "filters": choice([32, 64, 96, 128]),
    }

    def __init__(self, seed: int, learning_rate: float = 1e-3, dropout: float = 0.2, filters: int = 64):
        super().__init__(seed, learning_rate=learning_rate, dropout=dropout, filters=filters)

    def _network(self):
        return CNNNetwork(filters=self.hyperparameters["filters"], dropout=self.hyperparameters["dropout"])


DETECTORS: dict[str, type[Detector]] = {
    d.name: d for d in (LengthBaseline, EntropyBaseline, RandomForestModel, XGBoostModel, LSTMModel, CNNModel)
}


def make_detector(name: str, seed: int, **hyperparameters) -> Detector:
    if name not in DETECTORS:
        raise ValueError(f"unknown detector {name!r}; choose from {', '.join(DETECTORS)}")
    return DETECTORS[name](seed=seed, **hyperparameters)


def load_detector(path: Path) -> Detector:
    return joblib.load(path)


def _lengths(domain_labels: Sequence[str]) -> np.ndarray:
    return np.array([[len(label)] for label in domain_labels], dtype=float)
