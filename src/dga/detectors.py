"""Detectors: every model behind one interface, so training, evaluation and the demo treat them alike (spec Seam 2).

    detector = make_detector("len", seed=1)
    detector.fit(domain_labels, classes)           # classes: 1 = DGA domain, 0 = legitimate domain
    detector.score(domain_labels)                  # -> probability of being a DGA domain, one per label
    detector.save(path); load_detector(path)
"""

from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from dga.features import FeatureStep


class Detector:
    """Shared by all detectors. Subclasses set `name` and implement `fit` and `score`."""

    name: str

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


DETECTORS: dict[str, type[Detector]] = {d.name: d for d in (LengthBaseline, EntropyBaseline)}


def make_detector(name: str, seed: int, **hyperparameters) -> Detector:
    if name not in DETECTORS:
        raise ValueError(f"unknown detector {name!r}; choose from {', '.join(DETECTORS)}")
    return DETECTORS[name](seed=seed, **hyperparameters)


def load_detector(path: Path) -> Detector:
    return joblib.load(path)


def _lengths(domain_labels: Sequence[str]) -> np.ndarray:
    return np.array([[len(label)] for label in domain_labels], dtype=float)
