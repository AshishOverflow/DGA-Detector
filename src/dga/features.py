"""The feature step: turns a domain label into engineered features (spec "Features", Q16).

    step = FeatureStep().fit(domain_labels, classes)   # classes: 1 = DGA domain, 0 = legitimate domain
    step.features("google")                            # -> {"length": 6.0, "entropy": 1.918..., ...}

The step is fitted because the bigram score needs a bigram model of legitimate domain labels (Q10).
"""

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

FEATURE_NAMES = (
    "length",
    "entropy",
    "vowel_share",
    "digit_share",
    "longest_consonant_run",
    "distinct_char_share",
    "hyphen_count",
    "bigram_score",
)
VOWELS = frozenset("aeiou")
START, END = "^", "$"
# What can follow a character in a padded domain label: a-z, 0-9, hyphen, or the end.
NEXT_SYMBOLS = 26 + 10 + 1 + 1


class FeatureStep:
    """Computes the eight engineered features. Fit it on the training split before use (Q10)."""

    def __init__(self):
        self._bigrams: Counter | None = None
        self._starts: Counter = Counter()

    def fit(self, domain_labels: Sequence[str], classes: Sequence[int]) -> "FeatureStep":
        """Fit the bigram model on the legitimate domain labels (class 0) only; DGA domains are ignored."""
        self._bigrams = Counter()
        self._starts = Counter()
        for label, is_dga in zip(domain_labels, classes, strict=True):
            if is_dga:
                continue
            for a, b in _bigrams(label):
                self._bigrams[a, b] += 1
                self._starts[a] += 1
        return self

    def features(self, domain_label: str, names: Sequence[str] = FEATURE_NAMES) -> dict[str, float]:
        """The named features of one domain label, in the order asked for (all eight by default)."""
        return {name: float(_FEATURES[name](self, domain_label)) for name in names}

    def transform(self, domain_labels: Sequence[str], names: Sequence[str] = FEATURE_NAMES) -> np.ndarray:
        """Feature matrix, one row per domain label and one column per name. Unscaled (Q16)."""
        return np.array([list(self.features(label, names).values()) for label in domain_labels], dtype=float).reshape(
            len(domain_labels), len(names)
        )

    def _bigram_score(self, label: str) -> float:
        """Mean log-probability of the padded label's bigrams, add-one smoothed."""
        if self._bigrams is None:
            raise RuntimeError("FeatureStep must be fitted on training domain labels before computing features")
        pairs = _bigrams(label)
        return sum(
            math.log((self._bigrams[a, b] + 1) / (self._starts[a] + NEXT_SYMBOLS)) for a, b in pairs
        ) / len(pairs)


def _vowel_share(label: str) -> float:
    """Vowels / letters, so a label with no letters gets 0 instead of a division by zero (story 31)."""
    letters = sum(ch.isalpha() for ch in label)
    return sum(ch in VOWELS for ch in label) / letters if letters else 0.0


def _share(count: int, label: str) -> float:
    return count / len(label) if label else 0.0


def _entropy(label: str) -> float:
    """Shannon entropy in bits of the label's character distribution."""
    n = len(label)
    return -sum(c / n * math.log2(c / n) for c in Counter(label).values()) if n else 0.0


def _bigrams(label: str) -> list[tuple[str, str]]:
    padded = START + label + END
    return list(zip(padded, padded[1:]))


def _longest_consonant_run(label: str) -> int:
    """Longest stretch of consecutive letters that are not vowels; digits and hyphens break a run."""
    longest = run = 0
    for ch in label:
        run = run + 1 if ch.isalpha() and ch not in VOWELS else 0
        longest = max(longest, run)
    return longest


_FEATURES = {
    "length": lambda step, label: len(label),
    "entropy": lambda step, label: _entropy(label),
    "vowel_share": lambda step, label: _vowel_share(label),
    "digit_share": lambda step, label: _share(sum(ch.isdigit() for ch in label), label),
    "longest_consonant_run": lambda step, label: _longest_consonant_run(label),
    "distinct_char_share": lambda step, label: _share(len(set(label)), label),
    "hyphen_count": lambda step, label: label.count("-"),
    "bigram_score": lambda step, label: step._bigram_score(label),
}
assert tuple(_FEATURES) == FEATURE_NAMES
