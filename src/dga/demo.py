"""What the demo shows for one input, built only from the shared code (spec stories 64-68, Q14).

    saved = load_saved_detectors(Path("models"), Path("results"))
    result = classify("https://cdn.18qj4q71dic8kz1kb0d791xx10of.co.uk/path", saved)   # Classification, or a reason (str)

The demo (app/demo.py) only lays this out. Extraction, features, scoring and the flag rule all come from
the same modules the pipeline uses, so the demo can't drift from what was evaluated.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from dga.detectors import Detector, load_detector
from dga.evaluation import is_flagged
from dga.extraction import ExtractedDomain, extract_domain_label, why_no_domain_label
from dga.features import FEATURE_NAMES
from dga.reporting import MODEL_NAMES, model_order

FEATURE_LABELS = {
    "length": "Length (characters)",
    "entropy": "Shannon entropy (bits)",
    "vowel_share": "Vowel share (vowels ÷ letters)",
    "digit_share": "Digit share",
    "longest_consonant_run": "Longest consonant run",
    "distinct_char_share": "Distinct-character share",
    "hyphen_count": "Hyphen count",
    "bigram_score": "Bigram score (mean log-probability)",
}
assert tuple(FEATURE_LABELS) == FEATURE_NAMES


@dataclass(frozen=True)
class Example:
    """An input the demo offers as a button, with what it shows. Captions describe behaviour, not exact
    verdict counts, because the verdicts come from whatever models are in models/."""

    button: str
    input: str
    caption: str


EXAMPLES = (
    Example(
        "DGA: all flag",
        "https://cdn.18qj4q71dic8kz1kb0d791xx10of.co.uk/path",
        "A zeus-newgoz domain, a family seen in training. The `cdn.` subdomain and the `co.uk` suffix are removed, "
        "and the long, random, digit-heavy label that's left is the easiest kind for every detector to catch.",
    ),
    Example(
        "Legitimate",
        "www.google.com",
        "A legitimate domain. The `www.` subdomain is removed, and `google` scores low with every detector.",
    ),
    Example(
        "Unseen family: models split",
        "a0157b3850819f1a75e15514a6a5d4bfef.com",
        "dyre, a family held out of training. The character-level models (LSTM, 1D-CNN) catch it from local "
        "digit-hex patterns. The feature-based models (Random Forest, XGBoost) miss it, because no training family "
        "had features like these. The length-only baseline catches it only because every dyre label is 34 "
        "characters long.",
    ),
    Example(
        "Known miss",
        "https://x7f9kq2.co.uk/path",
        "It looks random, but no detector flags it. In training, short labels mixing letters and digits are "
        "all legitimate (`api288o`, `go360iq`, ...), so `x7f9kq2` looks like a brand. See *Known limitation* "
        "in the README.",
    ),
    Example(
        "IP address",
        "http://192.168.0.1/login",
        "An IP address has no domain label, so there is nothing for a detector to score.",
    ),
)


@dataclass(frozen=True)
class SavedDetector:
    """A trained detector from models/, with its frozen operating point from results/ (None if not evaluated)."""

    model: str
    seed: int
    detector: Detector
    threshold: float | None

    @property
    def display_name(self) -> str:
        return MODEL_NAMES.get(self.model, self.model)


@dataclass(frozen=True)
class Verdict:
    saved: SavedDetector
    score: float
    flagged: bool | None  # None: no operating point yet


@dataclass(frozen=True)
class Classification:
    extracted: ExtractedDomain
    verdicts: list[Verdict]
    # Readable feature name -> value, per detector with a feature step ("Random Forest seed 1", ...).
    features: dict[str, dict[str, float]]


def load_saved_detectors(models_dir: Path, results_dir: Path) -> list[SavedDetector]:
    """Every saved detector (<model>_<seed>.joblib), in report order, so new detectors appear by themselves.

    The operating point is the one scripts/04_evaluate.py froze in results/<model>_<seed>.json.
    """
    saved = []
    for path in Path(models_dir).glob("*.joblib"):
        detector = load_detector(path)
        result = Path(results_dir) / f"{path.stem}.json"
        threshold = json.loads(result.read_text(encoding="utf-8"))["operating_point"]["threshold"] if result.exists() else None
        saved.append(SavedDetector(detector.name, detector.seed, detector, threshold))
    order = model_order(s.model for s in saved)
    return sorted(saved, key=lambda s: (order.index(s.model), s.seed))


def classify(raw: str, saved: list[SavedDetector]) -> Classification | str:
    """Score `raw` with every saved detector, or say in plain words why it has no domain label."""
    extracted = extract_domain_label(raw)
    if extracted is None:
        return why_no_domain_label(raw)
    label = extracted.domain_label
    verdicts = []
    features = {}
    for s in saved:
        score = float(s.detector.score([label])[0])
        flagged = None if s.threshold is None else bool(is_flagged([score], s.threshold)[0])
        verdicts.append(Verdict(s, score, flagged))
        step = getattr(s.detector, "feature_step", None)
        if step is not None:
            values = step.features(label)
            features[f"{s.display_name} seed {s.seed}"] = {FEATURE_LABELS[n]: values[n] for n in FEATURE_NAMES}
    return Classification(extracted, verdicts, features)
