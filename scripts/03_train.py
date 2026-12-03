"""Train one model with one seed on the frozen training split and save it to models/<model>_<seed>.joblib.

Usage: python scripts/03_train.py <model> <seed>        e.g. python scripts/03_train.py len 1

Models: see dga.detectors.DETECTORS. Reads data/processed/ (written by 02_build_dataset.py).
The validation set is passed to fit for models that stop early on it; it never sets the operating point here.
"""

import argparse
import sys
import time
from pathlib import Path

from dga.dataset import load_split
from dga.detectors import DETECTORS, make_detector

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", choices=list(DETECTORS))
    parser.add_argument("seed", type=int)
    args = parser.parse_args()

    training = load_split(PROCESSED, "training")
    validation = load_split(PROCESSED, "validation")

    detector = make_detector(args.model, seed=args.seed)
    start = time.perf_counter()
    detector.fit(
        list(training["domain_label"]),
        training["is_dga"].to_numpy(),
        validation=(list(validation["domain_label"]), validation["is_dga"].to_numpy()),
    )
    seconds = time.perf_counter() - start

    path = model_path(args.model, args.seed)
    detector.save(path)
    print(f"Trained {args.model} (seed {args.seed}, {detector.hyperparameters}) on {len(training):,} domain labels in {seconds:.1f}s")
    print(f"Saved {path.relative_to(ROOT)}")
    return 0


def model_path(model: str, seed: int) -> Path:
    return MODELS / f"{model}_{seed}.joblib"


if __name__ == "__main__":
    sys.exit(main())
