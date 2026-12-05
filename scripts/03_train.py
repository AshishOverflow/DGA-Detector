"""Train one model with one seed on the frozen training split and save it to models/<model>_<seed>.joblib.

Usage: python scripts/03_train.py <model> <seed>        e.g. python scripts/03_train.py len 1

Models: see dga.detectors.DETECTORS. Reads data/processed/ (written by 02_build_dataset.py).
The validation set is passed to fit for models that stop early on it; it never sets the operating point here.
A detector with a search space is tuned first: TRIALS random-search trials, each judged on the validation set
(dga.tuning), several at once if the detector declares `tuning_jobs`. The chosen hyperparameters and the tuning
record are saved with the model.
"""

import argparse
import sys
import time
from pathlib import Path

from dga.dataset import load_split
from dga.detectors import DETECTORS, make_detector
from dga.tuning import tune

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
# Q12: every tunable detector gets the same budget of random-search trials.
TRIALS = 20


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", choices=list(DETECTORS))
    parser.add_argument("seed", type=int)
    args = parser.parse_args()

    training = load_split(PROCESSED, "training")
    validation = load_split(PROCESSED, "validation")

    training_data = (list(training["domain_label"]), training["is_dga"].to_numpy())
    validation_data = (list(validation["domain_label"]), validation["is_dga"].to_numpy())
    search_space = DETECTORS[args.model].search_space

    start = time.perf_counter()
    if search_space:
        detector = tune(
            lambda **hyperparameters: make_detector(args.model, seed=args.seed, **hyperparameters),
            search_space,
            trials=TRIALS,
            training=training_data,
            validation=validation_data,
            seed=args.seed,
            jobs=DETECTORS[args.model].tuning_jobs,
        )
        print(f"Tuned with {TRIALS} trials: best validation log loss {detector.tuning['best_validation_log_loss']:.4f}")
    else:
        detector = make_detector(args.model, seed=args.seed).fit(*training_data, validation=validation_data)
    seconds = time.perf_counter() - start
    detector.training_seconds = seconds

    path = model_path(args.model, args.seed)
    detector.save(path)
    print(f"Trained {args.model} (seed {args.seed}, {detector.hyperparameters}) on {len(training):,} domain labels in {seconds:.1f}s")
    if detector.training_history is not None:
        h = detector.training_history
        print(f"Final model: {h['epochs']} epochs, best epoch {h['best_epoch']}, {detector.parameter_count:,} parameters")
    print(f"Saved {path.relative_to(ROOT)}")
    return 0


def model_path(model: str, seed: int) -> Path:
    return MODELS / f"{model}_{seed}.joblib"


if __name__ == "__main__":
    sys.exit(main())
