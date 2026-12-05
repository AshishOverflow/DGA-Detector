"""Evaluate one trained model on the validation set and both test sets; write results/<model>_<seed>.json.

Usage: python scripts/04_evaluate.py <model> <seed>     e.g. python scripts/04_evaluate.py len 1

1. Score the validation set and choose the operating point for FPR = 0.1% there (Q5d).
2. Freeze it, and measure every metric at it on the random and family-held-out test sets (Q5b, Q5c).
3. Time the model on CPU through the detector interface and record its saved file size (Q13).
4. Store every score with its true class in data/scores/<model>_<seed>.npz (not tracked in git, ~0.1-0.6 MB),
   so scripts/05_report.py can draw ROC and PR curves; the result file keeps only summary metrics.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from dga.dataset import load_split
from dga.detectors import DETECTORS, load_detector
from dga.evaluation import TARGET_FPR, choose_operating_point, evaluate
from dga.reporting import save_scores, scores_path
from dga.timing import batched_throughput, file_size_bytes, machine, single_domain_latency

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
SCORES = ROOT / "data" / "scores"
SETS = ("validation", "random_test", "family_held_out_test")
LATENCY_DOMAINS = 1000


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", choices=list(DETECTORS))
    parser.add_argument("seed", type=int)
    args = parser.parse_args()

    path = MODELS / f"{args.model}_{args.seed}.joblib"
    if not path.exists():
        print(f"No trained model at {path.relative_to(ROOT)}; run scripts/03_train.py {args.model} {args.seed} first.")
        return 1
    detector = load_detector(path)
    splits = {name: load_split(PROCESSED, name) for name in SETS}
    scores = {name: detector.score(list(split["domain_label"])) for name, split in splits.items()}

    threshold = choose_operating_point(scores["validation"], splits["validation"]["is_dga"], TARGET_FPR)
    metrics = {
        name: evaluate(scores[name], split["is_dga"], split["dga_family"], threshold) for name, split in splits.items()
    }

    random_test_labels = list(splits["random_test"]["domain_label"])
    latency_labels = list(np.random.default_rng(args.seed).choice(random_test_labels, LATENCY_DOMAINS, replace=False))
    summary = json.loads((PROCESSED / "summary.json").read_text(encoding="utf-8"))

    result = {
        "model": args.model,
        "seed": args.seed,
        "hyperparameters": detector.hyperparameters,
        "tuning": detector.tuning,
        "training": {
            "seconds": detector.training_seconds,
            "includes_tuning": detector.tuning is not None,
            "history": detector.training_history,
        },
        "operating_point": {"threshold": threshold, "target_fpr": TARGET_FPR, "chosen_on": "validation"},
        "metrics": metrics,
        "latency": single_domain_latency(detector, latency_labels),
        "throughput": batched_throughput(detector, random_test_labels),
        "size": {"file_bytes": file_size_bytes(path), "parameter_count": detector.parameter_count},
        "machine": machine(),
        "data": summary["data"],
        "dataset_build": summary["config"],
    }
    scores_file = scores_path(SCORES, args.model, args.seed)
    save_scores(scores_file, scores, {name: split["is_dga"] for name, split in splits.items()})
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{args.model}_{args.seed}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print_result(result)
    print(f"\nWrote {out.relative_to(ROOT)} and {scores_file.relative_to(ROOT)}")
    return 0


def print_result(r: dict) -> None:
    print(f"{r['model']} seed {r['seed']}: operating point {r['operating_point']['threshold']:.6f} (FPR {TARGET_FPR:.1%} on validation)\n")
    print(f"{'':24}{'recall':>9}{'FPR':>9}{'prec@1%':>9}{'prec@0.1%':>11}{'ROC-AUC':>9}{'PR-AUC':>9}")
    for name, m in r["metrics"].items():
        p = m["prevalence_adjusted_precision"]
        print(
            f"{name:24}{m['recall']:>9.4f}{m['fpr']:>9.4f}{_maybe(p['0.01']):>9}{_maybe(p['0.001']):>11}"
            f"{m['roc_auc']:>9.4f}{m['pr_auc']:>9.4f}"
        )
    print(
        f"\nlatency {r['latency']['median_ms']:.3f} ms/domain (median), "
        f"throughput {r['throughput']['domains_per_second']:,.0f} domains/s, size {r['size']['file_bytes']:,} bytes"
        + ("" if r["size"]["parameter_count"] is None else f", {r['size']['parameter_count']:,} parameters")
    )


def _maybe(value: float | None) -> str:
    """Prevalence-adjusted precision is undefined (None) when nothing is flagged."""
    return "n/a" if value is None else f"{value:.4f}"


if __name__ == "__main__":
    sys.exit(main())
