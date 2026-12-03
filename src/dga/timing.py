"""Timing and size: CPU speed measured through the detector interface, so feature extraction is included (Q13)."""

import os
import platform
import statistics
import time
from collections.abc import Sequence
from pathlib import Path

from dga.detectors import Detector


def single_domain_latency(detector: Detector, domain_labels: Sequence[str], warmup: int = 20) -> dict:
    """Time `score([label])` once per label: the cost of classifying one domain as it arrives."""
    for label in domain_labels[:warmup]:
        detector.score([label])
    seconds = []
    for label in domain_labels:
        start = time.perf_counter()
        detector.score([label])
        seconds.append(time.perf_counter() - start)
    seconds.sort()
    return {
        "domains_timed": len(seconds),
        "median_ms": statistics.median(seconds) * 1000,
        "p95_ms": seconds[int(0.95 * (len(seconds) - 1))] * 1000,
    }


def batched_throughput(detector: Detector, domain_labels: Sequence[str], repeats: int = 3, warmup: int = 100) -> dict:
    """Score all labels in one call; report the fastest of `repeats` runs, in domains per second."""
    detector.score(domain_labels[:warmup])
    best = min(_timed(detector.score, domain_labels) for _ in range(repeats))
    return {"domains_per_batch": len(domain_labels), "domains_per_second": len(domain_labels) / best}


def file_size_bytes(path: Path) -> int:
    return Path(path).stat().st_size


def machine() -> dict:
    """The one stated machine every timing was measured on (Q13)."""
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }


def _timed(fn, *args) -> float:
    start = time.perf_counter()
    fn(*args)
    return time.perf_counter() - start
