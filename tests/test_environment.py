"""Smoke test for the Q19 environment: Python 3.12, `dga` importable, CPU-only torch."""

import sys


def test_runs_on_python_312():
    assert sys.version_info[:2] == (3, 12)


def test_dga_package_is_importable():
    import dga  # noqa: F401  (the import is the test)


def test_torch_is_cpu_only_build():
    import torch

    assert torch.version.cuda is None
