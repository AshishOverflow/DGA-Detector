"""Reporting: combining run result files into the comparison, checked on small hand-made result records."""

import json
import math

import numpy as np
import pytest

from dga.reporting import (
    comparison_table,
    family_recall_table,
    load_all_scores,
    load_runs,
    render_table,
    save_scores,
    scores_path,
)


def run(model, seed, random_recall, held_out_recall, *, random_precision=0.5, families=None):
    """A minimal run result record, shaped like the ones scripts/04_evaluate.py writes."""

    def metrics(recall, precision, per_family):
        return {
            "recall": recall,
            "fpr": 0.001,
            "prevalence_adjusted_precision": {"0.01": precision, "0.001": precision},
            "roc_auc": 0.9,
            "pr_auc": 0.8,
            "f1": 0.7,
            "accuracy_misleading": 0.95,
            "recall_per_family": {f: {"recall": r, "dga_domains": 10} for f, r in per_family.items()},
        }

    return {
        "model": model,
        "seed": seed,
        "metrics": {
            "random_test": metrics(random_recall, random_precision, families or {"conficker": random_recall}),
            "family_held_out_test": metrics(held_out_recall, 0.4, {"rovnix": held_out_recall}),
        },
        "latency": {"median_ms": 0.25},
        "throughput": {"domains_per_second": 1000.0},
        "size": {"file_bytes": 2000, "parameter_count": None},
    }


def test_table_reports_mean_and_sample_std_over_seeds():
    table = comparison_table([run("len", 1, 0.2, 0.1), run("len", 2, 0.4, 0.1)])

    row = table.loc["len"]
    assert row[("seeds", "", "")] == 2
    assert row[("recall", "random_test", "mean")] == pytest.approx(0.3)
    assert row[("recall", "random_test", "std")] == pytest.approx(math.sqrt(0.02))  # ddof=1: (0.1² + 0.1²) / 1


def test_gap_is_random_minus_family_held_out_recall_per_seed():
    table = comparison_table([run("rf", 1, 0.9, 0.5), run("rf", 2, 0.8, 0.6)])

    # gaps per seed are 0.4 and 0.2
    assert table.loc["rf", ("recall_gap", "", "mean")] == pytest.approx(0.3)
    assert table.loc["rf", ("recall_gap", "", "std")] == pytest.approx(math.sqrt(0.02))


def test_known_detectors_come_in_registry_order_and_new_ones_are_picked_up():
    runs = [run("newmodel", 1, 0.5, 0.5), run("xgb", 1, 0.5, 0.5), run("len", 1, 0.5, 0.5)]

    assert list(comparison_table(runs).index) == ["len", "xgb", "newmodel"]


def test_undefined_precision_stays_undefined_instead_of_becoming_zero():
    table = comparison_table([run("len", 1, 0.0, 0.0, random_precision=None)])

    assert math.isnan(table.loc["len", ("precision@1%", "random_test", "mean")])
    assert "n/a" in render_table(table)


def test_rendered_table_marks_accuracy_as_misleading():
    text = render_table(comparison_table([run("len", 1, 0.2, 0.1)]))

    accuracy_lines = [line for line in text.splitlines() if "accuracy" in line.lower()]
    assert accuracy_lines and all("misleading" in line.lower() for line in accuracy_lines)


def test_family_recall_averages_seeds_and_flags_wordlist_families():
    runs = [
        run("len", 1, 0.2, 0.1, families={"conficker": 0.2, "suppobox": 0.0}),
        run("len", 2, 0.4, 0.3, families={"conficker": 0.4, "suppobox": 0.1}),
    ]

    families = family_recall_table(runs)

    conficker = families[(families["family"] == "conficker") & (families["model"] == "len")].iloc[0]
    assert conficker["mean"] == pytest.approx(0.3)
    assert conficker["test_set"] == "random_test"
    assert not conficker["wordlist"]
    suppobox = families[families["family"] == "suppobox"].iloc[0]
    assert suppobox["wordlist"]
    rovnix = families[families["family"] == "rovnix"].iloc[0]
    assert rovnix["test_set"] == "family_held_out_test" and rovnix["wordlist"]


def test_load_runs_reads_every_result_file_and_ignores_other_files(tmp_path):
    (tmp_path / "len_1.json").write_text(json.dumps(run("len", 1, 0.2, 0.1)))
    (tmp_path / "rf_2.json").write_text(json.dumps(run("rf", 2, 0.2, 0.1)))
    (tmp_path / ".gitkeep").write_text("")
    (tmp_path / "report").mkdir()

    runs = load_runs(tmp_path)

    assert sorted((r["model"], r["seed"]) for r in runs) == [("len", 1), ("rf", 2)]


def test_stored_scores_round_trip_and_runs_without_scores_are_named(tmp_path):
    scores = {"random_test": np.array([0.1, 0.9]), "family_held_out_test": np.array([0.2, 0.8])}
    classes = {"random_test": np.array([0, 1]), "family_held_out_test": np.array([0, 1])}
    save_scores(scores_path(tmp_path, "len", 1), scores, classes)

    loaded, missing = load_all_scores([run("len", 1, 0.5, 0.5), run("rf", 1, 0.5, 0.5)], tmp_path)

    s, is_dga = loaded["len"][0]["random_test"]
    assert list(s) == [0.1, 0.9] and list(is_dga) == [0, 1]
    assert missing == ["rf_1"]
