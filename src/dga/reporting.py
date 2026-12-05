"""Reporting: combines every run result file into the comparison table and plots (Q21, spec stories 61-63).

It reports whatever runs exist: a detector shows up as soon as one of its result files does.
Summary metrics come from the result files in results/. Curves need every score, which would
make those files large, so scripts/04_evaluate.py also writes each run's validation and test-set
scores to data/scores/<model>_<seed>.npz (~0.1-0.6 MB each, not tracked in git; see save_scores).
Runs without a scores file are left out of the curve plots only.
"""

import json
import math
from collections.abc import Iterable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from dga.detectors import DETECTORS  # noqa: E402
from dga.evaluation import TARGET_FPR  # noqa: E402

TEST_SETS = ("random_test", "family_held_out_test")
SET_NAMES = {"random_test": "random test set", "family_held_out_test": "family-held-out test set"}

# Wordlist DGA families: Suppobox and Matsnu (GLOSSARY), Gozi, Pizd and Rovnix (spec, Further Notes).
WORDLIST_FAMILIES = frozenset({"gozi", "matsnu", "pizd", "rovnix", "suppobox"})

MODEL_NAMES = {
    "len": "length-only baseline",
    "ent": "entropy-only baseline",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "lstm": "LSTM",
    "cnn": "1D-CNN",
}

# Categorical colours, assigned to models in a fixed order so a model keeps its colour in every plot
# (dataviz reference palette, light mode). A model past the eighth slot falls back to grey.
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


# ---------------------------------------------------------------- run result files


def load_runs(results_dir: Path) -> list[dict]:
    """Every run result record (<model>_<seed>.json) in `results_dir`; other files are ignored."""
    runs = []
    for path in sorted(Path(results_dir).glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(record, dict) and {"model", "seed", "metrics"} <= record.keys():
            runs.append(record)
    return runs


def model_order(models: Iterable[str]) -> list[str]:
    """Known detectors in registry order, then any others alphabetically."""
    models = set(models)
    return [m for m in DETECTORS if m in models] + sorted(models - set(DETECTORS))


def model_colours(models: Iterable[str]) -> dict[str, str]:
    """A fixed colour per model: registry slot for known detectors, the next free slots for others."""
    known = list(DETECTORS)
    extra = sorted(set(models) - set(known))
    slots = known + extra
    return {m: PALETTE[slots.index(m)] if slots.index(m) < len(PALETTE) else MUTED for m in models}


# ---------------------------------------------------------------- comparison table


def _per_run_values(r: dict) -> dict[tuple[str, str], float]:
    """The table's metrics for one run, keyed (metric, test set). Undefined values become NaN."""

    def num(value) -> float:
        return math.nan if value is None else float(value)

    values = {}
    for s in TEST_SETS:
        m = r["metrics"][s]
        values[("recall", s)] = num(m["recall"])
        values[("precision@1%", s)] = num(m["prevalence_adjusted_precision"]["0.01"])
        values[("precision@0.1%", s)] = num(m["prevalence_adjusted_precision"]["0.001"])
        values[("roc_auc", s)] = num(m["roc_auc"])
        values[("pr_auc", s)] = num(m["pr_auc"])
        values[("f1", s)] = num(m["f1"])
        values[("accuracy_misleading", s)] = num(m["accuracy_misleading"])
    values[("recall_gap", "")] = values[("recall", "random_test")] - values[("recall", "family_held_out_test")]
    values[("latency_ms", "")] = num(r["latency"]["median_ms"])
    values[("throughput_per_s", "")] = num(r["throughput"]["domains_per_second"])
    values[("file_bytes", "")] = num(r["size"]["file_bytes"])
    values[("parameters", "")] = num(r["size"].get("parameter_count"))
    return values


def comparison_table(runs: list[dict]) -> pd.DataFrame:
    """One row per model; columns (metric, test set, mean|std) over its seeds, plus ("seeds", "", "").

    std is the sample standard deviation (ddof=1), NaN with a single seed. A metric undefined in
    any seed (prevalence-adjusted precision when nothing is flagged) stays NaN rather than being
    averaged over the seeds where it happens to be defined.
    """
    rows = {}
    for model in model_order(r["model"] for r in runs):
        per_seed = pd.DataFrame([_per_run_values(r) for r in runs if r["model"] == model])
        row = {("seeds", "", ""): len(per_seed)}
        for (metric, test_set), column in per_seed.items():
            row[(metric, test_set, "mean")] = column.mean(skipna=False)
            row[(metric, test_set, "std")] = column.std(ddof=1, skipna=False) if len(column) > 1 else math.nan
        rows[model] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table


# Sections of the rendered table: (heading, [(column header, metric, test set, format)]).
_RATE = "{:.4f}"
_SECTIONS = [
    (
        f"Headline: recall at the operating point (FPR {TARGET_FPR:.1%} on the validation set)",
        [
            ("recall, random", "recall", "random_test", _RATE),
            ("recall, family-held-out", "recall", "family_held_out_test", _RATE),
            ("gap (random - held-out)", "recall_gap", "", _RATE),
        ],
    ),
    (
        "Prevalence-adjusted precision at base rates 1% and 0.1%",
        [
            ("random @1%", "precision@1%", "random_test", _RATE),
            ("random @0.1%", "precision@0.1%", "random_test", _RATE),
            ("held-out @1%", "precision@1%", "family_held_out_test", _RATE),
            ("held-out @0.1%", "precision@0.1%", "family_held_out_test", _RATE),
        ],
    ),
    (
        "Secondary metrics (F1 depends on each test set's class mix)",
        [
            ("ROC-AUC, random", "roc_auc", "random_test", _RATE),
            ("ROC-AUC, held-out", "roc_auc", "family_held_out_test", _RATE),
            ("PR-AUC, random", "pr_auc", "random_test", _RATE),
            ("PR-AUC, held-out", "pr_auc", "family_held_out_test", _RATE),
            ("F1, random", "f1", "random_test", _RATE),
            ("F1, held-out", "f1", "family_held_out_test", _RATE),
        ],
    ),
    (
        "Accuracy - MISLEADING: it rewards flagging nothing, and depends on the test sets' class mix, not real traffic",
        [
            ("accuracy (misleading), random", "accuracy_misleading", "random_test", _RATE),
            ("accuracy (misleading), held-out", "accuracy_misleading", "family_held_out_test", _RATE),
        ],
    ),
    (
        "Cost on CPU (latency and throughput include feature extraction)",
        [
            ("latency, ms/domain (median)", "latency_ms", "", "{:.3f}"),
            ("throughput, domains/s", "throughput_per_s", "", "{:,.0f}"),
            ("size, bytes", "file_bytes", "", "{:,.0f}"),
            ("parameters", "parameters", "", "{:,.0f}"),
        ],
    ),
]


def _cell(mean: float, std: float, fmt: str) -> str:
    if math.isnan(mean):
        return "n/a"
    return fmt.format(mean) if math.isnan(std) else f"{fmt.format(mean)} ± {fmt.format(std)}"


def render_table(table: pd.DataFrame) -> str:
    """The comparison as Markdown: one table per section, cells "mean ± std" over seeds."""
    lines = ["Each cell is mean ± std over seeds (std omitted with one seed). n/a = undefined (precision with nothing flagged) or not applicable (parameter count of non-neural models).", ""]
    for heading, columns in _SECTIONS:
        header = ["model", "seeds"] + [c[0] for c in columns]
        lines += [f"### {heading}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for model, row in table.iterrows():
            cells = [MODEL_NAMES.get(model, model), str(int(row[("seeds", "", "")]))]
            cells += [_cell(row[(m, s, "mean")], row[(m, s, "std")], fmt) for _, m, s, fmt in columns]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def flat_table(table: pd.DataFrame) -> pd.DataFrame:
    """The comparison table with single-level column names, for CSV."""
    flat = table.copy()
    flat.columns = ["_".join(p for p in col if p) for col in table.columns]
    flat.index.name = "model"
    return flat


# ---------------------------------------------------------------- per-family recall


def family_recall_table(runs: list[dict]) -> pd.DataFrame:
    """Long table: model, test set, DGA family, wordlist (bool), mean and std recall over seeds.

    Training families are measured on the random test set, held-out families on the
    family-held-out test set; each family appears in exactly one of them.
    """
    records = [
        {"model": r["model"], "test_set": s, "family": family, "recall": v["recall"]}
        for r in runs
        for s in TEST_SETS
        for family, v in r["metrics"][s]["recall_per_family"].items()
    ]
    if not records:
        return pd.DataFrame(columns=["model", "test_set", "family", "wordlist", "mean", "std", "seeds"])
    grouped = pd.DataFrame(records).groupby(["model", "test_set", "family"])["recall"]
    out = grouped.agg(
        mean=lambda x: x.mean(skipna=False),
        std=lambda x: x.std(ddof=1, skipna=False) if len(x) > 1 else math.nan,
        seeds="count",
    )
    out = out.reset_index()
    out["wordlist"] = out["family"].isin(WORDLIST_FAMILIES)
    return out


# ---------------------------------------------------------------- scores for curves


def save_scores(path: Path, scores: dict[str, np.ndarray], classes: dict[str, np.ndarray]) -> None:
    """Store one run's scores and true classes per set, so the report can draw ROC and PR curves."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name in scores:
        arrays[f"{name}__scores"] = np.asarray(scores[name], dtype=float)
        arrays[f"{name}__is_dga"] = np.asarray(classes[name], dtype=np.int8)
    np.savez_compressed(path, **arrays)


def scores_path(scores_dir: Path, model: str, seed: int) -> Path:
    """Where one run's scores live: <scores_dir>/<model>_<seed>.npz."""
    return Path(scores_dir) / f"{model}_{seed}.npz"


def load_all_scores(runs: list[dict], scores_dir: Path) -> tuple[dict[str, list[dict]], list[str]]:
    """Scores for every run that has them, as model -> one load_scores() result per seed (seed order),
    plus the names (<model>_<seed>) of runs without a scores file."""
    scores, missing = {}, []
    for r in sorted(runs, key=lambda r: (r["model"], r["seed"])):
        path = scores_path(scores_dir, r["model"], r["seed"])
        if path.exists():
            scores.setdefault(r["model"], []).append(load_scores(path))
        else:
            missing.append(path.stem)
    return scores, missing


def load_scores(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Set name -> (scores, is_dga), as written by save_scores."""
    with np.load(path) as data:
        names = {key.split("__")[0] for key in data.files}
        return {name: (data[f"{name}__scores"], data[f"{name}__is_dga"]) for name in names}


# ---------------------------------------------------------------- plots


def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)


def plot_curves(scores: dict[str, list[dict]], kind: str, path: Path) -> None:
    """ROC (kind="roc") or PR (kind="pr") curves, one panel per test set, one line per run.

    `scores` maps model -> one load_scores() result per seed. Seeds share their model's colour.
    """
    colours = model_colours(scores)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, test_set in zip(axes, TEST_SETS):
        for model in model_order(scores):
            for i, run_scores in enumerate(scores[model]):
                s, y = run_scores[test_set]
                if kind == "roc":
                    x_values, y_values, _ = roc_curve(y, s)
                else:
                    precision, recall, _ = precision_recall_curve(y, s)
                    x_values, y_values = recall, precision
                ax.plot(
                    x_values,
                    y_values,
                    color=colours[model],
                    linewidth=2,
                    alpha=0.85,
                    label=MODEL_NAMES.get(model, model) if i == 0 else None,
                )
        if kind == "roc":
            ax.set_xscale("log")
            ax.set_xlim(1e-4, 1)
            ax.axvline(TARGET_FPR, color=MUTED, linestyle=":", linewidth=1.2)
            ax.annotate(
                f"operating FPR {TARGET_FPR:.1%}",
                (TARGET_FPR, 0.97),
                xytext=(4, 0),
                textcoords="offset points",
                color=MUTED,
                fontsize=9,
                va="top",
            )
            ax.set_xlabel("false positive rate (log scale)", color=TEXT)
        else:
            ax.set_xlim(0, 1)
            ax.set_xlabel("recall", color=TEXT)
        ax.set_ylim(0, 1.01)
        ax.set_title(SET_NAMES[test_set], color=TEXT)
        _style(ax)
    axes[0].set_ylabel("true positive rate (recall)" if kind == "roc" else "precision (test-set class mix)", color=TEXT)
    title = "ROC curves" if kind == "roc" else "Precision-recall curves"
    fig.suptitle(f"{title} (one line per seed)", color=TEXT, fontsize=13)
    axes[1].legend(loc="lower right", frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_family_recall(families: pd.DataFrame, path: Path) -> None:
    """Heatmap of mean recall per DGA family (rows) and model (columns), one panel per test set.

    Wordlist DGA families are boxed, bold and tagged "[wordlist]".
    """
    models = model_order(families["model"])
    lookup = families.set_index(["test_set", "family", "model"])["mean"]
    panels = []  # (test set, its families), training families first, then held-out families
    for test_set in TEST_SETS:
        names = sorted(families.loc[families["test_set"] == test_set, "family"].unique())
        if names:
            panels.append((test_set, names))
    if not panels:
        return
    titles = {
        "random_test": "families seen in training (random test set)",
        "family_held_out_test": "held-out families, never seen in training (family-held-out test set)",
    }

    heights = [len(names) for _, names in panels]
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(3.2 + 1.4 * len(models), 1.8 + 0.34 * sum(heights) + 0.6 * len(panels)),
        gridspec_kw={"height_ratios": heights}, squeeze=False,
    )
    for ax, (test_set, names) in zip(axes[:, 0], panels):
        grid = np.array([[lookup.get((test_set, f, m), np.nan) for m in models] for f in names])
        image = ax.imshow(grid, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i, j in np.ndindex(grid.shape):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if grid[i, j] > 0.6 else TEXT)
        ax.set_yticks(range(len(names)), [f"{f}  [wordlist]" if f in WORDLIST_FAMILIES else f for f in names])
        for i, (label, family) in enumerate(zip(ax.get_yticklabels(), names)):
            if family in WORDLIST_FAMILIES:
                label.set_fontweight("bold")
                ax.add_patch(plt.Rectangle((-0.5, i - 0.5), len(models), 1, fill=False, edgecolor=TEXT, linewidth=2))
        ax.set_xticks(range(len(models)), [MODEL_NAMES.get(m, m) for m in models])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, labelcolor=TEXT, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(titles[test_set], color=TEXT, fontsize=10, loc="left", pad=22)
    colourbar = fig.colorbar(image, ax=axes[:, 0].tolist(), fraction=0.04, pad=0.02)
    colourbar.set_label("recall at the operating point (mean over seeds)", color=TEXT)
    fig.suptitle("Recall per DGA family (wordlist DGA families boxed and bold)", color=TEXT, fontsize=13)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_gap(table: pd.DataFrame, path: Path) -> None:
    """Per model: recall on the random test set vs the family-held-out test set, with the gap between them."""
    models = list(table.index)
    fig, ax = plt.subplots(figsize=(9, 1.4 + 0.7 * len(models)))
    for i, model in enumerate(models):
        y = len(models) - 1 - i
        r = table.loc[model, ("recall", "random_test", "mean")]
        h = table.loc[model, ("recall", "family_held_out_test", "mean")]
        r_std = np.nan_to_num(table.loc[model, ("recall", "random_test", "std")])
        h_std = np.nan_to_num(table.loc[model, ("recall", "family_held_out_test", "std")])
        ax.plot([r, h], [y, y], color=GRID, linewidth=4, solid_capstyle="round", zorder=1)
        ax.errorbar(r, y, xerr=r_std, fmt="o", color=TEXT, markersize=9, capsize=3, zorder=3,
                    label="random test set" if i == 0 else None)
        ax.errorbar(h, y, xerr=h_std, fmt="o", markerfacecolor="white", markeredgecolor=TEXT, markeredgewidth=2,
                    ecolor=TEXT, markersize=9, capsize=3, zorder=3, label="family-held-out test set" if i == 0 else None)
        gap = table.loc[model, ("recall_gap", "", "mean")]
        ax.annotate(f"gap {gap:+.3f}", (max(r, h), y), xytext=(12, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(models)), [MODEL_NAMES.get(m, m) for m in reversed(models)])
    ax.set_xlim(0, 1.15)
    ax.set_ylim(-0.7, len(models) - 0.3)
    ax.set_xlabel(f"recall at the operating point (FPR {TARGET_FPR:.1%} on validation); bars = ±1 std over seeds",
                  color=TEXT)
    ax.set_title("Known vs unseen DGA families: gap = random − family-held-out recall", color=TEXT)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
