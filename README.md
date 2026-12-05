# DGA Detector

Feature-based vs character-level detection of DGA domains. See [the abstract](DGA_Detector_Abstract.md), [GLOSSARY.md](GLOSSARY.md) and [docs/design-decisions.md](docs/design-decisions.md).

## Setup

Needs Python 3.12 (other Python versions can stay installed). On Windows, from the project root:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m pytest
```

These call the venv's Python directly, so no activation is needed. (Running `.venv\Scripts\activate` in PowerShell first needs `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.)

`requirements.txt` pins every package. PyTorch is the CPU-only build, pulled from the PyTorch CPU index named at the top of that file. `pip install -e .` makes the `dga` package importable from `scripts/`, `app/` and `tests/`.

## Layout

```
src/dga/     shared code: domain-label extraction, features, models, metrics
config/      dataset.toml: pinned data versions, checksums, held-out families
scripts/     pipeline, run in order:
  01_download.py       fetch Tranco + UMUDGA
  02_build_dataset.py  labels, dedupe, conflicts, splits -> data/processed/
  03_train.py          train one model with one seed
  04_evaluate.py       metrics -> results/*.json, scores -> data/scores/
  05_report.py         comparison table + plots -> results/report/
app/         Streamlit demo: .venv\Scripts\streamlit run app/demo.py
tests/       pytest: environment, extraction, dataset, features, detectors, evaluation, reporting
results/     one JSON per run, plus report/ (tracked)
data/        raw + processed data, per-run scores for curves (not tracked)
models/      trained models (not tracked)
```

## Demo

```powershell
.venv\Scripts\streamlit run app/demo.py
```

Paste any domain, hostname or URL. The page shows the domain label the models classify, every saved detector's score
(each model and seed in `models/`), whether each is flagged at its frozen operating point (from `results/`), and the
eight feature values. It needs at least one trained model; a model not yet evaluated is shown without a verdict.
