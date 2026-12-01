# DGA Detector

Feature-based vs character-level detection of DGA domains. See [the abstract](DGA_Detector_Abstract.md), [GLOSSARY.md](GLOSSARY.md) and [docs/design-decisions.md](docs/design-decisions.md).

## Layout

```
src/dga/     shared code: domain-label extraction, features, models, metrics
scripts/     pipeline, run in order:
  01_download.py       fetch Tranco + UMUDGA
  02_build_dataset.py  labels, dedupe, conflicts, splits -> data/processed/
  03_train.py          train one model with one seed
  04_evaluate.py       metrics -> results/*.json
  05_report.py         comparison table + plots
app/         Streamlit demo
tests/       pytest: extraction, features, split leakage
results/     one JSON per run (tracked)
data/        raw + processed data (not tracked)
models/      trained models (not tracked)
```
