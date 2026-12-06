# DGA Detector

Feature-based vs character-level detection of DGA domains.

Malware often finds its command-and-control server through a Domain Generation Algorithm (DGA), which makes
thousands of random-looking domain names such as `a0157b3850819f1a75e15514a6a5d4bfef`. Because the names change
daily, blocklists can't keep up, so detection has to come from the name itself. This project builds and compares two
ways of doing that. Random Forest and XGBoost classify 8 hand-made lexical features (length, entropy, vowel and digit
share). An LSTM and a 1D-CNN learn directly from the raw characters. All models are
trained on Tranco top-100k domains and UMUDGA malware domains. They are evaluated at a strict 0.1% false-positive
rate, on malware families seen in training and on 5 families held out entirely.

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

## Results

Six detectors, 2 seeds each (12 runs), all on the same frozen dataset. Every tuned model got the same budget of 20
random-search trials. Values are mean ± std over the 2 seeds. `scripts/05_report.py` builds every table and plot from
the committed `results/<model>_<seed>.json` files. The full table is in
[results/report/comparison.md](results/report/comparison.md).

**Headline metric:** recall (the share of DGA domains caught) at a threshold that flags 0.1% of legitimate domains on
the validation set. Both test sets share the same 20,000 legitimate domains. The **random test set** adds 11,250 DGA
domains from the 30 families seen in training. The **family-held-out test set** adds 12,500 from 5 families never
seen in training.

### Known vs unseen families

![Recall on the random and family-held-out test sets, with the gap between them](results/report/gap.png)

- **Seen families:** no clear winner. XGBoost has the highest recall (0.530 ± 0.018), and Random Forest and the LSTM
  (both 0.514 ± 0.016) are within about one std of it. The 1D-CNN scores 0.472 ± 0.004.
- **Unseen families:** the 1D-CNN wins clearly (0.525), then the LSTM (0.379). The feature-based models lose about
  half their recall (gap ≈ 0.27). The 1D-CNN loses nothing (gap −0.054).

### Across all thresholds

![ROC curves on both test sets, log-scale false positive rate](results/report/roc.png)

Over all thresholds the character-level models rank a little better. ROC-AUC on the random test set is 0.984 for the
LSTM, 0.982 for the 1D-CNN and 0.966 for both feature-based models. At the strict 0.1% operating point (dotted line)
that edge disappears. On unseen families, the 1D-CNN's curve stays above the others at almost every FPR.

### Per held-out family

**The held-out result rests on 2 of the 5 families.** Recall per held-out family (mean over seeds):

| Held-out family | Example label | Length-only | Random Forest | XGBoost | LSTM | 1D-CNN |
|---|---|---|---|---|---|---|
| dyre | `a0157b3850819f1a75e15514a6a5d4bfef` | 1.000 | 0.000 | 0.000 | 0.316 | 0.996 |
| murofet | `a17o21m69isd10gyd50oymul58j66l28n40h54k57o11` | 0.452 | 0.552 | 0.607 | 0.875 | 0.953 |
| necurs | `aahtyhdojvhcgal` | 0.000 | 0.676 | 0.699 | 0.653 | 0.645 |
| rovnix (wordlist DGA) | `aamongstpeopletrialexercise` | 0.110 | 0.000 | 0.000 | 0.016 | 0.015 |
| simda | `bofabuk` | 0.000 | 0.005 | 0.019 | 0.032 | 0.017 |

- **dyre and murofet:** the character-level models win because they see local character patterns such as digit–hex
  mixes (`7b38`, `o21m69`), and those carry over between DGA families. The 8 hand-made features summarise a dyre
  label (34 hex characters) in a way no training family resembled, so the trees flag none of it.
- **necurs:** all four learned models do about equally well (0.65–0.70).
- **rovnix and simda:** no detector catches them (all ≤ 0.11). rovnix joins real English words, and simda makes
  short pronounceable labels. At this strict threshold the domain label alone can't separate them from legitimate
  domains.
  The 4 wordlist DGA families in training show the same thing on the random test set: recall on gozi, matsnu, pizd
  and suppobox is ≤ 0.03 for every model.

So the 1D-CNN's lead and its negative gap say **"it generalises to unseen families with distinctive character
patterns"**, not "it generalises to unseen families" in general. A different choice of 5 held-out families could
change the ranking. The baselines' negative gaps are an artefact of the same family mix. Every dyre label is exactly
34 characters long, so the length-only baseline catches all of dyre on length alone. Its 0.313 held-out recall comes
from dyre plus part of murofet and rovnix, not from skill at detecting DGA domains (its random-test recall is 0.010).

### Why not accuracy

| | Random test set | Family-held-out | Real traffic (1% / 0.1% DGA) |
|---|---|---|---|
| Accuracy of flagging nothing | 0.640 | 0.615 | 0.99 / 0.999 |

Flagging nothing already scores well, and the length-only baseline (0.643 on the random test set) beats it while
catching 1% of DGA domains. So the report leads with recall at a fixed FPR, plus **prevalence-adjusted precision**:
the precision expected when 1% of domains are DGA domains. On the random test set it is 0.85 for XGBoost and the LSTM,
0.81 for the 1D-CNN and 0.80 for Random Forest.

## Limitations

- **Short random-looking labels are not flagged.** `https://x7f9kq2.co.uk/path` reduces to `x7f9kq2`, and no detector
  flags it:

  | Detector | Score (seed 1 / seed 2) | Operating point |
  |---|---|---|
  | Length-only / Entropy-only | 0.220 / 0.404 | 0.992 / 0.931 |
  | Random Forest | 0.012 / 0.008 | 0.987 / 0.990 |
  | XGBoost | 0.001 / 0.007 | 0.993 / 0.991 |
  | LSTM | 0.008 / 0.190 | 0.997 / 0.996 |
  | 1D-CNN | 0.981 / 0.602 | 0.998 / 0.997 |

  In the training split, 2,378 legitimate labels are 8 characters or shorter and mix letters with digits (`api288o`,
  `go360iq`, `tv4play`), and no DGA label does. Only about 5% of DGA labels are that short at all, so to every model
  a short alphanumeric label looks like a brand or a handle. 2.81 bits is the most entropy any 7-character label can
  have, and many legitimate labels reach it. The same characters at greater length do get caught: `x7f9kq2x7f9kq2` is
  flagged by the LSTM and 1D-CNN seed 1, and `q8z3x7f9kq2wplm` by every trained model except LSTM seed 2. A DGA family
  that generates short alphanumeric labels would get past all six detectors at this operating point. A looser
  operating point or training families with short labels might help, but neither was tested.
- **Wordlist DGA families are out of reach.** Labels built from real words (rovnix, gozi, matsnu, pizd, suppobox)
  get recall ≤ 0.11 from every model. The domain label alone isn't enough for them.
- **The held-out ranking depends on the family mix.** The 1D-CNN's lead comes mostly from dyre and murofet. A
  different set of held-out families could change it.
- **Rough latency figures.** Timings come from one laptop, partly on battery.

## Demo

```powershell
.venv\Scripts\streamlit run app/demo.py
```

Paste any domain, hostname or URL. The page shows the domain label the models classify, every saved detector's score
(each model and seed in `models/`), whether each is flagged at its frozen operating point (from `results/`), and the
eight feature values. It needs at least one trained model; a model not yet evaluated is shown without a verdict.

## Cost on CPU

Median latency per domain and saved model size:

| Detector | Latency | Size | Training time per seed (tuning included) |
|---|---|---|---|
| Random Forest | 10.9 ms | 59 MB | 1–2 min |
| XGBoost | 0.63 ms | 0.45 MB and 0.95 MB (seed 1 chose trees of depth 3, seed 2 of depth 6) | 1–2 min |
| LSTM | 0.82 ms | 0.34 MB (84,289 parameters) | 34–96 min |
| 1D-CNN | 0.99 ms | 0.25 MB (59,585 parameters) | 70–87 min |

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
