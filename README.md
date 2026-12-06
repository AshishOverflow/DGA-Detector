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

## Results

Six detectors, 2 seeds each (12 runs), all on the same frozen dataset, and every tuned model given the same budget of
20 random-search trials. The metrics below come from [results/report/comparison.md](results/report/comparison.md)
and [results/report/family_recall.csv](results/report/family_recall.csv). `scripts/05_report.py` builds both from the
12 committed files `results/<model>_<seed>.json`. Those files also hold the trial budget (`tuning.trials`), the
test-set sizes (`metrics.*.dga_domains`, `legit_domains`) and the training times (`training.seconds`). The accuracy of
flagging nothing (0.640, 0.615, 99–99.9%) is worked out from the test-set sizes and base rates in the text. The
example labels and the 34-character length of dyre labels come from the frozen dataset in `data/processed/`. Values
are mean ± std over the 2 seeds. With only 2 seeds the std
is a rough guide to run-to-run spread, not a firm one. The length-only and entropy-only baselines show std 0 because
they don't depend on the seed.

**Headline metric:** recall (the share of DGA domains caught) at a threshold that flags 0.1% of legitimate domains on the
validation set. Both test sets share the same 20,000 legitimate domains. The random test set adds 11,250 DGA domains
from the 30 families seen in training. The family-held-out test set adds 12,500 from 5 families never seen in training.

| Detector | Recall, random | Recall, family-held-out | Gap (random − held-out) |
|---|---|---|---|
| Length-only baseline | 0.010 | 0.313 | −0.303 |
| Entropy-only baseline | 0.034 | 0.126 | −0.091 |
| Random Forest | 0.514 ± 0.016 | 0.247 ± 0.012 | 0.268 ± 0.004 |
| XGBoost | **0.530 ± 0.018** | 0.265 ± 0.003 | 0.265 ± 0.015 |
| LSTM | 0.514 ± 0.016 | 0.379 ± 0.003 | 0.135 ± 0.019 |
| 1D-CNN | 0.472 ± 0.004 | **0.525 ± 0.002** | −0.054 ± 0.007 |

**Random test set (families seen in training): no clear winner among XGBoost, Random Forest and the LSTM.** XGBoost
has the highest recall (0.530), but Random Forest and the LSTM (both 0.514) are within about one std of it. The 1D-CNN
is lowest of the four (0.472). Ranked over all thresholds, the character-level models are a little ahead: ROC-AUC
is 0.984 for the LSTM and 0.982 for the 1D-CNN, against 0.966 for both feature-based models. At the strict 0.1%
operating point that edge disappears.

**Family-held-out test set (unseen families): the 1D-CNN wins clearly, then the LSTM.** Recall is 0.525 for the
1D-CNN, 0.379 for the LSTM, 0.265 for XGBoost and 0.247 for Random Forest. The feature-based models lose about half
their recall on unseen families (gap ≈ 0.27). The LSTM loses about a quarter (gap 0.135). The 1D-CNN loses nothing:
its gap is slightly negative (−0.054).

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

**Known limitation: short random-looking labels are not flagged.** `https://x7f9kq2.co.uk/path` reduces to the domain
label `x7f9kq2`, which looks random to a person, but no detector flags it. Scores against each detector's operating
point:

| Detector | Score (seed 1 / seed 2) | Operating point |
|---|---|---|
| Length-only / Entropy-only | 0.220 / 0.404 | 0.992 / 0.931 |
| Random Forest | 0.012 / 0.008 | 0.987 / 0.990 |
| XGBoost | 0.001 / 0.007 | 0.993 / 0.991 |
| LSTM | 0.008 / 0.190 | 0.997 / 0.996 |
| 1D-CNN | 0.981 / 0.602 | 0.998 / 0.997 |

The training data explains why. In the training split, 2,378 legitimate labels are 8 characters or shorter and mix
letters with digits (`api288o`, `a188tra`, `go360iq`, `08tg88`, `tv4play`), and no DGA label does. Only about 5% of
DGA labels are that short at all. So to every model, a short alphanumeric label looks like a brand or a handle. The
engineered features don't help either: 7 characters is at the low end of DGA lengths, and 2.81 bits is the most
entropy any 7-character label can have, which many legitimate labels also reach. A threshold strict enough to flag
only 0.1% of legitimate domains needs more evidence than 7 characters can carry. The 1D-CNN comes closest (0.981),
but it still falls short. The same characters at greater length do get caught. `x7f9kq2x7f9kq2` is flagged by LSTM
and 1D-CNN seed 1, and `q8z3x7f9kq2wplm` by every trained model except LSTM seed 2. A DGA family that generates short
alphanumeric labels would get past all six detectors at this operating point. A looser operating point or training
families with short labels might close the gap, but neither was tested here.

**Where accuracy would have been misleading.** Both test sets are mostly legitimate domains, so flagging nothing scores
0.640 accuracy on the random test set (20,000 / 31,250) and 0.615 on the family-held-out test set (20,000 / 32,500).
The length-only baseline scores 0.643 on the random test set, slightly above that, while catching 1% of DGA domains.
Accuracy also moves with each test set's mix of DGA and legitimate domains, which the test sets fix by construction
and real traffic doesn't. In real traffic, where perhaps 1 domain in 100 or 1,000 is a DGA domain, flagging nothing
would score 99–99.9%. That's why the report leads with recall at a fixed false-positive rate, and gives
prevalence-adjusted precision: the precision expected when 1% or 0.1% of domains are DGA domains. At 1%, it is 0.85
for XGBoost and the LSTM, 0.80 for Random Forest and 0.81 for the 1D-CNN on the random test set.

**Cost on CPU** (median latency per domain, saved model size). Measured on one laptop, partly on battery, so the
latency figures are rough:

| Detector | Latency | Size |
|---|---|---|
| Random Forest | 10.9 ms | 59 MB |
| XGBoost | 0.63 ms | 0.45 MB and 0.95 MB (seed 2 chose trees of depth 6, seed 1 of depth 3) |
| LSTM | 0.82 ms | 0.34 MB (84,289 parameters) |
| 1D-CNN | 0.99 ms | 0.25 MB (59,585 parameters) |

Training (tuning included) took about 1–2 minutes per seed for Random Forest and XGBoost, and 34–96 minutes for the
LSTM and 70–87 minutes for the 1D-CNN.

## Demo

```powershell
.venv\Scripts\streamlit run app/demo.py
```

Paste any domain, hostname or URL. The page shows the domain label the models classify, every saved detector's score
(each model and seed in `models/`), whether each is flagged at its frozen operating point (from `results/`), and the
eight feature values. It needs at least one trained model; a model not yet evaluated is shown without a verdict.
