# Design decisions (grilling session, 2026-12-01)

Terms used here are defined in [GLOSSARY.md](../GLOSSARY.md).

## Data
- **Q1** Models classify the domain label only. The public suffix is kept as metadata, never as input (`tldextract`).
- **Q6** Legitimate domains: top 100k of one pinned Tranco list ID, recorded in the repo.
- **Q7** DGA domains: UMUDGA (Mendeley Data, record version + DOI). Cap each family at ~2–3k domains so no family dominates.
- **Q3** Wordlist DGA families are included.
- **Q8** Deduplicate by domain label within each class. Drop label conflicts from both classes and log how many.

## Task and splits
- **Q2** Binary classification. DGA family kept for per-family recall.
- **Q4** Random stratified train/val/test split, plus a family-held-out test set. No duplicate labels across splits.
- **Q5d** Both test sets share one legitimate slice (≥20k). The validation set holds only training families. The operating point is chosen there and frozen before either test set is used.
- **Q10** Every fitted step (bigram model, scalers, vocabularies) is fitted on the training split only.

## Training
- **Q5a** 1:1 balanced training by downsampling the larger class.
- **Q11** Character models: lowercase, vocab `a–z 0–9 -` + padding, max length 63, punycode kept as is.
- **Q12** Same splits, equal tuning budget (~20 random-search trials on the validation set), 3 seeds, mean ± std. Changed to **2 seeds** (1 and 2) for every detector in ticket 10: the CNN's seeds took 70–87 min each on this laptop, so its third was dropped, and the others were cut to 2 so every mean ± std is over the same number of seeds. With 2 seeds the std is a rough guide, not a firm one.

## Evaluation
- **Q5c** Headline metric: recall at FPR = 0.1% on both test sets. Secondary: ROC-AUC, PR-AUC, F1, prevalence-adjusted precision. Accuracy is reported but marked as misleading.
- **Q5b** Prevalence-adjusted precision at base rates 1% and 0.1%: precision(π) = TPR·π / (TPR·π + FPR·(1−π)).
- **Q9** Length-only and entropy-only logistic regression baselines. Natural length distributions are kept.
- **Q13** Speed on CPU only: single-domain latency and batched throughput, with feature extraction included. Size = saved file on disk, plus parameter count for neural models. One stated machine.

## Demo
- **Q14** Accepts any input, runs the training extraction, shows the extracted domain label, every model's score side by side, and the feature values for the feature-based models.

## Family-held-out test set (session 2)
- **Q15a** Hold out ~5 families (~10–15%), including at least one wordlist DGA family (e.g. Rovnix). All variants of a family go to the same side. The list is fixed and recorded before any model is trained.
- **Q15b** Remove any held-out-family label that also appears in a training family, and log the count. UMUDGA documents 551 such cross-family labels (e.g. Pizd/Suppobox share 441).

## Features and models (session 2)
- **Q16** Eight engineered features, no scaling: length, Shannon entropy, vowel share (vowels ÷ letters), digit share, longest consonant run, distinct-character share, hyphen count, bigram score.
- **Q17** Character models use a 32-dim embedding. LSTM: 1 layer, unidirectional, 64 hidden, packed sequences, final hidden state → linear. 1D-CNN: kernel widths 2/3/4/5 × 64 filters, global max pool, dropout, linear. ~50k–100k parameters each.
- **Q18** `BCEWithLogitsLoss`, Adam, batch 256, early stopping on validation loss (patience 3, max 20 epochs), keep the best checkpoint. Tuned: learning rate, dropout, hidden size/filters.

## Engineering (session 2)
- **Q19** Python 3.12 in a project `.venv`, pinned `requirements.txt`, CPU-only PyTorch (the machine has no NVIDIA GPU).
- **Q20** `src/dga/` package + numbered scripts in `scripts/` + `app/` demo. Splits are built once and saved to `data/processed/`. **No notebooks**: exploration and figures are produced by scripts.
- **Q21** Each run (model × seed) writes one JSON to `results/`. A report script builds the comparison table and plots. No MLflow/W&B.
- **Q22** Local git. pytest tests for domain-label extraction, each feature on hand-computed examples, and no domain label in two splits.

## Resolved (2026-12-02)
- **Held-out families**: dyre, murofet, necurs, rovnix, simda (one per generator style; rovnix is the wordlist DGA family). Recorded in `config/dataset.toml`.
- **Tranco list ID**: JZYLY. Recorded in `config/dataset.toml`.

## Dataset build (ticket 02, 2026-12-02)
- **DGA family = UMUDGA variant name before the first `_`** (`gozi_gpl`, `suppobox_1` → `gozi`, `suppobox`). Rows keep both `dga_family` and `dga_variant`. The cap and the held-out split work on families, so all variants move together.
- **UMUDGA list size:** each variant's `10000.txt` list. With the 2,500 cap, bigger lists add nothing.
- **Cross-family labels are resolved during deduplication, before the cap, using the full lists.** A label shared with a training family stays with the training family and is removed from the held-out family (Q15b). Otherwise the alphabetically first family keeps it. This differs from the spec's order (cap → held-out split → cross-family removal): a held-out label must count as "seen" even if the cap happened to drop it from the training family. In the 10k lists there are only 12 such labels, not the 551 UMUDGA documents for its full lists; the Pizd/Suppobox overlap does not occur in them.
- **Public suffixes are registry-controlled only** (tldextract's bundled list, private suffixes off), as the glossary defines them. As a result Corebot and Symmi, which generate subdomains of a dynamic-DNS provider, reduce to the single label `ddns`. That label is also in Tranco (a label conflict), so both families drop out. The summary lists them under "families with no domains left".
- **Split sizes:** each class's validation share is `validation_fraction` of that class. The DGA random test share is `random_test_fraction` per family. The legitimate side of both test sets is the fixed shared slice of `legit_test_size` (Q5d).
- **Unicode input** is converted to its punycode label (`bücher.de` → `xn--bcher-kva`), the form DNS and both datasets use.

## Evaluation (ticket 03, 2026-12-03)
- **Operating point:** a domain is flagged when its score is strictly above the threshold. With n legitimate domains in the validation set, at most floor(0.001·n) may be flagged (13 of 13,260). Tied legitimate scores are flagged together or not at all, so the validation FPR can land below 0.1%, never above it.
- **Prevalence-adjusted precision is null** when a model flags nothing on a set (0/0), rather than 0.
- **PR-AUC is average precision** (scikit-learn `average_precision_score`).
- **Timing:** latency is the median (and p95) of `score([label])` over 1,000 random-test-set domain labels; throughput is the fastest of 3 runs scoring the whole random test set in one call. Both go through the detector interface.
- **Seeds and deterministic models:** the length-only baseline has no randomness, so its seeds give identical results (std 0). It still runs every seed, like every detector.

## Feature-based models and tuning (ticket 05, 2026-12-05)
- **Tuning harness** (`dga.tuning.tune`): random search, 20 trials (`TRIALS` in `scripts/03_train.py`). Each trial fits on the training split and is judged by **log loss on the validation set**; the lowest wins and that trial's fitted model is the final model. The harness only receives the training split and the validation set. A detector is tunable when its class declares a `search_space`; the train command then tunes it.
- **The search is seeded by the run seed**, so each seed may choose different hyperparameters. The spread across seeds then includes tuning luck, not only training randomness. Each result file records the chosen hyperparameters and every trial (`tuning`).
- **Search spaces:** Random Forest: trees 50–400, depth 4–30. XGBoost: trees 50–500, depth 2–10, learning rate 0.01–0.3 (log scale). Everything else is the library default (XGBoost uses `tree_method="hist"`).
- **Baseline models are not tuned.** Their only hyperparameter is logistic regression's `C`, which barely moves a one-feature model fitted on 105k domain labels; they keep the default `C=1`. Story 49's equal budget applies to the four compared models.
- **Training time is recorded** in each result file (`training.seconds`, tuning included for tuned models), so "trains on CPU in minutes" (story 48) can be checked.
- **Train on all cores, score on one:** tree ensembles train with `n_jobs=-1`, then switch to `n_jobs=1` for scoring, like the baselines. With a thread pool per call, Random Forest single-domain latency was ~33 ms of mostly thread overhead.

## LSTM character-level model (ticket 06, 2026-12-05)
- **Encoding** (`dga.characters.encode`): lowercase, `a–z` → 1–26, `0–9` → 27–36, `-` → 37, padding 0, width 63. A character outside the vocabulary, or a label over 63 characters, raises `ValueError` instead of being dropped or cut: domain label extraction only produces these characters (punycode), and the frozen splits contain no others. An empty label is read as one padding character.
- **Shared training loop** (`dga.characters.train_network`): `BCEWithLogitsLoss`, Adam, batch 256 in a shuffle seeded by the run seed. After each epoch the loss on the whole validation set is measured. Training stops when it has not improved for 3 epochs (max 20), and the best epoch's weights are restored. Without a validation set (only in tests), it trains all 20 epochs. The history (epochs run, best epoch, every validation loss) goes into the result file under `training.history`.
- **LSTM**: 32-dim embedding (padding row fixed at zero), one unidirectional layer over packed sequences, **dropout on the final hidden state** (a one-layer `nn.LSTM` ignores its own dropout argument), linear → logit. With the default 64 hidden units it has 26,369 parameters, below Q17's ~50k–100k estimate; the search can raise hidden size to 128 (~85k).
- **Search space**: learning rate 3e-4–1e-2 (log scale), dropout 0–0.5, hidden size {32, 64, 96, 128}. Defaults (untuned): 1e-3, 0.2, 64.
- **Parameter count** is recorded under `size.parameter_count` (null for non-neural detectors).
- **Tuning trials run in parallel for character-level models** (`tuning_jobs = -1`, one process per core). A small LSTM trains no faster with more threads (~17 s/epoch at 1 to 16 threads: each character is a sequential step), and 20 sequential trials would take ~80 min per seed. Each trial is seeded on its own and the LSTM always trains on one thread (the CNN on a fixed 4, see ticket 07), so the outcome is identical to running them one by one (tested for the harness; one thread because summing in a different thread order changed LSTM scores by up to ~4e-6). Feature-based models keep `tuning_jobs = 1`, as they already train on every core.
- **Determinism**: weights and dropout are seeded inside `torch.random.fork_rng()`, so a seed gives the same model and the caller's random state is untouched.
- **Scores are computed in float64**: a float32 sigmoid rounds every logit above ~17 to exactly 1.0, which would tie the highest scores and blur the operating point.

## 1D-CNN character-level model (ticket 07, 2026-12-05)
- **Reuses ticket 06's encoding and training loop** (`dga.characters.encode`, `train_network`); only the network (`CNNNetwork`) and detector (`CNNModel`, name `cnn`) are new.
- **Network**: 32-dim embedding (padding row fixed at zero) → four parallel `Conv1d`s, kernel widths 2/3/4/5, 64 filters each → global max pooling per filter → dropout on the 256 pooled features → linear → logit. 30,401 parameters at 64 filters, below Q17's ~50k–100k estimate like the LSTM; the search can raise filters to 128 (~60k).
- **Padding is left out of the max pool**: each convolution's input is zero-padded on the right by width − 1, giving one window starting at every position, and only windows that start inside the label are pooled. A window running past the end reads zero embeddings, which marks where the label ends; windows lying wholly in padding are masked out, so a label's score depends on the label alone, not on the padded width or the rest of the batch. An empty label is read as one padding character, as in the LSTM.
- **Search space**: learning rate 3e-4–1e-2 (log scale), dropout 0–0.5, filters per kernel width {32, 64, 96, 128}. Defaults (untuned): 1e-3, 0.2, 64.
- **Trains on a fixed 4 threads** (`training_threads = 4`; the LSTM keeps 1). Unlike the LSTM, convolutions split across threads: one training batch took 108 ms on 1 thread, 36 ms on 4, 41 ms on 8 and 308 ms on 22 (22-core machine). A full untuned run on the frozen dataset took 1006 s on 1 thread and **445 s on 4**, with the same outcome (17 epochs, best epoch 14, validation loss 0.179). The count is fixed rather than "all cores", so on a given machine a seed gives the same model whether tuning trials run in parallel or not. Across machines the last digits may differ, as CPU convolution kernels can depend on the processor's instruction set. Tuning runs `cpu_count / 4` trials at once, rounded up so every core is busy (6 here; it was 5, leaving 2 cores idle, until ticket 10, when the LSTM's 34-minute seed made the CNN's run time worth cutting). The trial count changes only the speed, never the chosen model.

## Comparison report (ticket 08, 2026-12-05)
- **One command**, `scripts/05_report.py`, reads every `results/*.json` and writes `results/report/` (tracked): `comparison.md` (also printed), `comparison.csv`, `family_recall.csv`, and `roc.png`, `pr.png`, `family_recall.png`, `gap.png`. Logic lives in `dga.reporting`. Detectors appear as soon as a result file exists, in registry order, then any unknown names alphabetically.
- **Scores for curves are stored outside git.** `scripts/04_evaluate.py` also writes every validation and test-set score with its true class to `data/scores/<model>_<seed>.npz` (compressed, ~0.1–0.6 MB per run; `data/` is untracked). Result files keep only summary metrics. A run without a scores file is left out of the ROC/PR curves only, with a message naming it.
- **Mean ± sample std (ddof=1) over seeds**; with one seed only the mean is shown. The gap is random − family-held-out recall, computed per seed, then averaged. A metric undefined in any seed (prevalence-adjusted precision with nothing flagged) is shown as n/a, not averaged over the seeds where it happens to be defined.
- **Accuracy is labelled "misleading"** in its section heading and every column header.
- **Wordlist DGA families for reporting**: gozi, matsnu, pizd, rovnix, suppobox (`dga.reporting.WORDLIST_FAMILIES`), from the glossary and the families confirmed during design. They are boxed, bold and tagged `[wordlist]` in the per-family heatmap.
- **ROC curves use a log FPR axis** with the 0.1% operating FPR marked, since the region that matters is the far left. PR curves' precision uses each test set's class mix, so it is labelled as such; realistic precision is the prevalence-adjusted one in the table.

## Streamlit demo (ticket 09, 2026-12-05)
- **One command**: `streamlit run app/demo.py`. The page is layout only; `dga.demo` builds what it shows from the pipeline's own code: `extract_domain_label`, each detector's `score` and `feature_step`, and `dga.evaluation.is_flagged`, the flag rule `evaluate` uses (score above the operating point).
- **Saved detectors** are every `models/<model>_<seed>.joblib`, in report order, each with the operating point frozen in `results/<model>_<seed>.json`. A model not yet evaluated is shown with its score but no verdict, since it has no operating point. The page reloads them when those files change.
- **Every seed is listed**, not one per model: the seeds' operating points differ, and the demo shows exactly what was evaluated.
- **Bad input is explained**, never dropped silently: `dga.extraction.why_no_domain_label` gives the reason (empty, IP address, no public suffix, only a public suffix, unusable characters or length). It shares one decision path with `extract_domain_label`, so the two can't disagree.
- **Feature values** are shown for every detector with a feature step (Random Forest, XGBoost and the entropy-only baseline). They collapse to one column when all agree, which is the normal case, since every feature step is fitted on the same training split.
