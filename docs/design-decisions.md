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
- **Q12** Same splits, equal tuning budget (~20 random-search trials on the validation set), 3 seeds, mean ± std.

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

## Still open
- The concrete held-out family list (apply Q15a once UMUDGA is downloaded).
- The pinned Tranco list ID (pick when downloading).
