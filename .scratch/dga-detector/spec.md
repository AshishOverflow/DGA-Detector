# Spec: DGA Detector, end-to-end comparison pipeline and demo

Status: ready-for-agent

Terms follow `GLOSSARY.md`. Every decision traces to `docs/design-decisions.md` (Q-numbers below).

## Problem Statement

I want to understand machine learning end to end by building one complete, honest project: telling DGA domains apart from legitimate domains. It should compare feature-based models with character-level models. Right now there is only an abstract, a glossary and a list of design decisions. There is no data, no code and no results.

The risk isn't only that I fail to build it. It's that I build something that *looks* impressive but is quietly wrong:
- duplicated domain labels leaking between splits
- the public suffix giving the answer away
- accuracy hiding false positives at a realistic base rate
- one model getting more tuning than another

I need a pipeline whose every step I can explain and defend, and whose numbers mean what they claim.

## Solution

A reproducible, script-driven pipeline that:

1. Downloads a pinned Tranco snapshot and the UMUDGA dataset.
2. Builds one frozen dataset of domain labels. It deduplicates them, removes label conflicts, and splits the data into training, a validation set, a random test set and a family-held-out test set.
3. Trains six detectors through one shared interface:
   - two baseline models (length-only, entropy-only)
   - two feature-based models (Random Forest, XGBoost) on eight engineered features
   - two character-level models (LSTM, 1D-CNN)
4. Evaluates every detector the same way. The operating point is fixed on the validation set at FPR = 0.1%. The headline metric is recall at that operating point on both test sets, with prevalence-adjusted precision, ROC-AUC, PR-AUC, F1, latency and size as secondary metrics.
5. Produces a comparison table and plots from per-run result files.
6. Serves a Streamlit demo. It accepts any domain-like input, shows the domain label it extracted, and shows every model's score side by side.

## User Stories

### Data acquisition
1. As the learner, I want one command that downloads the pinned Tranco list, so that I never hand-download data.
2. As the learner, I want the Tranco list ID recorded in the repo, so that anyone can rebuild exactly the same legitimate domains.
3. As the learner, I want only the top 100k Tranco entries used, so that the legitimate class isn't polluted by CDN hashes and tracking hosts further down the list.
4. As the learner, I want the UMUDGA domain lists downloaded with their version and DOI recorded, so that the DGA data is citable and reproducible.
5. As the learner, I want downloaded files checked against recorded checksums, so that a silently changed download can't change my results.
6. As the learner, I want raw data kept out of git, so that the repository stays small and only code and decisions are versioned.

### Domain label extraction
7. As the learner, I want every input reduced to its domain label with the public suffix removed, so that no model can learn "this suffix means DGA".
8. As the learner, I want multi-part public suffixes (`.co.uk`) handled correctly, so that `amazon.co.uk` becomes `amazon`, not `co`.
9. As the learner, I want subdomains removed, so that `x7f9kq2.malware-cdn.co.uk` becomes `malware-cdn`.
10. As the learner, I want full URLs (scheme, path, port) accepted, so that the demo and the pipeline handle whatever a user pastes.
11. As the learner, I want labels lowercased, so that `Google` and `google` are the same input.
12. As the learner, I want the public suffix kept as metadata, so that I can still analyse results by suffix without the model seeing it.
13. As the learner, I want inputs with no extractable domain label reported, not silently dropped, so that I know how much data the extraction lost.

### Dataset construction
14. As the learner, I want duplicates removed by domain label within each class, so that `amazon.com` and `amazon.de` don't become two copies of `amazon` across splits.
15. As the learner, I want label conflicts removed from both classes and counted, so that no input carries two contradictory labels.
16. As the learner, I want each DGA family capped at about 2–3k domains, so that no single family dominates training or the metrics.
17. As the learner, I want wordlist DGA families included, so that the comparison covers the hardest, most natural-looking DGAs.
18. As the learner, I want the DGA family kept as metadata on every DGA domain, so that I can report recall per family.
19. As the learner, I want about 5 families (10–15%) held out entirely, with at least one wordlist family among them, so that the family-held-out test set measures generalisation to unseen DGAs.
20. As the learner, I want every variant of a held-out family held out together, so that training on one version and testing on another can't fake "unseen".
21. As the learner, I want the held-out family list fixed and recorded before any model is trained, so that I can't choose it, even unconsciously, to flatter a model.
22. As the learner, I want labels shared between a held-out family and a training family removed from the family-held-out test set and counted, so that "unseen" really means unseen.
23. As the learner, I want a random stratified split into training, validation and random test set built from the remaining families, so that I also measure recognition of known families.
24. As the learner, I want the validation set to contain only training families, so that choosing the operating point never sees held-out families.
25. As the learner, I want both test sets to share one slice of at least 20k legitimate domains, so that FPR is measured on enough data and differences between the test sets come only from the DGA side.
26. As the learner, I want training balanced 1:1 by downsampling the larger class, so that neither class dominates the loss.
27. As the learner, I want all splits written to disk once, with a fixed seed, so that every detector reads exactly the same data.
28. As the learner, I want the dataset build to print a summary (counts per split, per class and per family, plus duplicates, conflicts and cross-family labels removed), so that I can check the data before training anything.

### Engineered features
29. As the learner, I want length as a feature, so that the model can use the fact that DGA labels tend to be long.
30. As the learner, I want Shannon entropy as a feature, so that evenly spread random characters stand out.
31. As the learner, I want vowel share (vowels ÷ letters) instead of a vowel-consonant ratio, so that the feature never divides by zero.
32. As the learner, I want digit share as a feature, so that digit-mixing DGAs stand out against brand names.
33. As the learner, I want longest consonant run as a feature, so that unpronounceable strings stand out.
34. As the learner, I want distinct-character share as a feature, so that strings that rarely repeat characters stand out.
35. As the learner, I want hyphen count as a feature, so that hyphenated human-made names are recognised.
36. As the learner, I want a bigram score as a feature, fitted only on the training split's legitimate domain labels, so that "language-likeness" is measured without leaking test data.
37. As the learner, I want features left unscaled, so that I can explain why tree models don't need scaling.
38. As the demo visitor, I want to see the feature values behind a feature-based model's score, so that I understand why it decided what it did.

### Detectors
39. As the learner, I want all six detectors behind one interface (fit on domain labels and classes, score domain labels), so that training, evaluation and the demo treat them the same way.
40. As the learner, I want a length-only baseline model, so that I know how much performance comes "for free" from length.
41. As the learner, I want an entropy-only baseline model, so that I know how much entropy adds beyond length.
42. As the learner, I want a Random Forest feature-based model, so that I have an interpretable ensemble of decision trees.
43. As the learner, I want an XGBoost feature-based model, so that I can compare bagging with boosting on the same features.
44. As the learner, I want an LSTM character-level model (32-dim embedding, 1 unidirectional layer, 64 hidden units, padding skipped), so that I learn how a recurrent model reads a label character by character.
45. As the learner, I want a 1D-CNN character-level model (32-dim embedding, kernel widths 2–5 with 64 filters each, global max pooling, dropout), so that I learn how convolutions find character n-gram patterns.
46. As the learner, I want the character-level models to read a 37-character vocabulary plus padding, up to 63 characters, so that no domain label is ever cut short.
47. As the learner, I want the character-level models trained with binary cross-entropy, Adam, batch 256 and early stopping on validation loss (patience 3, maximum 20 epochs), keeping the best checkpoint, so that training is standard and explainable.
48. As the learner, I want every model to train on CPU in minutes, so that I can iterate on a machine without a GPU.

### Fair comparison
49. As the learner, I want every detector to get the same tuning budget (about 20 random-search trials judged on the validation set), so that a gap between models isn't just a gap in tuning effort.
50. As the learner, I want each detector trained with 3 seeds and reported as mean ± std, so that I can tell a real difference from a lucky seed.
51. As the learner, I want training a detector to be one command naming the model and the seed, so that every run is repeatable.

### Evaluation
52. As the learner, I want the operating point chosen on the validation set to hit FPR = 0.1% and then frozen, so that neither test set influences the threshold.
53. As a security analyst reading the results, I want recall at the operating point on both test sets as the headline metric, so that models are compared the way they'd actually be deployed.
54. As a security analyst, I want prevalence-adjusted precision at base rates of 1% and 0.1%, so that I know what share of alerts would be real in realistic traffic.
55. As the learner, I want ROC-AUC, PR-AUC and F1 reported as secondary metrics, so that results can be compared with published work.
56. As the learner, I want accuracy reported but clearly marked as misleading, so that the write-up explains why it isn't trusted.
57. As the learner, I want recall reported per DGA family, so that I can see which families each approach misses (especially wordlist DGA families).
58. As the learner, I want single-domain latency and batched throughput measured on CPU, with feature extraction included, so that speed comparisons are honest.
59. As the learner, I want model size reported as the saved file size, plus parameter count for character-level models, so that "lightweight vs heavy" is backed by numbers.
60. As the learner, I want each run (model × seed) to write one result file with its hyperparameters, metrics, timing and size, so that results are never lost or overwritten.

### Reporting
61. As the learner, I want one command that combines all run results into a comparison table, so that I don't assemble numbers by hand.
62. As the learner, I want that command to produce plots (ROC and PR curves, recall per family, the gap between the random and family-held-out test sets), so that I can present results without notebooks.
63. As a reader of the project, I want the gap between the random test set and the family-held-out test set shown per model, so that I can see which approach memorises families and which generalises.

### Demo
64. As a demo visitor, I want to paste any domain, hostname or URL, so that I don't have to know what a domain label is.
65. As a demo visitor, I want to see the domain label that was actually classified, so that I understand the suffix isn't used.
66. As a demo visitor, I want every model's score shown side by side, so that I can see where models disagree.
67. As a demo visitor, I want each score marked as flagged or not at that model's frozen operating point, so that the score has a clear meaning.
68. As a demo visitor, I want a clear message when the input has no usable domain label, so that the demo never crashes on bad input.

### Engineering
69. As the learner, I want the project on Python 3.12 in a project virtual environment with pinned versions and CPU-only PyTorch, so that the setup is reproducible on my machine.
70. As the learner, I want all logic in one importable package shared by the scripts and the demo, so that the demo can't drift from what was evaluated.
71. As the learner, I want no notebooks, so that everything runs as plain scripts I'm comfortable with.
72. As the learner, I want automated tests for dataset construction, the detectors and the evaluation metrics, so that silent mistakes (leakage, wrong formulas) are caught.

## Implementation Decisions

- **Modules (inside one package):**
  - **Domain label extraction:** turns raw input into a domain label plus public suffix, or reports that there is none. Uses the public suffix list (tldextract). It is the only path from raw text to model input, shared by the dataset build and the demo.
  - **Dataset builder:** takes raw Tranco rows, UMUDGA family lists and a config (Tranco top-N, per-family cap, held-out families, seed, size of the legitimate test slice). Writes the frozen splits (training, validation set, random test set, family-held-out test set) plus a summary of counts and removals. Applies, in order: extraction, deduplication by domain label within each class, removal of label conflicts, per-family cap, the held-out family split, removal of cross-family labels from the family-held-out test set, the stratified split, and 1:1 downsampling of training. Each row stores the domain label, class, DGA family (when a DGA) and public suffix.
  - **Features:** computes the eight engineered features for a domain label. The bigram score needs a bigram model fitted on the training split's legitimate domain labels, so the feature step is itself fitted, never fitted globally.
  - **Detectors:** one interface shared by all six models: fit(domain labels, classes, validation data), score(domain labels) → probability of being a DGA domain, save, load. Feature-based models and baseline models wrap the feature step. Character-level models own their encoding (37-character vocabulary, padding, max length 63).
  - **Evaluation:** takes scores and true classes (plus families). Chooses the operating point on the validation set for a target FPR. Computes recall at the operating point, FPR, prevalence-adjusted precision at given base rates, ROC-AUC, PR-AUC, F1, accuracy and per-family recall. Prevalence-adjusted precision = TPR·π / (TPR·π + FPR·(1−π)).
  - **Timing and size:** single-domain latency and batched throughput on CPU, measured through the detector interface so feature extraction is included. Size is the saved file size, plus parameter count for neural models.
  - **Reporting:** reads all run results and produces the comparison table and plots.
  - **Demo:** Streamlit. Loads every saved detector with its frozen operating point. Shows the extracted domain label, each score, flagged or not, and the feature values for feature-based models.
- **Pipeline:** numbered scripts run in order: download → build dataset → train (model, seed) → evaluate → report. Each step reads only the previous step's outputs on disk.
- **Run result record:** one structured file per (model, seed) holding: model name, seed, chosen hyperparameters, operating point, metrics on each set, per-family recall, latency, throughput, file size, parameter count (where relevant), and the data versions used (Tranco list ID, UMUDGA version).
- **Tuning:** random search, about 20 trials per detector, judged on validation loss for character-level models and on validation log loss / ROC-AUC for feature-based models. Tuned for character-level models: learning rate, dropout, hidden size or filter count. Tuned for feature-based models: tree count, depth, learning rate (XGBoost).
- **Environment:** Python 3.12, project virtual environment, pinned requirements, CPU-only PyTorch. Data and trained models are not tracked in git; result files are.
- **Still open:** the concrete held-out family list (apply the rules in user stories 19–21 to the downloaded UMUDGA family list) and the pinned Tranco list ID. Both are recorded in the dataset config before the first training run.

## Testing Decisions

- **What makes a good test:** it checks externally visible behaviour through a public seam, using small hand-made inputs whose correct output can be worked out by hand. Tests never inspect private helpers, internal data layouts or model weights. A refactor that keeps behaviour must not break a test.
- **Seam 1, dataset builder:** run it on tiny made-up raw data (a few Tranco rows and a few small fake families, including a wordlist one, suffix variants of one label, a label conflict and a label shared across families). Assert on the written splits:
  - no domain label appears in two splits
  - label conflicts are absent from both classes
  - held-out families are absent from training and the validation set
  - cross-family labels are absent from the family-held-out test set
  - training is 1:1
  - both test sets share the same legitimate domains
  - the summary counts match

  Domain label extraction (multi-part suffixes, subdomains, URLs with scheme/path/port, uppercase, input with no label) is tested through this seam and through the demo-facing extraction call. They are the same function.
- **Seam 2, detector interface:** for each of the six detectors, fit on a few labels and check that scores are probabilities, one per input, deterministic for a fixed seed, and that save/load round-trips to identical scores. Feature values are checked against hand-computed examples through the feature step that feature-based models expose (e.g. `google` → entropy ≈ 1.92, longest consonant run, vowel share). The bigram score is checked to depend only on the training split's legitimate domain labels.
- **Seam 3, evaluation:** feed hand-built score/class arrays and check:
  - the operating point hits the target FPR on validation
  - recall at the operating point
  - prevalence-adjusted precision matches the worked example (TPR 95%, FPR 1%, base rate 1% → ≈ 48.7%)
  - per-family recall
- **Not tested directly:** the download script (network), the report script and the demo UI. Each is a thin layer over the seams above.
- **Prior art:** none yet. This is the first code in the repository, and these tests set the pattern. Tests use pytest.

## Out of Scope

- Multi-class prediction of DGA family (family is metadata only).
- Using the public suffix, subdomains, WHOIS, DNS responses or traffic features as model inputs.
- GPU training, large or bidirectional character models, transformers.
- Live DNS integration, blocklist export or production deployment of any kind.
- Experiment-tracking services (MLflow, W&B) and notebooks.
- Physically skewed test sets. Realistic precision comes from prevalence-adjusted precision instead.
- Adversarial robustness (DGAs designed to evade these models).
- Calibrating scores to real-world probabilities.

## Further Notes

- Facts gathered during design: UMUDGA is MIT-licensed and provides at least 10k domains per DGA across about 50 family variants. Gozi, Pizd and Rovnix are confirmed wordlist DGA families. 551 labels are shared across families (Pizd/Suppobox 441, Matsnu/Nymaim 53, Gozi/Matsnu 14).
- The machine has no NVIDIA GPU and only Python 3.7.9 installed, so installing Python 3.12 is a prerequisite.
- The project's purpose is understanding, not leaderboard scores. When a choice is between simpler-and-explainable and slightly-better-but-opaque, pick the explainable one.
- Q1 (domain label only as input) and Q4 (the two test sets) are candidates for formal architecture decision records.
