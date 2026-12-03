# 03: Tracer bullet: length-only baseline end to end

**What to build:** the first real result, end to end. One train command (model name + seed) fits the length-only baseline model on the frozen training split and saves it. One evaluate command scores the validation set and both test sets and writes one result file for that run. This ticket introduces the three seams every later ticket reuses (spec: Detectors, Evaluation, Fair comparison; decisions Q5b, Q5c, Q9, Q12, Q13, Q21):

- **Detector interface:** fit on domain labels and classes, score domain labels into probabilities of being a DGA domain, save, load.
- **Evaluation:** choose the operating point on the validation set for FPR = 0.1% and freeze it. Then compute recall at the operating point on both test sets, FPR, prevalence-adjusted precision at base rates 1% and 0.1%, ROC-AUC, PR-AUC, F1, accuracy (marked misleading) and recall per DGA family.
- **Timing and size:** CPU single-domain latency and batched throughput measured through the detector interface, plus saved file size.

The result file holds model name, seed, hyperparameters, operating point, all metrics per set, per-family recall, latency, throughput, size and the data versions used.

**Blocked by:** 02 (Frozen dataset).

**Status:** ready-for-agent

- [x] Training the length-only baseline is one command taking model name and seed; the trained model is saved outside git
- [x] Evaluating writes one result file per (model, seed) with every field listed above
- [x] The operating point is chosen only from the validation set and reused unchanged on both test sets
- [x] Detector-interface tests: scores are probabilities, one per input, deterministic for a fixed seed, and identical after save/load
- [x] Evaluation tests on hand-built score/class arrays check that:
  - the operating point hits the target FPR
  - recall at the operating point is correct
  - per-family recall is correct
  - prevalence-adjusted precision reproduces the worked example (TPR 95%, FPR 1%, base rate 1% → ≈ 48.7%)
- [x] Running the three commands (train for 3 seeds, then evaluate) on the real frozen dataset produces three result files

## Comments

- 2026-12-03: Done. `python scripts/03_train.py len <seed>` saves `models/len_<seed>.joblib` (gitignored); `python scripts/04_evaluate.py len <seed>` writes `results/len_<seed>.json`. New modules: `dga.detectors` (interface + `LengthBaseline`), `dga.evaluation`, `dga.timing`. Seeds 1-3 give identical models and metrics: L-BFGS logistic regression has no randomness, so std will be 0 for `len`. Result at the operating point (threshold 0.9919, validation FPR 0.08%): recall 1.0% on the random test set, 31.3% on the family-held-out test set (dyre's 34-character hashes are long); ROC-AUC 0.82 / 0.84. The ticket's worked example "≈ 48.7%" is a typo: the formula gives 48.97%, which the test checks.
