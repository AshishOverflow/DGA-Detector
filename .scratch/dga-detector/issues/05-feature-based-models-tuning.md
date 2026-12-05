# 05: Feature-based models (Random Forest, XGBoost) + tuning harness

**What to build:** the two feature-based models (Random Forest and XGBoost) on the eight engineered features, behind the detector interface, plus the shared tuning harness every tunable detector uses (spec stories 42, 43, 49–51; decision Q12). The harness runs random search with ~20 trials, scores each trial on the validation set only, records the chosen hyperparameters in the result file, then trains the final model for the given seed. It searches tree count and depth (both models) and learning rate (XGBoost).

**Blocked by:** 04 (Engineered features + entropy-only baseline).

**Status:** done

- [x] Random Forest and XGBoost each train and evaluate through the existing commands, producing result files for 3 seeds
- [x] The tuning harness is reusable by any detector: it takes a search space and a trial budget and judges trials on the validation set only. Test splits are never touched during tuning
- [x] Chosen hyperparameters and the trial budget appear in each result file
- [x] Detector-interface tests from ticket 03 pass for both models (probabilities, determinism per seed, save/load round-trip)
- [x] Each model trains on CPU in minutes on the frozen dataset

## Comments

- 2026-12-05: Done. New module `dga.tuning`: `tune(make_detector, search_space, trials, training, validation, seed)` runs random search, judges each trial by log loss on the validation set, and returns the winning trial's fitted detector with its record in `detector.tuning`. A detector becomes tunable by declaring `search_space` on its class (samplers `int_range`, `uniform`, `log_uniform`, `choice`). `03_train.py` then tunes it with `TRIALS = 20`. `rf` and `xgb` (`FeatureModel` subclasses, exposing `feature_step`) train and evaluate through the existing commands. Each result file now has `tuning` (budget, objective, chosen hyperparameters, every trial) and `training.seconds`.
- Choices: the search is seeded by the run seed, so seeds may pick different hyperparameters and the std includes tuning luck. Baselines are not tuned. Models train on all cores and score on one, for honest latency. All are recorded in `docs/design-decisions.md`.
- Results (seeds 1-3): RF tunes and trains in ~107 s, XGBoost in ~75 s. Recall at the operating point: RF 0.50-0.53 random / 0.23-0.26 family-held-out; XGBoost 0.51-0.54 / 0.26-0.27. Family-held-out ROC-AUC: RF 0.86-0.87, XGBoost 0.80-0.81. RF single-domain latency is ~11 ms (scikit-learn's per-tree overhead on one core); XGBoost's is ~0.65 ms. RF files are ~60 MB, XGBoost's ≤1.1 MB.
- `len_*`/`ent_*` result files predate the `tuning` and `training` keys. The report script (ticket 08) should treat missing keys as null, or re-run their evaluation.
