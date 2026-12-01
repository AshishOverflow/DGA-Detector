# 05: Feature-based models (Random Forest, XGBoost) + tuning harness

**What to build:** the two feature-based models (Random Forest and XGBoost) on the eight engineered features, behind the detector interface, plus the shared tuning harness every tunable detector uses (spec stories 42, 43, 49–51; decision Q12). The harness runs random search with ~20 trials, scores each trial on the validation set only, records the chosen hyperparameters in the result file, then trains the final model for the given seed. It searches tree count and depth (both models) and learning rate (XGBoost).

**Blocked by:** 04 (Engineered features + entropy-only baseline).

**Status:** ready-for-agent

- [ ] Random Forest and XGBoost each train and evaluate through the existing commands, producing result files for 3 seeds
- [ ] The tuning harness is reusable by any detector: it takes a search space and a trial budget and judges trials on the validation set only. Test splits are never touched during tuning
- [ ] Chosen hyperparameters and the trial budget appear in each result file
- [ ] Detector-interface tests from ticket 03 pass for both models (probabilities, determinism per seed, save/load round-trip)
- [ ] Each model trains on CPU in minutes on the frozen dataset
