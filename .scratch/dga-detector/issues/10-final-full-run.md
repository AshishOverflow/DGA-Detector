# 10: Final full run

**What to build:** the finished comparison. All six detectors (length-only, entropy-only, Random Forest, XGBoost, LSTM, 1D-CNN) are trained with 3 seeds each on the frozen dataset, using the same tuning budget, and evaluated. The final report is generated, and the result files and report are committed, so the project's claims are backed by versioned numbers.

**Blocked by:** 05 (Feature-based models + tuning harness), 07 (1D-CNN character-level model), 08 (Comparison report).

**Status:** ready-for-agent

- [ ] 18 result files exist (6 detectors × 3 seeds), all from the same frozen dataset version and the same trial budget
- [ ] The report table and plots are regenerated from those files and committed
- [ ] A short written results summary in the README states which approach wins on each test set and how big the random vs family-held-out gap is for each, with the numbers it rests on. It notes where accuracy would have been misleading
- [ ] Every number in the summary can be traced to a committed result file

## Comments

- 2026-12-05: The LSTM's 3 seeds were deferred here from ticket 06. Run `scripts/03_train.py lstm <seed>` then `scripts/04_evaluate.py lstm <seed>` for seeds 1–3. Each seed tunes 20 trials in parallel (one process per core). Expect roughly 10–20 min per seed (a single trial is ~4–5 min), not yet measured. Check that each result file records `training.history` and `size.parameter_count`.
- 2026-12-05: The CNN's 3 seeds were deferred here from ticket 07, as for the LSTM. Run `scripts/03_train.py cnn <seed>` then `scripts/04_evaluate.py cnn <seed>` for seeds 1–3. Each trial trains on 4 threads (~7.5 min untuned at 64 filters; bigger filter counts take longer), with `cpu_count // 4` trials at once (5 on a 22-core machine), so 20 trials is 4 rounds: expect roughly 30–45 min per seed, not yet measured. Check that each result file records `training.history` and `size.parameter_count`.
