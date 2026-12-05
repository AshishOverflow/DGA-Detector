# 10: Final full run

**What to build:** the finished comparison. All six detectors (length-only, entropy-only, Random Forest, XGBoost, LSTM, 1D-CNN) are trained with 3 seeds each (changed to 2; see the last comment) on the frozen dataset, using the same tuning budget, and evaluated. The final report is generated, and the result files and report are committed, so the project's claims are backed by versioned numbers.

**Blocked by:** 05 (Feature-based models + tuning harness), 07 (1D-CNN character-level model), 08 (Comparison report).

**Status:** done

- [x] 12 result files exist (6 detectors × 2 seeds; see the comment below), all from the same frozen dataset version and the same trial budget
- [x] The report table and plots are regenerated from those files and committed
- [x] A short written results summary in the README states which approach wins on each test set and how big the random vs family-held-out gap is for each, with the numbers it rests on. It notes where accuracy would have been misleading
- [x] Every number in the summary can be traced to a committed result file

## Comments

- 2026-12-05: The LSTM's 3 seeds were deferred here from ticket 06. Run `scripts/03_train.py lstm <seed>` then `scripts/04_evaluate.py lstm <seed>` for seeds 1–3. Each seed tunes 20 trials in parallel (one process per core). Expect roughly 10–20 min per seed (a single trial is ~4–5 min), not yet measured. Check that each result file records `training.history` and `size.parameter_count`.
- 2026-12-05: The CNN's 3 seeds were deferred here from ticket 07, as for the LSTM. Run `scripts/03_train.py cnn <seed>` then `scripts/04_evaluate.py cnn <seed>` for seeds 1–3. Each trial trains on 4 threads (~7.5 min untuned at 64 filters; bigger filter counts take longer), with `cpu_count // 4` trials at once (5 on a 22-core machine), so 20 trials is 4 rounds: expect roughly 30–45 min per seed, not yet measured. Check that each result file records `training.history` and `size.parameter_count`.
- 2026-12-05: Decided: every detector gets 2 seeds (1 and 2), not 3. The CNN's seeds took 70+ min each on this laptop (20 trials, mostly 96–128 filters, 6 at once), well over the 30–45 min estimate, so its third seed was dropped; the other detectors were cut to 2 as well so that every mean ± std in the report is over the same number of seeds. Seed-3 runs already made (length-only, entropy-only, Random Forest, XGBoost, LSTM) were moved out of `results/`, `models/` and `data/scores/` into `data/unused_seed3/` (untracked); the four tracked ones stay in git history. With 2 seeds the std is a rough guide to run-to-run spread, not a firm one; the README summary says so where a claim rests on it. Measured times per seed: LSTM 34 and 96 min (seed 2 mostly on battery), CNN 70 min (mostly on battery) and 87 min (`training.seconds` in `results/cnn_2.json`). CNN tuning now runs `ceil(cpu_count / 4)` trials at once (6 here, was 5), which uses every core and never changes the chosen model.
