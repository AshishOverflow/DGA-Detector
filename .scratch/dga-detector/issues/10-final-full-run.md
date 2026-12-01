# 10: Final full run

**What to build:** the finished comparison. All six detectors (length-only, entropy-only, Random Forest, XGBoost, LSTM, 1D-CNN) are trained with 3 seeds each on the frozen dataset, using the same tuning budget, and evaluated. The final report is generated, and the result files and report are committed, so the project's claims are backed by versioned numbers.

**Blocked by:** 05 (Feature-based models + tuning harness), 07 (1D-CNN character-level model), 08 (Comparison report).

**Status:** ready-for-agent

- [ ] 18 result files exist (6 detectors × 3 seeds), all from the same frozen dataset version and the same trial budget
- [ ] The report table and plots are regenerated from those files and committed
- [ ] A short written results summary in the README states which approach wins on each test set and how big the random vs family-held-out gap is for each, with the numbers it rests on. It notes where accuracy would have been misleading
- [ ] Every number in the summary can be traced to a committed result file
