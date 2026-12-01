# 07: 1D-CNN character-level model

**What to build:** the second character-level model, reusing the character encoding and training loop from ticket 06 (spec story 45, decision Q17). It is a 32-dim character embedding, then parallel convolutions with kernel widths 2, 3, 4 and 5 (64 filters each), global max pooling, dropout and a linear output. It is tuned with the shared harness over learning rate, dropout and filter count.

**Blocked by:** 06 (LSTM character-level model).

**Status:** ready-for-agent

- [ ] The CNN trains and evaluates through the existing commands, producing result files for 3 seeds, with parameter count recorded
- [ ] It reuses ticket 06's encoding and training loop rather than duplicating them
- [ ] Padding doesn't change predictions (same check as ticket 06)
- [ ] Detector-interface tests from ticket 03 pass
- [ ] A full training run finishes on CPU in minutes
