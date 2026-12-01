# 06: LSTM character-level model

**What to build:** the first character-level model, behind the detector interface (spec stories 44, 46–48; decisions Q11, Q17, Q18). It includes the character encoding that both character-level models share: lowercase domain label, a vocabulary of `a–z`, `0–9` and `-` plus padding, max length 63. It also includes the shared training loop: binary cross-entropy, Adam, batch 256, early stopping on validation loss with patience 3 and at most 20 epochs, best checkpoint kept.

The LSTM is a 32-dim character embedding, one unidirectional layer of 64 hidden units with padding skipped (packed sequences), and the final hidden state going into a linear output. It is tuned with the ticket 05 harness over learning rate, dropout and hidden size. Its result files include parameter count.

**Blocked by:** 05 (Feature-based models + tuning harness).

**Status:** ready-for-agent

- [ ] The LSTM trains and evaluates through the existing commands, producing result files for 3 seeds, with parameter count recorded
- [ ] Encoding tests: a known domain label encodes to the expected indices and padding, a 63-character label is never cut short, and any character outside the vocabulary is handled explicitly
- [ ] Padding doesn't change predictions: the same domain label gives the same score whatever else is in its batch
- [ ] Detector-interface tests from ticket 03 pass (probabilities, determinism per seed, save/load round-trip)
- [ ] Training stops early on validation loss and keeps the best checkpoint, and the epoch count is recorded
- [ ] A full training run finishes on CPU in minutes
