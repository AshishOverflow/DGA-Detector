# 06: LSTM character-level model

**What to build:** the first character-level model, behind the detector interface (spec stories 44, 46–48; decisions Q11, Q17, Q18). It includes the character encoding that both character-level models share: lowercase domain label, a vocabulary of `a–z`, `0–9` and `-` plus padding, max length 63. It also includes the shared training loop: binary cross-entropy, Adam, batch 256, early stopping on validation loss with patience 3 and at most 20 epochs, best checkpoint kept.

The LSTM is a 32-dim character embedding, one unidirectional layer of 64 hidden units with padding skipped (packed sequences), and the final hidden state going into a linear output. It is tuned with the ticket 05 harness over learning rate, dropout and hidden size. Its result files include parameter count.

**Blocked by:** 05 (Feature-based models + tuning harness).

**Status:** done

- [x] The LSTM trains and evaluates through the existing commands, with parameter count recorded. The 3-seed result files are produced in ticket 10's final full run.
- [x] Encoding tests: a known domain label encodes to the expected indices and padding, a 63-character label is never cut short, and any character outside the vocabulary is handled explicitly
- [x] Padding doesn't change predictions: the same domain label gives the same score whatever else is in its batch
- [x] Detector-interface tests from ticket 03 pass (probabilities, determinism per seed, save/load round-trip)
- [x] Training stops early on validation loss and keeps the best checkpoint, and the epoch count is recorded
- [x] A full training run finishes on CPU in minutes

## Comments

- 2026-12-05: Done. New module `dga.characters`: `encode` (vocabulary indices 1–37, padding 0, width 63; any other character, or a longer label, raises `ValueError`), `train_network` (the shared loop for both character-level models: BCE with logits, Adam, batch 256, early stopping on validation loss with patience 3 and max 20 epochs, best epoch's weights restored) and `LSTMNetwork`. `CharacterModel`/`LSTMModel` in `dga.detectors`; `lstm` trains and evaluates through `03_train.py`/`04_evaluate.py`. Result files gain `training.history` (epochs run, best epoch, validation loss per epoch) and `size.parameter_count`.
- Tuning space: learning rate 3e-4–1e-2 (log), dropout 0–0.5 (applied to the final hidden state), hidden size {32, 64, 96, 128}. 26,369 parameters at 64 hidden.
- Timing: one full training run on the frozen dataset took 250 s (17 epochs, best epoch 14, validation loss 0.189). More threads don't help (~17 s/epoch at 1–16 threads), so the tuning harness gained `jobs` and character-level models run their 20 trials in parallel, one process per core (same outcome as serial, tested).
- Deferred to ticket 10 at the user's request: the 3-seed tuned runs (`lstm_1..3.json`). Decisions recorded in `docs/design-decisions.md`.
