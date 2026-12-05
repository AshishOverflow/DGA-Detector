# 07: 1D-CNN character-level model

**What to build:** the second character-level model, reusing the character encoding and training loop from ticket 06 (spec story 45, decision Q17). It is a 32-dim character embedding, then parallel convolutions with kernel widths 2, 3, 4 and 5 (64 filters each), global max pooling, dropout and a linear output. It is tuned with the shared harness over learning rate, dropout and filter count.

**Blocked by:** 06 (LSTM character-level model).

**Status:** done

- [x] The CNN trains and evaluates through the existing commands, with parameter count recorded. The 3-seed result files are produced in ticket 10's final full run.
- [x] It reuses ticket 06's encoding and training loop rather than duplicating them
- [x] Padding doesn't change predictions (same check as ticket 06)
- [x] Detector-interface tests from ticket 03 pass
- [x] A full training run finishes on CPU in minutes

## Comments

- 2026-12-05: Done. `CNNNetwork` in `dga.characters` (32-dim embedding, `Conv1d` widths 2/3/4/5 × 64 filters, global max pooling over windows that start inside the label, dropout, linear) and `CNNModel` (`cnn`) in `dga.detectors`, on the shared encoding and `train_network`. 30,401 parameters at 64 filters. Tuning space: learning rate 3e-4–1e-2 (log), dropout 0–0.5, filters {32, 64, 96, 128}.
- Timing: one full untuned training run took 1006 s on 1 thread and 445 s on 4 (17 epochs, best epoch 14, validation loss 0.179 both times). The CNN trains on a fixed 4 threads (`training_threads`), and tuning runs `cpu_count // 4` trials at once.
- Deferred to ticket 10 at the user's request: the 3-seed tuned runs (`cnn_1..3.json`). Decisions recorded in `docs/design-decisions.md`.
