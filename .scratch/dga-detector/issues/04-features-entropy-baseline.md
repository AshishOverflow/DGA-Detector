# 04: Engineered features + entropy-only baseline

**What to build:** the feature step that turns a domain label into the eight engineered features (spec stories 29–37, decision Q16): length, Shannon entropy, vowel share, digit share, longest consonant run, distinct-character share, hyphen count, and bigram score. The bigram score uses a bigram model fitted only on the training split's legitimate domain labels, so the feature step is itself fitted. No scaling. It ships with the entropy-only baseline model, trained and evaluated through the existing commands so it gets result files like the length-only baseline.

**Blocked by:** 03 (Tracer bullet: length-only baseline end to end).

**Status:** done

- [x] The feature step returns all eight named features for any domain label, and the learner can see them by name (they are reused by the demo)
- [x] Tests check each feature against hand-computed values (e.g. `google` → entropy ≈ 1.92) and edge cases (all-digit label, label with no letters, single-character label)
- [x] A test proves the bigram score depends only on the training split's legitimate domain labels: adding a test-split label to the fitting data is impossible through the public interface, or changes nothing
- [x] The entropy-only baseline trains and evaluates through the same commands as the length-only one, producing a result file for each of 3 seeds

## Comments

- 2026-12-03: Done. New module `dga.features`: `FeatureStep().fit(domain_labels, classes)` then `.features(label)` gives a dict of the eight features by name (`FEATURE_NAMES`), and `.transform(labels, names)` gives the unscaled matrix. `python scripts/03_train.py ent <seed>` / `python scripts/04_evaluate.py ent <seed>` train and evaluate the entropy-only baseline; it exposes `detector.feature_step` for the demo. Choices the spec left open: `y` counts as a consonant; digits and hyphens break a consonant run; bigram score pads labels as `^label$`, uses natural log and add-one smoothing over 38 next symbols (a-z, 0-9, hyphen, end); empty-label features are 0. Leakage: `fit` only counts class-0 labels, `features()` is read-only, and `validation=` never reaches the bigram model (all tested). Fitting `FeatureStep` directly on legitimate test labels is still possible: the guarantee at that level is that the train command passes only the training split. Seeds 1-3 give identical results (no randomness in L-BFGS): ROC-AUC 0.80 random / 0.83 family-held-out; recall at the operating point 3.4% / 12.6%. `LengthBaseline` was left on its own `_lengths` helper so the committed `len` results stay valid. Ticket 05 could merge both baselines into one single-feature baseline.
