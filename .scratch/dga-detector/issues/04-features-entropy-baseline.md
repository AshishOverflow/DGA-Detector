# 04: Engineered features + entropy-only baseline

**What to build:** the feature step that turns a domain label into the eight engineered features (spec stories 29–37, decision Q16): length, Shannon entropy, vowel share, digit share, longest consonant run, distinct-character share, hyphen count, and bigram score. The bigram score uses a bigram model fitted only on the training split's legitimate domain labels, so the feature step is itself fitted. No scaling. It ships with the entropy-only baseline model, trained and evaluated through the existing commands so it gets result files like the length-only baseline.

**Blocked by:** 03 (Tracer bullet: length-only baseline end to end).

**Status:** ready-for-agent

- [ ] The feature step returns all eight named features for any domain label, and the learner can see them by name (they are reused by the demo)
- [ ] Tests check each feature against hand-computed values (e.g. `google` → entropy ≈ 1.92) and edge cases (all-digit label, label with no letters, single-character label)
- [ ] A test proves the bigram score depends only on the training split's legitimate domain labels: adding a test-split label to the fitting data is impossible through the public interface, or changes nothing
- [ ] The entropy-only baseline trains and evaluates through the same commands as the length-only one, producing a result file for each of 3 seeds
