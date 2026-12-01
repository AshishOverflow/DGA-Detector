# DGA Detector

Tells domains made by malware Domain Generation Algorithms apart from legitimate ones, and compares feature-based models with character-level deep learning models.

## Inputs

**Domain label**:
The second-level label of a domain, with subdomains and the public suffix removed (`malware-cdn` from `x7f9kq2.malware-cdn.co.uk`). It is the only text a model ever sees, so it is also the unit of uniqueness.
_Avoid_: domain, hostname, URL (when you mean the model input)

**Public suffix**:
The registry-controlled ending of a domain (`.com`, `.co.uk`). It is kept as metadata for analysis and is never a model input.
_Avoid_: TLD (when the suffix has more than one part)

**Registered domain**:
A domain label plus its public suffix (`amazon.co.uk`). Several registered domains can share one domain label (`amazon.com`, `amazon.de`).
_Avoid_: root domain, apex domain

## Labels

**DGA domain**:
A domain from the UMUDGA dataset, produced by a malware family's Domain Generation Algorithm. Its class label is positive.
_Avoid_: malicious domain, bad domain

**Legitimate domain**:
A registered domain taken from the pinned Tranco top-100k snapshot. Its class label is negative.
_Avoid_: benign domain, clean domain, whitelist

**Label conflict**:
A domain label that occurs among both legitimate domains and DGA domains. Label conflicts are excluded from both classes.
_Avoid_: collision, overlap

**DGA family**:
The malware family whose algorithm generated a DGA domain (e.g. Conficker, Suppobox). It is kept as metadata for per-family analysis and is never a prediction target.
_Avoid_: malware type, DGA class

**Wordlist DGA family**:
A DGA family that builds domain labels by joining dictionary words, so they look like natural language (e.g. Suppobox, Matsnu).
_Avoid_: dictionary DGA, word-based malware

## Models

**Feature-based model**:
A classifier (Random Forest or XGBoost) that sees a domain label only through engineered lexical features.
_Avoid_: classical model, traditional ML

**Character-level model**:
A neural network (LSTM or 1D-CNN) that reads the domain label's raw characters, with no engineered features.
_Avoid_: deep model, NLP model

**Baseline model**:
A logistic regression on a single feature (length-only or entropy-only). It sets the score every other model must beat.
_Avoid_: dummy model, naive model

**Bigram score**:
The average log-probability of a domain label's character bigrams under a bigram model built from the training split's legitimate domain labels.
_Avoid_: n-gram statistics, pronounceability score

## Evaluation

**Random test set**:
A held-out split stratified by class, whose DGA families also appear in training. It measures recognition of known families.
_Avoid_: test set (unqualified)

**Family-held-out test set**:
A test set made of DGA families that never appear in training, plus the same legitimate domains as the random test set. It measures generalisation to unseen DGAs.
_Avoid_: zero-day set, OOD set

**Validation set**:
A split containing only training DGA families. It is used for tuning and for choosing the operating point.
_Avoid_: dev set, holdout set

**Base rate**:
The share of DGA domains among all domains a detector would see in real traffic; assumed to be 1% or 0.1%.
_Avoid_: prevalence, contamination rate

**Operating point**:
The score threshold above which a domain is flagged as a DGA domain. It is chosen on the validation set to hit a target false positive rate, then frozen.
_Avoid_: cutoff, decision boundary

**Prevalence-adjusted precision**:
Precision computed from a model's measured recall and false positive rate at an assumed base rate, rather than from the class mix of a test set.
_Avoid_: real-world precision, expected precision
