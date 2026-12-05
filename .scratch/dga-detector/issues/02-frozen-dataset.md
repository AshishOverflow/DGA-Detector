# 02: Frozen dataset

**What to build:** one command downloads the raw data, and a second builds the frozen dataset every detector will use. The learner can inspect a printed summary before any model exists.

Download: the pinned Tranco list (top 100k) and the UMUDGA domain lists, with checksums verified and the Tranco list ID and UMUDGA version/DOI recorded.

Build, applying every rule in the spec (Domain label extraction and Dataset construction stories 7–28; decisions Q1, Q3, Q4, Q5a, Q5d, Q6, Q7, Q8, Q15a, Q15b):
- domain-label extraction with the public suffix kept as metadata
- deduplication by domain label within each class
- label conflicts removed from both classes
- each DGA family capped at ~2–3k domains
- held-out families split off, all variants of a family together
- labels shared across families removed from the family-held-out test set
- a stratified split into training, validation set and random test set
- one shared slice of ≥20k legitimate domains used in both test sets
- 1:1 downsampling of training

Splits are written to disk once with a fixed seed.

**The held-out family list and Tranco list ID need the learner's approval.** Propose a held-out list following Q15a (~5 families, at least one wordlist DGA family, all variants together), with the reasoning. Record both choices in the dataset config only after the learner approves.

**Blocked by:** 01 (Python 3.12 project environment).

**Status:** ready-for-agent

- [x] One command downloads Tranco and UMUDGA into the untracked data area and verifies checksums. The Tranco list ID and UMUDGA version/DOI are recorded in the repo
- [x] One command builds and writes training, validation set, random test set and family-held-out test set. Each row has domain label, class, DGA family (DGA domains only) and public suffix
- [x] The build prints a summary: counts per split, class and family, plus how many duplicates, label conflicts, cross-family labels and unextractable inputs were removed
- [x] The held-out family list is proposed, approved by the learner and recorded before freezing
- [x] Tests (pytest, on tiny hand-made raw data, through the dataset builder as a whole) prove that:
  - no domain label is in two splits
  - label conflicts are absent from both classes
  - held-out families are absent from training and validation
  - cross-family labels are absent from the family-held-out test set
  - training is 1:1
  - both test sets share the same legitimate domains
  - suffix variants (`amazon.com`, `amazon.de`) collapse to one domain label
- [x] Domain-label extraction tests cover multi-part suffixes, subdomains, full URLs with scheme/path/port, uppercase, and input with no extractable label
- [x] Rebuilding with the same config and seed produces identical splits

## Comments

- 2026-12-02: Done. `python scripts/01_download.py` fetches Tranco JZYLY (top 100k) and the 50 UMUDGA `10000.txt` variant lists, verifying sha256 (Mendeley's published hashes; Tranco's recorded on first download). `python scripts/02_build_dataset.py` writes the four splits and `summary.json` to `data/processed/` and prints the summary. Held-out families approved by the learner: dyre, murofet, necurs, rovnix, simda. Both pins live in `config/dataset.toml`. Result: training 52,500 + 52,500; validation 13,260 legit / 11,250 DGA; random test set 20,000 / 11,250; family-held-out test set 20,000 / 12,500. Corebot and Symmi drop out (they reduce to the label `ddns`); build decisions are recorded in `docs/design-decisions.md`.
