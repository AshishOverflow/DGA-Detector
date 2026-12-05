# 09: Streamlit demo

**What to build:** a Streamlit app where a visitor pastes any domain, hostname or URL (spec stories 64–68, decision Q14). It shows:
- the domain label actually classified
- every saved detector's score
- whether each detector flags it at its frozen operating point
- for feature-based models, the eight feature values

Bad input (nothing extractable) gets a clear message, never a crash. It uses the same domain-label extraction, feature step and detector interface as the pipeline, so it can't drift from what was evaluated. Detectors added later appear automatically.

**Blocked by:** 04 (Engineered features + entropy-only baseline).

**Status:** done

- [x] One command launches the demo locally
- [x] Pasting `https://x7f9kq2.malware-cdn.co.uk/path` shows the domain label `malware-cdn` and a score for every saved detector
- [x] Each score is shown as flagged / not flagged at that detector's frozen operating point
- [x] The eight feature values are shown with readable names
- [x] Empty input, plain garbage and a bare suffix (`co.uk`) each give a clear message
- [x] No logic is duplicated from the package: extraction, features and scoring all come from the shared code

## Comments

- 2026-12-05: Done. `streamlit run app/demo.py` (layout only); what it shows comes from `dga.demo`: `load_saved_detectors` loads every `models/<model>_<seed>.joblib` with the operating point frozen in `results/<model>_<seed>.json` (none → shown without a verdict), and `classify` uses `extract_domain_label`, each detector's `score`, its `feature_step` and `dga.evaluation.is_flagged` (the flag rule, now shared with `evaluate`). Bad input is explained by the new `dga.extraction.why_no_domain_label`, which shares one decision path with `extract_domain_label` and is tested at the extraction seam. All seeds are listed; the feature table collapses to one column when every model's values agree (they share the training split). Checked headlessly with Streamlit's AppTest on the ticket's inputs.
