# 09: Streamlit demo

**What to build:** a Streamlit app where a visitor pastes any domain, hostname or URL (spec stories 64–68, decision Q14). It shows:
- the domain label actually classified
- every saved detector's score
- whether each detector flags it at its frozen operating point
- for feature-based models, the eight feature values

Bad input (nothing extractable) gets a clear message, never a crash. It uses the same domain-label extraction, feature step and detector interface as the pipeline, so it can't drift from what was evaluated. Detectors added later appear automatically.

**Blocked by:** 04 (Engineered features + entropy-only baseline).

**Status:** ready-for-agent

- [ ] One command launches the demo locally
- [ ] Pasting `https://x7f9kq2.malware-cdn.co.uk/path` shows the domain label `malware-cdn` and a score for every saved detector
- [ ] Each score is shown as flagged / not flagged at that detector's frozen operating point
- [ ] The eight feature values are shown with readable names
- [ ] Empty input, plain garbage and a bare suffix (`co.uk`) each give a clear message
- [ ] No logic is duplicated from the package: extraction, features and scoring all come from the shared code
