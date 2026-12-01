# 08: Comparison report

**What to build:** one command that reads every result file and produces the comparison (spec stories 61–63, decision Q21). It doesn't need all detectors to exist; it reports whatever runs are present.

The table shows, per detector, mean ± std over seeds of:
- recall at the operating point on the random test set and the family-held-out test set
- the gap between those two recalls
- prevalence-adjusted precision at both base rates
- ROC-AUC, PR-AUC, F1
- accuracy, marked misleading
- latency, throughput, size

Plots: ROC and PR curves, recall per DGA family per detector, and the gap between the random and family-held-out test sets.

**Blocked by:** 03 (Tracer bullet: length-only baseline end to end).

**Status:** ready-for-agent

- [ ] One command produces the comparison table (shown in the terminal and saved as a file) and the plots as image files
- [ ] It works with only the length-only baseline present, and picks up new detectors automatically
- [ ] Wordlist DGA families are visibly distinguished in the per-family plot
- [ ] Accuracy is labelled as misleading wherever it appears
- [ ] Curves need scores, not just summary metrics. Whatever the evaluate step stores to make curves possible is documented, and stays outside git if large
