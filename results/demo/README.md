# CES Pro synthetic demo outputs

All files in this directory were produced by `scripts/run_demo_analysis.py`
from the explicitly synthetic `data/demo_sequences.fasta` alignment. They are
**not evidence about real species**.

| File | Content |
|---|---|
| `model_comparison.csv` | A/B/C/D/E lnL, k, AIC, BIC, Δ, weights |
| `parameter_estimates.csv` | ML estimates, standard errors, CIs, boundary flags |
| `information_criteria_sensitivity.csv` | AIC/BIC with and without frequency parameters |
| `ancestral_sites.csv` | Full ancestral site posterior summaries |
| `simulation_events.csv` | Synthetic Gillespie event history |
| `analysis_summary.json` | Machine-readable summary and caveats |
| `analysis_report.md` | Human-readable full report |
| `analysis_report.json` | Report bundle JSON |
| `CES_Pro_demo_report.pdf` | 9-page PDF with figures and tables |
| `tables.zip` | One CSV per report table |
| `figures/` | Static PNG figures used in the report |

Key demo findings (synthetic):

- Q2 strongly improves lnL (A→B, p≈7.9e-20).
- Q3 gives a smaller improvement (B→C, p≈0.0125).
- AIC selects C; BIC with frequency parameters counted selects E (MG94);
  BIC without frequency parameters selects C. This conflict is a documented
  lesson about model-complexity accounting, not a bug.

Reproduce:

```bash
python scripts/build_demo_data.py
python scripts/run_demo_analysis.py
```
