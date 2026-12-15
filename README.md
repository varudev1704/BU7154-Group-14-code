# BU7154 Group 14 — Online review helpfulness: Beauty vs Electronics

Amazon Reviews 2023 (McAuley Lab, UCSD). Two 20,000-review random samples (seed `BU7154G14`).

| Path | What it is |
|---|---|
| `BU7154_Group14_REVISED_Validation_executed.ipynb` | **Main analysis, executed with outputs:** data and sampling (Part A), variables and count models (Steps 4–7), pooled category model, revision analyses (Part F) and validation of the text-mining variables (Part H) |
| `analysis/` | The analysis as plain Python scripts |
| `data/` | The two 20,000-review sample files and the Warriner VAD lexicon |
| `outputs/` | Feature files, model tables (CSV), figures (PNG) and text-variable checks |
| `outputs/revision/` | Revision outputs: sensitivity analyses, pooled models, predictive validation, final figures, run log and package versions |
| `Group14_Human_Validation.xlsm` | Completed human-validation workbook (contrast marker, purchase advice, absolutist rate) |
| `Group14_Validation_Reconciled.xlsx` | Reconciled validation judgements, read by Part H |
| `requirements.txt` | Python packages needed |

Reproduce: `pip install -r requirements.txt`, then run the notebook top to bottom from the repo root. Set the download flag to `False` to reuse the samples in `data/` (re-downloading Electronics takes 20–25 minutes).
