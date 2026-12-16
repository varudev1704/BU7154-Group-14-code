# BU7154 Group 14 — Online review helpfulness: Beauty vs Electronics

Amazon Reviews 2023 (McAuley Lab, UCSD). Two original 20,000-review samples (seed `BU7154G14`).

| Path | Purpose |
|---|---|
| `BU7154_Group14_Codefile.ipynb` | Main analysis notebook (Parts A–H) |
| `analysis/` | Supporting Python scripts from the earlier analysis |
| `data/` | Original sample CSVs and Warriner VAD lexicon |
| `outputs/` | Feature files, statistical results and figures |
| `outputs/revision/` | Sensitivity analyses, pooled models, predictive validation and revision figures |
| `Group14_Validation_Reconciled.xlsm` (or `.xlsx`) | Final review-level validation workbook; original AI comparator records are frozen in Part H |
| `requirements.txt` | Python dependencies (tested with Python 3.12) |

## Run in Google Colab

Open the notebook from GitHub and run Settings first, then Runtime → Run all. Settings locates or clones the repository and installs its requirements. If cloning fails because the repository is private, download an authorised ZIP copy, extract it, and set the environment variable `BU7154_REPO_ROOT` to that directory before running Settings. No Google Drive mount is required.

## Run locally

Clone or extract the repository and run `python -m pip install -r requirements.txt` in your intended Python environment. Open the notebook in Jupyter with the same environment, from the repository root, and run all cells.

Keep `RESAMPLE = False` to reuse the original samples. The archived optional Part G is skipped by default; Part H is the completed validation audit. The workbook is read without executing macros. Outputs are saved under `outputs/`, including the audit tables under `outputs/revision/validation_audit/`.

## Reproduction check

On 16 December 2026 the full notebook code was executed sequentially in a fresh local repository-shaped folder using Python 3.12 and the listed package versions, the two original sample CSVs, the Warriner lexicon and the supplied final `.xlsm`. All code cells completed (the archived block was skipped as intended). Both sample content hashes matched those recorded in the report. The main results reproduced to report precision: length IRRs 2.11 and 2.86; pooled Wald χ² 44.55; random-holdout AUC improvements 0.001 and 0.014; final validation 12/20, 16/20 and 14/20. All 60 validation texts matched the source samples. Small floating-point differences can occur across environments. The live GitHub/Colab connection was not tested.
