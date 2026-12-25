# Identifying a self-reported history of myocardial infarction (MI) in CDC BRFSS survey data

Bachelor-thesis data-science project. The full specification (research questions, hypotheses, feature catalogue, protocol) is `PROJECT_SPEC.md`; this file explains how to reproduce the results.

## Summary

- **Task.** Binary classification with severe class imbalance (about 5.5% positives): does a respondent report ever having been told they had a heart attack (`CVDINFR4`)?
- **Data.** CDC BRFSS 2023 (about 433,000 respondents, split 80/20 into train and test) for development, and BRFSS 2024 for external temporal validation only.
- **Framing.** BRFSS is cross-sectional: all features are measured *after* a possible MI. The models identify respondents whose profile matches an MI history (risk-profile screening). They are **not** prospective risk scores, and reverse causality is discussed explicitly in Phase 4.
- **Research questions.**
  - RQ1: do social determinants add predictive value beyond clinical and lifestyle features?
  - RQ2: why is accuracy misleading under imbalance, and what does rebalancing change and not change?
  - RQ3: how well does a 2023 model generalise to 2024?
- **Models.** Logistic regression baseline, random forest, XGBoost, LightGBM and a soft-voting ensemble. The selected model is XGBoost (`models/final_model.joblib`).
- **Protocol.** All preprocessing and resampling live inside `sklearn` / `imblearn` pipelines. Thresholds (Youden J, max-F1, recall ≥ 0.80) are chosen on out-of-fold training predictions only. The 2023 test set is used once for the final evaluation and is read-only afterwards. `RANDOM_STATE = 42` everywhere.

## Repository structure

```
.
├── PROJECT_SPEC.md             # single source of truth for the project
├── README.md
├── requirements.txt            # direct dependencies
├── requirements.lock           # pinned versions of the working environment
├── data/
│   ├── raw/                    # LLCP2023.XPT, LLCP2024.XPT (not tracked)
│   ├── interim/                # brfss{year}_selected.parquet (raw codes, selected columns)
│   └── processed/              # clean_{year}.parquet, train.parquet, test.parquet
├── docs/codebook/              # CDC codebook HTML files (used for the code audit)
├── notebooks/
│   ├── 01_phase1_problem_and_data_understanding.ipynb
│   ├── 02_phase2_data_eda_baseline.ipynb
│   ├── 03_phase3_model_development_comparison.ipynb
│   ├── 03b_phase3_experiments.ipynb
│   └── 04_phase4_error_analysis_interpretation.ipynb
├── src/
│   ├── config.py               # variable catalogue, coding families, special-code decoding, paths
│   ├── data.py                 # XPT loading and parquet caching
│   ├── features.py             # code validation, cleaning, derived features, train/test split
│   ├── eda.py                  # descriptive-analysis helpers (Phase 2)
│   ├── evaluation.py           # metrics, thresholds, prior correction, paired bootstrap
│   ├── modeling.py             # LR baseline, tree-model pipelines, Optuna tuning, cached OOF / final fits
│   ├── experiments.py          # RQ1-RQ3 experiments (Phase 3B)
│   ├── interpret.py            # error analysis, SHAP, sensitivity refits, what-if, decision curves (Phase 4)
│   └── viz.py                  # figure style and `savefig`
├── models/                     # cached tuned parameters, OOF / test probabilities, SHAP values, fitted models
├── reports/
│   ├── figures/                # PNG (300 dpi) and SVG
│   └── tables/                 # CSV
├── exports/                    # text of the "EXPORT FOR REVIEW" cell of each notebook
└── logs/                       # terminal logs of notebook runs
```

## Setup

Python 3.12 is required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt          # or: pip install -r requirements.lock  (exact versions)
python -m ipykernel install --user --name brfss-mi --display-name "Python (brfss-mi)"
```

The notebooks expect the kernel name `brfss-mi`. A CUDA GPU is optional and not needed: all models train on CPU in seconds to minutes. The pipeline is memory-conscious (only the catalogue columns of the XPT files are read, columns are downcast to `float32`, and everything is cached as parquet), but 16 GB of RAM is recommended for the first read of the XPT files.

## Getting the data

The BRFSS files are public and are **not** included in the repository.

1. Open the CDC BRFSS annual data pages: [2023](https://www.cdc.gov/brfss/annual_data/annual_2023.html) and [2024](https://www.cdc.gov/brfss/annual_data/annual_2024.html).
2. Under "Data Files" download the **SAS Transport Format** archives (`LLCP2023XPT.zip` and `LLCP2024XPT.zip`) and unzip them.
3. Place the extracted files at

   ```
   data/raw/LLCP2023.XPT
   data/raw/LLCP2024.XPT
   ```

4. Optionally download the matching codebooks ("Codebook Report - Land-Line and Cell-Phone data", HTML) into `docs/codebook/`. They are only needed to re-run the code audit of Phase 1.

The XPT files are read with `encoding="latin1"`. Phase 1 builds `data/interim/` and Phase 2 builds `data/processed/`; nothing else has to be prepared by hand.

## Run order

Run the notebooks in this order. Each one caches its expensive results in `models/` (and `data/`) and reloads them when it is executed again, so a re-run takes minutes or less. Runtimes are rough estimates for a laptop-class CPU with a cold cache; replace them with your measured wall-clock times.

| # | Notebook | What it does | Cold run | Re-run (cached) |
|---|---|---|---|---|
| 1 | `01_phase1_problem_and_data_understanding.ipynb` | variable availability, code validation, target, SDOH coverage, dummy baselines | ≈ 5–10 min (XPT parsing) | < 1 min |
| 2 | `02_phase2_data_eda_baseline.ipynb` | cleaning, missingness, train/test split, EDA, logistic-regression baseline | ≈ 10–15 min | 1–2 min |
| 3 | `03_phase3_model_development_comparison.ipynb` | tuning (Optuna, 30 trials per model), OOF predictions, final fits, one-time test evaluation, selection (saves `models/final_model.joblib`) | ≈ 30–45 min | 1–2 min |
| 4 | `03b_phase3_experiments.ipynb` | RQ2 rebalancing sweep, RQ1 tier experiment, feature-count ablation (H7), "what not to do" demo, RQ3 temporal validation on 2024 | ≈ 20–30 min | 1–2 min |
| 5 | `04_phase4_error_analysis_interpretation.ipynb` | error analysis, SHAP, sensitivity refits, what-if, decision curves | ≈ 5–10 min | < 1 min |

Notebook 4 (`03b`) needs the outputs of notebook 3 (tuned parameters and the final model); notebook 5 (`04`) needs the outputs of notebooks 2, 3 and 4.

Notebooks 3, 4 and 5 are best run from a terminal so that a closed laptop lid or an idle timeout does not interrupt them. The command below keeps the machine awake for the duration of the run, executes the notebook in place with the `brfss-mi` kernel and writes a log:

```bash
source .venv/bin/activate
for nb in 01_phase1_problem_and_data_understanding \
          02_phase2_data_eda_baseline \
          03_phase3_model_development_comparison \
          03b_phase3_experiments \
          04_phase4_error_analysis_interpretation; do
  systemd-inhibit --what=idle:sleep --why="thesis notebook $nb" \
    jupyter execute --inplace "notebooks/$nb.ipynb" > "logs/$nb.log" 2>&1 || break
done
```

A single notebook is run the same way, for example:

```bash
systemd-inhibit --what=idle:sleep --why="thesis phase 4" \
  jupyter execute --inplace notebooks/04_phase4_error_analysis_interpretation.ipynb > logs/p4.log 2>&1
```

`systemd-inhibit` is Linux-specific (on macOS use `caffeinate -i` in its place). Without it, run `jupyter execute --inplace <notebook>` directly. To force a recomputation, delete the corresponding `models/p3_*`, `models/p3b_*` or `models/p4_*` cache files (each cache is also invalidated automatically when its features, parameters or row index change).

Every notebook ends with an **EXPORT FOR REVIEW** cell that prints the key numbers of the phase; copy its output to `exports/` (for example `exports/p4_export.txt`).

## Where outputs are saved

| Output | Location | Naming |
|---|---|---|
| Figures | `reports/figures/` | `pX_figNN_name.png` (300 dpi) and `.svg`, saved with `src.viz.savefig` |
| Tables | `reports/tables/` | `pX_tabNN_name.csv`, where `X` is the phase (`p1`, `p2`, `p3`, `p3b`, `p4`) |
| Cached models, parameters, predictions, SHAP values and bootstraps | `models/` | `p2_*`, `p3_*`, `p3b_*`, `p4_*`, plus `final_model.joblib`, `final_oof_proba.parquet`, `final_test_proba.parquet` |
| Review exports | `exports/` | text of the final cell of each notebook |
| Terminal logs | `logs/` | one file per notebook run |

## Notes on reproducibility

- Library versions are printed at the top of every notebook; `requirements.lock` pins the environment used for the reported results.
- `_MICHD` is never a feature, and `CVDCRHD4` appears only in the labelled leakage demo of Phase 3B.
- `_RACE` and `_STATE` are audit columns used for the fairness analysis and the state-composition checks only.
- The 2024 data are used only for the RQ3 temporal validation (Phase 3B); they are never used for fitting, tuning, threshold choice or feature selection.
