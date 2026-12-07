# Diabetes classification: data cleaning, EDA, and Random Forest vs XGBoost

Two scripts, run in order. Together they take the raw spreadsheet to a cleaned CSV, 15 report
figures, and a tuned-vs-untuned model comparison.

## Folder contents

| File | What it is |
|---|---|
| `MLNN_assignment_data_2026A.xlsx` | Raw, hand-typed patient data (input; must sit next to the scripts) |
| `clean_and_eda.py` | Script 1: cleans the data, prints a log of every fix, draws the EDA figures |
| `train_models.py` | Script 2: trains and tunes Random Forest and XGBoost, draws the model figures |
| `requirements.txt` | Exact package versions (tested with Python 3.12) |

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run (in this order)

```bash
python clean_and_eda.py            # ~10 seconds
python train_models.py             # several minutes (see below)
```

Both scripts find their input files in their own folder, so you can run them from anywhere.
`train_models.py` needs `diabetes_cleaned.csv`, which `clean_and_eda.py` creates - that is why
the order matters.

Optional smoke test for the second script (3 seeds, tiny search, about a minute; writes to
`quick_run/` so it never overwrites real results):

```bash
python train_models.py --quick
```

## What you get

After `clean_and_eda.py`:

- `diabetes_cleaned.csv` - cleaned data; missing values left as NaN for imputation inside the model pipeline
- `cleaning_log.csv` - every fix and how many cells/rows it changed (also printed to the console)
- `figures/01` to `figures/09` - class balance, feature distributions and box plots by outcome,
  correlation heatmap, missing values (per feature, by class, pattern), prevalence by risk band,
  pair plot, data-quality fixes

After `train_models.py`:

- `model_comparison_summary.csv` - mean ± std over 10 seeds for each model x split x (untuned, tuned),
  plus the paired tuned-minus-untuned difference. This is the table that is also printed at the end.
- `model_comparison_all_runs.csv` - every individual run, including the hyperparameters the search chose
- `figures/10_split_comparison.png` - all metrics, all three split sizes, untuned vs tuned
- `figures/11_confusion_matrices.png`
- `figures/12_roc_pr_curves.png`
- `figures/13_xgb_logloss_early_stopping.png` - XGBoost train vs validation log-loss with early stopping
- `figures/14_rf_oob_error.png` - Random Forest out-of-bag error vs number of trees
- `figures/15_permutation_importance.png` - permutation importance on the test sets

## How the modelling is set up

- 80/20, 70/30 and 60/40 stratified splits, each repeated over seeds 0-9 (30 splits in total
  across the three sizes; both models and both versions use the same splits).
- Imputation (median + missing-value indicators) is inside an sklearn `Pipeline`, so it is only
  ever fitted on training data.
- Class imbalance is handled with class weights (`class_weight` for the forest, `scale_pos_weight` for XGBoost).
- Tuning: randomised search, 12 settings, stratified 5-fold CV, run inside each seed's own
  training split. The metric is average precision (see the comment in `train_models.py`).
  Test rows never influence which settings are chosen.
- The curve and diagnostic figures (11-15) use the 80/20 split; change `REFERENCE_SPLIT` at the top of
  `train_models.py` to use another.

## Notes

- Runtime depends mostly on CPU cores: the search runs in parallel across all of them. Expect
  roughly 5-10 minutes on a 4-8 core machine; a single core takes several times longer. `--quick` is
  the way to check the setup first.
- Results are seeded and should reproduce, but tiny differences between machines (different CPU,
  thread count, library build) are possible, especially for XGBoost.
- If you use different package versions than `requirements.txt`, expect small numerical
  differences, and possibly API changes (XGBoost's early-stopping interface has changed between major versions).
