# Diabetes Classification Project

This project cleans a diabetes dataset, performs exploratory data analysis,
and compares Random Forest and XGBoost classification models.

## Project files

Keep these files in the same folder:

- `MLNN_assignment_data_2026A.xlsx` — original Excel workbook
- `clean_diabetes_data.py` — data cleaning and EDA script
- `compare_diabetes_models.py` — model comparison and hyperparameter tuning
- `requirements.txt` — pinned Python dependencies

## 1. Python environment

Python 3.10 or 3.11 is recommended.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it.

macOS/Linux:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the pinned dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The project pins:

- `scikit-learn==1.5.2`
- `xgboost==2.1.4`

Keep these versions fixed when comparing results across machines.

## 2. Run the cleaning and EDA script

Run:

```bash
python clean_diabetes_data.py
```

The script reads:

```text
MLNN_assignment_data_2026A.xlsx
```

It produces:

```text
diabetes_cleaned.csv
eda_figures/
```

The cleaning process:

- Converts recoverable numeric text into numeric values.
- Normalises common missing-value markers.
- Converts impossible measurements to missing values.
- Treats zero insulin and zero BMI as missing values.
- Converts the outcome column to binary values:
  - `0` = no diabetes
  - `1` = diabetes
- Removes duplicate records.
- Does not impute missing values.

The EDA directory contains class-balance, feature-distribution,
missing-value, correlation and boxplot figures.

## 3. Run the model comparison script

After the cleaning script has created `diabetes_cleaned.csv`, run:

```bash
python compare_diabetes_models.py
```

The model script compares:

- Baseline Random Forest
- Tuned Random Forest
- Baseline XGBoost
- Tuned XGBoost

It evaluates the models using:

- 80/20 train/test split
- 70/30 train/test split
- 60/40 train/test split

Each split is evaluated over ten stratified random seeds.

## 4. Hyperparameter tuning

For each train/test ratio, the script:

1. Creates a stratified outer training/test split using seed 42.
2. Performs one RandomizedSearchCV run for Random Forest.
3. Performs one RandomizedSearchCV run for XGBoost.
4. Uses stratified five-fold cross-validation.
5. Uses a fixed random seed for reproducibility.
6. Selects parameters using recall as the scoring metric.
7. Evaluates the selected parameters on separate held-out test partitions.

Recall is the tuning objective because this is a diabetes screening
classification exercise. A false negative represents a positive case
classified as negative, so reducing missed positive cases is important.

Precision, F1, ROC-AUC and accuracy are also reported to show the trade-offs.
A model with higher recall may have lower precision, so recall should not be
interpreted in isolation.

## 5. Missing-value handling

The cleaning script leaves missing predictor values as missing.

The modelling script uses median imputation inside scikit-learn pipelines.
The imputer is fitted using training data only, rather than the complete
dataset, to avoid information leakage.

No feature scaling is used because Random Forest and XGBoost are tree-based
models.

Class imbalance is handled using:

- `class_weight="balanced"` for Random Forest.
- Training-partition-derived `scale_pos_weight` for XGBoost.

XGBoost early stopping uses a validation subset taken from the training
partition. The held-out test partition is not used for early stopping.

## 6. Model outputs

The modelling script produces:

```text
model_comparison_summary.csv
model_comparison_by_seed.csv
tuned_vs_untuned_summary.csv
tuning_best_parameters.json
model_figures/
```

The diagnostic figures include:

- Confusion matrices for tuned models.
- ROC curves.
- Precision-recall curves.
- XGBoost training and validation log-loss curves.
- Random Forest out-of-bag error versus tree count.
- Permutation feature importance on held-out test data.
- Tuned-versus-untuned metric comparison.

Diagnostic plots use the seed-0 holdout as a representative example for
each train/test ratio.

## 7. Important interpretation note

This is an educational machine-learning exercise. The models are not
clinical diagnostic systems and should not be used to make medical decisions.