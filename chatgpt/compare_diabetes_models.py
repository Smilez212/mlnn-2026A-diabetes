#!/usr/bin/env python3
"""
Compare baseline and tuned Random Forest and XGBoost models.

Input:
    diabetes_cleaned.csv

Outputs:
    model_comparison_summary.csv
    model_comparison_by_seed.csv
    tuned_vs_untuned_summary.csv
    tuning_best_parameters.json
    model_figures/*.png

Run:
    python compare_diabetes_models.py

Important evaluation design:
    - Each train/test split and seed gets its own hyperparameter search.
    - RandomizedSearchCV sees only that run's training partition.
    - Cross-validation is stratified and uses five folds.
    - The corresponding held-out test partition is not used for tuning.
    - XGBoost early stopping uses a validation subset from training only.
    - The test partition is used only for final evaluation and diagnostics.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import randint, uniform

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV,
)
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

HERE = Path(__file__).resolve().parent

INPUT_CSV = HERE / "diabetes_cleaned.csv"

OUTPUT_SUMMARY = HERE / "model_comparison_summary.csv"
OUTPUT_RUNS = HERE / "model_comparison_by_seed.csv"
OUTPUT_TUNED_COMPARISON = HERE / "tuned_vs_untuned_summary.csv"
OUTPUT_PARAMETERS = HERE / "tuning_best_parameters.json"

FIGURE_DIR = HERE / "model_figures"

TARGET = "Outcome / Target"

TEST_SIZES = [0.20, 0.30, 0.40]
SEEDS = list(range(10))

CV_FOLDS = 5
N_ITER_SEARCH = 5

TUNING_SCORING = "recall"

SPLIT_LABELS = {
    0.20: "80/20",
    0.30: "70/30",
    0.40: "60/40",
}

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
]

MODEL_NAMES = [
    "Random Forest",
    "XGBoost",
]

# Recall is used for tuning because this is a screening exercise:
# a false negative is a positive case classified as negative.
# Precision, F1, ROC-AUC and accuracy are also reported to show
# the trade-off rather than treating recall as the only measure.


# ---------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------

def load_data():
    """Read the cleaned CSV and validate the modelling data."""

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Could not find {INPUT_CSV.name}. "
            "Run clean_diabetes_data.py first."
        )

    data = pd.read_csv(INPUT_CSV)

    if TARGET not in data.columns:
        raise ValueError(
            f"Target column '{TARGET}' was not found."
        )

    y_numeric = pd.to_numeric(
        data[TARGET],
        errors="coerce",
    )

    valid_target = y_numeric.isin([0, 1])

    dropped = int((~valid_target).sum())

    if dropped:
        print(
            f"[INFO] Dropping {dropped} row(s) "
            "with missing or invalid target values."
        )

    data = data.loc[valid_target].copy()
    y = y_numeric.loc[valid_target].astype(int)

    X = (
        data.drop(columns=[TARGET])
        .apply(pd.to_numeric, errors="coerce")
    )

    if X.empty:
        raise ValueError("No predictor columns were found.")

    if y.nunique() != 2:
        raise ValueError(
            "Both outcome classes (0 and 1) must be present."
        )

    if y.value_counts().min() < CV_FOLDS:
        raise ValueError(
            f"Each class needs at least {CV_FOLDS} records "
            "for stratified five-fold cross-validation."
        )

    print(
        f"Loaded {len(data)} labelled records "
        f"and {X.shape[1]} features."
    )

    print(
        "Class counts:",
        y.value_counts().sort_index().to_dict(),
    )

    print(
        "Missing predictor cells:",
        int(X.isna().sum().sum()),
    )

    return X, y


# ---------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------

def calculate_scale_pos_weight(y_train):
    """Calculate XGBoost class weighting from training labels only."""

    counts = pd.Series(y_train).value_counts()

    negatives = int(counts.get(0, 0))
    positives = int(counts.get(1, 0))

    if positives == 0:
        raise ValueError(
            "The training partition contains no positive cases."
        )

    return negatives / positives


def make_random_forest(seed, parameters=None, oob_score=False):
    """Create a Random Forest classifier."""

    params = {
        "n_estimators": 300,
        "random_state": seed,
        "class_weight": "balanced",
        "n_jobs": -1,
        "oob_score": oob_score,
        "bootstrap": True,
    }

    if parameters:
        params.update(parameters)

    return RandomForestClassifier(**params)


def make_xgboost(seed, y_train, parameters=None, early_stopping=False):
    """Create an XGBoost classifier."""

    params = {
        "n_estimators": 250,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 1,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "scale_pos_weight": calculate_scale_pos_weight(y_train),
        "random_state": seed,
        "n_jobs": 1,
        "verbosity": 0,
    }

    if parameters:
        params.update(parameters)

    if early_stopping:
        params["early_stopping_rounds"] = 25

    return XGBClassifier(**params)


# ---------------------------------------------------------------------
# Pipeline and evaluation helpers
# ---------------------------------------------------------------------

def make_pipeline(classifier):
    """Create a median-imputation and classifier pipeline."""

    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "classifier",
                classifier,
            ),
        ]
    )


def evaluate_predictions(y_true, y_pred, y_probability):
    """Calculate metrics for a held-out test partition."""

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(
            y_true,
            y_probability,
        ),
    }


def predict_and_score(model, X_test, y_test):
    """Generate test predictions, probabilities and evaluation metrics."""

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    scores = evaluate_predictions(
        y_test,
        predictions,
        probabilities,
    )

    return predictions, probabilities, scores


# ---------------------------------------------------------------------
# Randomized hyperparameter searches
# ---------------------------------------------------------------------

def tune_random_forest(X_train, y_train, seed):
    """
    Tune Random Forest using only the current run's training partition.

    The imputer is inside the pipeline, so it is fitted separately
    inside each cross-validation training fold.
    """

    pipeline = make_pipeline(
        RandomForestClassifier(
            random_state=seed,
            class_weight="balanced",
            n_jobs=1,
            bootstrap=True,
        )
    )

    parameter_distributions = {
        "classifier__n_estimators": randint(150, 401),
        "classifier__max_depth": [
            None, 4, 6, 8, 10, 14, 18
        ],
        "classifier__min_samples_split": randint(2, 12),
        "classifier__min_samples_leaf": randint(1, 7),
        "classifier__max_features": [
            "sqrt", "log2", None
        ],
        "classifier__criterion": [
            "gini", "entropy"
        ],
    }

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=seed,
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_distributions,
        n_iter=N_ITER_SEARCH,
        scoring=TUNING_SCORING,
        cv=cv,
        random_state=seed,
        n_jobs=-1,
        verbose=0,
        refit=True,
        return_train_score=False,
    )

    search.fit(X_train, y_train)

    best_parameters = {
        key.replace("classifier__", ""): value
        for key, value in search.best_params_.items()
    }

    return best_parameters, float(search.best_score_)


def tune_xgboost(X_train, y_train, seed):
    """
    Tune XGBoost using only the current run's training partition.

    The class weight is calculated from this training partition.
    The imputer is fitted within each cross-validation fold.
    """

    scale_pos_weight = calculate_scale_pos_weight(y_train)

    pipeline = make_pipeline(
        XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )
    )

    parameter_distributions = {
        "classifier__n_estimators": randint(100, 351),
        "classifier__max_depth": randint(2, 7),
        "classifier__learning_rate": uniform(0.02, 0.18),
        "classifier__subsample": uniform(0.65, 0.35),
        "classifier__colsample_bytree": uniform(0.65, 0.35),
        "classifier__min_child_weight": randint(1, 8),
        "classifier__gamma": uniform(0, 2),
        "classifier__reg_lambda": uniform(0.5, 5),
    }

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=seed,
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_distributions,
        n_iter=N_ITER_SEARCH,
        scoring=TUNING_SCORING,
        cv=cv,
        random_state=seed,
        n_jobs=-1,
        verbose=0,
        refit=True,
        return_train_score=False,
    )

    search.fit(X_train, y_train)

    best_parameters = {
        key.replace("classifier__", ""): value
        for key, value in search.best_params_.items()
    }

    return best_parameters, float(search.best_score_)


# ---------------------------------------------------------------------
# XGBoost early stopping and final fit
# ---------------------------------------------------------------------

def fit_tuned_xgboost(X_train, y_train, parameters, seed):
    """
    Find a suitable boosting-round count using a validation subset
    taken from the current training partition.

    Then refit a final model on the complete training partition using
    that selected number of rounds.

    Returns:
        final_pipeline:
            Imputer and XGBoost model fitted on all outer training rows.

        evaluation_history:
            Training and validation log-loss history from the
            early-stopping fit.
    """

    X_fit, X_validation, y_fit, y_validation = train_test_split(
        X_train,
        y_train,
        test_size=0.15,
        random_state=seed,
        stratify=y_train,
    )

    # Fit this preliminary imputer on the inner training subset only.
    preliminary_imputer = SimpleImputer(strategy="median")

    X_fit_imputed = preliminary_imputer.fit_transform(X_fit)
    X_validation_imputed = preliminary_imputer.transform(X_validation)

    preliminary_model = make_xgboost(
        seed=seed,
        y_train=y_fit,
        parameters=parameters,
        early_stopping=True,
    )

    preliminary_model.fit(
        X_fit_imputed,
        y_fit,
        eval_set=[
            (X_fit_imputed, y_fit),
            (X_validation_imputed, y_validation),
        ],
        verbose=False,
    )

    evaluation_history = preliminary_model.evals_result()

    best_iteration = getattr(
        preliminary_model,
        "best_iteration",
        None,
    )

    if best_iteration is None:
        selected_rounds = int(parameters.get("n_estimators", 250))
    else:
        selected_rounds = int(best_iteration) + 1

    # Refit on the complete outer training partition.
    # The held-out test partition is still untouched.
    final_parameters = dict(parameters)
    final_parameters["n_estimators"] = selected_rounds

    final_imputer = SimpleImputer(strategy="median")
    X_train_imputed = final_imputer.fit_transform(X_train)

    final_model = make_xgboost(
        seed=seed,
        y_train=y_train,
        parameters=final_parameters,
        early_stopping=False,
    )

    final_model.fit(
        X_train_imputed,
        y_train,
        verbose=False,
    )

    final_pipeline = Pipeline(
        steps=[
            ("imputer", final_imputer),
            ("classifier", final_model),
        ]
    )

    return final_pipeline, evaluation_history, selected_rounds


# ---------------------------------------------------------------------
# Diagnostic plots
# ---------------------------------------------------------------------

def plot_confusion_roc_pr(
    y_test,
    y_pred,
    y_probability,
    model_name,
    split_label,
    filename_prefix,
):
    """Save confusion matrix, ROC curve and precision-recall curve."""

    # Confusion matrix.
    fig, ax = plt.subplots(figsize=(6, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix(
            y_test,
            y_pred,
        ),
        display_labels=[
            "No diabetes",
            "Diabetes",
        ],
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
    )

    ax.set_title(
        f"{model_name} confusion matrix ({split_label})"
    )

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / f"{filename_prefix}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # ROC curve.
    fig, ax = plt.subplots(figsize=(6, 5))

    RocCurveDisplay.from_predictions(
        y_test,
        y_probability,
        ax=ax,
        name=model_name,
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="grey",
        label="Chance",
    )

    ax.set_title(
        f"{model_name} ROC curve ({split_label})"
    )

    ax.legend()

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / f"{filename_prefix}_roc_curve.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Precision-recall curve.
    fig, ax = plt.subplots(figsize=(6, 5))

    PrecisionRecallDisplay.from_predictions(
        y_test,
        y_probability,
        ax=ax,
        name=model_name,
    )

    ax.set_title(
        f"{model_name} precision-recall curve ({split_label})"
    )

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / f"{filename_prefix}_precision_recall_curve.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_xgb_logloss(evaluation_history, split_label):
    """Plot XGBoost training and validation log-loss by boosting round."""

    training_loss = (
        evaluation_history
        .get("validation_0", {})
        .get("logloss", [])
    )

    validation_loss = (
        evaluation_history
        .get("validation_1", {})
        .get("logloss", [])
    )

    if not training_loss or not validation_loss:
        print(
            "[WARNING] XGBoost log-loss history was unavailable "
            "for this diagnostic plot."
        )
        return

    rounds = np.arange(1, len(training_loss) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        rounds,
        training_loss,
        label="Training log-loss",
    )

    ax.plot(
        rounds,
        validation_loss,
        label="Validation log-loss",
    )

    ax.set_title(
        f"XGBoost training and validation log-loss ({split_label})"
    )

    ax.set_xlabel("Boosting round")
    ax.set_ylabel("Log-loss")

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / (
            f"xgboost_logloss_"
            f"{split_label.replace('/', '_')}.png"
        ),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_rf_oob_curve(X_train, y_train, parameters, seed, split_label):
    """Plot Random Forest out-of-bag error as tree count increases."""

    imputer = SimpleImputer(strategy="median")
    X_train_imputed = imputer.fit_transform(X_train)

    rf_parameters = dict(parameters)

    # n_estimators is changed at each point in the OOB curve.
    rf_parameters.pop("n_estimators", None)

    # Avoid passing any duplicate or incompatible settings.
    rf_parameters.pop("oob_score", None)
    rf_parameters.pop("warm_start", None)
    rf_parameters.pop("n_jobs", None)
    rf_parameters.pop("random_state", None)
    rf_parameters.pop("class_weight", None)
    rf_parameters.pop("bootstrap", None)

    tree_counts = [25, 50, 75, 100, 150, 200, 250, 300, 350, 400]
    oob_errors = []

    model = RandomForestClassifier(
        **rf_parameters,
        n_estimators=1,
        warm_start=True,
        oob_score=True,
        bootstrap=True,
        random_state=seed,
        class_weight="balanced",
        n_jobs=-1,
    )

    for tree_count in tree_counts:
        model.set_params(n_estimators=tree_count)

        model.fit(
            X_train_imputed,
            y_train,
        )

        oob_errors.append(
            1.0 - model.oob_score_
        )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        tree_counts,
        oob_errors,
        marker="o",
    )

    ax.set_title(
        f"Random Forest OOB error by tree count ({split_label})"
    )

    ax.set_xlabel("Number of trees")
    ax.set_ylabel("Out-of-bag classification error")

    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / (
            f"random_forest_oob_error_"
            f"{split_label.replace('/', '_')}.png"
        ),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_permutation_importance(
    model,
    X_test,
    y_test,
    model_name,
    split_label,
    filename_prefix,
):
    """Calculate and plot permutation importance on held-out test data."""

    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="recall",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )

    importance = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values(
        "importance_mean",
        ascending=True,
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.barh(
        importance["feature"],
        importance["importance_mean"],
        xerr=importance["importance_std"],
        capsize=3,
    )

    ax.set_title(
        f"{model_name} permutation importance ({split_label})"
    )

    ax.set_xlabel(
        "Decrease in recall after permutation"
    )

    ax.set_ylabel("Feature")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / f"{filename_prefix}_permutation_importance.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    return importance


# ---------------------------------------------------------------------
# Summary tables and comparison plot
# ---------------------------------------------------------------------

def make_summary_table(run_results):
    """Calculate mean and standard deviation for each model and split."""

    summary = (
        run_results
        .groupby(
            ["split", "test_size", "model", "version"],
            sort=False,
        )[METRICS]
        .agg(["mean", "std"])
    )

    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    summary = summary.reset_index()

    for metric in METRICS:
        mean_col = f"{metric}_mean"
        std_col = f"{metric}_std"

        summary[f"{metric}_mean_pm_std"] = summary.apply(
            lambda row: (
                f"{row[mean_col]:.3f} "
                f"± {row[std_col]:.3f}"
            ),
            axis=1,
        )

    return summary


def make_tuned_vs_untuned_table(run_results):
    """Create the final tuned-versus-untuned comparison table."""

    return make_summary_table(run_results)


def plot_tuned_vs_untuned(run_results):
    """
    Plot mean metrics for tuned and untuned models.

    This function deliberately aggregates the raw run-level table itself.
    It does not expect summary-table columns such as 'accuracy_mean',
    preventing the earlier KeyError.
    """

    aggregated = (
        run_results
        .groupby(
            ["split", "model", "version"],
            sort=False,
        )[METRICS]
        .mean()
        .reset_index()
    )

    split_order = [
        "80/20",
        "70/30",
        "60/40",
    ]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(16, 9),
    )

    axes = axes.ravel()

    for ax, metric in zip(axes, METRICS):

        for model_name in MODEL_NAMES:

            for version in ["Untuned", "Tuned"]:

                subset = aggregated[
                    (aggregated["model"] == model_name)
                    & (aggregated["version"] == version)
                ]

                values = []

                for split in split_order:
                    matching = subset[
                        subset["split"] == split
                    ]

                    if matching.empty:
                        values.append(np.nan)
                    else:
                        values.append(
                            float(matching[metric].iloc[0])
                        )

                linestyle = "--" if version == "Untuned" else "-"

                marker = "o" if version == "Untuned" else "s"

                ax.plot(
                    range(len(split_order)),
                    values,
                    marker=marker,
                    linestyle=linestyle,
                    label=f"{model_name} {version.lower()}",
                )

        ax.set_title(metric.replace("_", " ").upper())

        ax.set_xticks(range(len(split_order)))
        ax.set_xticklabels(split_order)

        ax.set_ylim(0, 1.05)

        ax.set_xlabel("Train/test split")
        ax.set_ylabel("Mean test score")

        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    # There are five metrics and six axes; hide the unused panel.
    axes[-1].axis("off")

    fig.suptitle(
        "Tuned versus untuned model performance",
        fontsize=15,
    )

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "tuned_vs_untuned_metrics.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


# ---------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------

def run_experiments(X, y):
    """
    Run the complete experiment.

    For every train/test ratio and every seed:
        1. Create that seed's stratified training/test split.
        2. Tune RF using only that training partition.
        3. Tune XGBoost using only that training partition.
        4. Fit baseline models on that training partition.
        5. Fit tuned models on that training partition.
        6. Evaluate all models on that seed's held-out test partition.

    The tuning searches are intentionally inside the seed loop.
    """

    records = []
    parameter_log = {}

    for test_size in TEST_SIZES:

        split_label = SPLIT_LABELS[test_size]

        print(
            f"\n{'=' * 65}\n"
            f"Starting {split_label} train/test split\n"
            f"{'=' * 65}"
        )

        for seed in SEEDS:

            print(
                f"\n[{split_label}] Seed {seed}: "
                "creating stratified train/test split."
            )

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size,
                random_state=seed,
                stratify=y,
            )

            # -----------------------------------------------------
            # Tune inside this seed's training partition only.
            # -----------------------------------------------------

            print(
                f"[{split_label}] Seed {seed}: "
                "tuning Random Forest..."
            )

            rf_parameters, rf_cv_recall = tune_random_forest(
                X_train,
                y_train,
                seed,
            )

            print(
                f"[{split_label}] Seed {seed}: "
                f"RF best CV recall = {rf_cv_recall:.3f}"
            )

            print(
                f"[{split_label}] Seed {seed}: "
                "tuning XGBoost..."
            )

            xgb_parameters, xgb_cv_recall = tune_xgboost(
                X_train,
                y_train,
                seed,
            )

            print(
                f"[{split_label}] Seed {seed}: "
                f"XGB best CV recall = {xgb_cv_recall:.3f}"
            )

            parameter_log.setdefault(
                split_label,
                {},
            )[str(seed)] = {
                "Random Forest": {
                    "best_parameters": rf_parameters,
                    "best_cv_recall": rf_cv_recall,
                },
                "XGBoost": {
                    "best_parameters": xgb_parameters,
                    "best_cv_recall": xgb_cv_recall,
                },
            }

            # -----------------------------------------------------
            # Random Forest baseline
            # -----------------------------------------------------

            rf_baseline = make_pipeline(
                make_random_forest(seed)
            )

            rf_baseline.fit(
                X_train,
                y_train,
            )

            _, _, rf_baseline_scores = predict_and_score(
                rf_baseline,
                X_test,
                y_test,
            )

            records.append(
                {
                    "split": split_label,
                    "test_size": test_size,
                    "seed": seed,
                    "model": "Random Forest",
                    "version": "Untuned",
                    **rf_baseline_scores,
                }
            )

            # -----------------------------------------------------
            # Random Forest tuned
            # -----------------------------------------------------

            rf_tuned = make_pipeline(
                make_random_forest(
                    seed,
                    parameters=rf_parameters,
                )
            )

            rf_tuned.fit(
                X_train,
                y_train,
            )

            rf_pred, rf_prob, rf_tuned_scores = predict_and_score(
                rf_tuned,
                X_test,
                y_test,
            )

            records.append(
                {
                    "split": split_label,
                    "test_size": test_size,
                    "seed": seed,
                    "model": "Random Forest",
                    "version": "Tuned",
                    **rf_tuned_scores,
                }
            )

            # -----------------------------------------------------
            # XGBoost baseline
            # -----------------------------------------------------

            xgb_baseline = make_pipeline(
                make_xgboost(
                    seed,
                    y_train,
                )
            )

            xgb_baseline.fit(
                X_train,
                y_train,
            )

            _, _, xgb_baseline_scores = predict_and_score(
                xgb_baseline,
                X_test,
                y_test,
            )

            records.append(
                {
                    "split": split_label,
                    "test_size": test_size,
                    "seed": seed,
                    "model": "XGBoost",
                    "version": "Untuned",
                    **xgb_baseline_scores,
                }
            )

            # -----------------------------------------------------
            # XGBoost tuned, with training-only early stopping
            # -----------------------------------------------------

            xgb_tuned, xgb_history, selected_rounds = (
                fit_tuned_xgboost(
                    X_train,
                    y_train,
                    xgb_parameters,
                    seed,
                )
            )

            xgb_pred, xgb_prob, xgb_tuned_scores = predict_and_score(
                xgb_tuned,
                X_test,
                y_test,
            )

            records.append(
                {
                    "split": split_label,
                    "test_size": test_size,
                    "seed": seed,
                    "model": "XGBoost",
                    "version": "Tuned",
                    **xgb_tuned_scores,
                }
            )

            parameter_log[split_label][str(seed)][
                "XGBoost"
            ]["selected_early_stopping_rounds"] = selected_rounds

            print(
                f"[{split_label}] Seed {seed}: "
                f"RF test recall={rf_tuned_scores['recall']:.3f}; "
                f"XGB test recall={xgb_tuned_scores['recall']:.3f}"
            )

            # -----------------------------------------------------
            # Diagnostic figures for seed 0 of each split
            # -----------------------------------------------------

            if seed == 0:

                prefix_rf = (
                    f"rf_{split_label.replace('/', '_')}"
                )

                prefix_xgb = (
                    f"xgb_{split_label.replace('/', '_')}"
                )

                plot_confusion_roc_pr(
                    y_test,
                    rf_pred,
                    rf_prob,
                    "Tuned Random Forest",
                    split_label,
                    prefix_rf,
                )

                plot_confusion_roc_pr(
                    y_test,
                    xgb_pred,
                    xgb_prob,
                    "Tuned XGBoost",
                    split_label,
                    prefix_xgb,
                )

                plot_xgb_logloss(
                    xgb_history,
                    split_label,
                )

                plot_rf_oob_curve(
                    X_train,
                    y_train,
                    rf_parameters,
                    seed,
                    split_label,
                )

                rf_importance = plot_permutation_importance(
                    rf_tuned,
                    X_test,
                    y_test,
                    "Tuned Random Forest",
                    split_label,
                    prefix_rf,
                )

                xgb_importance = plot_permutation_importance(
                    xgb_tuned,
                    X_test,
                    y_test,
                    "Tuned XGBoost",
                    split_label,
                    prefix_xgb,
                )

                rf_importance.to_csv(
                    FIGURE_DIR / (
                        f"{prefix_rf}_permutation_importance.csv"
                    ),
                    index=False,
                )

                xgb_importance.to_csv(
                    FIGURE_DIR / (
                        f"{prefix_xgb}_permutation_importance.csv"
                    ),
                    index=False,
                )

        print(
            f"\nCompleted all {len(SEEDS)} seeds for {split_label}."
        )

    return pd.DataFrame(records), parameter_log


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():

    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    X, y = load_data()

    run_results, parameter_log = run_experiments(
        X,
        y,
    )

    # Save all individual seed results.
    run_results.to_csv(
        OUTPUT_RUNS,
        index=False,
    )

    # Create and save aggregate summary.
    summary = make_summary_table(run_results)

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False,
    )

    # Save tuned-versus-untuned table.
    tuned_comparison = make_tuned_vs_untuned_table(
        run_results
    )

    tuned_comparison.to_csv(
        OUTPUT_TUNED_COMPARISON,
        index=False,
    )

    # Save the parameters selected separately for each seed and ratio.
    with open(
        OUTPUT_PARAMETERS,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            parameter_log,
            file,
            indent=4,
        )

    # Plot mean tuned and untuned metrics.
    plot_tuned_vs_untuned(
        run_results
    )

    # Print results in a compact form.
    display_columns = (
        ["split", "model", "version"]
        + [
            f"{metric}_mean_pm_std"
            for metric in METRICS
        ]
    )

    print(
        "\n=== Mean ± standard deviation across the ten seeds ==="
    )

    print(
        summary[display_columns].to_string(
            index=False
        )
    )

    print("\nSaved outputs:")
    print(f"  Summary table: {OUTPUT_SUMMARY}")
    print(f"  Per-seed results: {OUTPUT_RUNS}")
    print(f"  Tuned vs untuned table: {OUTPUT_TUNED_COMPARISON}")
    print(f"  Per-seed best parameters: {OUTPUT_PARAMETERS}")
    print(f"  Diagnostic figures: {FIGURE_DIR}")

    print(
        "\nTuning objective: recall."
    )

    print(
        "For every split and seed, tuning and cross-validation "
        "were restricted to that run's training partition. "
        "Its held-out test partition was not used for parameter "
        "selection or early stopping."
    )


if __name__ == "__main__":
    main()