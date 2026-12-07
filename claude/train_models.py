#!/usr/bin/env python3
"""
train_models.py
===============
Random Forest vs XGBoost on the cleaned diabetes data: untuned defaults vs randomised-search
tuning, across three stratified train/test splits (80/20, 70/30, 60/40), each repeated over
10 random seeds.

Reads   diabetes_cleaned.csv                 (from clean_and_eda.py, same folder as this script)
Writes  model_comparison_summary.csv         mean +/- std per model x split x version (+ paired delta)
        model_comparison_all_runs.csv        every individual run, incl. the settings the search chose
        figures/10_split_comparison.png      untuned and tuned scores for every split size
        figures/11_confusion_matrices.png
        figures/12_roc_pr_curves.png
        figures/13_xgb_logloss_early_stopping.png
        figures/14_rf_oob_error.png
        figures/15_permutation_importance.png

Run:    python train_models.py            # full run
        python train_models.py --quick    # ~1-minute smoke test (3 seeds, tiny search) -> ./quick_run/
Needs:  see requirements.txt

How leakage is prevented
------------------------
* Each (split, seed) first creates its own stratified train/test split. EVERYTHING that makes a
  decision - imputation medians, the hyperparameter search, early stopping, the OOB curve - sees
  the TRAINING rows only. Test rows are only ever used to score the finished models.
* The imputer is part of the Pipeline, so inside the 5-fold CV it is re-fitted on each
  fold's training part; the validation fold never leaks into it.
* Scaling is not used: forests and boosted trees are insensitive to feature scale.

Class imbalance (~35% positive)
-------------------------------
Class weights, not resampling (nothing synthetic can reach a test set):
  Random Forest -> class_weight ("balanced_subsample" by default; the search may pick "balanced")
  XGBoost       -> scale_pos_weight (n_neg/n_pos by default; the search chooses among 1, sqrt and the
                   full ratio, computed from that seed's TRAINING labels).

Notes on interpretation
-----------------------
* "std" is the sample std (ddof=1) over the seeds. Seeds sharing a split size have overlapping
  training sets, so treat it as a guide to noise, not a formal confidence interval.
* The tuned and untuned models use the SAME splits, so the "delta" rows in the summary are paired
  differences (tuned minus untuned within each seed) - a fairer test than comparing two means.
* Precision/recall/F1/accuracy use the default 0.5 probability threshold. ROC-AUC and
  average precision are threshold-free.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import loguniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# --------------------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_FILE = HERE / "diabetes_cleaned.csv"
OUT_DIR = HERE                                   # --quick redirects this to ./quick_run
TARGET = "outcome"

SPLITS = {"80/20": 0.20, "70/30": 0.30, "60/40": 0.40}   # label -> test fraction
SEEDS = range(10)                                        # 10 different random splits
REFERENCE_SPLIT = "80/20"                                # split used for curves/diagnostic figures
ADD_MISSING_INDICATORS = True                            # imputer also adds "was missing" columns

# ---- Hyper-parameter search ------------------------------------------------------------
N_ITER = 12          # random settings tried per search
CV_FOLDS = 5         # stratified folds inside each seed's training split
#
# SCORING METRIC: average precision (area under the precision-recall curve).
#   Screening cares about FINDING the diabetic patients (a missed case is the costly error)
#   without drowning clinicians in false alarms. Average precision measures exactly that
#   trade-off: how well the model ranks true cases above non-cases, summarised over every
#   possible threshold, with the diabetes class as the focus. Why not the alternatives?
#     * accuracy / F1 / recall at 0.5 are threshold-dependent and easy to game (recall can be
#       raised by flagging everybody); they are also noisy on small CV folds.
#     * ROC-AUC is also threshold-free but is flattered by the many easy negatives when the
#       positive class is the minority; average precision is more sensitive to that class.
#   The actual screening threshold (sensitivity vs specificity) is a separate decision made
#   AFTER tuning - the precision-recall plot shows what each choice would cost.
SCORING = "average_precision"

# ---- Diagnostic-figure settings --------------------------------------------------------
ES_ROUNDS = 30           # XGBoost early stopping patience (rounds without validation improvement)
ES_MAX_TREES = 1000      # upper limit for the early-stopping diagnostic
ES_VAL_FRACTION = 0.2    # share of the TRAINING rows held back as validation for early stopping
OOB_GRID = range(25, 501, 25)    # forest sizes for the out-of-bag curve
PERM_REPEATS = 10        # shuffles per feature in permutation importance

METRICS = {"accuracy": accuracy_score, "precision": precision_score, "recall": recall_score,
           "f1": f1_score, "roc_auc": roc_auc_score}
METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Precision (diabetes class)",
                 "recall": "Recall (diabetes class)", "f1": "F1 score (diabetes class)",
                 "roc_auc": "ROC-AUC"}
MODEL_NAMES = ["Random Forest", "XGBoost"]
VERSIONS = ["untuned", "tuned"]
CLASS_LABELS = ["No diabetes (0)", "Diabetes (1)"]
FEATURE_LABELS = {"pregnancies": "Pregnancies", "glucose": "Glucose",
                  "blood_pressure": "Blood pressure", "skin_thickness": "Skin thickness",
                  "insulin": "Insulin", "bmi": "BMI", "diabetes_pedigree": "Pedigree function",
                  "age": "Age"}
COLORS = {("Random Forest", "untuned"): "#9DBAD9", ("Random Forest", "tuned"): "#1F4E8C",
          ("XGBoost", "untuned"): "#F2A98C", ("XGBoost", "tuned"): "#B8300F"}


def series_name(model, version):
    return f"{model} \u2013 {version}"


# --------------------------------------------------------------------------------------
# MODELS
# --------------------------------------------------------------------------------------
def build_pipeline(model_name, seed, y_train, model_n_jobs=-1):
    """A fresh, unfitted Pipeline: median imputer -> classifier, at library-style defaults.
    `y_train` only feeds XGBoost's imbalance weight (training labels only).
    Inside the parallel search the model itself runs single-threaded (model_n_jobs=1) so the
    cores are used by the search instead of fighting each other."""
    imputer = SimpleImputer(strategy="median", add_indicator=ADD_MISSING_INDICATORS)
    if model_name == "Random Forest":
        model = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                       random_state=seed, n_jobs=model_n_jobs)
    elif model_name == "XGBoost":
        n_pos, n_neg = int((y_train == 1).sum()), int((y_train == 0).sum())
        model = XGBClassifier(scale_pos_weight=n_neg / n_pos, eval_metric="logloss",
                              random_state=seed, n_jobs=model_n_jobs)
    else:
        raise ValueError(model_name)
    return Pipeline([("impute", imputer), ("model", model)])


def param_space(model_name, y_train):
    """The (deliberately small) search space. Keys are prefixed model__ to reach the pipeline step."""
    if model_name == "Random Forest":
        return {
            "model__max_depth": [None, 4, 6, 8, 12],
            "model__min_samples_leaf": [1, 2, 3, 5, 8, 12],
            "model__max_features": ["sqrt", 0.3, 0.5, 0.7],
            "model__max_samples": [None, 0.6, 0.8],               # bootstrap sample size
            "model__class_weight": ["balanced", "balanced_subsample"],
        }
    ratio = (y_train == 0).sum() / (y_train == 1).sum()
    return {
        "model__n_estimators": [100, 200, 400],
        "model__learning_rate": loguniform(0.02, 0.3),            # sampled on a log scale
        "model__max_depth": [2, 3, 4, 5, 6],
        "model__min_child_weight": [1, 3, 5, 10],
        "model__subsample": [0.6, 0.8, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__reg_lambda": [1, 5, 10, 20],
        "model__gamma": [0, 0.5, 1, 2],
        "model__scale_pos_weight": [1.0, float(np.sqrt(ratio)), float(ratio)],
    }


def tune(model_name, seed, X_train, y_train, n_iter):
    """Randomised search with stratified 5-fold CV on the TRAINING split only.
    Returns the fitted search; its best_estimator_ is already refitted on the whole training split."""
    search = RandomizedSearchCV(
        estimator=build_pipeline(model_name, seed, y_train, model_n_jobs=1),
        param_distributions=param_space(model_name, y_train),
        n_iter=n_iter, scoring=SCORING,
        cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed),
        n_jobs=-1, random_state=seed, refit=True, error_score="raise")
    return search.fit(X_train, y_train)


def evaluate(pipe, X_test, y_test):
    """Score a fitted pipeline on held-out data. Returns (metric dict, P(diabetes), class prediction)."""
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    scores = {}
    for name, fn in METRICS.items():
        if name == "roc_auc":
            scores[name] = fn(y_test, proba)
        elif name in ("precision", "recall", "f1"):
            scores[name] = fn(y_test, pred, zero_division=0)
        else:
            scores[name] = fn(y_test, pred)
    return scores, proba, pred


def to_json(params):
    return json.dumps({k.replace("model__", ""): v for k, v in params.items()},
                      default=lambda o: o.item() if hasattr(o, "item") else str(o))


# --------------------------------------------------------------------------------------
# EXPERIMENT
# --------------------------------------------------------------------------------------
def run_experiment(X, y, seeds, n_iter):
    """Untuned + tuned model for every split x seed x model.
    Also keeps what the diagnostic figures need for the reference split."""
    rows, ref = [], {}
    t0 = time.perf_counter()
    for split_label, test_size in SPLITS.items():
        for seed in seeds:
            # Stratified split: same % of diabetes cases in train and test; seed picks which patients.
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y,
                                                      random_state=seed)
            for model_name in MODEL_NAMES:
                base = dict(model=model_name, split=split_label, seed=seed,
                            n_train=len(y_tr), n_test=len(y_te))

                # --- untuned: defaults, fitted on the training split
                untuned = build_pipeline(model_name, seed, y_tr).fit(X_tr, y_tr)
                s_un, p_un, pred_un = evaluate(untuned, X_te, y_te)
                rows.append(dict(**base, version="untuned", **s_un, best_params="", cv_best_score=np.nan))

                # --- tuned: search on the training split only (CV inside), then score on test
                search = tune(model_name, seed, X_tr, y_tr, n_iter)
                s_tu, p_tu, pred_tu = evaluate(search.best_estimator_, X_te, y_te)
                rows.append(dict(**base, version="tuned", **s_tu,
                                 best_params=to_json(search.best_params_),
                                 cv_best_score=search.best_score_))

                if split_label == REFERENCE_SPLIT:
                    ref[(model_name, seed)] = dict(
                        X_tr=X_tr, y_tr=y_tr, X_te=X_te, y_te=y_te,
                        tuned_pipe=search.best_estimator_,
                        best_params={k.replace("model__", ""): v for k, v in search.best_params_.items()},
                        proba={"untuned": p_un, "tuned": p_tu},
                        pred={"untuned": pred_un, "tuned": pred_tu})
        print(f"  finished split {split_label}: {len(list(seeds))} seeds x {len(MODEL_NAMES)} models "
              f"x (untuned + {n_iter}-setting search x {CV_FOLDS}-fold CV)   "
              f"[{time.perf_counter() - t0:.0f}s elapsed]")
    return pd.DataFrame(rows), ref


def summarise(runs):
    """Mean +/- std over seeds per model x split x version, plus the paired tuned-minus-untuned delta."""
    out = []
    for (model, split), g in runs.groupby(["model", "split"], sort=False):
        un = g[g.version == "untuned"].set_index("seed")[list(METRICS)].sort_index()
        tu = g[g.version == "tuned"].set_index("seed")[list(METRICS)].sort_index()
        for label, d, signed in [("untuned", un, False), ("tuned", tu, False),
                                 ("delta (tuned - untuned)", tu - un, True)]:
            row = dict(model=model, split=split, version=label, n_seeds=len(d))
            for m in METRICS:
                fmt = "{:+.3f} \u00b1 {:.3f}" if signed else "{:.3f} \u00b1 {:.3f}"
                row[m] = fmt.format(d[m].mean(), d[m].std(ddof=1))
            out.append(row)
    t = pd.DataFrame(out)
    t["split"] = pd.Categorical(t["split"], list(SPLITS), ordered=True)
    t["model"] = pd.Categorical(t["model"], MODEL_NAMES, ordered=True)
    t["version"] = pd.Categorical(t["version"], ["untuned", "tuned", "delta (tuned - untuned)"], ordered=True)
    return t.sort_values(["model", "split", "version"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# FIGURES
# --------------------------------------------------------------------------------------
def save(fig, name):
    fig_dir = OUT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {(fig_dir / name).relative_to(HERE)}")


def ref_seeds(ref):
    return sorted({seed for (_, seed) in ref})


def plot_split_comparison(runs, n_seeds):
    """Figure 10: every metric, every split size, untuned vs tuned, both models."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.1)
    data = runs.copy()
    data["series"] = [series_name(m, v) for m, v in zip(data.model, data.version)]
    hue_order = [series_name(m, v) for m in MODEL_NAMES for v in VERSIONS]
    palette = {series_name(m, v): COLORS[(m, v)] for m in MODEL_NAMES for v in VERSIONS}
    order = list(SPLITS)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for ax, metric in zip(axes.ravel(), METRICS):
        sns.stripplot(data=data, x="split", y=metric, hue="series", order=order, hue_order=hue_order,
                      palette=palette, dodge=0.6, alpha=0.3, size=3, legend=False, ax=ax)
        sns.pointplot(data=data, x="split", y=metric, hue="series", order=order, hue_order=hue_order,
                      palette=palette, dodge=0.6, errorbar="sd", capsize=0.08, markers="o",
                      linestyles=["--", "-", "--", "-"], legend=False, ax=ax)
        ax.set_xlabel("Train / test split (% of patients)")
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_title(METRIC_LABELS[metric], fontweight="bold")
    ax = axes.ravel()[-1]
    ax.axis("off")
    handles = [Line2D([0], [0], marker="o", color=palette[s], lw=2,
                      ls="--" if s.endswith("untuned") else "-", label=s) for s in hue_order]
    ax.legend(handles=handles, title="Model \u2013 version", loc="upper left", frameon=False,
              fontsize=13, title_fontsize=14)
    ax.text(0.0, 0.42, f"Marker = mean over {n_seeds} random seeds\nError bars = \u00b1 1 standard deviation\n"
            "Faint dots = individual seeds\nDashed = untuned defaults, solid = tuned\n"
            f"Tuning metric: {SCORING.replace('_', ' ')}, {CV_FOLDS}-fold CV on training data only\n"
            "Threshold 0.5 for precision / recall / F1 / accuracy",
            fontsize=12, va="top", transform=ax.transAxes)
    fig.suptitle("Random Forest vs XGBoost: untuned vs tuned, across split sizes", fontsize=18,
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, "10_split_comparison.png")


def plot_confusion_matrices(ref):
    """Figure 11: test-set confusion matrices at the 0.5 threshold, pooled over all seeds of the reference split."""
    seeds = ref_seeds(ref)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 10))
    for i, model in enumerate(MODEL_NAMES):
        for j, version in enumerate(VERSIONS):
            cm = sum(confusion_matrix(ref[(model, s)]["y_te"], ref[(model, s)]["pred"][version], labels=[0, 1])
                     for s in seeds)
            pct = cm / cm.sum(axis=1, keepdims=True)
            annot = np.array([[f"{cm[r, c]}\n({pct[r, c]:.0%} of true class)" for c in range(2)]
                              for r in range(2)])
            ax = axes[i, j]
            sns.heatmap(pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False,
                        xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS, linewidths=1,
                        annot_kws=dict(fontsize=12), ax=ax)
            ax.set_xlabel("Predicted class")
            ax.set_ylabel("True class")
            ax.set_title(f"{model} \u2013 {version}", fontweight="bold")
            ax.grid(False)
    fig.suptitle(f"Confusion matrices, {REFERENCE_SPLIT} split, test sets pooled over {len(seeds)} seeds\n"
                 "(threshold 0.5; shading = share of each true class)", fontsize=15, fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, "11_confusion_matrices.png")


def _mean_roc(items):
    grid = np.linspace(0, 1, 101)
    tprs = [np.interp(grid, *roc_curve(y, p)[:2]) for y, p in items]
    return grid, np.mean(tprs, axis=0), np.std(tprs, axis=0, ddof=1)


def _mean_pr(items):
    """Interpolated precision (best precision achievable at >= each recall), averaged over seeds."""
    grid = np.linspace(0, 1, 101)
    curves = []
    for y, p in items:
        prec, rec, _ = precision_recall_curve(y, p)
        curves.append([prec[rec >= r].max() if (rec >= r).any() else 0.0 for r in grid])
    curves = np.array(curves)
    return grid, curves.mean(axis=0), curves.std(axis=0, ddof=1)


def plot_roc_pr(ref):
    """Figure 12: mean ROC and precision-recall curves over seeds (reference split)."""
    seeds = ref_seeds(ref)
    fig, (a_roc, a_pr) = plt.subplots(1, 2, figsize=(16, 7))
    prevalence = np.mean([ref[(MODEL_NAMES[0], s)]["y_te"].mean() for s in seeds])
    for model in MODEL_NAMES:
        for version in VERSIONS:
            items = [(ref[(model, s)]["y_te"], ref[(model, s)]["proba"][version]) for s in seeds]
            color, tuned = COLORS[(model, version)], version == "tuned"
            ls = "-" if tuned else "--"
            auc = np.mean([roc_auc_score(y, p) for y, p in items])
            ap = np.mean([average_precision_score(y, p) for y, p in items])
            x, m, sd = _mean_roc(items)
            a_roc.plot(x, m, color=color, ls=ls, lw=2.5 if tuned else 2,
                       label=f"{series_name(model, version)} (AUC {auc:.3f})")
            if tuned:
                a_roc.fill_between(x, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=color, alpha=0.15)
            x, m, sd = _mean_pr(items)
            a_pr.plot(x, m, color=color, ls=ls, lw=2.5 if tuned else 2,
                      label=f"{series_name(model, version)} (AP {ap:.3f})")
            if tuned:
                a_pr.fill_between(x, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=color, alpha=0.15)
            # where the default 0.5 threshold sits on each curve
            tn_fp = [confusion_matrix(ref[(model, s)]["y_te"], ref[(model, s)]["pred"][version], labels=[0, 1])
                     for s in seeds]
            cm = np.sum(tn_fp, axis=0)
            a_roc.plot(cm[0, 1] / cm[0].sum(), cm[1, 1] / cm[1].sum(), marker="X", ms=11, color=color,
                       mec="black")
            a_pr.plot(cm[1, 1] / cm[1].sum(), cm[1, 1] / cm[:, 1].sum(), marker="X", ms=11, color=color,
                      mec="black")
    a_roc.plot([0, 1], [0, 1], color="grey", ls=":", label="Chance")
    a_pr.axhline(prevalence, color="grey", ls=":", label=f"Chance (prevalence {prevalence:.0%})")
    a_roc.set_xlabel("False positive rate (1 \u2212 specificity)")
    a_roc.set_ylabel("True positive rate (sensitivity / recall)")
    a_roc.set_title("ROC curve", fontweight="bold")
    a_pr.set_xlabel("Recall (sensitivity)")
    a_pr.set_ylabel("Precision (positive predictive value)")
    a_pr.set_title("Precision\u2013recall curve", fontweight="bold")
    for ax in (a_roc, a_pr):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower right" if ax is a_roc else "upper right", frameon=True, fontsize=10.5)
    fig.suptitle(f"Test-set curves, {REFERENCE_SPLIT} split: mean over {len(seeds)} seeds "
                 "(band = \u00b11 SD for tuned models; X = default 0.5 threshold)", fontsize=15,
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, "12_roc_pr_curves.png")


def plot_xgb_early_stopping(ref):
    """Figure 13: XGBoost train vs validation log-loss per boosting round, with early stopping.
    The tuned configuration is refitted with up to ES_MAX_TREES trees on a stratified 80% of the
    TRAINING rows; the other 20% of the training rows is the validation set that triggers
    early stopping. Test rows are not involved."""
    seeds = ref_seeds(ref)
    fig, ax = plt.subplots(figsize=(11, 6.5))
    best_rounds, tuned_trees = [], []
    for seed in seeds:
        art = ref[("XGBoost", seed)]
        params = dict(art["best_params"])
        tuned_trees.append(params.pop("n_estimators"))
        X_fit, X_val, y_fit, y_val = train_test_split(art["X_tr"], art["y_tr"], test_size=ES_VAL_FRACTION,
                                                      stratify=art["y_tr"], random_state=seed)
        imputer = SimpleImputer(strategy="median", add_indicator=ADD_MISSING_INDICATORS).fit(X_fit)
        Xf, Xv = imputer.transform(X_fit), imputer.transform(X_val)
        model = XGBClassifier(**params, n_estimators=ES_MAX_TREES, eval_metric="logloss",
                              early_stopping_rounds=ES_ROUNDS, random_state=seed, n_jobs=-1)
        # eval_set order: [train, validation]. XGBoost stops on the LAST entry (validation).
        model.fit(Xf, y_fit, eval_set=[(Xf, y_fit), (Xv, y_val)], verbose=False)
        hist = model.evals_result()
        train_loss, val_loss = hist["validation_0"]["logloss"], hist["validation_1"]["logloss"]
        best = int(model.best_iteration)
        best_rounds.append(best + 1)
        rounds = np.arange(1, len(train_loss) + 1)
        ax.plot(rounds, train_loss, color=COLORS[("XGBoost", "untuned")], ls="--", lw=1.3, alpha=0.8)
        ax.plot(rounds, val_loss, color=COLORS[("XGBoost", "tuned")], lw=1.3, alpha=0.8)
        ax.plot(best + 1, val_loss[best], "o", color="black", ms=5, zorder=5)
    ax.set_xlabel("Boosting round (number of trees)")
    ax.set_ylabel("Log-loss (lower is better)")
    ax.set_title(f"XGBoost (tuned settings): training vs validation log-loss, one line per seed "
                 f"({len(seeds)} seeds)\nEarly stopping after {ES_ROUNDS} rounds without validation "
                 f"improvement; median best round = {int(np.median(best_rounds))} trees "
                 f"(search chose a median of {int(np.median(tuned_trees))})", fontsize=12.5,
                 fontweight="bold")
    handles = [Line2D([0], [0], color=COLORS[("XGBoost", "untuned")], ls="--", label="Training set"),
               Line2D([0], [0], color=COLORS[("XGBoost", "tuned")], label="Validation set"),
               Line2D([0], [0], marker="o", color="black", ls="", label="Best round (early stopping)")]
    ax.legend(handles=handles, frameon=True)
    fig.tight_layout()
    save(fig, "13_xgb_logloss_early_stopping.png")
    print(f"    XGBoost early stopping: best round per seed = {best_rounds}; "
          f"n_estimators chosen by the search = {tuned_trees}")


def plot_rf_oob(ref):
    """Figure 14: Random Forest out-of-bag error vs number of trees (training rows only)."""
    seeds = ref_seeds(ref)
    grid = list(OOB_GRID)
    fig, ax = plt.subplots(figsize=(10, 6))
    for version in VERSIONS:
        curves = []
        for seed in seeds:
            art = ref[("Random Forest", seed)]
            params = {} if version == "untuned" else {k: v for k, v in art["best_params"].items()}
            params.setdefault("class_weight", "balanced_subsample")
            imputer = SimpleImputer(strategy="median", add_indicator=ADD_MISSING_INDICATORS).fit(art["X_tr"])
            Xt = imputer.transform(art["X_tr"])
            rf = RandomForestClassifier(**params, n_estimators=grid[0], oob_score=True, warm_start=True,
                                        random_state=seed, n_jobs=-1)
            errs = []
            for n in grid:                      # warm_start: each fit() ADDS trees to the same forest
                rf.set_params(n_estimators=n)
                rf.fit(Xt, art["y_tr"])
                errs.append(1 - rf.oob_score_)
            curves.append(errs)
        curves = np.array(curves)
        m, sd = curves.mean(axis=0), curves.std(axis=0, ddof=1)
        color = COLORS[("Random Forest", version)]
        ax.plot(grid, m, color=color, lw=2.5, ls="-" if version == "tuned" else "--",
                label=f"Random Forest \u2013 {version}")
        ax.fill_between(grid, m - sd, m + sd, color=color, alpha=0.15)
    ax.axvline(300, color="grey", ls=":", lw=1.2)
    ax.text(305, ax.get_ylim()[1], "300 trees\n(used in the models)", va="top", fontsize=10, color="dimgrey")
    ax.set_xlabel("Number of trees in the forest")
    ax.set_ylabel("Out-of-bag error (1 \u2212 OOB accuracy)")
    ax.set_title(f"Random Forest out-of-bag error vs forest size\n(training rows only, {REFERENCE_SPLIT} split, "
                 f"mean \u00b1 1 SD over {len(seeds)} seeds)", fontweight="bold")
    ax.legend(frameon=True)
    fig.tight_layout()
    save(fig, "14_rf_oob_error.png")


def plot_permutation_importance(ref):
    """Figure 15: permutation importance of the TUNED models on the held-out test sets."""
    seeds = ref_seeds(ref)
    features = list(ref[(MODEL_NAMES[0], seeds[0])]["X_te"].columns)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), sharex=True)
    for ax, model in zip(axes, MODEL_NAMES):
        per_seed = []
        for seed in seeds:
            art = ref[(model, seed)]
            r = permutation_importance(art["tuned_pipe"], art["X_te"], art["y_te"], scoring=SCORING,
                                       n_repeats=PERM_REPEATS, random_state=seed, n_jobs=-1)
            per_seed.append(r.importances_mean)
        per_seed = np.array(per_seed)
        m, sd = per_seed.mean(axis=0), per_seed.std(axis=0, ddof=1)
        order = np.argsort(m)                       # least important at the bottom
        ax.barh([FEATURE_LABELS.get(features[i], features[i]) for i in order], m[order],
                xerr=sd[order], color=COLORS[(model, "tuned")], capsize=3, ecolor="#333333")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"{model} (tuned)", fontweight="bold")
        ax.set_xlabel(f"Drop in {SCORING.replace('_', ' ')} when the feature is shuffled")
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Permutation feature importance on the test sets ({REFERENCE_SPLIT} split; "
                 f"bar = mean over {len(seeds)} seeds, whisker = \u00b11 SD)", fontsize=15,
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, "15_permutation_importance.png")


# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Random Forest vs XGBoost: untuned vs tuned comparison")
    parser.add_argument("--quick", action="store_true",
                        help="fast smoke test: 3 seeds, 4-setting search, outputs go to ./quick_run/")
    args = parser.parse_args()
    seeds, n_iter = SEEDS, N_ITER
    if args.quick:
        seeds, n_iter = range(3), 4
        OUT_DIR = HERE / "quick_run"
        OUT_DIR.mkdir(exist_ok=True)

    warnings.filterwarnings("ignore", category=UserWarning)   # harmless sklearn / xgboost notices
    start = time.perf_counter()

    data = pd.read_csv(DATA_FILE)
    X, y = data.drop(columns=TARGET), data[TARGET].astype(int)
    assert y.isin([0, 1]).all(), "outcome must be 0/1 - run clean_and_eda.py first"
    print(f"Loaded {len(data)} patients, {X.shape[1]} features; diabetes prevalence {y.mean():.1%}; "
          f"missing cells {int(X.isna().sum().sum())} (left as NaN, imputed inside the pipeline)")
    print(f"Tuning: {n_iter} random settings x {CV_FOLDS}-fold CV per search, scored by {SCORING}"
          f"{'   [QUICK MODE]' if args.quick else ''}\n")

    print("Running experiment ...")
    runs, ref = run_experiment(X, y, seeds, n_iter)
    runs.to_csv(OUT_DIR / "model_comparison_all_runs.csv", index=False)

    summary = summarise(runs)
    summary.to_csv(OUT_DIR / "model_comparison_summary.csv", index=False)
    print("\nFINAL TABLE - held-out test sets, mean \u00b1 std over seeds (delta = paired tuned minus untuned)\n")
    with pd.option_context("display.width", 280, "display.max_columns", 20):
        print(summary.to_string(index=False))
    print(f"\nSaved {OUT_DIR.name + '/' if args.quick else ''}model_comparison_summary.csv and "
          f"model_comparison_all_runs.csv")

    print("\nFigures ...")
    plot_split_comparison(runs, len(list(seeds)))
    plot_confusion_matrices(ref)
    plot_roc_pr(ref)
    plot_xgb_early_stopping(ref)
    plot_rf_oob(ref)
    plot_permutation_importance(ref)
    print(f"\nDone in {(time.perf_counter() - start) / 60:.1f} minutes.")
