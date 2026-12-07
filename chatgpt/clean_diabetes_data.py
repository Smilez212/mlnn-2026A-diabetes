#!/usr/bin/env python3
"""
Clean the diabetes spreadsheet and create exploratory data analysis figures.

Input:
    MLNN_assignment_data_2026A.xlsx

Outputs:
    diabetes_cleaned.csv
    eda_figures/*.png

Run:
    python clean_diabetes_data.py
"""

from pathlib import Path
import logging
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

HERE = Path(__file__).resolve().parent

INPUT_FILE = HERE / "MLNN_assignment_data_2026A.xlsx"
OUTPUT_CSV = HERE / "diabetes_cleaned.csv"
FIGURE_DIR = HERE / "eda_figures"

FEATURES = [
    "Pregnancies",
    "glucose_level (mg/dL)",
    "Blood Pressure",
    "SKIN_THICKNESS",
    "Insulin (mu U/ml)",
    "BMI",
    "Diabetes_Pedigree_Func",
    "Age",
]

TARGET = "Outcome / Target"

# Broad physical plausibility limits.
# Zero insulin and zero BMI are separately treated as missing below.
PHYSICAL_LIMITS = {
    "Pregnancies": (0, 60),
    "glucose_level (mg/dL)": (1, 600),
    "Blood Pressure": (1, 250),
    "SKIN_THICKNESS": (1, 100),
    "Insulin (mu U/ml)": (1, 10000),
    "BMI": (0.1, 100),
    "Diabetes_Pedigree_Func": (0.000001, 10),
    "Age": (1, 120),
}

MISSING_TOKENS = {
    "",
    "?",
    "missing",
    "na",
    "n/a",
    "null",
    "none",
    "nan",
}

CLASS_NAMES = {
    0: "No diabetes (0)",
    1: "Diabetes (1)",
}

CLASS_PALETTE = {
    "No diabetes (0)": "#1f77b4",
    "Diabetes (1)": "#ff7f0e",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)

log = logging.getLogger("diabetes_cleaning")


# ---------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------

def record_fix(action, column, count, detail=""):
    """Print a consistent cleaning summary."""

    log.info(
        f"[{'FIX' if count else 'OK '}] "
        f"{action:<30} | {column:<27} | "
        f"{count:>5} {detail}"
    )


def safe_filename(value):
    """
    Convert a feature name into a safe filename.

    For example:
        glucose_level (mg/dL) -> glucose_level_mg_dl

    This prevents slashes and other punctuation from being interpreted
    as directory separators or invalid filename characters.
    """

    value = str(value).lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def parse_numeric_column(series, column):
    """
    Convert recoverable numeric strings into numbers.

    Examples:
        '"0.627"'     -> 0.627
        '0,351'       -> 0.351
        '116 mg/dL'   -> 116
        '28.1 kg/m2'  -> 28.1
        'zero'        -> 0

    Unparseable and explicit missing values become NaN.
    """

    original = series.copy()

    text = series.astype("string").str.strip()
    lowered = text.str.lower()

    missing_mask = lowered.isin(MISSING_TOKENS)
    text = text.mask(missing_mask)

    zero_word = text.str.lower().eq("zero").fillna(False)
    text = text.mask(zero_word, "0")

    normalized = text.str.replace('"', "", regex=False)
    normalized = normalized.str.replace("'", "", regex=False)
    normalized = normalized.str.replace(",", ".", regex=False)

    extracted = normalized.str.extract(
        r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
        expand=False,
    )

    numeric = pd.to_numeric(extracted, errors="coerce")

    unparsed_mask = (
        ~missing_mask
        & text.notna()
        & numeric.isna()
    )

    unparsed_count = int(unparsed_mask.sum())

    if unparsed_count:
        examples = (
            original.loc[unparsed_mask]
            .astype(str)
            .unique()[:5]
            .tolist()
        )

        record_fix(
            "unparseable values -> NaN",
            column,
            unparsed_count,
            f"examples={examples}",
        )

    record_fix(
        "explicit missing markers",
        column,
        int(missing_mask.sum()),
    )

    return numeric.astype(float)


def clean_target(series):
    """Convert supported outcome labels into nullable integer 0/1."""

    text = (
        series.astype("string")
        .str.strip()
        .str.lower()
    )

    positive = {
        "1", "yes", "y", "true", "positive", "pos"
    }

    negative = {
        "0", "no", "n", "false", "negative", "neg"
    }

    result = pd.Series(
        np.nan,
        index=series.index,
        dtype="float64",
    )

    result.loc[text.isin(positive)] = 1
    result.loc[text.isin(negative)] = 0

    unknown_mask = (
        text.notna()
        & ~text.isin(positive | negative | MISSING_TOKENS)
    )

    record_fix(
        "unknown outcome values -> NaN",
        TARGET,
        int(unknown_mask.sum()),
    )

    record_fix(
        "missing outcome markers",
        TARGET,
        int(text.isin(MISSING_TOKENS).sum()),
    )

    return result.astype("Int64")


# ---------------------------------------------------------------------
# Data cleaning
# ---------------------------------------------------------------------

def clean_data():
    """Load, clean and save the spreadsheet."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Cannot find {INPUT_FILE.name}. "
            "Place the workbook in the same folder as this script."
        )

    # The workbook's actual column headers are on its second row.
    raw = pd.read_excel(
        INPUT_FILE,
        header=None,
        sheet_name=0,
    )

    header_row = 1

    headers = (
        raw.iloc[header_row]
        .astype("string")
        .str.strip()
        .tolist()
    )

    data = raw.iloc[header_row + 1:].copy()
    data.columns = headers

    data = data.dropna(how="all").reset_index(drop=True)

    expected_columns = FEATURES + [TARGET]

    missing_columns = [
        column
        for column in expected_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Expected columns not found: {missing_columns}\n"
            f"Columns found: {list(data.columns)}"
        )

    data = data[expected_columns].copy()

    log.info(
        f"\nLoaded {len(data)} rows and "
        f"{len(expected_columns)} columns."
    )

    # Convert each feature to numeric.
    for column in FEATURES:
        data[column] = parse_numeric_column(
            data[column],
            column,
        )

        low, high = PHYSICAL_LIMITS[column]

        impossible_mask = (
            data[column].notna()
            & (
                (data[column] < low)
                | (data[column] > high)
            )
        )

        count = int(impossible_mask.sum())

        if count:
            examples = (
                data.loc[impossible_mask, column]
                .head(5)
                .tolist()
            )

            data.loc[impossible_mask, column] = np.nan

            record_fix(
                "physically impossible -> NaN",
                column,
                count,
                f"outside [{low}, {high}], examples={examples}",
            )
        else:
            record_fix(
                "physically impossible -> NaN",
                column,
                0,
            )

    # A zero insulin measurement is treated as missing.
    zero_insulin_mask = (
        data["Insulin (mu U/ml)"].notna()
        & data["Insulin (mu U/ml)"].eq(0)
    )

    zero_insulin_count = int(zero_insulin_mask.sum())

    data.loc[
        zero_insulin_mask,
        "Insulin (mu U/ml)",
    ] = np.nan

    record_fix(
        "zero insulin -> NaN",
        "Insulin (mu U/ml)",
        zero_insulin_count,
    )

    # A zero BMI measurement is treated as missing.
    zero_bmi_mask = (
        data["BMI"].notna()
        & data["BMI"].eq(0)
    )

    zero_bmi_count = int(zero_bmi_mask.sum())

    data.loc[
        zero_bmi_mask,
        "BMI",
    ] = np.nan

    record_fix(
        "zero BMI -> NaN",
        "BMI",
        zero_bmi_count,
    )

    # Clean the target.
    data[TARGET] = clean_target(data[TARGET])

    # Remove duplicate records after normalisation.
    duplicate_mask = data.duplicated(keep="first")
    duplicate_count = int(duplicate_mask.sum())

    data = (
        data.loc[~duplicate_mask]
        .reset_index(drop=True)
    )

    record_fix(
        "duplicate records removed",
        "all columns",
        duplicate_count,
    )

    # Save without imputing missing values.
    data.to_csv(
        OUTPUT_CSV,
        index=False,
        na_rep="",
    )

    log.info(f"\nSaved cleaned data to: {OUTPUT_CSV}")
    log.info(f"Final shape: {data.shape}")
    log.info(
        f"Missing cells remaining: {int(data.isna().sum().sum())}"
    )
    log.info(
        "Missing predictor values remain NaN for modelling-time imputation."
    )

    return data


# ---------------------------------------------------------------------
# Exploratory data analysis
# ---------------------------------------------------------------------

def make_eda(data):
    """Create and save EDA figures."""

    # Ensure the directory exists before any figure is saved.
    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    sns.set_theme(
        style="whitegrid",
        context="notebook",
    )

    plot_data = data.copy()

    plot_data[TARGET] = (
        plot_data[TARGET]
        .map(CLASS_NAMES)
    )

    legend_handles = [
        Patch(
            facecolor=CLASS_PALETTE["No diabetes (0)"],
            edgecolor="black",
            label="No diabetes (0)",
        ),
        Patch(
            facecolor=CLASS_PALETTE["Diabetes (1)"],
            edgecolor="black",
            label="Diabetes (1)",
        ),
    ]

    display_names = {
        "Pregnancies": "Pregnancies",
        "glucose_level (mg/dL)": "Glucose",
        "Blood Pressure": "Blood pressure",
        "SKIN_THICKNESS": "Skin thickness",
        "Insulin (mu U/ml)": "Insulin",
        "BMI": "Body mass index",
        "Diabetes_Pedigree_Func": "Diabetes pedigree function",
        "Age": "Age",
    }

    units = {
        "Pregnancies": "count",
        "glucose_level (mg/dL)": "mg/dL",
        "Blood Pressure": "mmHg",
        "SKIN_THICKNESS": "mm",
        "Insulin (mu U/ml)": "µU/mL",
        "BMI": "kg/m²",
        "Diabetes_Pedigree_Func": "unitless index",
        "Age": "years",
    }

    # -------------------------------------------------------------
    # 1. Class balance
    # -------------------------------------------------------------

    counts = (
        data[TARGET]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    labels = [
        CLASS_NAMES[index]
        for index in counts.index
    ]

    colors = [
        CLASS_PALETTE[label]
        for label in labels
    ]

    fig, ax = plt.subplots(figsize=(7, 5))

    bars = ax.bar(
        labels,
        counts.values,
        color=colors,
    )

    ax.set_title("Diabetes outcome class balance")
    ax.set_xlabel("Outcome")
    ax.set_ylabel("Number of patients")

    ax.bar_label(bars, padding=3)

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "01_class_balance.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # -------------------------------------------------------------
    # 2. Feature distributions by outcome
    # -------------------------------------------------------------

    for number, feature in enumerate(FEATURES, start=2):

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.histplot(
            data=plot_data,
            x=feature,
            hue=TARGET,
            hue_order=[
                "No diabetes (0)",
                "Diabetes (1)",
            ],
            palette=CLASS_PALETTE,
            element="step",
            stat="density",
            common_norm=False,
            fill=True,
            alpha=0.30,
            linewidth=1.5,
            legend=False,
            ax=ax,
        )

        # Explicit handles ensure that each legend label has the
        # correct corresponding colour.
        ax.legend(
            handles=legend_handles,
            title="Outcome",
        )

        ax.set_title(
            f"{display_names[feature]} distribution by outcome"
        )

        ax.set_xlabel(
            f"{display_names[feature]} ({units[feature]})"
        )

        ax.set_ylabel("Density")

        fig.tight_layout()

        filename = (
            f"{number:02d}_"
            f"{safe_filename(feature)}.png"
        )

        fig.savefig(
            FIGURE_DIR / filename,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

    # -------------------------------------------------------------
    # 3. Missing-value overview
    # -------------------------------------------------------------

    missing_counts = (
        data[FEATURES]
        .isna()
        .sum()
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        missing_counts.index,
        missing_counts.values,
        color="#777777",
    )

    ax.set_title("Missing values by feature")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Number of missing values")

    ax.tick_params(
        axis="x",
        rotation=40,
    )

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "10_missing_values.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # -------------------------------------------------------------
    # 4. Correlation heatmap
    # -------------------------------------------------------------

    numeric_data = data[FEATURES + [TARGET]].copy()

    correlation = numeric_data.corr(
        method="pearson"
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )

    ax.set_title("Feature and outcome correlation matrix")

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "11_correlation_heatmap.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # -------------------------------------------------------------
    # 5. Boxplots by outcome
    # -------------------------------------------------------------

    for number, feature in enumerate(FEATURES, start=12):

        fig, ax = plt.subplots(figsize=(7, 5))

        sns.boxplot(
            data=plot_data,
            x=TARGET,
            y=feature,
            order=[
                "No diabetes (0)",
                "Diabetes (1)",
            ],
            hue=TARGET,
            hue_order=[
                "No diabetes (0)",
                "Diabetes (1)",
            ],
            palette=CLASS_PALETTE,
            dodge=False,
            legend=False,
            ax=ax,
        )

        ax.set_title(
            f"{display_names[feature]} by diabetes outcome"
        )

        ax.set_xlabel("Outcome")
        ax.set_ylabel(
            f"{display_names[feature]} ({units[feature]})"
        )

        fig.tight_layout()

        filename = (
            f"{number:02d}_boxplot_"
            f"{safe_filename(feature)}.png"
        )

        fig.savefig(
            FIGURE_DIR / filename,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

    log.info(f"\nEDA figures saved in: {FIGURE_DIR}")


# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------

def main():
    data = clean_data()
    make_eda(data)

    print("\nCleaning and EDA completed.")
    print(f"Cleaned CSV: {OUTPUT_CSV}")
    print(f"EDA figures: {FIGURE_DIR}")


if __name__ == "__main__":
    main()