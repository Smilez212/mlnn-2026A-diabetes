#!/usr/bin/env python3
"""
clean_and_eda.py
================
Cleans the hand-typed diabetes spreadsheet and produces EDA figures for a report.

Part 1  CLEANING   -> diabetes_cleaned.csv  (+ cleaning_log.csv, and a printed log)
Part 2  EDA        -> PNG figures in ./figures/

Run it from anywhere; it looks for the spreadsheet in the SAME FOLDER AS THIS SCRIPT:

    python clean_and_eda.py

Requires: pandas, numpy, matplotlib, seaborn, openpyxl (pandas uses it to read .xlsx)

Cleaning philosophy (in order of preference)
--------------------------------------------
1. A value that is merely written in the wrong format is CONVERTED, so the row stays
   usable: numbers stored as text, quote marks, unit text ("115 mg/dL"), decimal commas
   ("0,627"), number words ("zero").
2. A value is set to NaN ONLY if it cannot be recovered (placeholders such as "?" or
   "missing") or is physically impossible (zero glucose, age 500, sentinel -999, ...).
3. Missing values stay NaN - no imputation here; do that inside the modelling pipeline
   (fit on training folds only, to avoid leakage).
"""

import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # headless backend: we only save files
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns

# --------------------------------------------------------------------------------------
# 0. CONFIGURATION
# --------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
INPUT_FILE = HERE / "MLNN_assignment_data_2026A.xlsx"
OUTPUT_CSV = HERE / "diabetes_cleaned.csv"
LOG_CSV = HERE / "cleaning_log.csv"
FIG_DIR = HERE / "figures"

# Per-column rules.  "lo"/"hi" are the INCLUSIVE limits of physically possible values.
#   units    : unit strings that may legitimately be glued to a number (normalised form)
#   integer  : value must be a whole number
#   zero_is_missing_code : in this kind of dataset a 0 in these columns is the classic
#                          "not measured" code (a living patient cannot have 0 glucose,
#                          0 BMI, 0 blood pressure...). Pregnancies = 0 IS valid.
SCHEMA = {
    "pregnancies":       dict(units=[],          lo=0,     hi=20,   integer=True),
    "glucose":           dict(units=["mg/dl"],   lo=20,    hi=600,  integer=True),
    "blood_pressure":    dict(units=["mmhg"],    lo=20,    hi=300,  integer=True),
    "skin_thickness":    dict(units=["mm"],      lo=1,     hi=100,  integer=True),
    "insulin":           dict(units=["muu/ml", "uiu/ml", "uu/ml"], lo=1, hi=1500, integer=True),
    "bmi":               dict(units=["kg/m2"],   lo=10,    hi=80,   integer=False),
    "diabetes_pedigree": dict(units=[],          lo=0.001, hi=5,    integer=False),
    "age":               dict(units=["years", "yrs", "y"], lo=1, hi=120, integer=True),
}
FEATURES = list(SCHEMA)
TARGET = "outcome"

# Map messy header text -> clean column name (matched on lower-case letters only).
HEADER_KEYS = [("pregnan", "pregnancies"), ("gluc", "glucose"),
               ("bloodpress", "blood_pressure"), ("skin", "skin_thickness"),
               ("insulin", "insulin"), ("bmi", "bmi"),
               ("pedigree", "diabetes_pedigree"), ("age", "age"),
               ("outcome", "outcome")]

# Text that means "no value".  Anything else that is not a number is reported as unparseable.
MISSING_TOKENS = {"", "?", "??", "missing", "n/a", "na", "nan", "null", "none", "-", "--",
                  "unknown"}
WORD_NUMBERS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
SENTINELS = {-999}                          # placeholder codes some systems use for "missing"
QUOTES = "\"'\u201c\u201d\u2018\u2019`"      # straight + curly quote marks
# number, optional unit text. e.g. "115 mg/dL", "0,627", "-999"
# (the unit must START with a letter but may contain digits, e.g. "kg/m2")
NUM_RE = re.compile(r"^([-+]?(?:\d+[.,]?\d*|[.,]\d+))\s*([A-Za-z\u00b5][A-Za-z0-9/%\u00b2\u00b3\u00b5 ]*)?$")

OUTCOME_MAP = {"0": 0, "1": 1, "false": 0, "true": 1, "no": 0, "yes": 1, "neg": 0,
               "pos": 1, "negative": 0, "positive": 1, "n": 0, "y": 1}

# Fix labels (kind decides how the fix is summarised in the data-quality figure)
CONVERTED, SET_MISSING = "converted", "set_missing"
F_TEXT = ("number stored as text -> number", CONVERTED)
F_QUOTES = ("stray quote marks removed", CONVERTED)
F_UNIT = ("unit text removed (mg/dL, mmHg, kg/m2)", CONVERTED)
F_COMMA = ("decimal comma -> decimal point", CONVERTED)
F_WORD = ("number word -> digit (e.g. 'zero' -> 0)", CONVERTED)
F_PLACEHOLDER = ("placeholder text ('?', 'missing', ...) -> NaN", SET_MISSING)
F_UNPARSEABLE = ("unparseable text -> NaN", SET_MISSING)
F_BADUNIT = ("unexpected unit, cannot convert safely -> NaN", SET_MISSING)

# --------------------------------------------------------------------------------------
# Logging helper: prints every fix and keeps it for cleaning_log.csv / the figure
# --------------------------------------------------------------------------------------
LOG = []


def log_fix(step, column, description, n, unit="cells", kind=None, note=""):
    """Record + print one fix. `n` is how many cells (or rows) it changed."""
    LOG.append(dict(step=step, column=column, fix=description, kind=kind,
                    n=int(n), unit=unit, note=note))
    tail = f"   e.g. {note}" if note else ""
    print(f"  [{step}] {column:<18} {description:<58} {int(n):>4} {unit}{tail}")


def normalise_unit(u):
    """'mu U/ml' -> 'muu/ml', 'kg/m²' -> 'kg/m2' so unit strings compare reliably."""
    return u.lower().replace(" ", "").replace("\u00b2", "2").replace("\u00b5", "u")


# --------------------------------------------------------------------------------------
# PART 1 - CLEANING
# --------------------------------------------------------------------------------------
def load_raw(path):
    """Read the sheet with NO assumptions about where the header is.
    The file starts with a blank row, so the header is the first non-empty row."""
    raw = pd.read_excel(path, header=None, dtype=object)       # dtype=object: keep exactly what was typed
    n_blank = int(raw.isna().all(axis=1).sum())
    raw = raw.dropna(how="all")                                # keeps original row numbers in the index
    header = raw.iloc[0]
    df = raw.iloc[1:].copy()
    df.columns = header
    if n_blank:
        log_fix("1", "(sheet)", "completely blank rows ignored", n_blank, "rows")
    return df.dropna(axis=1, how="all")                        # drop fully empty columns, if any


def standardise_headers(df):
    """Messy headers ('glucose_level (mg/dL)', ' Age ', 'Outcome / Target') -> clean snake_case names."""
    new_names = {}
    for col in df.columns:
        key = re.sub(r"[^a-z]", "", str(col).lower())
        match = next((name for frag, name in HEADER_KEYS if frag in key), None)
        if match is None:
            raise ValueError(f"Unrecognised column header: {col!r}")
        new_names[col] = match
    df = df.rename(columns=new_names)
    changed = sum(1 for old, new in new_names.items() if old != new)
    log_fix("1", "(headers)", "column names standardised (whitespace/case/units)", changed, "columns")
    return df


def parse_cell(value, expected_units):
    """Turn one typed cell into (float_or_nan, [fix labels]).
    An empty fix list means the cell was already fine."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan, []                                      # genuinely blank: nothing to fix
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return float(value), []                                # already numeric
    text = str(value).strip()
    fixes = []

    unquoted = text.strip(QUOTES).strip()                      # "0.627" -> 0.627
    if unquoted != text:
        fixes.append(F_QUOTES)
        text = unquoted

    low = text.lower()
    if low in MISSING_TOKENS:                                  # '?', 'missing', ...: nothing to recover
        return np.nan, [F_PLACEHOLDER]
    if low in WORD_NUMBERS:                                    # 'zero' -> 0
        return float(WORD_NUMBERS[low]), [F_WORD, F_TEXT]

    m = NUM_RE.match(text)
    if not m:
        return np.nan, [F_UNPARSEABLE]
    number, unit = m.group(1), (m.group(2) or "").strip()
    if unit:
        if normalise_unit(unit) not in expected_units:         # e.g. glucose in 'mmol/L': don't guess
            return np.nan, [F_BADUNIT]
        fixes.append(F_UNIT)
    if "," in number:                                          # European decimal comma 0,627 -> 0.627
        number = number.replace(",", ".")
        fixes.append(F_COMMA)
    fixes.append(F_TEXT)
    return float(number), fixes


def convert_formats(df):
    """Step 3: fix FORMAT problems in every feature column.
    Returns the converted frame plus masks of which cells were converted / set to NaN."""
    out = df.copy()
    converted = {}      # col -> bool Series: value recovered by a format fix
    nulled = {}         # col -> bool Series: set to NaN because it could not be recovered
    for col, spec in SCHEMA.items():
        values, counts, examples = [], Counter(), defaultdict(list)
        conv_flags, null_flags = [], []
        for raw in df[col]:
            val, fixes = parse_cell(raw, spec["units"])
            values.append(val)
            conv_flags.append(bool(fixes) and not np.isnan(val))
            null_flags.append(bool(fixes) and np.isnan(val))
            for fx in fixes:
                counts[fx] += 1
                if len(examples[fx]) < 3 and isinstance(raw, str):
                    examples[fx].append(repr(raw.strip()))
        out[col] = pd.Series(values, index=df.index, dtype="float64")
        converted[col] = pd.Series(conv_flags, index=df.index)
        nulled[col] = pd.Series(null_flags, index=df.index)
        for (label, kind), n in counts.items():
            log_fix("3", col, label, n, kind=kind, note=", ".join(examples[(label, kind)]))
    return out, converted, nulled


def clean_outcome(df):
    """Step 2: make the outcome 0/1. Accepts 0/1, '0'/'1', yes/no, true/false, pos/neg, ..."""
    def parse(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        if isinstance(v, (bool, np.bool_)):
            return int(v)
        if isinstance(v, (int, float, np.integer, np.floating)):
            key = str(int(v)) if float(v).is_integer() else str(v)
        else:
            key = str(v).strip().strip(QUOTES).strip().lower()
        return OUTCOME_MAP.get(key, np.nan)

    raw = df[TARGET]
    clean = raw.map(parse)
    already_ok = raw.map(lambda v: isinstance(v, (int, np.integer)) and v in (0, 1))
    changed = ~already_ok & clean.notna()
    for label, n in raw[changed].map(lambda v: repr(str(v).strip())).value_counts().items():
        log_fix("2", TARGET, f"recoded {label} -> 0/1", n)
    unmapped = raw.notna() & clean.isna()
    if unmapped.any():
        log_fix("2", TARGET, "UNRECOGNISED label -> NaN (check these rows!)", unmapped.sum(),
                note=", ".join(map(repr, raw[unmapped].unique()[:5])))
    df = df.copy()
    df[TARGET] = clean
    return df, changed


def drop_duplicate_records(df):
    """Step 4: drop exact duplicate records (after formats are normalised, so that
    '0,627' and 0.627 are recognised as the same value). First occurrence is kept."""
    dup = df.duplicated(keep="first")
    if dup.any():
        rows = ", ".join(str(i + 1) for i in df.index[dup][:10])      # +1: index is 0-based, Excel is 1-based
        log_fix("4", "(all columns)", "duplicate records dropped", dup.sum(), "rows",
                note=f"Excel rows {rows}")
    else:
        log_fix("4", "(all columns)", "duplicate records dropped", 0, "rows")
    return df[~dup]


def null_impossible_values(df):
    """Step 5: set values that cannot physically occur to NaN.
    Order matters so each cell is reported once, under its most specific reason."""
    df = df.copy()
    nulled = {}
    for col, spec in SCHEMA.items():
        s = df[col]
        done = pd.Series(False, index=df.index)

        sentinel = s.isin(SENTINELS)                                  # -999 style codes
        if sentinel.any():
            log_fix("5", col, f"sentinel code {sorted(SENTINELS)} -> NaN", sentinel.sum(),
                    kind=SET_MISSING)
        done |= sentinel

        if spec["lo"] > 0:                                            # zero where zero is impossible
            zero = (s == 0) & ~done
            if zero.any():
                log_fix("5", col, "0 = 'not measured' (impossible value) -> NaN", zero.sum(),
                        kind=SET_MISSING)
            done |= zero

        out_range = ((s < spec["lo"]) | (s > spec["hi"])) & ~done
        if out_range.any():
            vals = sorted(s[out_range].unique())[:5]
            log_fix("5", col, f"outside possible range [{spec['lo']}, {spec['hi']}] -> NaN",
                    out_range.sum(), kind=SET_MISSING, note=f"values {[float(v) for v in vals]}")
        done |= out_range

        if spec["integer"]:
            frac = s.notna() & ((s % 1) != 0) & ~done
            if frac.any():
                log_fix("5", col, "non-whole number in a count column -> NaN", frac.sum(),
                        kind=SET_MISSING)
            done |= frac

        df.loc[done, col] = np.nan
        nulled[col] = done
    return df, nulled


def clean_data():
    print("=" * 100)
    print("CLEANING LOG  (step / column / fix / number of cells or rows changed)")
    print("=" * 100)
    raw = load_raw(INPUT_FILE)
    print(f"\nLoaded {len(raw)} records x {raw.shape[1]} columns from {INPUT_FILE.name}\n")
    raw = standardise_headers(raw)

    # --- Step 2: outcome -> 0/1
    df, outcome_changed = clean_outcome(raw)
    # --- Step 3: format fixes (value recovered wherever possible)
    df, converted, nulled_fmt = convert_formats(df)
    # --- Step 4: duplicates
    n_before = len(df)
    df = drop_duplicate_records(df)
    # --- Step 5: physically impossible values
    df, nulled_imp = null_impossible_values(df)

    # Per-feature summary of distinct cells repaired (used by the data-quality figure)
    quality = {}
    for col in FEATURES:
        idx = df.index
        was_nulled = (nulled_fmt[col].reindex(idx) | nulled_imp[col].reindex(idx))
        was_conv = converted[col].reindex(idx) & ~nulled_imp[col].reindex(idx)
        quality[col] = {CONVERTED: int(was_conv.sum()), SET_MISSING: int(was_nulled.sum())}
    # outcome conversions
    quality[TARGET] = {CONVERTED: int(outcome_changed.reindex(df.index).sum()),
                       SET_MISSING: 0}

    # --- Final types: nullable integers for counts (CSV shows 6, not 6.0), float for the rest
    for col, spec in SCHEMA.items():
        df[col] = df[col].astype("Int64") if spec["integer"] else df[col].astype("float64")
    df[TARGET] = df[TARGET].astype("Int64")
    df = df[FEATURES + [TARGET]].reset_index(drop=True)

    print("\n" + "-" * 100)
    print(f"Records: {n_before} after format fixes -> {len(df)} after de-duplication "
          f"({len(raw) - len(df)} rows removed in total)")
    print("\nMissing values left as NaN (to impute inside the model pipeline):")
    miss = df.isna().sum()
    for col in df.columns:
        print(f"  {col:<18} {miss[col]:>4}  ({miss[col] / len(df):.1%})")
    print("\nOutcome counts (0 = no diabetes, 1 = diabetes):")
    print(df[TARGET].value_counts(dropna=False).sort_index().to_string())

    df.to_csv(OUTPUT_CSV, index=False)                            # NaN -> empty cell
    pd.DataFrame(LOG).to_csv(LOG_CSV, index=False)
    print(f"\nSaved cleaned data -> {OUTPUT_CSV}\nSaved fix log      -> {LOG_CSV}")
    return df, quality


# --------------------------------------------------------------------------------------
# PART 2 - EDA FIGURES
# --------------------------------------------------------------------------------------
CLASS_NAMES = {0: "No diabetes (0)", 1: "Diabetes (1)"}
CLASS_ORDER = list(CLASS_NAMES.values())
PALETTE = {"No diabetes (0)": "#4C78A8", "Diabetes (1)": "#E4572E"}   # colour-blind-friendly pair

AXIS_LABELS = {                               # long labels WITH units, for axes
    "pregnancies": "Number of pregnancies (count)",
    "glucose": "Glucose (mg/dL)",
    "blood_pressure": "Blood pressure (mmHg)",
    "skin_thickness": "Skin thickness (mm)",
    "insulin": "Insulin (\u00b5U/mL)",
    "bmi": "BMI (kg/m\u00b2)",
    "diabetes_pedigree": "Diabetes pedigree function (score)",
    "age": "Age (years)",
    "outcome": "Diabetes outcome (0/1)",
}
SHORT = {                                     # short labels, for heatmap ticks etc.
    "pregnancies": "Pregnancies", "glucose": "Glucose", "blood_pressure": "Blood pressure",
    "skin_thickness": "Skin thickness", "insulin": "Insulin", "bmi": "BMI",
    "diabetes_pedigree": "Pedigree function", "age": "Age", "outcome": "Diabetes outcome",
}


def save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {path.relative_to(HERE)}")


def class_legend(fig, df, **kw):
    handles = [Patch(color=PALETTE[n], label=f"{n}, n = {(df['class'] == n).sum()}")
               for n in CLASS_ORDER]
    fig.legend(handles=handles, **kw)


def wilson_ci(k, n, z=1.96):
    """95% Wilson confidence interval for a proportion (well behaved for small n)."""
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def run_eda(df, quality):
    print("\n" + "=" * 100 + "\nEDA FIGURES\n" + "=" * 100)
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.15)
    plot = df.astype({c: "float64" for c in FEATURES + [TARGET]})   # Int64 -> float so seaborn is happy
    plot["class"] = pd.Categorical(plot[TARGET].map(CLASS_NAMES), categories=CLASS_ORDER)
    n_total = len(plot)

    # ---- 1. Class balance ------------------------------------------------------------
    counts = plot["class"].value_counts().reindex(CLASS_ORDER)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    bars = ax.bar(CLASS_ORDER, counts.values, color=[PALETTE[c] for c in CLASS_ORDER], width=0.6)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + n_total * 0.01, f"{v}\n({v / n_total:.1%})",
                ha="center", va="bottom", fontweight="bold")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_ylabel("Number of patients")
    ax.set_xlabel("Diabetes outcome (class)")
    ax.set_title(f"Class balance (n = {n_total} patients)")
    ax.grid(axis="x", visible=False)
    save(fig, "01_class_balance.png")

    # ---- 2. Distribution of every feature by outcome (histogram + density) -----------
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    for ax, col in zip(axes.ravel(), FEATURES):
        discrete = col == "pregnancies"
        sns.histplot(data=plot, x=col, hue="class", hue_order=CLASS_ORDER, palette=PALETTE,
                     stat="density", common_norm=False, element="step", alpha=0.35,
                     discrete=discrete, kde=not discrete, bins=None if discrete else 30,
                     legend=False, ax=ax)
        ax.set_xlabel(AXIS_LABELS[col])
        ax.set_ylabel("Density (within class)")
        ax.set_title(SHORT[col], fontweight="bold")
    fig.suptitle("Feature distributions by diabetes outcome (each class scaled to area 1)", y=1.0,
                 fontsize=18, fontweight="bold")
    class_legend(fig, plot, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.03),
                 fontsize=14)
    fig.tight_layout()
    save(fig, "02_feature_distributions_by_outcome.png")

    # ---- 3. Box plots by outcome (medians, spread, outliers) -------------------------
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    for ax, col in zip(axes.ravel(), FEATURES):
        sns.boxplot(data=plot, x="class", y=col, order=CLASS_ORDER, hue="class", hue_order=CLASS_ORDER,
                    palette=PALETTE, legend=False, width=0.55, fliersize=3, ax=ax)
        ax.set_xlabel("")
        ax.set_ylabel(AXIS_LABELS[col])
        ax.set_title(SHORT[col], fontweight="bold")
        ax.tick_params(axis="x", labelsize=11)
    fig.suptitle("Feature values by diabetes outcome (box = middle 50%, line = median)", y=1.0,
                 fontsize=18, fontweight="bold")
    fig.tight_layout()
    save(fig, "03_feature_boxplots_by_outcome.png")

    # ---- 4. Correlation heatmap (Spearman, pairwise-complete) ------------------------
    corr = plot[FEATURES + [TARGET]].corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)          # show lower triangle only
    labels = [SHORT[c] for c in corr.columns]
    fig, ax = plt.subplots(figsize=(10, 8.5))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, center=0,
                square=True, linewidths=0.5, xticklabels=labels, yticklabels=labels,
                cbar_kws=dict(label="Spearman correlation coefficient", shrink=0.8), ax=ax)
    ax.set_title("Correlation between features and outcome\n"
                 "(Spearman; each pair uses patients with both values recorded)")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(False)                                               # whitegrid lines would show through
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    save(fig, "04_correlation_heatmap.png")

    # ---- 5. Missing values per feature (overall and by class) ------------------------
    miss_n = plot[FEATURES].isna().sum()
    miss_pct = miss_n / n_total * 100
    order = miss_pct.sort_values().index
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw=dict(width_ratios=[1, 1.2]))
    a1.barh([SHORT[c] for c in order], miss_pct[order], color="#7F7F7F")
    for i, c in enumerate(order):
        a1.text(miss_pct[c] + 0.5, i, f"{miss_pct[c]:.1f}%  ({miss_n[c]} of {n_total})", va="center")
    a1.set_xlim(0, max(miss_pct.max() * 1.45, 5))
    a1.set_xlabel("Patients with a missing value (%)")
    a1.set_title("Missing values per feature")
    a1.grid(axis="y", visible=False)

    by_class = (plot.groupby("class", observed=True)[FEATURES].apply(lambda g: g.isna().mean() * 100)
                .loc[CLASS_ORDER, order].T)
    by_class.index = [SHORT[c] for c in by_class.index]
    by_class.plot.barh(ax=a2, color=[PALETTE[c] for c in CLASS_ORDER], width=0.75)
    a2.set_xlabel("Patients in class with a missing value (%)")
    a2.set_title("Missing values per feature, split by outcome")
    a2.legend(title="Outcome class", frameon=False, loc="center right")
    a2.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "05_missing_values_per_feature.png")

    # ---- 6. Missingness pattern: which records / how many features missing ----------
    miss_mat = plot[FEATURES].isna()
    n_per_row = miss_mat.sum(axis=1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw=dict(width_ratios=[1.3, 1]))
    srt = miss_mat.loc[n_per_row.sort_values(kind="stable").index]
    sns.heatmap(srt.astype(int), cmap=["#F2F2F2", "#222222"], cbar=False, yticklabels=False,
                xticklabels=[SHORT[c] for c in FEATURES], ax=a1)
    a1.grid(False)
    a1.set_title("Missingness pattern (one row per patient; black = missing)")
    a1.set_xlabel("")
    a1.set_ylabel(f"Patients (n = {n_total}; sorted by number of missing features)", fontsize=11)
    plt.setp(a1.get_xticklabels(), rotation=40, ha="right")
    vc = n_per_row.value_counts().sort_index()
    a2.bar(vc.index.astype(str), vc.values, color="#7F7F7F")
    for x, v in enumerate(vc.values):
        a2.text(x, v + n_total * 0.008, f"{v}\n({v / n_total:.1%})", ha="center", va="bottom")
    a2.set_ylim(0, vc.max() * 1.18)
    a2.set_xlabel("Number of missing features in a patient's record")
    a2.set_ylabel("Number of patients")
    a2.set_title("How many features are missing per patient")
    a2.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "06_missingness_pattern.png")

    # ---- 7. Diabetes prevalence across bands of the key risk factors -----------------
    bands = {
        "age": ("Age group (years)", [0, 30, 40, 50, 60, 200], ["<30", "30\u201339", "40\u201349", "50\u201359", "60+"]),
        "bmi": ("BMI category (kg/m\u00b2)", [0, 25, 30, 35, 40, 200],
                ["<25\n(under/normal)", "25\u201329.9\n(overweight)", "30\u201334.9\n(obese I)",
                 "35\u201339.9\n(obese II)", "40+\n(obese III)"]),
        "glucose": ("Glucose band (mg/dL)", [0, 100, 120, 140, 160, 180, 1000],
                    ["<100", "100\u2013119", "120\u2013139", "140\u2013159", "160\u2013179", "180+"]),
        "pregnancies": ("Number of pregnancies", [0, 1, 3, 6, 10, 100],   # bins are [lo, hi)
                        ["0", "1\u20132", "3\u20135", "6\u20139", "10+"]),
    }
    overall = plot[TARGET].mean()
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for ax, (col, (xlabel, edges, names)) in zip(axes.ravel(), bands.items()):
        d = plot[[col, TARGET]].dropna()
        d["band"] = pd.cut(d[col], bins=edges, labels=names, right=False)
        g = d.groupby("band", observed=False)[TARGET].agg(["sum", "count"])
        p = g["sum"] / g["count"]
        ci = np.array([wilson_ci(k, n) if n else (np.nan, np.nan) for k, n in zip(g["sum"], g["count"])])
        tick_names = [f"{nm}\n(n={n})" if "\n" not in nm else f"{nm}\n(n={n})" for nm, n in zip(names, g["count"])]
        ax.bar(tick_names, p * 100, color=PALETTE["Diabetes (1)"], alpha=0.85, width=0.65,
               yerr=[(p - ci[:, 0]) * 100, (ci[:, 1] - p) * 100], capsize=4, ecolor="#333333")
        ax.axhline(overall * 100, ls="--", color="#333333", lw=1.2)
        ax.text(len(names) - 0.5, overall * 100 + 1.5, f"overall prevalence {overall:.0%}", ha="right", fontsize=10)
        ax.set_ylim(0, 105)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Patients with diabetes (%)")
        ax.grid(axis="x", visible=False)
    fig.suptitle("Diabetes prevalence by risk-factor band (error bars: 95% confidence interval)",
                 y=1.0, fontsize=18, fontweight="bold")
    fig.tight_layout()
    save(fig, "07_prevalence_by_risk_band.png")

    # ---- 8. Pair plot of the 4 features most associated with the outcome -------------
    top = corr[TARGET].drop(TARGET).abs().sort_values(ascending=False).index[:4].tolist()
    g = sns.pairplot(plot, vars=top, hue="class", hue_order=CLASS_ORDER, palette=PALETTE, corner=True,
                     diag_kind="kde", plot_kws=dict(alpha=0.45, s=18, edgecolor="none"),
                     diag_kws=dict(common_norm=False, fill=True, alpha=0.3), height=3.1)
    for i, row_var in enumerate(top):                              # readable labels with units
        for j, col_var in enumerate(top):
            ax = g.axes[i, j]
            if ax is not None:
                ax.set_xlabel(AXIS_LABELS[col_var], fontsize=12)
                ax.set_ylabel(AXIS_LABELS[row_var] if j == 0 else "", fontsize=12)
    g.legend.set_title("Outcome class")
    g.figure.suptitle("Pairwise relationships: the four features most correlated with outcome",
                      y=1.02, fontsize=16, fontweight="bold")
    save(g.figure, "08_pairplot_top_features.png")

    # ---- 9. What the cleaning fixed, per column --------------------------------------
    q = pd.DataFrame(quality).T.loc[FEATURES + [TARGET]]
    fig, ax = plt.subplots(figsize=(11, 6))
    ylab = [SHORT[c] for c in q.index]
    ax.barh(ylab, q[CONVERTED], color="#59A14F", label="Wrong format, converted (value kept)")
    ax.barh(ylab, q[SET_MISSING], left=q[CONVERTED], color="#B07AA1",
            label="Unrecoverable or impossible, set to missing (NaN)")
    for i, (a, b) in enumerate(zip(q[CONVERTED], q[SET_MISSING])):
        ax.text(a + b + 1, i, f"{a + b}", va="center")
    ax.invert_yaxis()
    ax.set_xlabel("Number of cells repaired")
    ax.set_title("Data-quality issues found and fixed, by column")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "09_data_quality_fixes.png")


# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    cleaned, quality_summary = clean_data()
    run_eda(cleaned, quality_summary)
    print("\nDone.")
