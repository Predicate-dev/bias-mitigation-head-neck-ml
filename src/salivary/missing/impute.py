# Copyright 2026 Shravan Balaji and Joshua Zhao
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SAP §4.3 handling strategies by variable type.

    outcomes      excluded when indeterminate (handled in features.outcomes)
    categorical   explicit "Unknown" level — never imputed
    continuous    <5% missing  -> median
                  5-30%        -> median, with MICE as a sensitivity comparison

The categorical rule is a deliberate modeling choice, not a shortcut: NCDB's
"unknown" codes are entered by registrars under defined rules, so the fact that a
value is unknown can itself carry clinical signal (an unstaged case tends to be a
different kind of case). Imputing it away would destroy that.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from salivary.config import (
    CATEGORICAL_FEATURES,
    MEDIAN_IMPUTE_MAX,
    MICE_COMPARE_MAX,
    NUMERIC_FEATURES,
)
from salivary.missing.audit import missing_fraction

UNKNOWN = "UNKNOWN"


def classify_continuous_strategy(df: pd.DataFrame, columns: list[str]) -> dict[str, str]:
    """Assign each continuous predictor its SAP §4.3 strategy band."""
    out: dict[str, str] = {}
    for c in columns:
        if c not in df.columns:
            continue
        frac = missing_fraction(df[c])
        if frac < MEDIAN_IMPUTE_MAX:
            out[c] = "median"
        elif frac <= MICE_COMPARE_MAX:
            out[c] = "median_with_mice_sensitivity"
        else:
            out[c] = "flagged_gt_30pct"
    return out


def code_unknown(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """SAP §4.3: give every categorical an explicit UNKNOWN level."""
    out = df.copy()
    for c in columns:
        if c not in out.columns:
            continue
        s = out[c].astype("string").str.strip()
        s = s.mask(s.isna() | s.eq("") | s.str.upper().isin({"NAN", "<NA>", "NONE"}), UNKNOWN)
        out[c] = s.astype(str)
    return out


def prep_xy(
    df: pd.DataFrame,
    y_col: str,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.Series]:
    """Build X / y, coding categorical missingness as UNKNOWN and dropping unlabeled rows."""
    missing = [c for c in [*feature_cols, y_col] if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")

    work = df[[*feature_cols, y_col]].copy()
    cats = [c for c in feature_cols if c not in NUMERIC_FEATURES]
    work = code_unknown(work, cats)

    y = pd.to_numeric(work[y_col], errors="coerce")
    keep = y.notna()
    return work.loc[keep, feature_cols], y.loc[keep].astype(int)


# Default cap on one-hot width per categorical. 40 comfortably covers every
# variable in the salivary schema; a caller that deliberately widens one (the
# pooled head and neck histology feature carries 44 levels) must raise it, or
# sklearn silently folds the least frequent levels into an "infrequent" bucket
# and the extra levels never reach the model.
MAX_CATEGORIES = 40


def _ohe(max_categories: int = MAX_CATEGORIES) -> OneHotEncoder:
    try:
        return OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, max_categories=max_categories
        )
    except TypeError:  # older sklearn
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def make_preprocessor(
    numeric: list[str] | None = None,
    categorical: list[str] | None = None,
    strategy: str = "median",
    max_categories: int = MAX_CATEGORIES,
) -> ColumnTransformer:
    """Median-impute + scale continuous; UNKNOWN-fill + one-hot categoricals.

    ``strategy='mice'`` swaps in IterativeImputer for the continuous block, which
    is the SAP §4.3 sensitivity comparison for the 5-30% missingness band. The
    imputer is fitted inside the pipeline, so it only ever sees training folds.
    """
    num = numeric if numeric is not None else NUMERIC_FEATURES
    cat = categorical if categorical is not None else CATEGORICAL_FEATURES

    if strategy == "mice":
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer

        num_imputer: Any = IterativeImputer(
            max_iter=10, random_state=42, sample_posterior=False
        )
    else:
        num_imputer = SimpleImputer(strategy="median")

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", num_imputer), ("scaler", StandardScaler())]), num),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value=UNKNOWN)),
                        ("ohe", _ohe(max_categories)),
                    ]
                ),
                cat,
            ),
        ],
        remainder="drop",
    )


def compare_median_vs_mice(
    df: pd.DataFrame,
    y_col: str,
    feature_cols: list[str],
    model_name: str = "logistic_l2",
    seed: int = 42,
) -> dict[str, Any]:
    """SAP §4.3 sensitivity: does MICE change results versus median imputation?

    Fits the same estimator under both strategies on the same split and reports the
    metric delta. A negligible delta is the expected — and reportable — result; it
    justifies median imputation for the primary analysis.
    """
    from sklearn.model_selection import train_test_split

    from salivary.evaluation.metrics import classification_metrics
    from salivary.models.zoo import build_estimator

    X, y = prep_xy(df, y_col, feature_cols)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    num = [c for c in feature_cols if c in NUMERIC_FEATURES]
    cat = [c for c in feature_cols if c not in NUMERIC_FEATURES]

    results: dict[str, Any] = {
        "strategy_by_variable": classify_continuous_strategy(df, num),
        "model": model_name,
    }
    for strategy in ("median", "mice"):
        pipe = Pipeline(
            [
                ("prep", make_preprocessor(num, cat, strategy=strategy)),
                ("clf", build_estimator(model_name, y_tr.to_numpy())),
            ]
        )
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        results[strategy] = classification_metrics(y_te.to_numpy(), proba)

    results["delta_mice_minus_median"] = {
        m: round(results["mice"][m] - results["median"][m], 4)
        for m in ("auroc", "auprc", "brier")
        if m in results["median"] and m in results["mice"]
    }
    return results
