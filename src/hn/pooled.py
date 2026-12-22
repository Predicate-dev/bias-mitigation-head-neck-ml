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

"""The pooled arm: one model over every histology, rare ones collapsed to `Other`.

Every other arm in this project either restricts to a curated histology list (the
top-15 arms) or pools the full tail behind a *single* unlabelled level (the
all-histology arm, where the 195 codes outside the top 15 all land in the same
bucket because the feature schema is deliberately frozen across arms).

This arm asks the question those two designs cannot: if you let the model see
histology at the resolution the registry actually supports — one level per code
with enough surgical volume to estimate a coefficient, everything scarcer folded
into `Other` — does a single pooled model do the job that fifteen per-histology
models were doing?

Two things follow from widening the schema:

* **The one-hot cap has to move.** `make_preprocessor` defaults to 40 categories
  per feature. With 43 named histologies plus `Other` plus `UNKNOWN`, the default
  would silently fold the scarcest levels back into an infrequent bucket — the
  exact grouping this arm exists to avoid — so the cap is raised explicitly.
* **Events per parameter falls.** The extra levels are not free. `fit_pooled`
  reports the encoded width and EPV per cell so the cost is visible rather than
  assumed away.

Calibration (SAP 6.1) is reported alongside discrimination for every family, on
the models exactly as fitted. Class weighting normally pushes predicted
probabilities off the natural prevalence scale, which would make an as-fitted
calibration slope hard to interpret — but this endpoint runs at 46.6% prevalence,
so `class_weight='balanced'` applies weights near 1.07 / 0.93 and the distortion
is negligible. That will not hold for a rare endpoint: at `Y_COMPOSITE_CORE` (5%)
the same models need recalibrating before their probabilities mean anything.

`min_n` is a threshold on the histology's size in the *whole* cohort, applied
before splitting. That is intentional: which levels exist is a property of the
schema, not of the training fold, and recomputing it per fold would give train
and test different feature spaces.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from hn.experiment import MODELS
from hn.frame import HN_FEATURE_COLS
from hn.sites import (
    EXTENDED_HISTOLOGIES,
    OTHER_FAMILY,
    OTHER_LABEL,
    POOLED_MIN_N,
)
from salivary.config import NUMERIC_FEATURES
from salivary.evaluation.calibration import calibration_report
from salivary.evaluation.metrics import classification_metrics
from salivary.missing.impute import make_preprocessor, prep_xy
from salivary.models.resampling import build_pipeline
from salivary.models.zoo import build_estimator

REFERENCE = "logistic_l2"

# SAP §5.3 names five models: a Charlson-Deyo clinical baseline, penalized logistic
# regression, XGBoost, LightGBM and random forest. `hn.experiment.MODELS` was built
# for the model-class grid, whose question is linear-versus-nonlinear, so it carries
# `xgboost_depth1` and `mlp` — useful there, not in the plan — and omits LightGBM,
# which the plan names as the secondary ML model. The pooled arm is the one the
# paper reports against §5.3, so it fits the union: the grid's five families plus
# LightGBM, plus the Charlson baseline handled separately below.
POOLED_MODELS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    *MODELS,
    ("lightgbm", "lightgbm", {}),
)

# The endpoint every pooled output defaults to. Results for it keep their bare
# filenames; any other endpoint is suffixed, so running a second target cannot
# silently overwrite the primary one's committed results.
DEFAULT_TARGET = "OUT_HIGH_LOS"


def target_path(path: Path, target: str, default: str = DEFAULT_TARGET) -> Path:
    """`outputs/x.csv` for the default endpoint, `outputs/x__y_composite_core.csv` otherwise."""
    if target == default:
        return path
    return path.with_name(f"{path.stem}__{target.lower()}{path.suffix}")

# Headroom over the 44 levels this arm produces, so a future registry release
# that pushes another code over the threshold does not silently re-bucket.
POOLED_MAX_CATEGORIES = 60


def assign_pooled_histology(
    frame: pd.DataFrame,
    target: str,
    min_n: int = POOLED_MIN_N,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Relabel HIST_LABEL / HIST_FAMILY at pooled resolution.

    Volume is counted on *labelled* rows only — a histology whose cases are mostly
    missing the outcome cannot support a coefficient no matter how many times it
    appears in the cohort, and counting them would put levels into the schema that
    the fit never sees.
    """
    out = frame.copy()
    labelled = out.loc[pd.to_numeric(out[target], errors="coerce").notna(), "HISTOLOGY"]
    counts = labelled.value_counts()
    named = [c for c in counts[counts >= min_n].index if c in EXTENDED_HISTOLOGIES]

    unlabelled = sorted(c for c in counts[counts >= min_n].index if c not in EXTENDED_HISTOLOGIES)
    if unlabelled:
        raise KeyError(
            f"Histologies clear min_n={min_n} but carry no label in "
            f"hn.sites.EXTENDED_HISTOLOGIES: {unlabelled}"
        )

    label_map = {c: EXTENDED_HISTOLOGIES[c][0] for c in named}
    family_map = {c: EXTENDED_HISTOLOGIES[c][1] for c in named}
    out["HIST_LABEL"] = out["HISTOLOGY"].map(label_map).fillna(OTHER_LABEL)
    # The tail spans both families and 166 codes we hold no registry entry for, so
    # it gets its own family level rather than a guess in either direction.
    out["HIST_FAMILY"] = out["HISTOLOGY"].map(family_map).fillna(OTHER_FAMILY)

    # Every count below is on labelled rows, matching the threshold: reporting the
    # raw cohort size next to a labelled-row threshold would overstate what the
    # model actually sees by the ~10% of cases with an indeterminate outcome.
    n_other = int(counts[~counts.index.isin(named)].sum())
    n_labelled = int(counts.sum())
    summary = {
        "min_n": min_n,
        "target": target,
        "n_rows_cohort": int(len(out)),
        "n_rows_labelled": n_labelled,
        "n_codes_total": int(labelled.nunique()),
        "n_codes_named": len(named),
        "n_codes_other": int(labelled.nunique() - len(named)),
        "n_rows_other": n_other,
        "pct_rows_other": round(100 * n_other / max(n_labelled, 1), 3),
        "largest_other_code_n": int(counts[~counts.index.isin(named)].max())
        if (~counts.index.isin(named)).any()
        else 0,
        "smallest_named_code_n": int(counts[named].min()) if named else 0,
        "named_codes": named,
    }
    return out, summary


def fit_pooled(
    frame: pd.DataFrame,
    target: str,
    seed: int = 0,
    feature_cols: list[str] = HN_FEATURE_COLS,
    test_size: float = 0.20,
    max_categories: int = POOLED_MAX_CATEGORIES,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], np.ndarray, pd.Index]:
    """Fit every model family on one shared split of the pooled cohort.

    Returns (rows, per-model test probabilities, y_test, test-row index). The index
    comes back so per-histology performance can be read off the *same* predictions
    the headline numbers use — recomputing it from a fresh split would mix the
    subgroup contrast with split noise.
    """
    X, y = prep_xy(frame, target, feature_cols)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    numeric = [c for c in feature_cols if c in NUMERIC_FEATURES]
    categorical = [c for c in feature_cols if c not in NUMERIC_FEATURES]

    prep = make_preprocessor(numeric, categorical, max_categories=max_categories)
    prep.fit(X_tr)
    n_encoded = int(prep.transform(X_tr.head(1)).shape[1])
    n_hist_levels = int(X_tr["HIST_LABEL"].nunique())

    rows: list[dict[str, Any]] = []
    probas: dict[str, np.ndarray] = {}

    for label, zoo_name, overrides in POOLED_MODELS:
        t0 = time.time()
        try:
            est = build_estimator(zoo_name, y_tr.to_numpy(), seed=seed, **overrides)
            pipe = build_pipeline(
                make_preprocessor(numeric, categorical, max_categories=max_categories),
                est,
                imbalance="class_weight",
                seed=seed,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(X_tr, y_tr)
                p = pipe.predict_proba(X_te)[:, 1]
            probas[label] = p
            metrics = classification_metrics(y_te.to_numpy(), p)
            cal = calibration_report(y_te.to_numpy(), p)
            rows.append({
                "model": label,
                "auprc": round(float(metrics["auprc"]), 5),
                "auroc": round(float(metrics["auroc"]), 5),
                "brier": round(float(metrics["brier"]), 5),
                "sens_at_90spec": round(
                    float(metrics.get("sens_at_90_spec", np.nan)), 5
                ),
                "n": int(len(y)),
                "n_train": int(len(y_tr)),
                "n_test": int(len(y_te)),
                "n_events": int(y.sum()),
                "prevalence": round(float(y.mean()), 5),
                "n_hist_levels": n_hist_levels,
                "n_encoded_cols": n_encoded,
                "epv": round(float(y_tr.sum()) / n_encoded, 2),
                # SAP 6.1. Slope 1 / intercept 0 is perfect; slope < 1 means the
                # predictions are too extreme. Hosmer-Lemeshow is reported but not
                # used as the verdict on its own: its power grows with n, and at a
                # 43,677-row test set it rejects on decile deviations of a
                # percentage point or two that carry no clinical consequence.
                "cal_slope": cal["slope"],
                "cal_intercept": cal["intercept"],
                "cal_slope_in_bounds": cal.get("slope_within_bounds"),
                "cal_hl_p": cal["hosmer_lemeshow"]["p_value"],
                "cal_max_decile_dev": cal["max_abs_decile_deviation"],
                "cal_deciles_outside_ci": cal["n_deciles_outside_ci"],
                "cal_verdict": cal["verdict"],
                "fit_seconds": round(time.time() - t0, 1),
                "error": None,
            })
        except Exception as exc:  # a failed family must not kill the run
            rows.append({"model": label, "error": f"{type(exc).__name__}: {exc}"})

    # SAP §5.3's clinical baseline. It does not go through the loop above because
    # it is not a zoo estimator over the full matrix: it is a single ordinal
    # predictor, and it is deliberately left unweighted while every other family
    # here is class-weighted. That asymmetry is the point — an unweighted maximum
    # likelihood fit on one predictor is calibrated by construction, so the §6.1
    # scale-dependent comparisons against it (Brier, NRI, net benefit) are honest.
    # Weighting it to match the others would put it on an inflated probability
    # scale and quietly break exactly those comparisons.
    t0 = time.time()
    try:
        base = _charlson_baseline(X_tr, y_tr, X_te)
        probas["charlson_only"] = base
        metrics = classification_metrics(y_te.to_numpy(), base)
        cal = calibration_report(y_te.to_numpy(), base)
        rows.append({
            "model": "charlson_only",
            "auprc": round(float(metrics["auprc"]), 5),
            "auroc": round(float(metrics["auroc"]), 5),
            "brier": round(float(metrics["brier"]), 5),
            "sens_at_90spec": round(float(metrics.get("sens_at_90_spec", np.nan)), 5),
            "n": int(len(y)),
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "n_events": int(y.sum()),
            "prevalence": round(float(y.mean()), 5),
            "n_hist_levels": n_hist_levels,
            "n_encoded_cols": 1,
            "epv": round(float(y_tr.sum()), 2),
            "cal_slope": cal["slope"],
            "cal_intercept": cal["intercept"],
            "cal_slope_in_bounds": cal.get("slope_within_bounds"),
            "cal_hl_p": cal["hosmer_lemeshow"]["p_value"],
            "cal_max_decile_dev": cal["max_abs_decile_deviation"],
            "cal_deciles_outside_ci": cal["n_deciles_outside_ci"],
            "cal_verdict": cal["verdict"],
            "fit_seconds": round(time.time() - t0, 1),
            "error": None,
        })
    except Exception as exc:
        rows.append({"model": "charlson_only", "error": f"{type(exc).__name__}: {exc}"})

    # Paired within-split deltas: same rows, same split, so the subtraction is the
    # model contrast and nothing else.
    if REFERENCE in probas:
        ref = next(r for r in rows if r["model"] == REFERENCE)
        for r in rows:
            if r.get("error") is None:
                r["delta_vs_ref"] = round(r["auprc"] - ref["auprc"], 6)
                r["delta_auroc_vs_ref"] = round(r["auroc"] - ref["auroc"], 6)

    return rows, probas, y_te.to_numpy(), X_te.index


def _charlson_baseline(
    X_tr: pd.DataFrame, y_tr: pd.Series, X_te: pd.DataFrame
) -> np.ndarray:
    """SAP §5.3 clinical baseline: Charlson-Deyo comorbidity score, alone.

    `CDCC` reaches the frame as an ordinal string with a `2+` top level and an
    `UNKNOWN`; both are mapped to numbers here rather than one-hot encoded, so the
    baseline stays the one-parameter model the plan describes.
    """
    from sklearn.linear_model import LogisticRegression

    def encode(x: pd.Series) -> np.ndarray:
        return (
            pd.to_numeric(x.replace({"UNKNOWN": np.nan, "2+": 2}), errors="coerce")
            .fillna(0)
            .to_numpy()
            .reshape(-1, 1)
        )

    clf = LogisticRegression(max_iter=1000)
    clf.fit(encode(X_tr["CDCC"]), y_tr)
    return clf.predict_proba(encode(X_te["CDCC"]))[:, 1]


def per_histology_breakdown(
    frame: pd.DataFrame,
    test_index: pd.Index,
    y_test: np.ndarray,
    probas: dict[str, np.ndarray],
    min_events: int = 25,
) -> list[dict[str, Any]]:
    """Score the pooled model separately inside each histology of the test set.

    This is the question the pooled design has to answer: a pooled AUPRC can look
    healthy while being carried entirely by SCC, which is four fifths of the
    cohort. Cells with fewer than `min_events` events either way are reported with
    null metrics rather than dropped, so the coverage gap stays visible.
    """
    hist = frame.loc[test_index, ["HISTOLOGY", "HIST_LABEL", "HIST_FAMILY"]]
    out: list[dict[str, Any]] = []
    for label, block in hist.groupby("HIST_LABEL"):
        mask = hist.index.isin(block.index)
        y = y_test[mask]
        codes = sorted(block["HISTOLOGY"].unique())
        row: dict[str, Any] = {
            "hist_label": label,
            "hist_family": block["HIST_FAMILY"].iloc[0],
            "histology": codes[0] if len(codes) == 1 else f"{len(codes)} codes",
            "n_test": int(mask.sum()),
            "n_events": int(y.sum()),
            "prevalence": round(float(y.mean()), 4) if len(y) else None,
        }
        scorable = y.sum() >= min_events and (len(y) - y.sum()) >= min_events
        for model, p in probas.items():
            row[f"auprc_{model}"] = (
                round(float(average_precision_score(y, p[mask])), 5) if scorable else None
            )
            row[f"auroc_{model}"] = (
                round(float(roc_auc_score(y, p[mask])), 5) if scorable else None
            )
        row["scorable"] = bool(scorable)
        out.append(row)
    return sorted(out, key=lambda r: -r["n_test"])


def calibration_deciles(
    y_test: np.ndarray,
    probas: dict[str, np.ndarray],
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    """Observed vs predicted risk by predicted-risk decile, one block per model.

    This is the calibration *plot* in tabular form — the thing a manuscript figure
    is drawn from. Bins are quantiles of predicted risk rather than fixed-width
    intervals, so the upper deciles stay populated.
    """
    out: list[dict[str, Any]] = []
    for model, p in probas.items():
        rep = calibration_report(y_test, p, n_bins=n_bins)
        for row in rep["decile_table"]:
            out.append({"model": model, **row})
    return out
