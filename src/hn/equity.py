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

"""SAP §7 — the equity analysis, run on the pooled head and neck cohort.

The plan's §7 was written for the salivary cohort, where every subgroup except
NH White was going to be underpowered and §7.2 said so in advance: *"if multiple
key subgroups are underpowered, the fairness audit is reframed as exploratory."*
On the pooled head and neck cohort that escape hatch is not needed. The test set
carries 43,677 operations and 20,343 events, and every one of the 28 subgroup
levels clears the §7.2 threshold of 50 positives — the smallest, AI/AN, carries
93. That is a real margin but not a large one, so the AI/AN and Uninsured rows
should still be read as the least precise in the audit. Every fairness metric
here is powered, which is what makes it worth running the mitigation experiments
below rather than only reporting gaps.

Six arms, in the order they answer questions:

1. **§7.2 subgroup audit** — per-level AUROC, calibration, equalized-odds and
   PPV-parity gaps, at one global operating point.
2. **§7.1 ablation** — full model versus clinical-only, DeLong on AUROC and a
   paired bootstrap on AUPRC, plus the SDoH group's share of mean |SHAP|.
3. **Neutral models** — drop *one* sensitive attribute at a time, the way
   Elani et al. (JAMA Netw Open 2023;6:e2341625) did. They reported that
   dropping race, age or income left overall AUC untouched and inferred proxy
   leakage. Overall AUC is the wrong place to look: a fairness intervention is
   supposed to move the *gaps*, so every neutral arm here is re-audited and the
   change in each gap is reported next to the change in AUROC.
4. **Proxy recovery** — the inference Elani et al. could only make in the
   discussion, measured directly. Fit a model to predict the protected attribute
   from exactly the columns the neutral model is left with. If race is
   recoverable at AUROC 0.7 from a race-blind feature set, "we removed race" is a
   statement about the schema, not about the model.
5. **Stratified models, at matched n** — one model per demographic level, as in
   Elani et al., who found stratified models tied or lost for every group and
   attributed it to smaller training sets. That confound is separable here: each
   stratified model is compared both to the pooled model *and* to a pooled model
   retrained on a random sample of the same size. Whatever is left after the
   matched-n control is the cost of stratification itself.
6. **Threshold policy** — one global threshold versus per-group thresholds set
   to equal specificity or to group prevalence. Equalizing one fairness criterion
   across groups necessarily unequalizes another; this arm prices that trade
   instead of asserting it.

Everything is fitted on one shared three-way split (train / calibration / test)
so that every contrast in the module is paired down to the patient.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from hn.frame import HN_CLINICAL_FEATURES, HN_ENGINEERED_FEATURES, HN_FEATURE_COLS
from hn.pooled import POOLED_MAX_CATEGORIES
from salivary.config import (
    CALIBRATION_SLOPE_BOUNDS,
    FACILITY_FEATURES,
    FAIRNESS_GAP_FLAG,
    FAIRNESS_MIN_POSITIVES,
    FAIRNESS_SUBGROUPS,
    NUMERIC_FEATURES,
    SDOH_FEATURES,
    TARGET_SPECIFICITY,
)
from salivary.equity.fairness import subgroup_audit
from salivary.evaluation.calibration import calibration_slope_intercept
from salivary.evaluation.metrics import classification_metrics, threshold_at_specificity
from salivary.missing.impute import make_preprocessor, prep_xy
from salivary.models.resampling import build_pipeline
from salivary.models.zoo import build_estimator

# Both model classes are carried through every arm. The pooled paper's finding is
# that they tie on discrimination; whether they also tie on *fairness* is a
# separate question and nobody has answered it on registry data.
EQUITY_MODELS = ("logistic_l2", "xgboost")

# Facility variables travel with SDoH in the §7.1 ablation: where a patient is
# operated on is structural, not clinical. VOL_LOG and ACADEMIC are engineered
# from facility fields and would otherwise smuggle the block back in.
SDOH_AND_FACILITY_HN = [*SDOH_FEATURES, *FACILITY_FEATURES, "VOL_LOG", "ACADEMIC"]
CLINICAL_ONLY_HN = [c for c in HN_FEATURE_COLS if c not in set(SDOH_AND_FACILITY_HN)]

# Subgroups audited. The SAP's five, plus the two Elani et al. used that the SAP
# omits: an age band (they split at 65) and sex. Both are free — the columns are
# already in the frame — and leaving them out would make the neutral-model arm
# for age unauditable.
AGE_BAND_CUTPOINT = 65
HN_FAIRNESS_SUBGROUPS = [*FAIRNESS_SUBGROUPS, "AGE_BAND", "SEX"]

# Frame columns that are not model features but that the fairness subcohorts
# (`hn.mitigation.subcohort_labels`) read: Hispanic origin and race kept apart
# from the combined RACE_ETHNICITY feature. `make_split` carries them on X by
# index; `fit_arm` selects its columns by name, so no model ever sees them.
SUBCOHORT_CONTEXT_COLS = ("HISPANIC_ORIGIN", "RACE_GROUP")

# Levels that encode "we do not know", not a group of people. They stay in the
# per-level tables — the SAP forbids suppressing anything — but gaps are reported
# both with and without them, because a gap driven by the Unknown bucket is a
# statement about registry completeness rather than about a disparity.
UNKNOWN_LEVELS = {"UNKNOWN", "Unknown", "Other/Unknown", "", "nan", "9", "99"}

# Each neutral arm drops one protected attribute. `audit_var` names the subgroup
# variable whose gaps that arm is *supposed* to close, which is what makes the
# re-audit interpretable; `age` and the two block arms have no single such
# variable.
SENSITIVE_ATTRIBUTES: dict[str, dict[str, Any]] = {
    "race": {"columns": ["RACE_ETHNICITY"], "audit_var": "RACE_ETHNICITY"},
    "insurance": {"columns": ["INSURANCE_STATUS"], "audit_var": "INSURANCE_STATUS"},
    "income": {"columns": ["MED_INC_QUAR_MATCHED"], "audit_var": "MED_INC_QUAR_MATCHED"},
    "education": {"columns": ["NO_HSD_QUAR_MATCHED"], "audit_var": "NO_HSD_QUAR_MATCHED"},
    "rurality": {"columns": ["UR_CD_MATCHED"], "audit_var": "UR_CD_MATCHED"},
    # Age is a legitimate clinical predictor as well as a protected attribute, so
    # an age-neutral model is a genuinely costly intervention rather than a free
    # one. Dropping AGE_NUM alone would not make the model age-blind: AGE_SQ and
    # AGE_CDCC carry age forward by construction.
    # Age has no categorical column to recover, so proxy recovery targets the
    # audited band instead; `proxy_target` names it.
    "age": {
        "columns": ["AGE_NUM", "AGE_SQ", "AGE_CDCC"],
        "audit_var": "AGE_BAND",
        "proxy_target": "AGE_BAND",
    },
}

# Two block arms on top of the single-attribute ones. `sdoh_and_facility` is the
# SAP §7.1 ablation itself; `sdoh_block` isolates the patient-level social
# variables from the facility ones.
NEUTRAL_BLOCKS: dict[str, list[str]] = {
    # Patient-level social variables only, facility left in.
    "sdoh_block": list(SDOH_FEATURES),
    # Both blocks. This *is* the SAP §7.1 clinical-only ablation arm — the two
    # are the same feature set by construction, so it is fitted once and named
    # for §7.1 rather than reported twice under two labels.
    "clinical_only": list(SDOH_AND_FACILITY_HN),
}

# Attributes fitted as stratified models. Race and insurance are the two the
# reference paper stratified on and the two with enough levels to be informative;
# income and education quartiles are ordinal and stratifying on them is a
# different (and weaker) question.
STRATIFY_VARS = ("RACE_ETHNICITY", "INSURANCE_STATUS")

# Below this many training events a stratified model is not fitted at all — the
# result would be reported as a fairness finding when it is a sample-size one.
STRATIFIED_MIN_TRAIN_EVENTS = 50


# --------------------------------------------------------------------------
# Split
# --------------------------------------------------------------------------


@dataclass
class EquitySplit:
    """One three-way split shared by every arm in this module.

    The calibration slice is carved out of the training portion, never out of
    test. Platt recalibration matters here in a way it does not for a pure
    discrimination table: every §7.2 metric except AUROC — the equalized-odds
    rates, PPV parity, the calibration slope itself — reads off the probability
    scale, and `class_weight='balanced'` deliberately distorts that scale.
    """

    X_train: pd.DataFrame
    X_calib: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_calib: pd.Series
    y_test: pd.Series
    context: pd.DataFrame  # subgroup labels for the test rows
    target: str
    seed: int

    @property
    def y_test_np(self) -> np.ndarray:
        return self.y_test.to_numpy()

    def describe(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "seed": self.seed,
            "n_train": int(len(self.y_train)),
            "n_calib": int(len(self.y_calib)),
            "n_test": int(len(self.y_test)),
            "n_train_events": int(self.y_train.sum()),
            "n_test_events": int(self.y_test.sum()),
            "prevalence": round(float(self.y_test.mean()), 5),
        }


def subgroup_context(X: pd.DataFrame) -> pd.DataFrame:
    """Subgroup labels for a set of rows, as strings.

    Every audited variable is already a model feature except the age band, which
    is derived here so that the age-neutral arm has something to be audited
    against. `prep_xy` has already replaced categorical missingness with the
    literal ``UNKNOWN``, so nothing is silently dropped.
    """
    ctx = pd.DataFrame(index=X.index)
    for col in HN_FAIRNESS_SUBGROUPS:
        if col == "AGE_BAND":
            continue
        if col in X.columns:
            ctx[col] = X[col].astype("string").fillna("UNKNOWN")

    if "AGE_NUM" in X.columns:
        age = pd.to_numeric(X["AGE_NUM"], errors="coerce")
        ctx["AGE_BAND"] = pd.Series(
            np.where(age.isna(), "UNKNOWN", np.where(age >= AGE_BAND_CUTPOINT, "65+", "18-64")),
            index=X.index,
            dtype="string",
        )
    return ctx


def make_split(
    frame: pd.DataFrame,
    target: str,
    feature_cols: list[str] = HN_FEATURE_COLS,
    seed: int = 0,
    test_size: float = 0.20,
    calib_size: float = 0.15,
) -> EquitySplit:
    """Build the shared train / calibration / test split.

    ``test_size`` matches the pooled paper exactly, so the test set here *is* the
    pooled paper's test set for a given seed. The calibration slice is then taken
    out of the remaining 80%, which is the only reason discrimination in this
    module sits a hair below `hn_pooled_model_fits.csv`: the model sees 68% of the
    cohort instead of 80%, not because anything else changed.
    """
    X, y = prep_xy(frame, target, feature_cols)
    extra = [c for c in SUBCOHORT_CONTEXT_COLS if c in frame.columns and c not in X.columns]
    if extra:
        X = X.join(frame.loc[X.index, extra])
    X_fit, X_test, y_fit, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    X_train, X_calib, y_train, y_calib = train_test_split(
        X_fit, y_fit, test_size=calib_size, random_state=seed, stratify=y_fit
    )
    return EquitySplit(
        X_train=X_train,
        X_calib=X_calib,
        X_test=X_test,
        y_train=y_train,
        y_calib=y_calib,
        y_test=y_test,
        context=subgroup_context(X_test),
        target=target,
        seed=seed,
    )


# --------------------------------------------------------------------------
# Fitting one arm
# --------------------------------------------------------------------------


@dataclass
class ArmFit:
    """One fitted model on one feature set, with its test-set predictions."""

    arm: str
    model: str
    columns: list[str]
    proba: np.ndarray
    metrics: dict[str, Any]
    pipeline: Any
    n_train: int
    fit_seconds: float


def _split_types(columns: list[str]) -> tuple[list[str], list[str]]:
    numeric = [c for c in columns if c in NUMERIC_FEATURES]
    categorical = [c for c in columns if c not in NUMERIC_FEATURES]
    return numeric, categorical


def fit_arm(
    split: EquitySplit,
    columns: list[str],
    model: str,
    arm: str,
    seed: int = 0,
    calibrate: bool = True,
    train_index: pd.Index | None = None,
    calib_index: pd.Index | None = None,
    test_index: pd.Index | None = None,
) -> ArmFit:
    """Fit one model on one feature set and score the test rows.

    The three index arguments exist for the stratified arm, which needs to train,
    calibrate and evaluate on row subsets while keeping the pipeline, the
    preprocessing and the calibration procedure byte-for-byte identical to the
    pooled arm. Leaving them ``None`` uses the whole split.
    """
    cols = [c for c in columns if c in split.X_train.columns]
    numeric, categorical = _split_types(cols)

    X_tr = split.X_train.loc[train_index] if train_index is not None else split.X_train
    y_tr = split.y_train.loc[X_tr.index]
    X_ca = split.X_calib.loc[calib_index] if calib_index is not None else split.X_calib
    y_ca = split.y_calib.loc[X_ca.index]
    X_te = split.X_test.loc[test_index] if test_index is not None else split.X_test
    y_te = split.y_test.loc[X_te.index]

    t0 = time.time()
    est = build_estimator(model, y_tr.to_numpy(), seed=seed)
    pipe = build_pipeline(
        make_preprocessor(numeric, categorical, max_categories=POOLED_MAX_CATEGORIES),
        est,
        imbalance="class_weight",
        seed=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X_tr[cols], y_tr)

        scorer: Any = pipe
        if calibrate and y_ca.nunique() > 1 and len(y_ca) >= 100:
            # FrozenEstimator rather than the removed cv='prefit': the pipeline is
            # already fitted and must not be refitted on the calibration slice.
            from sklearn.frozen import FrozenEstimator

            scorer = CalibratedClassifierCV(
                FrozenEstimator(pipe), method="sigmoid"
            ).fit(X_ca[cols], y_ca)

        proba = scorer.predict_proba(X_te[cols])[:, 1]

    metrics = classification_metrics(y_te.to_numpy(), proba)
    metrics["calibration"] = calibration_slope_intercept(y_te.to_numpy(), proba)
    metrics["calibrated"] = bool(scorer is not pipe)

    return ArmFit(
        arm=arm,
        model=model,
        columns=cols,
        proba=proba,
        metrics=metrics,
        pipeline=pipe,
        n_train=int(len(y_tr)),
        fit_seconds=round(time.time() - t0, 1),
    )


# --------------------------------------------------------------------------
# §7.2 — the audit, flattened into tidy rows
# --------------------------------------------------------------------------


def _is_unknown(level: str) -> bool:
    return str(level).strip() in UNKNOWN_LEVELS


def audit_arm(
    split: EquitySplit,
    fit: ArmFit,
    subgroups: list[str] | None = None,
    threshold: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the §7.2 audit for one fitted arm; return (level rows, gap rows).

    The per-level work is delegated to `salivary.equity.fairness.subgroup_audit`,
    which is the reference implementation the salivary paper used. What is added
    here is the second gap column set computed with the Unknown levels removed,
    and the flattening into tidy rows so that a dozen arms can be compared in one
    table rather than a dozen nested dicts.
    """
    subgroups = subgroups or HN_FAIRNESS_SUBGROUPS
    y = split.y_test_np
    if threshold is None:
        threshold = threshold_at_specificity(y, fit.proba, TARGET_SPECIFICITY)

    level_rows: list[dict[str, Any]] = []
    gap_rows: list[dict[str, Any]] = []

    for var in subgroups:
        if var not in split.context.columns:
            continue
        audit = subgroup_audit(
            y, fit.proba, split.context[var], var, threshold=threshold
        )
        for level, entry in audit["levels"].items():
            cal = entry.get("calibration", {})
            level_rows.append({
                "arm": fit.arm,
                "model": fit.model,
                "variable": var,
                "level": level,
                "is_unknown_level": _is_unknown(level),
                "n": entry["n"],
                "n_positives": entry["n_positives"],
                "adequately_powered": entry["adequately_powered"],
                "event_rate": entry.get("event_rate"),
                "auroc": entry.get("auroc"),
                "auprc": entry.get("auprc"),
                "brier": entry.get("brier"),
                "calib_slope": cal.get("slope"),
                "calib_intercept": cal.get("intercept"),
                "calib_slope_in_bounds": cal.get("slope_within_bounds"),
                "tpr": entry.get("tpr"),
                "fpr": entry.get("fpr"),
                "ppv": entry.get("ppv"),
                "threshold": audit["threshold"],
            })

        for scope in ("all_levels", "known_levels"):
            usable = {
                k: v for k, v in audit["levels"].items()
                if v["adequately_powered"] and "auroc" in v
                and (scope == "all_levels" or not _is_unknown(k))
            }
            row: dict[str, Any] = {
                "arm": fit.arm,
                "model": fit.model,
                "variable": var,
                "scope": scope,
                "n_levels": len(audit["levels"]),
                "n_levels_scored": len(usable),
                "threshold": audit["threshold"],
            }
            for metric in ("auroc", "tpr", "fpr", "ppv"):
                row.update(_gap(usable, metric))
            slopes = [
                v["calibration"]["slope"] for v in usable.values()
                if "calibration" in v and np.isfinite(v["calibration"].get("slope", np.nan))
            ]
            lo, hi = CALIBRATION_SLOPE_BOUNDS
            row["calib_slope_min"] = round(min(slopes), 4) if slopes else None
            row["calib_slope_max"] = round(max(slopes), 4) if slopes else None
            row["all_slopes_in_bounds"] = bool(slopes and all(lo <= s <= hi for s in slopes))
            # SAP §7.2's own criterion for subgroup discrimination.
            aurocs = [v["auroc"] for v in usable.values() if v.get("auroc")]
            row["auroc_min_max_ratio"] = (
                round(min(aurocs) / max(aurocs), 4) if len(aurocs) >= 2 else None
            )
            row["auroc_ratio_meets_0.80"] = (
                bool(row["auroc_min_max_ratio"] and row["auroc_min_max_ratio"] >= 0.80)
                if row["auroc_min_max_ratio"] is not None else None
            )
            gap_rows.append(row)

    return level_rows, gap_rows


def _gap(levels: dict[str, Any], metric: str) -> dict[str, Any]:
    """Max-minus-min of one metric across scored levels, with the levels named."""
    vals = {k: v[metric] for k, v in levels.items() if v.get(metric) is not None}
    if len(vals) < 2:
        return {
            f"{metric}_gap": None, f"{metric}_max_level": None,
            f"{metric}_min_level": None, f"{metric}_flagged": None,
        }
    hi = max(vals, key=lambda k: vals[k])
    lo = min(vals, key=lambda k: vals[k])
    g = float(vals[hi] - vals[lo])
    return {
        f"{metric}_gap": round(g, 4),
        f"{metric}_max_level": hi,
        f"{metric}_max_value": round(float(vals[hi]), 4),
        f"{metric}_min_level": lo,
        f"{metric}_min_value": round(float(vals[lo]), 4),
        # SAP §7.2 flags equalized-odds and PPV gaps over 0.10. AUROC gets the
        # same flag for readability; its own criterion is the min/max ratio.
        f"{metric}_flagged": bool(g > FAIRNESS_GAP_FLAG),
    }


# --------------------------------------------------------------------------
# Permutation baseline for subgroup gaps
# --------------------------------------------------------------------------


def permutation_gap_null(
    y_true: np.ndarray,
    proba: np.ndarray,
    groups: pd.Series,
    variable: str,
    n_perm: int = 200,
    seed: int = 0,
    threshold: float | None = None,
    min_positives: int = FAIRNESS_MIN_POSITIVES,
    metrics: tuple[str, ...] = ("auroc", "tpr", "fpr", "ppv"),
) -> list[dict[str, Any]]:
    """Is this gap larger than a gap over the same cells with no disparity in them?

    A max-minus-min over K subgroups is an extremum, so its expected value is
    above zero even when every subgroup is drawn from an identical distribution,
    and it grows with K and with how thin the cells are. That is a live problem
    for the intersectional audit specifically: it reports a wider gap over 19-25
    cells than the marginal audit does over 5, which is exactly what pure
    extremum bias would also produce. Seed-to-seed spread does not settle it —
    every seed carries the same bias.

    The null here shuffles which patient sits in which cell while holding the cell
    *sizes* fixed. That destroys any real association between group membership and
    how the model performs, and keeps the "largest of K estimates on cells of size
    n_1..n_K" geometry exactly as it is. The observed gap's percentile against that
    null is then interpretable on its own: a gap at the 55th percentile is the
    arithmetic of taking a maximum, and one past the 99th is a disparity.

    Returns one row per metric.
    """
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    g = pd.Series(groups).astype("string").fillna("UNKNOWN").to_numpy()

    if threshold is None:
        threshold = threshold_at_specificity(y_true, proba, TARGET_SPECIFICITY)

    def gaps_for(labels: np.ndarray) -> dict[str, float | None]:
        audit = subgroup_audit(
            y_true, proba, pd.Series(labels), variable,
            threshold=threshold, min_positives=min_positives,
        )
        usable = {
            k: v for k, v in audit["levels"].items()
            if v["adequately_powered"] and "auroc" in v and not _is_unknown(k)
        }
        out: dict[str, float | None] = {}
        for m in metrics:
            out[m] = _gap(usable, m).get(f"{m}_gap")
        out["_n_scored"] = float(len(usable))
        return out

    observed = gaps_for(g)
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {m: [] for m in metrics}
    n_scored_null: list[float] = []

    for _ in range(n_perm):
        # Permuting the labels (not the outcomes) keeps each cell's size and its
        # name, so the powered/unknown filtering above applies identically.
        null = gaps_for(rng.permutation(g))
        n_scored_null.append(null["_n_scored"])
        for m in metrics:
            if null[m] is not None:
                draws[m].append(float(null[m]))

    rows: list[dict[str, Any]] = []
    for m in metrics:
        arr = np.asarray(draws[m], dtype=float)
        obs = observed[m]
        row: dict[str, Any] = {
            "variable": variable,
            "metric": m,
            "observed_gap": obs,
            "n_perm": int(len(arr)),
            "n_levels_scored": int(observed["_n_scored"]),
            "mean_levels_scored_null": round(float(np.mean(n_scored_null)), 2)
            if n_scored_null else None,
        }
        if len(arr) and obs is not None:
            # One-sided: the question is only whether the gap is *larger* than
            # chance. The +1 is the standard finite-permutation correction, so the
            # p-value can never be reported as exactly zero.
            row.update({
                "null_mean_gap": round(float(arr.mean()), 4),
                "null_p50": round(float(np.percentile(arr, 50)), 4),
                "null_p95": round(float(np.percentile(arr, 95)), 4),
                "null_p99": round(float(np.percentile(arr, 99)), 4),
                "excess_over_null_mean": round(float(obs - arr.mean()), 4),
                "percentile_of_observed": round(
                    100 * float((arr <= obs).mean()), 2
                ),
                "perm_p": round(float((np.sum(arr >= obs) + 1) / (len(arr) + 1)), 5),
            })
            row["exceeds_null_p95"] = bool(obs > np.percentile(arr, 95))
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# Neutral models
# --------------------------------------------------------------------------


def neutral_feature_sets() -> dict[str, list[str]]:
    """The feature set each neutral arm is left with, keyed by arm name."""
    sets: dict[str, list[str]] = {"full": list(HN_FEATURE_COLS)}
    for name, spec in SENSITIVE_ATTRIBUTES.items():
        drop = set(spec["columns"])
        sets[f"neutral_{name}"] = [c for c in HN_FEATURE_COLS if c not in drop]
    for name, cols in NEUTRAL_BLOCKS.items():
        drop = set(cols)
        sets[f"neutral_{name}"] = [c for c in HN_FEATURE_COLS if c not in drop]
    return sets


def compare_to_full(
    y_true: np.ndarray,
    full: ArmFit,
    arm: ArmFit,
    n_boot: int = 400,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired significance tests for one neutral arm against the full model."""
    from salivary.evaluation.comparison import bootstrap_metric_difference, delong_test

    # Argument order matters: both helpers return a - b, and every delta column
    # in this table is "arm minus full", so the arm has to go first.
    d = delong_test(y_true, arm.proba, full.proba)
    a = bootstrap_metric_difference(
        y_true, arm.proba, full.proba, metric="auprc", n_boot=n_boot, seed=seed
    )
    return {
        "delta_auroc_vs_full": round(
            float(arm.metrics["auroc"] - full.metrics["auroc"]), 5
        ),
        "delta_auprc_vs_full": round(
            float(arm.metrics["auprc"] - full.metrics["auprc"]), 5
        ),
        "delta_brier_vs_full": round(
            float(arm.metrics["brier"] - full.metrics["brier"]), 5
        ),
        "delong_p": d.get("p_value"),
        "delong_auc_difference": d.get("auc_difference"),
        "auprc_diff_ci_low": a.get("ci_low"),
        "auprc_diff_ci_high": a.get("ci_high"),
    }


# --------------------------------------------------------------------------
# Proxy recovery
# --------------------------------------------------------------------------


def proxy_recovery(
    split: EquitySplit,
    attribute: str,
    feature_set: str,
    model: str = "xgboost",
    seed: int = 0,
    min_level_n: int = 200,
) -> list[dict[str, Any]]:
    """How well can the protected attribute be predicted from a blinded feature set?

    ``feature_set='neutral_input'`` uses exactly the columns the corresponding
    neutral model is left with — i.e. what a deployed "race-neutral" model
    actually sees, including every other social and facility variable.
    ``feature_set='clinical_only'`` strips all social and facility columns, which
    isolates leakage through tumour, treatment and demographic-adjacent clinical
    fields alone.

    Rows whose attribute value is an Unknown code are dropped. Keeping them would
    turn a chunk of the target into "predict whether this registrar filled in the
    field", which is a real and interesting question but not this one.
    """
    spec = SENSITIVE_ATTRIBUTES[attribute]
    target_col = spec.get("proxy_target", spec["columns"][0])
    derived = target_col not in split.X_train.columns
    if not derived and target_col in NUMERIC_FEATURES:
        return []
    if derived and target_col != "AGE_BAND":
        return []

    if feature_set == "neutral_input":
        cols = [c for c in HN_FEATURE_COLS if c not in set(spec["columns"])]
    elif feature_set == "clinical_only":
        cols = [
            c for c in [*HN_CLINICAL_FEATURES, *HN_ENGINEERED_FEATURES]
            if c not in set(spec["columns"])
        ]
    else:  # pragma: no cover - guarded by the caller
        raise ValueError(f"unknown feature_set {feature_set!r}")

    def _labels(X: pd.DataFrame) -> pd.Series:
        if derived:
            return subgroup_context(X)[target_col]
        return X[target_col].astype("string")

    lab_tr, lab_te = _labels(split.X_train), _labels(split.X_test)
    tr_idx = lab_tr.index[~lab_tr.map(_is_unknown).fillna(True)]
    te_idx = lab_te.index[~lab_te.map(_is_unknown).fillna(True)]
    y_tr, y_te = lab_tr.loc[tr_idx], lab_te.loc[te_idx]

    keep = {lvl for lvl, n in y_tr.value_counts().items() if n >= min_level_n}
    keep &= set(y_te.unique())
    if len(keep) < 2:
        return []
    tr_idx = tr_idx[y_tr.isin(keep).to_numpy()]
    te_idx = te_idx[y_te.isin(keep).to_numpy()]
    y_tr, y_te = y_tr.loc[tr_idx], y_te.loc[te_idx]

    classes = sorted(keep)
    code = {c: i for i, c in enumerate(classes)}
    numeric, categorical = _split_types(cols)

    t0 = time.time()
    est = build_estimator(model, np.zeros(2, dtype=int), seed=seed)
    # The zoo sizes binary estimators; a multiclass target needs the objective and
    # the per-class weighting swapped out rather than inherited.
    if hasattr(est, "set_params"):
        try:
            est.set_params(objective="multi:softprob", num_class=len(classes))
        except Exception:
            pass
        try:
            est.set_params(scale_pos_weight=1.0)
        except Exception:
            pass

    pipe = build_pipeline(
        make_preprocessor(numeric, categorical, max_categories=POOLED_MAX_CATEGORIES),
        est,
        imbalance="class_weight",
        seed=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(split.X_train.loc[tr_idx, cols], y_tr.map(code).to_numpy())
        proba = pipe.predict_proba(split.X_test.loc[te_idx, cols])

    y_true = y_te.map(code).to_numpy()
    fit_s = round(time.time() - t0, 1)

    # A two-level attribute (the age band) is an ordinary binary problem; the
    # multi_class="ovr" path requires three or more columns.
    macro = float(
        roc_auc_score(y_true, proba[:, 1])
        if len(classes) == 2
        else roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
    )
    rows: list[dict[str, Any]] = [{
        "attribute": attribute,
        "feature_set": feature_set,
        "model": model,
        "level": "__macro__",
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "prevalence": None,
        "ovr_auroc": round(macro, 4),
        "n_classes": len(classes),
        "n_features": len(cols),
        "fit_seconds": fit_s,
    }]
    for lvl in classes:
        j = code[lvl]
        bin_y = (y_true == j).astype(int)
        if len(np.unique(bin_y)) < 2:
            continue
        rows.append({
            "attribute": attribute,
            "feature_set": feature_set,
            "model": model,
            "level": lvl,
            "n_train": int((y_tr == lvl).sum()),
            "n_test": int(bin_y.sum()),
            "prevalence": round(float(bin_y.mean()), 4),
            "ovr_auroc": round(float(roc_auc_score(bin_y, proba[:, j])), 4),
            "n_classes": len(classes),
            "n_features": len(cols),
            "fit_seconds": fit_s,
        })
    return rows


# --------------------------------------------------------------------------
# Stratified models, with the matched-n control
# --------------------------------------------------------------------------


def _matched_subsample(
    y: pd.Series, n: int, seed: int
) -> pd.Index:
    """Draw n rows from y's index, stratified on the outcome so prevalence holds."""
    if n >= len(y):
        return y.index
    rng = np.random.default_rng(seed)
    frac = n / len(y)
    parts = []
    for _, idx in y.groupby(y).groups.items():
        idx = np.asarray(idx)
        take = max(1, int(round(len(idx) * frac)))
        parts.append(rng.choice(idx, size=min(take, len(idx)), replace=False))
    return pd.Index(np.concatenate(parts))


def stratified_models(
    split: EquitySplit,
    variable: str,
    full_fits: dict[str, ArmFit],
    models: tuple[str, ...] = EQUITY_MODELS,
    seed: int = 0,
    n_control_seeds: int = 3,
) -> list[dict[str, Any]]:
    """One model per level of `variable`, against two controls.

    Three arms per (level, model):

    * ``pooled`` — the full model, scored on this level's test rows. Already
      fitted; no refit.
    * ``stratified`` — trained and calibrated on this level's rows only.
    * ``pooled_matched_n`` — trained on a random draw from the *whole* training
      set of the same size as the stratified arm's, averaged over
      ``n_control_seeds`` draws, then scored on this level's test rows.

    Elani et al. reported stratified models tying or losing for every racial
    group and read that as a data-quality problem, but a stratified model for a
    group holding 6% of the cohort is also a model trained on 6% of the data.
    The matched-n arm holds sample size fixed so the two explanations separate:
    if ``stratified`` ≈ ``pooled_matched_n``, the deficit is sample size; if
    ``stratified`` < ``pooled_matched_n``, stratification is throwing away
    transferable structure on top of that.
    """
    if variable not in split.X_train.columns:
        return []

    g_tr = split.X_train[variable].astype("string")
    g_ca = split.X_calib[variable].astype("string")
    g_te = split.X_test[variable].astype("string")
    cols = list(HN_FEATURE_COLS)

    rows: list[dict[str, Any]] = []
    for level in sorted(set(g_tr.dropna().unique()) & set(g_te.dropna().unique())):
        tr_idx = split.X_train.index[(g_tr == level).to_numpy()]
        ca_idx = split.X_calib.index[(g_ca == level).to_numpy()]
        te_idx = split.X_test.index[(g_te == level).to_numpy()]
        y_te_lvl = split.y_test.loc[te_idx]
        n_tr_events = int(split.y_train.loc[tr_idx].sum())

        base = {
            "variable": variable,
            "level": level,
            "is_unknown_level": _is_unknown(level),
            "n_train": int(len(tr_idx)),
            "n_train_events": n_tr_events,
            "n_test": int(len(te_idx)),
            "n_test_events": int(y_te_lvl.sum()),
            "test_prevalence": round(float(y_te_lvl.mean()), 4) if len(y_te_lvl) else None,
            "share_of_cohort": round(len(tr_idx) / max(len(split.X_train), 1), 4),
        }

        scorable = (
            len(y_te_lvl) > 0
            and y_te_lvl.nunique() > 1
            and int(y_te_lvl.sum()) >= FAIRNESS_MIN_POSITIVES
        )

        for model in models:
            full = full_fits[model]
            pooled_mask = split.X_test.index.isin(te_idx)
            rows.append({
                **base, "model": model, "arm": "pooled", "n_control_seeds": None,
                **_score(split.y_test.to_numpy()[pooled_mask], full.proba[pooled_mask], scorable),
                "fit_seconds": 0.0,
            })

            if n_tr_events < STRATIFIED_MIN_TRAIN_EVENTS or not scorable:
                rows.append({
                    **base, "model": model, "arm": "stratified", "n_control_seeds": None,
                    "auroc": None, "auprc": None, "brier": None, "scorable": False,
                    "fit_seconds": 0.0,
                    "note": f"fewer than {STRATIFIED_MIN_TRAIN_EVENTS} training events"
                            if n_tr_events < STRATIFIED_MIN_TRAIN_EVENTS
                            else "test cell not scorable",
                })
                continue

            strat = fit_arm(
                split, cols, model, arm=f"stratified:{variable}={level}", seed=seed,
                calibrate=len(ca_idx) >= 100,
                train_index=tr_idx, calib_index=ca_idx, test_index=te_idx,
            )
            rows.append({
                **base, "model": model, "arm": "stratified", "n_control_seeds": None,
                **_score(split.y_test.loc[te_idx].to_numpy(), strat.proba, True),
                "fit_seconds": strat.fit_seconds,
            })

            # Matched-n control, averaged over draws so the comparison is not read
            # off a single lucky or unlucky subsample.
            ctl: list[dict[str, Any]] = []
            for s in range(n_control_seeds):
                sub_tr = _matched_subsample(split.y_train, len(tr_idx), seed=1000 * s + seed)
                sub_ca = _matched_subsample(split.y_calib, len(ca_idx), seed=2000 * s + seed)
                fit = fit_arm(
                    split, cols, model, arm=f"matched:{variable}={level}", seed=seed,
                    calibrate=len(sub_ca) >= 100,
                    train_index=sub_tr, calib_index=sub_ca, test_index=te_idx,
                )
                ctl.append(_score(split.y_test.loc[te_idx].to_numpy(), fit.proba, True))
            rows.append({
                **base, "model": model, "arm": "pooled_matched_n",
                "n_control_seeds": n_control_seeds,
                "auroc": _mean([c["auroc"] for c in ctl]),
                "auprc": _mean([c["auprc"] for c in ctl]),
                "brier": _mean([c["brier"] for c in ctl]),
                "auroc_sd": _sd([c["auroc"] for c in ctl]),
                "scorable": True,
                "fit_seconds": None,
            })

    return rows


def _score(y: np.ndarray, p: np.ndarray, scorable: bool) -> dict[str, Any]:
    if not scorable or len(np.unique(y)) < 2:
        return {"auroc": None, "auprc": None, "brier": None, "scorable": False}
    m = classification_metrics(y, p)
    return {
        "auroc": m["auroc"], "auprc": m["auprc"], "brier": m["brier"], "scorable": True,
    }


def _mean(v: list[Any]) -> float | None:
    vals = [x for x in v if x is not None]
    return round(float(np.mean(vals)), 4) if vals else None


def _sd(v: list[Any]) -> float | None:
    vals = [x for x in v if x is not None]
    return round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else None


# --------------------------------------------------------------------------
# Threshold policy
# --------------------------------------------------------------------------


def threshold_policies(
    split: EquitySplit,
    fit: ArmFit,
    variable: str,
) -> list[dict[str, Any]]:
    """Per-level rates under three ways of choosing the operating point.

    * ``global_90spec`` — one threshold for everyone, at 90% specificity overall.
      This is the SAP §6.1 operating point and the only policy that is a single
      deployable rule.
    * ``group_90spec`` — a per-group threshold at 90% specificity *within* group,
      which equalizes FPR by construction.
    * ``group_prevalence`` — flag the top k% of each group's predictions where k
      is that group's observed event rate, the policy Elani et al. tested.

    The point of running all three is that they cannot all be fair at once: with
    unequal event rates between groups, equalizing FPR forces PPV apart and vice
    versa. Reporting the gaps under each policy prices the trade.
    """
    if variable not in split.context.columns:
        return []

    y = split.y_test_np
    p = fit.proba
    g = split.context[variable].to_numpy()
    global_thr = threshold_at_specificity(y, p, TARGET_SPECIFICITY)

    rows: list[dict[str, Any]] = []
    for policy in ("global_90spec", "group_90spec", "group_prevalence"):
        for level in pd.unique(g):
            m = g == level
            y_l, p_l = y[m], p[m]
            n_pos = int(y_l.sum())
            if policy == "global_90spec":
                thr = global_thr
            elif len(np.unique(y_l)) < 2:
                thr = global_thr
            elif policy == "group_90spec":
                thr = threshold_at_specificity(y_l, p_l, TARGET_SPECIFICITY)
            else:
                thr = float(np.quantile(p_l, 1.0 - float(y_l.mean())))

            pred = (p_l >= thr).astype(int)
            tp = int(((pred == 1) & (y_l == 1)).sum())
            fp = int(((pred == 1) & (y_l == 0)).sum())
            fn = int(((pred == 0) & (y_l == 1)).sum())
            tn = int(((pred == 0) & (y_l == 0)).sum())
            rows.append({
                "arm": fit.arm,
                "model": fit.model,
                "policy": policy,
                "variable": variable,
                "level": str(level),
                "is_unknown_level": _is_unknown(level),
                "n": int(m.sum()),
                "n_positives": n_pos,
                "adequately_powered": bool(n_pos >= FAIRNESS_MIN_POSITIVES),
                "threshold": round(float(thr), 5),
                "flag_rate": round(float(pred.mean()), 4),
                "tpr": round(tp / max(tp + fn, 1), 4),
                "fpr": round(fp / max(fp + tn, 1), 4),
                "ppv": round(tp / max(tp + fp, 1), 4),
            })
    return rows


def policy_gaps(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse `threshold_policies` rows to one max-minus-min gap row per policy."""
    df = pd.DataFrame(rows)
    if df.empty:
        return []
    out: list[dict[str, Any]] = []
    for (arm, model, policy, var), block in df.groupby(
        ["arm", "model", "policy", "variable"], sort=False
    ):
        for scope in ("all_levels", "known_levels"):
            b = block[block["adequately_powered"]]
            if scope == "known_levels":
                b = b[~b["is_unknown_level"]]
            if len(b) < 2:
                continue
            row: dict[str, Any] = {
                "arm": arm, "model": model, "policy": policy,
                "variable": var, "scope": scope, "n_levels_scored": int(len(b)),
            }
            for metric in ("tpr", "fpr", "ppv", "flag_rate"):
                hi, lo = b[metric].max(), b[metric].min()
                row[f"{metric}_gap"] = round(float(hi - lo), 4)
                row[f"{metric}_max_level"] = b.loc[b[metric].idxmax(), "level"]
                row[f"{metric}_min_level"] = b.loc[b[metric].idxmin(), "level"]
            out.append(row)
    return out
