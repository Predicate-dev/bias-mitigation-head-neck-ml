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

"""Ratio fairness metrics and fairlearn bias mitigation on the pooled model.

Follows the design of Shimizu et al. (J Arthroplasty 2026;41(7S1):S179-S185):
five fairness ratios per subcohort against a reference group, a ratio outside
0.80-1.25 read as bias on that metric, and three mitigation strategies trialled
separately per protected attribute:

    threshold_optimizer   post-processing, equalized odds, on the original model
    reduction_tree        exponentiated gradient over a decision tree
    reduction_forest      exponentiated gradient over a random forest

Three things are done here that the reference design leaves open, because each
one otherwise decides the result:

* **One objective for every arm.** The original model is thresholded at the
  point that maximises balanced accuracy on the calibration slice, the
  post-processor optimises balanced accuracy, and the reductions minimise the
  equivalent cost-weighted error. "Before" and "after" therefore differ in the
  fairness constraint and not in the operating point. At a 3% endpoint an
  accuracy objective would select nobody and every ratio would be undefined.
* **The most effective strategy is chosen off the test set.** Selection reads
  the calibration slice; the post-processor, which is fitted on that slice, is
  scored there by two-fold cross-fitting. The test set is touched once.
* **Sparse levels are pooled for the mitigator, not for the report.** A level
  with too few events to constrain is merged with the other sparse levels when
  the mitigator is fitted, and still reported on its own row, flagged.
* **An attribute that is already fair is left alone.** Where every ratio of the
  original model is inside 0.80-1.25 on the selection slice, no mitigation is
  applied and the original model is what the after-mitigation table shows.

Subcohorts are binary by default, as in the reference paper (White against
non-White, private against other insurance, a median split of the area
quartiles, metropolitan-or-urban against rural); `set_cohort_scheme("full")`
restores every recorded level. Race and ethnicity are read from the frame's
`RACE_GROUP` and `HISPANIC_ORIGIN` columns, not the combined model feature, so
a patient with unknown origin stays in the cohort and in every comparison
except ethnicity (and race, which is compared among explicit non-Hispanics).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from hn.equity import AGE_BAND_CUTPOINT, ArmFit, EquitySplit
from salivary.config import FAIRNESS_MIN_POSITIVES

# The four-fifths rule and its reciprocal, as in the reference paper.
RATIO_BOUNDS = (0.80, 1.25)

UNKNOWN = "Unknown"
POOLED_SPARSE = "Pooled sparse groups"

# Comparison-group names of the binary scheme that are shared across functions.
NON_WHITE = "Non-White"
NON_PRIVATE = "Medicare, Medicaid or uninsured"
METRO_URBAN = "Metropolitan or urban"

# Events a level needs in the slice a mitigator is fitted on before it is given
# its own constraint. Equalized odds constrains a true-positive rate per level,
# and a rate estimated on a handful of events is a constraint on noise.
MITIGATION_MIN_EVENTS = 30

FAIRNESS_METRICS: dict[str, dict[str, str]] = {
    "eor": {
        "name": "Equal opportunity ratio",
        "rate": "tpr",
        "rate_name": "True-positive rate",
        "formula": "TP / (TP + FN)",
        "meaning": "Patients who have the outcome are identified at the same rate in both groups.",
    },
    "per": {
        "name": "Predictive equality ratio",
        "rate": "fpr",
        "rate_name": "False-positive rate",
        "formula": "FP / (FP + TN)",
        "meaning": "Patients who do not have the outcome are wrongly flagged at the same rate in both groups.",
    },
    "ppr": {
        "name": "Predictive parity ratio",
        "rate": "ppv",
        "rate_name": "Positive predictive value",
        "formula": "TP / (TP + FP)",
        "meaning": "A positive prediction is equally likely to be correct in both groups.",
    },
    "spr": {
        "name": "Statistical parity ratio",
        "rate": "selection_rate",
        "rate_name": "Positive prediction rate",
        "formula": "(TP + FP) / N",
        "meaning": "Both groups are flagged at the same overall rate, whatever the true outcome.",
    },
    "aer": {
        "name": "Accuracy equality ratio",
        "rate": "accuracy",
        "rate_name": "Accuracy",
        "formula": "(TP + TN) / N",
        "meaning": "Predictions are correct at the same overall rate in both groups.",
    },
}
RATES = [m["rate"] for m in FAIRNESS_METRICS.values()]

STRATEGIES: dict[str, str] = {
    "original": "Original model",
    "threshold_optimizer": "Threshold optimizer (post-processing)",
    "reduction_tree": "Reduction, decision tree",
    "reduction_forest": "Reduction, random forest",
}
MITIGATIONS = tuple(k for k in STRATEGIES if k != "original")

# Unconstrained versions of the two reduction learners. They separate what the
# fairness constraint does from what swapping the model class does.
COMPARATORS: dict[str, str] = {
    "tree_unconstrained": "Decision tree, no constraint",
    "forest_unconstrained": "Random forest, no constraint",
}


# --------------------------------------------------------------------------
# Subcohorts
# --------------------------------------------------------------------------


def _clean(s: pd.Series) -> pd.Series:
    return (
        s.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    )


def _mapped(s: pd.Series, mapping: dict[str, str]) -> pd.Series:
    return _clean(s).map(mapping).fillna(UNKNOWN).astype("string")


def _sex(X: pd.DataFrame) -> pd.Series:
    return _mapped(X["SEX"], {"1": "Male", "2": "Female"})


def _age(X: pd.DataFrame) -> pd.Series:
    age = pd.to_numeric(X["AGE_NUM"], errors="coerce")
    young, old = f"Under {AGE_BAND_CUTPOINT}", f"{AGE_BAND_CUTPOINT} or older"
    out = np.where(age.isna(), UNKNOWN, np.where(age >= AGE_BAND_CUTPOINT, old, young))
    return pd.Series(out, index=X.index, dtype="string")


# Race is compared among patients explicitly recorded as non-Hispanic, with a
# recorded race; ethnicity among patients with an explicit origin, whatever
# their race. A patient unknown on one attribute stays in the other's
# comparison and in the cohort.
_RACE_LEVELS = {
    "White": "White",
    "Black": "Black",
    "Asian/PI": "Asian or Pacific Islander",
    "AI/AN": "American Indian or Alaska Native",
    "Other": "Other race",
}


def _among_non_hispanic(X: pd.DataFrame, labelled: pd.Series) -> pd.Series:
    nh = _clean(X["HISPANIC_ORIGIN"]).eq("Non-Hispanic").fillna(False).astype(bool)
    return labelled.where(nh, UNKNOWN).astype("string")


def _race(X: pd.DataFrame) -> pd.Series:
    return _among_non_hispanic(X, _mapped(X["RACE_GROUP"], _RACE_LEVELS))


def _race_binary(X: pd.DataFrame) -> pd.Series:
    # White against every recorded non-White race. The non-White levels are 4%,
    # 1% and 0.3% of the cohort; on their own they are too sparse to constrain
    # and too wide to read. "Other" race (code 98) is a recorded non-White race.
    return _among_non_hispanic(X, _mapped(X["RACE_GROUP"], {
        "White": "White", "Black": NON_WHITE, "Asian/PI": NON_WHITE,
        "AI/AN": NON_WHITE, "Other": NON_WHITE,
    }))


def _ethnicity(X: pd.DataFrame) -> pd.Series:
    return _mapped(X["HISPANIC_ORIGIN"], {
        "Hispanic": "Hispanic", "Non-Hispanic": "Non-Hispanic",
    })


def _insurance(X: pd.DataFrame) -> pd.Series:
    return _mapped(X["INSURANCE_STATUS"], {
        k: k for k in ("Private", "Medicare", "Medicaid", "Uninsured")
    })


def _insurance_binary(X: pd.DataFrame) -> pd.Series:
    return _mapped(X["INSURANCE_STATUS"], {
        "Private": "Private",
        "Medicare": NON_PRIVATE, "Medicaid": NON_PRIVATE, "Uninsured": NON_PRIVATE,
    })


_QUARTILES = {"1": "Lowest quartile", "2": "Second quartile",
              "3": "Third quartile", "4": "Highest quartile"}


# Median split of the quartile variables: the two lower quartiles against the
# two upper, so the comparison group is half the cohort rather than a quarter.
_HALVES = {"1": "Below median", "2": "Below median",
           "3": "Above median", "4": "Above median"}


def _income(X: pd.DataFrame) -> pd.Series:
    return _mapped(X["MED_INC_QUAR_MATCHED"], _QUARTILES)


def _income_binary(X: pd.DataFrame) -> pd.Series:
    return _mapped(X["MED_INC_QUAR_MATCHED"], _HALVES)


def _education(X: pd.DataFrame) -> pd.Series:
    # NCDB codes the quartile by the share of adults *without* a high school
    # diploma, 1 being the largest share, so 1 is the lowest attainment.
    return _mapped(X["NO_HSD_QUAR_MATCHED"], _QUARTILES)


def _education_binary(X: pd.DataFrame) -> pd.Series:
    return _mapped(X["NO_HSD_QUAR_MATCHED"], _HALVES)


def _residence(X: pd.DataFrame) -> pd.Series:
    return _mapped(X["UR_CD_MATCHED"], {"Metro": "Metropolitan", "Urban": "Urban", "Rural": "Rural"})


def _residence_binary(X: pd.DataFrame) -> pd.Series:
    # Metropolitan and urban counties are one group: the registry's line between
    # them is a population cut-off, not a difference in access to care.
    return _mapped(X["UR_CD_MATCHED"], {"Metro": METRO_URBAN, "Urban": METRO_URBAN, "Rural": "Rural"})


# `reference` is the group every other level of the attribute is compared to.
# It is the largest or most advantaged level, as in the reference paper.
#
# Two schemes. `binary` is the reference paper's design and the default: every
# attribute is two groups, so each ratio is one pairwise comparison and no
# attribute carries a level too sparse to constrain. `full` keeps every recorded
# level and is retained so the earlier multi-level results can be regenerated.
SUBCOHORT_SCHEMES: dict[str, dict[str, dict[str, Any]]] = {
    "binary": {
        "sex": {"label": "Sex", "derive": _sex, "reference": "Male"},
        "age": {"label": "Age", "derive": _age, "reference": f"Under {AGE_BAND_CUTPOINT}"},
        "race": {"label": "Race", "derive": _race_binary, "reference": "White"},
        "ethnicity": {"label": "Ethnicity", "derive": _ethnicity, "reference": "Non-Hispanic"},
        "insurance": {"label": "Insurance", "derive": _insurance_binary, "reference": "Private"},
        "income": {"label": "Area income", "derive": _income_binary, "reference": "Above median"},
        "education": {"label": "Area education", "derive": _education_binary,
                      "reference": "Above median"},
        "residence": {"label": "Residence", "derive": _residence_binary, "reference": METRO_URBAN},
    },
    "full": {
        "sex": {"label": "Sex", "derive": _sex, "reference": "Male"},
        "age": {"label": "Age", "derive": _age, "reference": f"Under {AGE_BAND_CUTPOINT}"},
        "race": {"label": "Race", "derive": _race, "reference": "White"},
        "ethnicity": {"label": "Ethnicity", "derive": _ethnicity, "reference": "Non-Hispanic"},
        "insurance": {"label": "Insurance", "derive": _insurance, "reference": "Private"},
        "income": {"label": "Area income", "derive": _income, "reference": "Highest quartile"},
        "education": {"label": "Area education", "derive": _education,
                      "reference": "Highest quartile"},
        "residence": {"label": "Residence", "derive": _residence, "reference": "Metropolitan"},
    },
}
DEFAULT_SCHEME = "binary"

# The active scheme. Every function in this module reads it by name, so a run
# switches scheme once, with `set_cohort_scheme`, and nothing else changes.
SUBCOHORTS: dict[str, dict[str, Any]] = dict(SUBCOHORT_SCHEMES[DEFAULT_SCHEME])


def set_cohort_scheme(name: str) -> dict[str, dict[str, Any]]:
    """Make `name` the scheme `SUBCOHORTS` describes; return it."""
    if name not in SUBCOHORT_SCHEMES:
        raise ValueError(f"unknown cohort scheme {name!r}; one of {sorted(SUBCOHORT_SCHEMES)}")
    SUBCOHORTS.clear()
    SUBCOHORTS.update(SUBCOHORT_SCHEMES[name])
    return SUBCOHORTS


def subcohort_labels(X: pd.DataFrame) -> pd.DataFrame:
    """One string column per protected attribute, `Unknown` where unclassifiable."""
    return pd.DataFrame(
        {name: spec["derive"](X) for name, spec in SUBCOHORTS.items()}, index=X.index
    )


def level_order(attribute: str, levels: Any) -> list[str]:
    """Reference first, then the comparison levels, `Unknown` dropped."""
    ref = SUBCOHORTS[attribute]["reference"]
    seen = [str(v) for v in pd.unique(pd.Series(levels).dropna())]
    rest = sorted(v for v in seen if v not in (ref, UNKNOWN))
    return [ref, *rest]


def subcohort_table(
    labels: dict[str, pd.DataFrame], y: dict[str, pd.Series],
    min_positives: int = FAIRNESS_MIN_POSITIVES,
) -> pd.DataFrame:
    """Size and event count of every subcohort, in each slice of the split."""
    rows = []
    for attribute, spec in SUBCOHORTS.items():
        levels = level_order(attribute, labels["test"][attribute])
        for level in [*levels, UNKNOWN]:
            row: dict[str, Any] = {
                "attribute": attribute,
                "attribute_label": spec["label"],
                "level": level,
                "role": ("reference" if level == spec["reference"]
                         else "excluded" if level == UNKNOWN else "comparison"),
            }
            for part in labels:
                m = (labels[part][attribute] == level).to_numpy()
                row[f"n_{part}"] = int(m.sum())
                row[f"events_{part}"] = int(y[part].to_numpy()[m].sum())
            row["event_rate_test"] = (
                round(row["events_test"] / row["n_test"], 4) if row["n_test"] else None
            )
            row["adequately_powered"] = bool(row["events_test"] >= min_positives)
            if level == UNKNOWN and row["n_test"] == 0:
                continue
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# The five ratios
# --------------------------------------------------------------------------


def _rates_from_counts(tp, fp, fn, tn) -> dict[str, np.ndarray]:
    tp, fp, fn, tn = (np.asarray(a, dtype=float) for a in (tp, fp, fn, tn))
    n = tp + fp + fn + tn
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "tpr": np.where(tp + fn > 0, tp / (tp + fn), np.nan),
            "fpr": np.where(fp + tn > 0, fp / (fp + tn), np.nan),
            "ppv": np.where(tp + fp > 0, tp / (tp + fp), np.nan),
            "selection_rate": np.where(n > 0, (tp + fp) / n, np.nan),
            "accuracy": np.where(n > 0, (tp + tn) / n, np.nan),
        }


def _level_counts(code: np.ndarray, y: np.ndarray, pred: np.ndarray, n_levels: int):
    """tp, fp, fn, tn per level from integer level codes."""
    cell = np.bincount(code * 4 + y * 2 + pred, minlength=n_levels * 4).reshape(n_levels, 4)
    tn, fp, fn, tp = cell[:, 0], cell[:, 1], cell[:, 2], cell[:, 3]
    return tp, fp, fn, tn


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((den > 0) & np.isfinite(num), num / den, np.nan)


def within_bounds(ratio: float | None) -> bool | None:
    if ratio is None or not np.isfinite(ratio):
        return None
    return bool(RATIO_BOUNDS[0] <= ratio <= RATIO_BOUNDS[1])


def fairness_ratios(
    y_true: np.ndarray,
    pred: np.ndarray,
    groups: Any,
    attribute: str,
    min_positives: int = FAIRNESS_MIN_POSITIVES,
    n_boot: int = 0,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Five fairness ratios for every comparison level against the reference.

    Rows labelled `Unknown` are left out: an unrecorded attribute is a property
    of the registry and not a group of patients. A ratio is the comparison
    group's rate over the reference group's, so a value under 1 on the equal
    opportunity ratio means the comparison group's events are found less often.
    """
    g = pd.Series(groups).astype("string").fillna(UNKNOWN).to_numpy()
    keep = g != UNKNOWN
    y = np.asarray(y_true).astype(int)[keep]
    p = np.asarray(pred).astype(int)[keep]
    g = g[keep]

    levels = level_order(attribute, g)
    ref = levels[0]
    code = pd.Categorical(g, categories=levels).codes.astype(int)
    if (g == ref).sum() == 0:
        return []

    k = len(levels)
    counts = _level_counts(code, y, p, k)
    rates = _rates_from_counts(*counts)
    n_pos = counts[0] + counts[2]
    n_lvl = sum(counts)

    boot: dict[str, np.ndarray] = {}
    if n_boot:
        rng = np.random.default_rng(seed)
        draws = {r: np.full((n_boot, k), np.nan) for r in RATES}
        for b in range(n_boot):
            idx = rng.integers(0, len(y), len(y))
            rb = _rates_from_counts(*_level_counts(code[idx], y[idx], p[idx], k))
            for r in RATES:
                draws[r][b] = _ratio(rb[r], rb[r][0])
        boot = draws

    rows = []
    for i, level in enumerate(levels):
        row: dict[str, Any] = {
            "attribute": attribute,
            "attribute_label": SUBCOHORTS[attribute]["label"],
            "level": level,
            "reference": ref,
            "is_reference": i == 0,
            "n": int(n_lvl[i]),
            "n_positives": int(n_pos[i]),
            "adequately_powered": bool(n_pos[i] >= min_positives),
        }
        for r in RATES:
            row[r] = _round(rates[r][i])
        for key, meta in FAIRNESS_METRICS.items():
            r = meta["rate"]
            ratio = float(_ratio(rates[r][i:i + 1], rates[r][0:1])[0])
            row[key] = _round(ratio)
            row[f"{key}_within_bounds"] = within_bounds(ratio)
            if n_boot and i > 0:
                d = boot[r][:, i]
                d = d[np.isfinite(d)]
                # A ratio undefined in a third of resamples has no interval worth
                # printing; the point estimate is reported without one.
                if len(d) >= 2 * n_boot / 3:
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    row[f"{key}_ci_low"], row[f"{key}_ci_high"] = _round(lo), _round(hi)
        rows.append(row)
    return rows


def _round(v: Any, digits: int = 4) -> float | None:
    return round(float(v), digits) if v is not None and np.isfinite(v) else None


def summarise_ratios(rows: list[dict[str, Any]], powered_only: bool = True) -> dict[str, Any]:
    """How far one strategy's ratios for one attribute sit from parity.

    `n_outside` counts level-by-metric cells outside 0.80-1.25, an undefined
    ratio counting as outside: a model that flags nobody in a group has not
    achieved parity there. `mean_abs_log_ratio` breaks ties and is symmetric, so
    0.8 and 1.25 are equally far from 1.
    """
    cells, logs = [], []
    for row in rows:
        if row["is_reference"] or (powered_only and not row["adequately_powered"]):
            continue
        for key in FAIRNESS_METRICS:
            ok = row.get(f"{key}_within_bounds")
            cells.append(bool(ok))
            v = row.get(key)
            if v is not None and v > 0:
                logs.append(abs(np.log(v)))
    return {
        "n_cells": len(cells),
        "n_outside": int(len(cells) - sum(cells)),
        "mean_abs_log_ratio": _round(np.mean(logs)) if logs else None,
    }


def performance(y_true: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    """Overall operating characteristics of one set of hard predictions."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(pred).astype(int)
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    r = {k: float(v) for k, v in _rates_from_counts(tp, fp, fn, tn).items()}
    return {
        "n": len(y),
        "n_events": int(y.sum()),
        "sensitivity": _round(r["tpr"]),
        "specificity": _round(1 - r["fpr"]),
        "balanced_accuracy": _round((r["tpr"] + 1 - r["fpr"]) / 2),
        "ppv": _round(r["ppv"]),
        "accuracy": _round(r["accuracy"]),
        "selection_rate": _round(r["selection_rate"]),
    }


# --------------------------------------------------------------------------
# The original model's scores and operating point
# --------------------------------------------------------------------------


def balanced_accuracy_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """The threshold maximising sensitivity + specificity (Youden's J)."""
    fpr, tpr, thr = roc_curve(y_true, proba)
    j = tpr - fpr
    # roc_curve's first threshold is a sentinel above every score.
    i = int(np.argmax(j[1:])) + 1 if len(j) > 1 else 0
    return float(thr[i])


@dataclass
class OriginalModel:
    """The fitted original model with everything the mitigators read from it."""

    fit: ArmFit
    proba_calib: np.ndarray
    proba_test: np.ndarray
    threshold: float
    Z_train: np.ndarray
    Z_calib: np.ndarray
    Z_test: np.ndarray
    labels: dict[str, pd.DataFrame] = field(default_factory=dict)

    def predict(self, part: str) -> np.ndarray:
        proba = self.proba_calib if part == "calib" else self.proba_test
        return (proba >= self.threshold).astype(int)


def prepare_original(split: EquitySplit, fit: ArmFit) -> OriginalModel:
    """Score the calibration slice and encode the design matrices.

    `fit_arm` keeps the uncalibrated pipeline and the test probabilities. The
    Platt step is rebuilt here exactly as `fit_arm` builds it, which is
    deterministic, so that the calibration slice can be scored on the same scale;
    the assertion holds the two to agreement.
    """
    from sklearn.frozen import FrozenEstimator

    cols = fit.columns
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scorer = CalibratedClassifierCV(
            FrozenEstimator(fit.pipeline), method="sigmoid"
        ).fit(split.X_calib[cols], split.y_calib)
        proba_calib = scorer.predict_proba(split.X_calib[cols])[:, 1]
        proba_test = scorer.predict_proba(split.X_test[cols])[:, 1]
        prep = fit.pipeline.named_steps["prep"]
        Z = [_dense(prep.transform(X[cols]))
             for X in (split.X_train, split.X_calib, split.X_test)]

    if not np.allclose(proba_test, fit.proba, atol=1e-8):
        raise RuntimeError(
            "recalibrated test probabilities differ from fit_arm's: the original "
            "model scored here is not the one reported elsewhere"
        )
    return OriginalModel(
        fit=fit,
        proba_calib=proba_calib,
        proba_test=proba_test,
        threshold=balanced_accuracy_threshold(split.y_calib.to_numpy(), proba_calib),
        Z_train=Z[0], Z_calib=Z[1], Z_test=Z[2],
        labels={
            "train": subcohort_labels(split.X_train),
            "calib": subcohort_labels(split.X_calib),
            "test": subcohort_labels(split.X_test),
        },
    )


def _dense(Z: Any) -> np.ndarray:
    Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
    return np.ascontiguousarray(Z, dtype=np.float32)


# --------------------------------------------------------------------------
# Mitigation
# --------------------------------------------------------------------------


def mitigation_groups(
    levels: pd.Series, y: np.ndarray, reference: str,
    min_events: int = MITIGATION_MIN_EVENTS,
) -> dict[str, str]:
    """Map each known level to the group the mitigator constrains.

    Levels short of `min_events` events, or of that many non-events, are pooled.
    A single sparse level has nothing to pool with and joins the smallest
    standing comparison group instead; the reference is never merged.
    """
    lv = pd.Series(levels).astype("string").to_numpy()
    y = np.asarray(y).astype(int)
    known = [v for v in pd.unique(lv) if v != UNKNOWN]
    events = {v: int(y[lv == v].sum()) for v in known}
    sizes = {v: int((lv == v).sum()) for v in known}
    sparse = [v for v in known if v != reference
              and min(events[v], sizes[v] - events[v]) < min_events]
    mapping = {v: v for v in known}
    if not sparse:
        return mapping

    pooled_events = sum(events[v] for v in sparse)
    pooled_non = sum(sizes[v] - events[v] for v in sparse)
    standing = [v for v in known if v != reference and v not in sparse]
    if min(pooled_events, pooled_non) >= min_events or not standing:
        target = POOLED_SPARSE
    else:
        target = min(standing, key=lambda v: sizes[v])
    for v in sparse:
        mapping[v] = target
    return mapping


class _Scores(ClassifierMixin, BaseEstimator):
    """A prefit estimator whose input *is* the original model's probability."""

    def __init__(self) -> None:
        self.classes_ = np.array([0, 1])

    def fit(self, X, y=None, **kwargs):
        return self

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def predict_proba(self, X) -> np.ndarray:
        s = np.asarray(X, dtype=float).reshape(len(X), -1)[:, 0]
        return np.column_stack([1.0 - s, s])

    def __sklearn_is_fitted__(self) -> bool:
        return True


def _threshold_optimizer(proba_fit, y_fit, groups_fit):
    from fairlearn.postprocessing import ThresholdOptimizer

    to = ThresholdOptimizer(
        estimator=_Scores(),
        constraints="equalized_odds",
        objective="balanced_accuracy_score",
        prefit=True,
        predict_method="predict_proba",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        to.fit(np.asarray(proba_fit).reshape(-1, 1), np.asarray(y_fit),
               sensitive_features=np.asarray(groups_fit))
    return to


def _to_predict(to, proba, groups, seed: int) -> np.ndarray:
    return np.asarray(
        to.predict(np.asarray(proba).reshape(-1, 1),
                   sensitive_features=np.asarray(groups), random_state=seed)
    ).astype(int)


def reduction_learner(kind: str, seed: int, n_jobs: int = -1, weighted: bool = False):
    """The base learner handed to the reduction.

    Depth and leaf size are held down on purpose: exponentiated gradient refits
    the learner on reweighted data at every iteration, and an unpruned tree
    memorises each reweighting instead of responding to it.
    """
    cw = "balanced" if weighted else None
    if kind == "tree":
        return DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=50, class_weight=cw, random_state=seed
        )
    return RandomForestClassifier(
        n_estimators=100, max_depth=10, min_samples_leaf=25, max_features="sqrt",
        class_weight=cw, random_state=seed, n_jobs=n_jobs,
    )


def _reduction(kind, Z, y, groups, seed, max_iter, eps, n_jobs):
    from fairlearn.reductions import EqualizedOdds, ErrorRate, ExponentiatedGradient

    # Cost-weighted error with a missed event priced at the non-event share and a
    # false alarm at the event share is balanced accuracy, up to a constant.
    prev = float(np.mean(y))
    eg = ExponentiatedGradient(
        estimator=reduction_learner(kind, seed, n_jobs),
        constraints=EqualizedOdds(difference_bound=eps),
        objective=ErrorRate(costs={"fp": prev, "fn": 1.0 - prev}),
        eps=eps,
        max_iter=max_iter,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eg.fit(Z, np.asarray(y), sensitive_features=np.asarray(groups))
    return eg


def mitigate_attribute(
    split: EquitySplit,
    original: OriginalModel,
    attribute: str,
    strategies: tuple[str, ...] = MITIGATIONS,
    comparators: bool = True,
    seed: int = 0,
    max_iter: int = 50,
    eps: float = 0.01,
    n_jobs: int = -1,
    log=print,
) -> dict[str, Any]:
    """Fit every strategy for one attribute; return hard predictions per slice.

    Everything is restricted to rows whose level of `attribute` is recorded, so
    each strategy for an attribute is scored on the same patients.
    """
    import time

    ref = SUBCOHORTS[attribute]["reference"]
    lab = {p: original.labels[p][attribute] for p in ("train", "calib", "test")}
    known = {p: (lab[p] != UNKNOWN).to_numpy() for p in lab}
    y = {
        "train": split.y_train.to_numpy().astype(int),
        "calib": split.y_calib.to_numpy().astype(int),
        "test": split.y_test.to_numpy().astype(int),
    }

    # One level map for all three strategies, set by the calibration slice: it is
    # the smallest slice any mitigator is fitted on, so a level that stands there
    # stands everywhere.
    mapping = mitigation_groups(lab["calib"][known["calib"]], y["calib"][known["calib"]], ref)
    grp = {p: lab[p][known[p]].map(mapping).fillna(POOLED_SPARSE).to_numpy() for p in lab}
    yk = {p: y[p][known[p]] for p in y}

    preds: dict[str, dict[str, np.ndarray]] = {
        "original": {p: original.predict(p)[known[p]] for p in ("calib", "test")}
    }
    seconds: dict[str, float] = {}

    if "threshold_optimizer" in strategies:
        t0 = time.time()
        pc, pt = original.proba_calib[known["calib"]], original.proba_test[known["test"]]
        to = _threshold_optimizer(pc, yk["calib"], grp["calib"])
        cross = np.zeros(len(pc), dtype=int)
        strata = pd.Series(grp["calib"]).astype(str) + "|" + pd.Series(yk["calib"]).astype(str)
        for a, b in StratifiedKFold(2, shuffle=True, random_state=seed).split(pc, strata):
            cross[b] = _to_predict(
                _threshold_optimizer(pc[a], yk["calib"][a], grp["calib"][a]),
                pc[b], grp["calib"][b], seed,
            )
        preds["threshold_optimizer"] = {
            "calib": cross, "test": _to_predict(to, pt, grp["test"], seed)
        }
        seconds["threshold_optimizer"] = round(time.time() - t0, 1)
        log(f"    threshold_optimizer   {seconds['threshold_optimizer']:>7.1f}s")

    Z = {"train": original.Z_train[known["train"]],
         "calib": original.Z_calib[known["calib"]],
         "test": original.Z_test[known["test"]]}

    for kind in ("tree", "forest"):
        name = f"reduction_{kind}"
        if name in strategies:
            t0 = time.time()
            eg = _reduction(kind, Z["train"], yk["train"], grp["train"],
                            seed, max_iter, eps, n_jobs)
            preds[name] = {
                p: np.asarray(eg.predict(Z[p], random_state=seed)).astype(int)
                for p in ("calib", "test")
            }
            seconds[name] = round(time.time() - t0, 1)
            log(f"    {name:<21} {seconds[name]:>7.1f}s  "
                f"({len(eg.predictors_)} learners fitted)")
        if comparators:
            base = reduction_learner(kind, seed, n_jobs, weighted=True)
            base.fit(Z["train"], yk["train"])
            preds[f"{kind}_unconstrained"] = {
                p: base.predict(Z[p]).astype(int) for p in ("calib", "test")
            }

    return {
        "attribute": attribute,
        "known": known,
        "y": yk,
        "levels": {p: lab[p][known[p]].to_numpy() for p in lab},
        "mitigator_groups": mapping,
        "predictions": preds,
        "fit_seconds": seconds,
    }


def selection_summaries(
    calib_rows: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Per-strategy summaries for selection, and whether they rest on powered cells.

    Selection counts adequately powered cells. A comparison group can clear the
    50-event line on the test set and not on the smaller calibration slice; then
    the powered summary has no cells at all, and reading that as "already fair"
    would leave a visibly unfair attribute unmitigated. In that case every cell
    is counted instead, and the caller is told so.
    """
    powered = {s: summarise_ratios(r) for s, r in calib_rows.items()}
    if powered["original"]["n_cells"] > 0:
        return powered, True
    return {s: summarise_ratios(r, powered_only=False) for s, r in calib_rows.items()}, False


def select_strategy(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Which strategy, if any, to report for one attribute, from selection-slice ratios.

    Mitigation is a repair, and an attribute whose ratios already sit inside
    0.80-1.25 on the selection slice has nothing to repair: the original model is
    kept and no constraint is imposed. Otherwise the mitigations are ranked by
    fewest out-of-range cells, then smallest mean absolute log ratio, and the
    best one is kept only if it beats the original model on that key. Where none
    does, the original model is again the result, and the table says so.
    """
    def key(name: str):
        s = summaries[name]
        dist = s["mean_abs_log_ratio"]
        return (s["n_outside"], dist if dist is not None else np.inf)

    mitigations = [m for m in MITIGATIONS if m in summaries]
    best = min(mitigations, key=key)
    improves = bool(key(best) < key("original"))
    if summaries["original"]["n_outside"] == 0:
        selected, reason = "original", "already fair"
    elif improves:
        selected, reason = best, "fewest out-of-range ratios after mitigation"
    else:
        selected, reason = "original", "no strategy improves on the original model"
    return {
        "selected": selected,
        "mitigation_applied": selected != "original",
        "best_mitigation": best,
        "improves_on_original": improves,
        "reason": reason,
        **{f"{m}_n_outside": summaries[m]["n_outside"] for m in summaries},
        **{f"{m}_mean_abs_log_ratio": summaries[m]["mean_abs_log_ratio"] for m in summaries},
    }
