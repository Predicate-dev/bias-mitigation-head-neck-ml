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

"""SAP §6.1 clinical utility for the pooled model: decision curves and NRI.

Discrimination and calibration say whether the model *ranks* and whether its
probabilities *mean* anything. Neither answers the question a surgeon actually
has, which is whether acting on the model beats the two policies available
without it — operate on the assumption everyone is high risk, or on the
assumption nobody is. Decision curve analysis answers that directly, in units of
net benefit, across the range of thresholds a clinician might plausibly hold.

Two departures from the SAP's wording, both forced by the endpoint:

1. **The threshold range moves.** §6.1 asks for positive net benefit over a
   5-30% risk range, which was written for a salivary composite expected at
   5-15% prevalence. This endpoint runs at 46.6%. Below a 46.6% threshold,
   treat-all is a genuinely strong policy and every model is pinned near it, so
   evaluating only over 5-30% would score the model on a band where no clinician
   would ever operate the decision. The curve is therefore computed over
   1-90% and reported over both the SAP band and a prevalence-centred band.

2. **The Charlson-Deyo baseline is reported two ways.** §6.1 asks for NRI
   "over a Charlson-Deyo baseline." Read literally that is a model on CDCC
   alone, which at this endpoint is barely better than chance — an NRI against it
   is large and uninformative, because almost any model reclassifies almost
   everyone. The literal baseline is reported for compliance, and an
   age + sex + CDCC baseline is reported alongside it as the comparison that
   carries meaning.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split

from hn.frame import HN_FEATURE_COLS
from hn.pooled import POOLED_MAX_CATEGORIES
from salivary.config import DCA_THRESHOLD_RANGE, NUMERIC_FEATURES
from salivary.evaluation.comparison import continuous_nri, delong_test
from salivary.evaluation.dca import decision_curve
from salivary.missing.impute import make_preprocessor, prep_xy
from salivary.models.resampling import build_pipeline
from salivary.models.zoo import build_estimator

# SAP §6.1 reads "Charlson-Deyo baseline" literally; the second is the informative
# comparator. Both are reported so the compliance answer and the meaningful answer
# are separable.
BASELINES: dict[str, list[str]] = {
    "charlson_only": ["CDCC"],
    "age_sex_charlson": ["AGE_NUM", "SEX", "CDCC"],
}

# Wide enough to cover a 46.6%-prevalence endpoint. The SAP band is a subset.
THRESHOLDS = np.round(np.arange(0.01, 0.91, 0.01), 2)

# Centred on prevalence: the band where the treat-all policy stops dominating and
# a risk model can actually change a decision.
PREVALENCE_BAND = (0.35, 0.65)


def _fit_predict(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_te: pd.DataFrame,
    columns: list[str],
    model: str,
    seed: int,
    X_cal: pd.DataFrame | None = None,
    y_cal: pd.Series | None = None,
    method: str = "sigmoid",
) -> np.ndarray:
    """Fit one estimator on a column subset and return test probabilities.

    When a calibration slice is supplied the fitted pipeline is wrapped in a
    prefit recalibration — ``method`` picks Platt scaling (``sigmoid``) or
    isotonic regression. This is not optional at a rare endpoint: every
    estimator here is class-weighted, which at 5% prevalence applies weights near
    10x and 0.5x and pushes predicted probabilities roughly three logits above the
    natural scale. Discrimination is unaffected — the ranking is identical — but
    net benefit and any threshold-based decision read the probability itself, so
    an uncalibrated decision curve at that prevalence measures the weighting
    rather than the model.
    """
    numeric = [c for c in columns if c in NUMERIC_FEATURES]
    categorical = [c for c in columns if c not in NUMERIC_FEATURES]
    est = build_estimator(model, y_tr.to_numpy(), seed=seed)
    pipe = build_pipeline(
        make_preprocessor(numeric, categorical, max_categories=POOLED_MAX_CATEGORIES),
        est,
        imbalance="class_weight",
        seed=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X_tr[columns], y_tr)
        if X_cal is None or y_cal is None:
            return pipe.predict_proba(X_te[columns])[:, 1]
        # FrozenEstimator rather than the removed cv="prefit": the pipeline is
        # already fitted on the training slice and must not be refitted on the
        # calibration slice, which would leak it into the model.
        from sklearn.frozen import FrozenEstimator

        cal = CalibratedClassifierCV(FrozenEstimator(pipe), method=method)
        cal.fit(X_cal[columns], y_cal)
        return cal.predict_proba(X_te[columns])[:, 1]


def fit_utility_models(
    frame: pd.DataFrame,
    target: str,
    models: tuple[str, ...] = ("logistic_l2", "xgboost"),
    seed: int = 0,
    test_size: float = 0.20,
    calibrate: bool = False,
    calib_size: float = 0.15,
    calibration_method: str = "sigmoid",
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Fit the full models and both baselines on one shared split.

    Every model in the returned dict is scored on the same test rows, which is
    what makes the DeLong and NRI contrasts paired rather than parallel.

    ``calibrate`` carves a calibration slice out of the training data and applies
    a prefit recalibration to every model. The test set is untouched by that
    split, so calibrated and uncalibrated runs are scored on identical rows and
    remain directly comparable.

    ``calibration_method`` selects Platt scaling (``sigmoid``) or isotonic
    regression. Platt is the default because it is a two-parameter fit and cannot
    do much harm on a small calibration slice; isotonic is nonparametric and
    strictly more flexible, which at 26,000 calibration rows is a real option
    rather than an overfitting risk, so the plan's calibration requirement is
    worth checking under both rather than asserting one.
    """
    X, y = prep_xy(frame, target, HN_FEATURE_COLS)
    X_fit, X_te, y_fit, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    if calibrate:
        X_tr, X_cal, y_tr, y_cal = train_test_split(
            X_fit, y_fit, test_size=calib_size, random_state=seed, stratify=y_fit
        )
    else:
        X_tr, y_tr, X_cal, y_cal = X_fit, y_fit, None, None

    probas: dict[str, np.ndarray] = {}
    for model in models:
        probas[model] = _fit_predict(
            X_tr, y_tr, X_te, HN_FEATURE_COLS, model, seed, X_cal, y_cal,
            method=calibration_method,
        )
    # Baselines are always logistic: they exist to represent "what a clinician
    # already has," and a boosted three-variable model is not that.
    for name, cols in BASELINES.items():
        probas[name] = _fit_predict(
            X_tr, y_tr, X_te, cols, "logistic_l2", seed, X_cal, y_cal,
            method=calibration_method,
        )
    return y_te.to_numpy(), probas


def utility_curves(
    y_true: np.ndarray, probas: dict[str, np.ndarray]
) -> list[dict[str, Any]]:
    """Long-format net benefit for every model, plus treat-all and treat-none.

    Treat-all and treat-none are emitted once rather than per model: they do not
    depend on any model, and duplicating them per series is how a decision curve
    ends up with five identical reference lines.
    """
    rows: list[dict[str, Any]] = []
    first = next(iter(probas))
    ref = decision_curve(y_true, probas[first], THRESHOLDS)
    for _, r in ref.iterrows():
        rows.append({"series": "treat_all", "threshold": float(r["threshold"]),
                     "net_benefit": round(float(r["net_benefit_treat_all"]), 6)})
        rows.append({"series": "treat_none", "threshold": float(r["threshold"]),
                     "net_benefit": 0.0})
    for name, p in probas.items():
        for _, r in decision_curve(y_true, p, THRESHOLDS).iterrows():
            rows.append({"series": name, "threshold": float(r["threshold"]),
                         "net_benefit": round(float(r["net_benefit_model"]), 6)})
    return rows


def utility_summary(
    y_true: np.ndarray, probas: dict[str, np.ndarray]
) -> list[dict[str, Any]]:
    """Per-model verdict over the SAP band and the prevalence-centred band.

    `n_thresholds_beating_both` is the count of thresholds where the model's net
    benefit exceeds treat-all *and* treat-none — the only region where using the
    model changes a decision for the better.
    """
    out: list[dict[str, Any]] = []
    for name, p in probas.items():
        curve = decision_curve(y_true, p, THRESHOLDS)
        row: dict[str, Any] = {"model": name}
        for label, (lo, hi) in {
            "sap_5_30": DCA_THRESHOLD_RANGE,
            "prevalence_35_65": PREVALENCE_BAND,
        }.items():
            band = curve[(curve["threshold"] >= lo) & (curve["threshold"] <= hi)]
            beats = band["benefit_over_best_default"] > 0
            gain = band["benefit_over_best_default"].max()
            row[f"{label}_thresholds"] = int(len(band))
            row[f"{label}_beats_both"] = int(beats.sum())
            row[f"{label}_max_gain_vs_best_default"] = round(float(gain), 6)
        out.append(row)
    return out


def reclassification(
    y_true: np.ndarray,
    probas: dict[str, np.ndarray],
    models: tuple[str, ...],
    n_boot: int = 1000,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Continuous NRI and DeLong for each model against each baseline."""
    rows: list[dict[str, Any]] = []
    for model in models:
        for base in BASELINES:
            nri = continuous_nri(y_true, probas[model], probas[base],
                                 n_boot=n_boot, seed=seed)
            dl = delong_test(y_true, probas[model], probas[base])
            rows.append({
                "model": model,
                "baseline": base,
                "auroc_model": round(float(dl["auc_a"]), 5),
                "auroc_baseline": round(float(dl["auc_b"]), 5),
                "auroc_delta": round(float(dl["auc_a"] - dl["auc_b"]), 5),
                "delong_p": dl.get("p_value"),
                **{f"nri_{k}" if not k.startswith("nri") else k: v
                   for k, v in nri.items()},
            })
    return rows
