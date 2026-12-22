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

"""SAP §6.1 decision curve analysis.

Net benefit at threshold p_t:

    NB = TP/n - FP/n * (p_t / (1 - p_t))

The weight p_t/(1-p_t) is the exchange rate the threshold implies: a clinician
willing to act at 10% risk is saying one avoided event is worth nine unnecessary
interventions. Net benefit is compared against treat-all and treat-none, which are
the two strategies any model has to beat to be worth using.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from salivary.config import DCA_THRESHOLD_RANGE


def net_benefit(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> float:
    """Net benefit of treating everyone the model scores at or above ``threshold``."""
    y_true = np.asarray(y_true).astype(int)
    n = len(y_true)
    if n == 0 or threshold >= 1.0:
        return 0.0
    pred = np.asarray(proba, dtype=float) >= threshold
    tp = int(np.sum(pred & (y_true == 1)))
    fp = int(np.sum(pred & (y_true == 0)))
    return tp / n - (fp / n) * (threshold / (1 - threshold))


def decision_curve(
    y_true: np.ndarray,
    proba: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Net benefit across thresholds for the model, treat-all, and treat-none."""
    if thresholds is None:
        thresholds = np.arange(0.01, 0.51, 0.01)
    y_true = np.asarray(y_true).astype(int)
    prevalence = float(np.mean(y_true))

    rows = []
    for t in thresholds:
        # Treat-all: every case is positive, so TP/n = prevalence, FP/n = 1 - prevalence.
        nb_all = prevalence - (1 - prevalence) * (t / (1 - t))
        rows.append(
            {
                "threshold": round(float(t), 4),
                "net_benefit_model": round(net_benefit(y_true, proba, float(t)), 6),
                "net_benefit_treat_all": round(float(nb_all), 6),
                "net_benefit_treat_none": 0.0,
            }
        )
    df = pd.DataFrame(rows)
    df["benefit_over_best_default"] = df["net_benefit_model"] - df[
        ["net_benefit_treat_all", "net_benefit_treat_none"]
    ].max(axis=1)
    return df


def dca_summary(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold_range: tuple[float, float] = DCA_THRESHOLD_RANGE,
) -> dict[str, Any]:
    """Whether the model shows positive net benefit over the SAP's 5-30% range."""
    curve = decision_curve(y_true, proba)
    lo, hi = threshold_range
    band = curve[(curve["threshold"] >= lo) & (curve["threshold"] <= hi)]

    return {
        "threshold_range": [lo, hi],
        "positive_net_benefit_throughout": bool((band["benefit_over_best_default"] > 0).all()),
        "share_of_range_with_positive_benefit": round(
            float((band["benefit_over_best_default"] > 0).mean()), 4
        ),
        "max_benefit_over_default": round(float(band["benefit_over_best_default"].max()), 6),
        "threshold_at_max_benefit": float(
            band.loc[band["benefit_over_best_default"].idxmax(), "threshold"]
        )
        if len(band)
        else None,
        "curve": curve.to_dict(orient="records"),
    }
