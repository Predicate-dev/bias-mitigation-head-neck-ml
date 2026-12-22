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

"""SAP §6.1 calibration: decile curve, Hosmer-Lemeshow, and calibration slope."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from salivary.config import CALIBRATION_BINS, CALIBRATION_SLOPE_BOUNDS


def calibration_table(
    y_true: np.ndarray,
    proba: np.ndarray,
    n_bins: int = CALIBRATION_BINS,
) -> pd.DataFrame:
    """Observed vs predicted risk by predicted-risk decile (SAP §6.1).

    Bins on quantiles of predicted risk rather than fixed-width intervals: with a
    heavily imbalanced outcome most predictions crowd into the low-risk range, and
    fixed-width bins would leave the upper deciles nearly empty.
    """
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)

    # 'ordinal' breaks ties by position, so equal predicted risks spread across
    # bins instead of collapsing whole deciles into one.
    ranks = stats.rankdata(proba, method="ordinal")
    try:
        bins = pd.qcut(ranks, n_bins, labels=False, duplicates="drop")
    except ValueError:
        bins = np.zeros(len(proba), dtype=int)

    df = pd.DataFrame({"y": y_true, "p": proba, "bin": bins})
    out = (
        df.groupby("bin")
        .agg(
            n=("y", "size"),
            n_events=("y", "sum"),
            mean_predicted=("p", "mean"),
            observed=("y", "mean"),
        )
        .reset_index()
    )
    # Wilson interval — appropriate for the small event counts in low-risk deciles.
    z = 1.96
    n, k = out["n"].to_numpy(float), out["n_events"].to_numpy(float)
    phat = np.divide(k, n, out=np.zeros_like(n), where=n > 0)
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    margin = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    out["observed_ci_low"] = np.clip(centre - margin, 0, 1)
    out["observed_ci_high"] = np.clip(centre + margin, 0, 1)
    return out


def hosmer_lemeshow(
    y_true: np.ndarray,
    proba: np.ndarray,
    n_bins: int = CALIBRATION_BINS,
) -> dict[str, Any]:
    """Hosmer-Lemeshow goodness-of-fit test (SAP §6.1 target: p > 0.05).

    Caveat worth carrying into the write-up: HL is highly sensitive to sample
    size. At n in the thousands it rejects on calibration deviations too small to
    matter clinically, so the decile table and calibration slope should be read
    alongside it rather than the p-value alone.
    """
    tab = calibration_table(y_true, proba, n_bins)
    obs = tab["n_events"].to_numpy(float)
    n = tab["n"].to_numpy(float)
    exp = tab["mean_predicted"].to_numpy(float) * n

    denom = exp * (1 - exp / np.maximum(n, 1))
    valid = denom > 1e-9
    chi2 = float(np.sum((obs[valid] - exp[valid]) ** 2 / denom[valid]))
    dof = max(int(valid.sum()) - 2, 1)
    p = float(1 - stats.chi2.cdf(chi2, dof))
    return {
        "chi2": round(chi2, 3),
        "dof": dof,
        "p_value": round(p, 4),
        "well_calibrated": bool(p > 0.05),
        "n_bins_used": int(valid.sum()),
        "note": "HL is sample-size sensitive; read with the decile table and slope.",
    }


def calibration_slope_intercept(y_true: np.ndarray, proba: np.ndarray) -> dict[str, Any]:
    """Calibration slope and intercept from a logistic recalibration.

    Regresses the outcome on the model's log-odds. Slope 1 / intercept 0 is
    perfect; slope < 1 means predictions are too extreme, slope > 1 too
    conservative. SAP §7.2 wants the slope inside 0.8-1.2 within each subgroup.
    """
    y_true = np.asarray(y_true).astype(int)
    proba = np.clip(np.asarray(proba, dtype=float), 1e-6, 1 - 1e-6)
    logit = np.log(proba / (1 - proba))

    if len(np.unique(y_true)) < 2:
        return {"slope": float("nan"), "intercept": float("nan"), "n": int(len(y_true))}

    import statsmodels.api as sm

    try:
        model = sm.Logit(y_true, sm.add_constant(logit, has_constant="add")).fit(disp=0)
        intercept, slope = float(model.params[0]), float(model.params[1])
    except Exception:
        return {"slope": float("nan"), "intercept": float("nan"), "n": int(len(y_true))}

    lo, hi = CALIBRATION_SLOPE_BOUNDS
    return {
        "slope": round(slope, 4),
        "intercept": round(intercept, 4),
        "slope_within_bounds": bool(lo <= slope <= hi),
        "n": int(len(y_true)),
        "n_events": int(y_true.sum()),
    }


def calibration_report(
    y_true: np.ndarray, proba: np.ndarray, n_bins: int = CALIBRATION_BINS
) -> dict[str, Any]:
    """Everything SAP §6.1 asks for on calibration, in one object.

    The overall verdict weighs three signals rather than the Hosmer-Lemeshow
    p-value alone. HL's power grows with n, so at a test set of several thousand it
    rejects on decile deviations of a percentage point or two — deviations with no
    clinical consequence. A model can therefore show slope ~1.00, intercept ~0.00
    and 9 of 10 deciles inside their confidence interval while still "failing" HL.
    Reporting that as miscalibrated would be misleading, so HL is reported in full
    and read alongside the slope and the decile coverage.
    """
    tab = calibration_table(y_true, proba, n_bins)
    hl = hosmer_lemeshow(y_true, proba, n_bins)
    slope = calibration_slope_intercept(y_true, proba)

    inside = (
        (tab["mean_predicted"] >= tab["observed_ci_low"])
        & (tab["mean_predicted"] <= tab["observed_ci_high"])
    )
    n_out = int((~inside).sum())
    max_abs_dev = float((tab["observed"] - tab["mean_predicted"]).abs().max())

    slope_ok = bool(slope.get("slope_within_bounds"))
    coverage_ok = n_out <= max(1, n_bins // 5)
    if slope_ok and coverage_ok:
        verdict = "well calibrated" if hl["well_calibrated"] else (
            "well calibrated in slope and decile coverage; "
            "Hosmer-Lemeshow rejects (large-sample sensitivity)"
        )
    elif slope_ok:
        verdict = "acceptable global calibration but local deviation in some deciles"
    else:
        verdict = "miscalibrated"

    return {
        "hosmer_lemeshow": hl,
        **slope,
        "n_deciles_outside_ci": n_out,
        "n_deciles": int(len(tab)),
        "max_abs_decile_deviation": round(max_abs_dev, 4),
        "verdict": verdict,
        "decile_table": tab.round(4).to_dict(orient="records"),
    }
