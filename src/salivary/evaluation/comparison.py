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

"""SAP §6.1 / §7.1 model-vs-model comparison: DeLong and NRI."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from salivary.config import N_BOOTSTRAP, RANDOM_SEED


def _midrank(x: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged — the building block of the DeLong estimator."""
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n - 1 and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[i : j + 1] = 0.5 * (i + j) + 1
        i = j + 1
    out = np.empty(n, dtype=float)
    out[order] = ranks
    return out


def _structural_components(pos: np.ndarray, neg: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """DeLong's V10/V01 placement values and the AUC they imply."""
    m, n = len(pos), len(neg)
    combined = np.concatenate([pos, neg])
    r_all = _midrank(combined)
    r_pos = _midrank(pos)
    r_neg = _midrank(neg)

    auc = (np.sum(r_all[:m]) - m * (m + 1) / 2) / (m * n)
    v10 = (r_all[:m] - r_pos) / n
    v01 = 1.0 - (r_all[m:] - r_neg) / m
    return float(auc), v10, v01


def delong_test(
    y_true: np.ndarray,
    proba_a: np.ndarray,
    proba_b: np.ndarray,
) -> dict[str, Any]:
    """DeLong's test for two correlated ROC curves on the same cases.

    "Correlated" is the important part: both models scored the same patients, so a
    two-sample test would ignore that shared variance and overstate significance.
    Used for the SAP §7.1 full-vs-clinical-only comparison.
    """
    y_true = np.asarray(y_true).astype(int)
    a = np.asarray(proba_a, dtype=float)
    b = np.asarray(proba_b, dtype=float)

    pos_mask = y_true == 1
    m, n = int(pos_mask.sum()), int((~pos_mask).sum())
    if m == 0 or n == 0:
        return {"error": "test set contains a single class"}

    auc_a, v10_a, v01_a = _structural_components(a[pos_mask], a[~pos_mask])
    auc_b, v10_b, v01_b = _structural_components(b[pos_mask], b[~pos_mask])

    # 2x2 covariance of the two AUCs from their placement values.
    s10 = np.cov(np.vstack([v10_a, v10_b]))
    s01 = np.cov(np.vstack([v01_a, v01_b]))
    s = s10 / m + s01 / n

    var = float(s[0, 0] + s[1, 1] - 2 * s[0, 1])
    diff = auc_a - auc_b
    if var <= 0:
        return {
            "auc_a": round(auc_a, 4),
            "auc_b": round(auc_b, 4),
            "auc_difference": round(diff, 4),
            "p_value": float("nan"),
            "note": "degenerate variance; models may produce identical rankings",
        }

    z = diff / np.sqrt(var)
    p = float(2 * (1 - stats.norm.cdf(abs(z))))
    se = float(np.sqrt(var))
    return {
        "auc_a": round(auc_a, 4),
        "auc_b": round(auc_b, 4),
        "auc_difference": round(diff, 4),
        "std_error": round(se, 5),
        "ci_low": round(diff - 1.96 * se, 4),
        "ci_high": round(diff + 1.96 * se, 4),
        "z": round(float(z), 4),
        "p_value": round(p, 5),
        "significant_at_0.05": bool(p < 0.05),
    }


def continuous_nri(
    y_true: np.ndarray,
    proba_new: np.ndarray,
    proba_old: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Continuous (category-free) NRI versus a baseline model — SAP §6.1.

    NRI = P(up | event) - P(down | event) + P(down | non-event) - P(up | non-event)

    It counts, without needing risk categories, how often the new model moves
    predicted risk in the correct direction. Range is -2 to 2. Reported with a
    bootstrap CI because NRI has no clean closed-form variance and is known to
    reject too readily when treated as if it did.
    """
    y_true = np.asarray(y_true).astype(int)
    new = np.asarray(proba_new, dtype=float)
    old = np.asarray(proba_old, dtype=float)

    def _nri(y: np.ndarray, pn: np.ndarray, po: np.ndarray) -> tuple[float, float, float]:
        ev, nev = y == 1, y == 0
        if ev.sum() == 0 or nev.sum() == 0:
            return float("nan"), float("nan"), float("nan")
        d = pn - po
        nri_events = float(np.mean(d[ev] > 0) - np.mean(d[ev] < 0))
        nri_nonevents = float(np.mean(d[nev] < 0) - np.mean(d[nev] > 0))
        return nri_events + nri_nonevents, nri_events, nri_nonevents

    point, ev_part, nonev_part = _nri(y_true, new, old)

    rng = np.random.default_rng(seed)
    n = len(y_true)
    draws: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        val, _, _ = _nri(y_true[idx], new[idx], old[idx])
        if np.isfinite(val):
            draws.append(val)

    if not draws:
        return {"nri": round(point, 4), "ci_low": float("nan"), "ci_high": float("nan")}

    lo, hi = np.percentile(draws, [2.5, 97.5])
    # Two-sided bootstrap p: how much of the distribution sits on the other side of 0.
    p = 2 * min(float(np.mean(np.array(draws) <= 0)), float(np.mean(np.array(draws) >= 0)))
    return {
        "nri": round(point, 4),
        "nri_events": round(ev_part, 4),
        "nri_nonevents": round(nonev_part, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "p_value": round(min(p, 1.0), 4),
        "significant_at_0.05": bool(lo > 0 or hi < 0),
        "n_boot": len(draws),
    }


def bootstrap_metric_difference(
    y_true: np.ndarray,
    proba_a: np.ndarray,
    proba_b: np.ndarray,
    metric: str = "auprc",
    n_boot: int = N_BOOTSTRAP,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Paired bootstrap CI for a metric difference (SAP §7.1 uses this for AUPRC).

    AUPRC has no DeLong analogue, so the SAP asks for a bootstrap CI instead. Both
    models are scored on the *same* resampled indices to preserve their pairing.
    """
    from salivary.evaluation.metrics import _SCORERS

    scorer = _SCORERS[metric]
    y_true = np.asarray(y_true).astype(int)
    a = np.asarray(proba_a, dtype=float)
    b = np.asarray(proba_b, dtype=float)

    point = scorer(y_true, a) - scorer(y_true, b)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    draws: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        try:
            draws.append(scorer(yt, a[idx]) - scorer(yt, b[idx]))
        except ValueError:
            continue

    if not draws:
        return {"metric": metric, "difference": round(point, 4)}

    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {
        "metric": metric,
        "difference": round(float(point), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "significant_at_0.05": bool(lo > 0 or hi < 0),
        "n_boot": len(draws),
    }
