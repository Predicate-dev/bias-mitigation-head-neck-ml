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

"""SAP §6.1 discrimination metrics and bootstrap confidence intervals."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from salivary.config import N_BOOTSTRAP, RANDOM_SEED, TARGET_SPECIFICITY


def best_f1_threshold(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    """Threshold maximizing F1 on the PR curve."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    if len(thresholds) == 0:
        return 0.5, float(f1_score(y_true, proba >= 0.5, zero_division=0))
    denom = np.maximum(precision[:-1] + recall[:-1], 1e-12)
    f1s = 2 * precision[:-1] * recall[:-1] / denom
    i = int(np.nanargmax(f1s))
    return float(thresholds[i]), float(f1s[i])


def sensitivity_at_specificity(
    y_true: np.ndarray, proba: np.ndarray, target_spec: float = TARGET_SPECIFICITY
) -> float:
    """SAP §6.1: sensitivity at a fixed specificity (default 90%).

    Read off the ROC curve rather than by scanning thresholds, so ties in the
    predicted probabilities are handled the same way AUROC handles them.
    """
    fpr, tpr, _ = roc_curve(y_true, proba)
    spec = 1.0 - fpr
    ok = spec >= target_spec
    if not ok.any():
        return 0.0
    return float(np.max(tpr[ok]))


def threshold_at_specificity(
    y_true: np.ndarray, proba: np.ndarray, target_spec: float = TARGET_SPECIFICITY
) -> float:
    """The decision threshold achieving a target specificity."""
    fpr, _, thr = roc_curve(y_true, proba)
    spec = 1.0 - fpr
    ok = spec >= target_spec
    if not ok.any():
        return 1.0
    return float(thr[ok][-1])


def classification_metrics(
    y_true: np.ndarray, proba: np.ndarray, prefix: str = ""
) -> dict[str, Any]:
    """AUROC, AUPRC, Brier, F1, and sensitivity at 90% specificity."""
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    base = {
        f"{prefix}event_rate": round(float(np.mean(y_true)), 4),
        f"{prefix}n": int(len(y_true)),
        f"{prefix}n_events": int(y_true.sum()),
    }
    if len(np.unique(y_true)) < 2:
        return {
            f"{prefix}auroc": float("nan"),
            f"{prefix}auprc": float("nan"),
            f"{prefix}brier": float(brier_score_loss(y_true, proba)),
            **base,
        }

    thr, f1_best = best_f1_threshold(y_true, proba)
    pred = (proba >= thr).astype(int)
    return {
        f"{prefix}auroc": round(float(roc_auc_score(y_true, proba)), 4),
        f"{prefix}auprc": round(float(average_precision_score(y_true, proba)), 4),
        f"{prefix}auprc_over_prevalence": round(
            float(average_precision_score(y_true, proba)) / max(float(np.mean(y_true)), 1e-9), 3
        ),
        f"{prefix}brier": round(float(brier_score_loss(y_true, proba)), 4),
        f"{prefix}f1_at_0.5": round(float(f1_score(y_true, proba >= 0.5, zero_division=0)), 4),
        f"{prefix}f1_best": round(f1_best, 4),
        f"{prefix}f1_threshold": round(thr, 4),
        f"{prefix}precision_at_best_f1": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        f"{prefix}recall_at_best_f1": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        f"{prefix}sens_at_90_spec": round(sensitivity_at_specificity(y_true, proba), 4),
        **base,
    }


_SCORERS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "auroc": lambda y, p: float(roc_auc_score(y, p)),
    "auprc": lambda y, p: float(average_precision_score(y, p)),
    "brier": lambda y, p: float(brier_score_loss(y, p)),
    "sens_at_90_spec": sensitivity_at_specificity,
}


def bootstrap_ci(
    y_true: np.ndarray,
    proba: np.ndarray,
    metric: str = "auprc",
    n_boot: int = N_BOOTSTRAP,
    seed: int = RANDOM_SEED,
    alpha: float = 0.05,
) -> dict[str, float]:
    """SAP §6.1: point estimate with a percentile bootstrap CI over test resamples.

    Resamples cases, not predictions, so the interval reflects sampling
    variability in the test set itself. Draws where the resample happens to
    contain a single class are skipped rather than scored as 0.
    """
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    scorer = _SCORERS[metric]
    rng = np.random.default_rng(seed)
    n = len(y_true)

    point = scorer(y_true, proba) if len(np.unique(y_true)) > 1 else float("nan")
    scores: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        try:
            scores.append(scorer(yt, proba[idx]))
        except ValueError:
            continue

    if not scores:
        return {"estimate": round(point, 4), "ci_low": float("nan"), "ci_high": float("nan"), "n_boot": 0}

    lo, hi = np.percentile(scores, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "estimate": round(point, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "n_boot": len(scores),
    }


def metrics_with_ci(
    y_true: np.ndarray,
    proba: np.ndarray,
    metrics: tuple[str, ...] = ("auroc", "auprc", "brier", "sens_at_90_spec"),
    n_boot: int = N_BOOTSTRAP,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Point estimates plus 95% bootstrap CIs for the headline §6.1 metrics."""
    out = classification_metrics(y_true, proba)
    out["ci"] = {m: bootstrap_ci(y_true, proba, m, n_boot=n_boot, seed=seed) for m in metrics}
    return out
