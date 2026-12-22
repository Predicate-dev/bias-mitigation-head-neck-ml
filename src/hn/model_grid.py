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

"""Per-histology learning curves with paired model comparison.

The earlier experiment asked whether *pooling* histologies creates a nonlinear
advantage. This one asks the complementary question: **within** a histology, does the
choice of learner matter, and is whatever difference exists explained by the histology
itself or just by how many cases it has?

Two design points make the comparison paired rather than parallel:

1. Every model in a cell is fitted on the *same* train/test split, so the difference
   between two models is measured on identical patients. Comparing AUPRCs from
   independent splits would confound the model contrast with split noise, which at the
   effect sizes involved here (~0.01 AUPRC) is the larger of the two.
2. Predicted probabilities are retained inside the cell so the bootstrap resamples the
   *same* test rows for every model. An unpaired bootstrap would inflate the CI on the
   difference by roughly the sum of the two individual CIs, when the quantity of
   interest is far better determined than either.

`xgboost_depth1` is fitted as a mechanism probe, not a competitor: depth-1 trees are
stumps, so XGBoost minus XGBoost-depth-1 measures how much interaction structure the
cell contains.
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from hn.frame import HN_FEATURE_COLS
from salivary.config import NUMERIC_FEATURES
from salivary.missing.impute import make_preprocessor, prep_xy
from salivary.models.resampling import build_pipeline
from salivary.models.zoo import build_estimator

# The four families under comparison, plus the interaction probe.
COMPETITORS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("logistic_l2", "logistic_l2", {}),
    ("logistic_elasticnet", "logistic_elasticnet", {}),
    ("xgboost", "xgboost", {}),
    ("mlp", "mlp", {}),
)
PROBE = ("xgboost_depth1", "xgboost", {"max_depth": 1})
ALL_MODELS = COMPETITORS + (PROBE,)

REFERENCE = "logistic_l2"


def size_ladder(n_available: int, sizes: tuple[int, ...]) -> list[int | None]:
    """Sizes this cohort can support, plus None meaning 'use everything'.

    A requested size is only used when it leaves real headroom (<= 80% of what is
    available); otherwise it would duplicate the full-n cell under a different label.
    """
    ladder: list[int | None] = [s for s in sizes if s <= 0.8 * n_available]
    ladder.append(None)
    return ladder


def fit_grid_cell(
    frame: pd.DataFrame,
    target: str,
    seed: int,
    feature_cols: list[str] = HN_FEATURE_COLS,
    test_size: float = 0.20,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], np.ndarray]:
    """Fit every family on one split. Returns (rows, probabilities, y_test)."""
    X, y = prep_xy(frame, target, feature_cols)
    if y.sum() < 30 or (len(y) - y.sum()) < 30:
        return [], {}, np.array([])

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    numeric = [c for c in feature_cols if c in NUMERIC_FEATURES]
    categorical = [c for c in feature_cols if c not in NUMERIC_FEATURES]

    prep = make_preprocessor(numeric, categorical)
    prep.fit(X_tr)
    n_encoded = int(prep.transform(X_tr.head(1)).shape[1])

    rows: list[dict[str, Any]] = []
    probas: dict[str, np.ndarray] = {}

    for label, zoo_name, overrides in ALL_MODELS:
        t0 = time.time()
        try:
            est = build_estimator(zoo_name, y_tr.to_numpy(), seed=seed, **overrides)
            pipe = build_pipeline(
                make_preprocessor(numeric, categorical), est,
                imbalance="class_weight", seed=seed,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(X_tr, y_tr)
                p = pipe.predict_proba(X_te)[:, 1]
            probas[label] = p
            rows.append({
                "model": label,
                "auprc": float(average_precision_score(y_te, p)),
                "auroc": float(roc_auc_score(y_te, p)),
                "n_train": int(len(y_tr)),
                "n_test": int(len(y_te)),
                "n_events_train": int(y_tr.sum()),
                "prevalence": float(y.mean()),
                "n_encoded_cols": n_encoded,
                "epv": float(y_tr.sum()) / n_encoded,
                "fit_seconds": round(time.time() - t0, 2),
                "error": None,
            })
        except Exception as exc:
            rows.append({"model": label, "error": f"{type(exc).__name__}: {exc}"})

    # Paired within-split deltas against the linear reference. Same rows, same split,
    # so this subtraction is the model contrast and nothing else.
    if REFERENCE in probas:
        ref = next(r for r in rows if r["model"] == REFERENCE)
        for r in rows:
            if r.get("error") is None:
                r["delta_vs_ref"] = round(r["auprc"] - ref["auprc"], 6)
                r["delta_auroc_vs_ref"] = round(r["auroc"] - ref["auroc"], 6)
    return rows, probas, y_te.to_numpy()


def paired_bootstrap(
    y_true: np.ndarray,
    probas: dict[str, np.ndarray],
    reference: str = REFERENCE,
    n_boot: int = 500,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Bootstrap CIs for each model's AUPRC advantage over the reference.

    Every model is scored on the *same* resampled indices, so the resampling noise
    common to all models cancels in the difference. Returns one record per model with
    the CI on the difference and a two-sided bootstrap p-value.
    """
    rng = np.random.default_rng(seed)
    names = [m for m in probas if m != reference]
    if reference not in probas or not names:
        return []

    diffs: dict[str, list[float]] = {m: [] for m in names}
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y_true[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        ref_ap = average_precision_score(yb, probas[reference][idx])
        for m in names:
            diffs[m].append(average_precision_score(yb, probas[m][idx]) - ref_ap)

    out = []
    for m, d in diffs.items():
        arr = np.asarray(d)
        if not len(arr):
            continue
        # Two-sided bootstrap p: how often the difference lands on the far side of
        # zero, doubled. Bounded below by 1/n_boot — the resolution of the resample.
        share_le0 = float((arr <= 0).mean())
        p = min(1.0, 2 * min(share_le0, 1 - share_le0))
        out.append({
            "model": m,
            "delta_mean": round(float(arr.mean()), 6),
            "delta_lo95": round(float(np.percentile(arr, 2.5)), 6),
            "delta_hi95": round(float(np.percentile(arr, 97.5)), 6),
            "boot_p": round(p, 4),
            "significant": bool(np.percentile(arr, 2.5) > 0 or np.percentile(arr, 97.5) < 0),
            "n_boot": int(len(arr)),
        })
    return out
