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

"""The head and neck model-class experiment.

One row per (cohort x model x seed) fit. The quantity of interest is not any single
AUPRC but

    delta = AUPRC(best nonlinear) - AUPRC(regularized logistic)

measured in cells that vary systematically in the two things that could produce a
nonlinear advantage: **heterogeneity** (how many biologically distinct histologies
are pooled) and **sample size**. Those two axes push in opposite directions and are
confounded in the naive "add rare histologies and see" design, so every heterogeneity
contrast here is run at matched n.

Also measured per cell:

    interaction_budget = AUPRC(unrestricted XGBoost) - AUPRC(XGBoost, max_depth=1)

Depth-1 trees are stumps, so the depth-1 model is strictly additive. The difference
is a direct measurement of how much interaction structure the feature set contains —
the quantity the registry-abstraction thesis predicts is near zero.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from hn.frame import HN_FEATURE_COLS
from hn.sites import NON_SQUAMOUS_CODES, SCC_CORE_CODES, SQUAMOUS_CODES, TOP15_CODES
from salivary.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RANDOM_SEED
from salivary.evaluation.metrics import classification_metrics
from salivary.missing.impute import make_preprocessor, prep_xy
from salivary.models.resampling import build_pipeline
from salivary.models.zoo import build_estimator

# (label, zoo name, param overrides). "logistic_l2" is the linear reference;
# elasticnet/SAGA is deliberately absent — at this sample size it does not converge
# in reasonable time and L2/lbfgs is the same model class.
MODELS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("logistic_l2", "logistic_l2", {}),
    ("xgboost", "xgboost", {}),
    ("xgboost_depth1", "xgboost", {"max_depth": 1}),
    ("mlp", "mlp", {}),
    ("random_forest", "random_forest", {}),
)

NONLINEAR = ("xgboost", "mlp", "random_forest")
LINEAR = "logistic_l2"


@dataclass
class Cohort:
    """One analytic cell: a row subset, plus the descriptors the meta-analysis needs."""

    name: str
    frame: pd.DataFrame
    arm: str  # heterogeneity arm: pooled15 / scc_core / squamous / non_squamous / single
    n_histologies: int
    target_n: int | None = None
    seed: int = RANDOM_SEED
    meta: dict[str, Any] = field(default_factory=dict)


def histology_entropy(hist: pd.Series) -> float:
    """Shannon entropy (nats) of the histology mix — the heterogeneity measure."""
    p = hist.value_counts(normalize=True)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def subsample(df: pd.DataFrame, n: int, target: str, seed: int) -> pd.DataFrame:
    """Draw n rows, stratified on the outcome so prevalence is held fixed.

    Prevalence has to be preserved: AUPRC's floor *is* the prevalence, so an
    unstratified draw would confound sample size with the metric's own baseline.
    """
    y = pd.to_numeric(df[target], errors="coerce")
    df = df.loc[y.notna()]
    y = y.loc[df.index]
    if n >= len(df):
        return df
    rng = np.random.default_rng(seed)
    frac = n / len(df)
    parts = []
    for _, idx in df.groupby(y).groups.items():
        idx = np.asarray(idx)
        take = int(round(len(idx) * frac))
        parts.append(rng.choice(idx, size=min(take, len(idx)), replace=False))
    return df.loc[np.concatenate(parts)]


def fit_cell(
    cohort: Cohort,
    target: str,
    feature_cols: list[str] = HN_FEATURE_COLS,
    test_size: float = 0.20,
) -> list[dict[str, Any]]:
    """Fit every model family on one cohort and return one result row each."""
    from sklearn.model_selection import train_test_split

    X, y = prep_xy(cohort.frame, target, feature_cols)
    if y.sum() < 25 or (len(y) - y.sum()) < 25:
        return []

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=cohort.seed, stratify=y
    )

    numeric = [c for c in feature_cols if c in NUMERIC_FEATURES]
    categorical = [c for c in feature_cols if c not in NUMERIC_FEATURES]

    # Encoded width is a cohort descriptor (it drives events-per-parameter), and it
    # is cohort-specific: a single-histology cell has fewer live category levels.
    prep = make_preprocessor(numeric, categorical)
    prep.fit(X_tr)
    n_encoded = int(prep.transform(X_tr.head(1)).shape[1])

    base = {
        "cohort": cohort.name,
        "arm": cohort.arm,
        "target": target,
        "seed": cohort.seed,
        "n_histologies": cohort.n_histologies,
        "target_n": cohort.target_n,
        "n": int(len(y)),
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "n_events": int(y.sum()),
        "prevalence": round(float(y.mean()), 4),
        "n_encoded_cols": n_encoded,
        "epv": round(float(y_tr.sum()) / n_encoded, 2),
        # Fixed schema. Cells differ in which meta keys they carry (single-histology
        # cells add a label and family), and splatting the dict would append columns
        # mid-row, so results appended to one CSV would no longer line up.
        "hist_entropy": round(cohort.meta.get("hist_entropy", 0.0), 4),
        "n_sites": cohort.meta.get("n_sites", 0),
        "pct_squamous": cohort.meta.get("pct_squamous"),
        "histology_label": cohort.meta.get("histology_label"),
        "histology_family": cohort.meta.get("histology_family"),
    }

    rows: list[dict[str, Any]] = []
    for label, zoo_name, overrides in MODELS:
        t0 = time.time()
        try:
            est = build_estimator(
                zoo_name, y_tr.to_numpy(), seed=cohort.seed, **overrides
            )
            pipe = build_pipeline(
                make_preprocessor(numeric, categorical),
                est,
                imbalance="class_weight",
                seed=cohort.seed,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(X_tr, y_tr)
                proba = pipe.predict_proba(X_te)[:, 1]
            metrics = classification_metrics(y_te.to_numpy(), proba)
            rows.append(
                {
                    **base,
                    "model": label,
                    "auprc": round(float(metrics["auprc"]), 5),
                    "auroc": round(float(metrics["auroc"]), 5),
                    "brier": round(float(metrics["brier"]), 5),
                    "sens_at_90spec": round(
                        float(metrics.get("sens_at_90_spec", np.nan)), 5
                    ),
                    "fit_seconds": round(time.time() - t0, 1),
                    "error": None,
                }
            )
        except Exception as exc:  # a failed family must not kill the grid
            rows.append({**base, "model": label, "error": f"{type(exc).__name__}: {exc}"})
        print(
            f"    {label:<16} "
            + (
                f"AUPRC {rows[-1].get('auprc')}  AUROC {rows[-1].get('auroc')}  "
                f"({rows[-1].get('fit_seconds')}s)"
                if rows[-1].get("error") is None
                else f"FAILED {rows[-1]['error'][:60]}"
            )
        )
    return rows


# --------------------------------------------------------------------------
# Cohort construction
# --------------------------------------------------------------------------

ARM_CODES = {
    "pooled15": TOP15_CODES,
    "squamous": SQUAMOUS_CODES,
    "non_squamous": NON_SQUAMOUS_CODES,
    "scc_core": SCC_CORE_CODES,
}


def make_cohort(
    frame: pd.DataFrame,
    arm: str,
    target: str,
    codes: set[str] | frozenset[str] | None = None,
    n: int | None = None,
    seed: int = RANDOM_SEED,
    name: str | None = None,
) -> Cohort:
    codes = codes if codes is not None else ARM_CODES[arm]
    sub = frame.loc[frame["HISTOLOGY"].isin(codes)]
    if n is not None:
        sub = subsample(sub, n, target, seed)
    label = name or (f"{arm}_n{n}" if n else f"{arm}_full")
    return Cohort(
        name=label,
        frame=sub,
        arm=arm,
        n_histologies=int(sub["HISTOLOGY"].nunique()),
        target_n=n,
        seed=seed,
        meta={
            "hist_entropy": histology_entropy(sub["HISTOLOGY"]),
            "n_sites": int(sub["SITE_GROUP_HN"].nunique()),
            "pct_squamous": round(float(sub["HISTOLOGY"].isin(SQUAMOUS_CODES).mean()), 4),
        },
    )
