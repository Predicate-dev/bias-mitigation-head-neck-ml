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

"""SAP §6.2 interpretability via SHAP.

TreeSHAP for the boosted/forest models, KernelSHAP for logistic regression. SHAP
values are computed in the *encoded* feature space the pipeline produces, then
aggregated back to the original variables — otherwise a 6-level categorical shows
up as six unrelated one-hot columns and the SDoH group total in §7.1 would be
meaningless.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from salivary.config import RANDOM_SEED, SDOH_FEATURES

try:
    import shap

    HAS_SHAP = True
except Exception:  # pragma: no cover
    HAS_SHAP = False

_TREE_MODELS = {
    "xgboost",
    "lightgbm",
    "catboost",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
    "hist_gradient_boosting",
}


def encoded_feature_names(preprocessor: Any) -> list[str]:
    """Feature names out of the fitted ColumnTransformer."""
    try:
        return [str(c) for c in preprocessor.get_feature_names_out()]
    except Exception:
        return []


def map_encoded_to_source(encoded: list[str], source_features: list[str]) -> dict[str, str]:
    """Map each encoded column back to the predictor it came from.

    ColumnTransformer emits ``num__AGE_NUM`` and ``cat__RACE_ETHNICITY_NH White``.
    Matching on the longest source-name prefix avoids mis-assigning variables whose
    names are prefixes of others.
    """
    mapping: dict[str, str] = {}
    ordered = sorted(source_features, key=len, reverse=True)
    for col in encoded:
        stripped = col.split("__", 1)[-1]
        match = next((f for f in ordered if stripped == f or stripped.startswith(f + "_")), None)
        mapping[col] = match or stripped
    return mapping


def compute_shap(
    pipeline: Any,
    X: pd.DataFrame,
    model_name: str,
    max_samples: int = 2000,
    seed: int = RANDOM_SEED,
) -> dict[str, Any] | None:
    """SHAP values for a fitted pipeline, aggregated to source variables.

    Subsamples the explanation set — TreeSHAP is fast but KernelSHAP is not, and
    global importance stabilizes well before the full test set is used.
    """
    if not HAS_SHAP:
        return None

    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]

    rng = np.random.default_rng(seed)
    if len(X) > max_samples:
        # Subsample positions, then keep the resulting index: callers that pair SHAP
        # rows back to patient rows (dependence / interaction plots) must align on
        # this index, not on the first n rows of the original frame.
        X = X.iloc[np.sort(rng.choice(len(X), max_samples, replace=False))]

    X_enc = prep.transform(X)
    if hasattr(X_enc, "toarray"):
        X_enc = X_enc.toarray()
    names = encoded_feature_names(prep) or [f"f{i}" for i in range(X_enc.shape[1])]

    try:
        if model_name in _TREE_MODELS:
            explainer = shap.TreeExplainer(clf)
            values = explainer.shap_values(X_enc)
        else:
            background = shap.kmeans(X_enc, min(50, len(X_enc)))
            explainer = shap.KernelExplainer(
                lambda d: clf.predict_proba(d)[:, 1], background
            )
            values = explainer.shap_values(X_enc[: min(200, len(X_enc))], silent=True)
    except Exception as exc:
        return {"error": str(exc), "model": model_name}

    values = np.asarray(values)
    # Some explainers return (n, features, classes) or a per-class list; take class 1.
    if values.ndim == 3:
        values = values[..., -1] if values.shape[-1] <= 2 else values[..., 1]

    mean_abs = np.abs(values).mean(axis=0)
    per_encoded = dict(zip(names, mean_abs.tolist()))

    # KernelSHAP explains only a truncated prefix of the subsample (it is far slower
    # than TreeSHAP), so shap_values can be shorter than X_enc. Everything returned
    # here is trimmed to the explained rows, otherwise callers that pair SHAP values
    # with feature values or patient rows silently mismatch lengths.
    n = int(values.shape[0])
    return {
        "model": model_name,
        "n_explained": n,
        "encoded_importance": per_encoded,
        "shap_values": values,
        "encoded_names": names,
        "X_encoded": X_enc[:n],
        # Row i of shap_values corresponds to explained_index[i].
        "explained_index": X.index[:n],
    }


def aggregate_importance(
    encoded_importance: dict[str, float],
    source_features: list[str],
) -> dict[str, float]:
    """Sum encoded-column importance back onto the source variables, ranked."""
    mapping = map_encoded_to_source(list(encoded_importance), source_features)
    agg: dict[str, float] = {}
    for col, val in encoded_importance.items():
        agg[mapping[col]] = agg.get(mapping[col], 0.0) + float(val)
    return dict(sorted(agg.items(), key=lambda kv: -kv[1]))


def sdoh_contribution(
    encoded_importance: dict[str, float],
    source_features: list[str],
    sdoh: list[str] | None = None,
) -> dict[str, Any]:
    """SAP §7.1: aggregate SDoH SHAP contribution as a share of the total.

    The direct numeric answer to "how much predictive power comes from structural
    factors" — reported as a share of total mean |SHAP| across all features.
    """
    sdoh = sdoh or SDOH_FEATURES
    agg = aggregate_importance(encoded_importance, source_features)
    total = sum(agg.values())
    if total <= 0:
        return {"error": "zero total SHAP importance"}

    sdoh_total = sum(v for k, v in agg.items() if k in set(sdoh))
    return {
        "sdoh_features": sdoh,
        "sdoh_mean_abs_shap": round(sdoh_total, 6),
        "total_mean_abs_shap": round(total, 6),
        "sdoh_share_of_total": round(sdoh_total / total, 4),
        "per_feature": {k: round(v, 6) for k, v in agg.items()},
    }
