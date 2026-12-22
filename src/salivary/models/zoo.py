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

"""SAP §5.3 algorithms, plus strong tabular comparators.

Every estimator here is class-imbalance aware by default (``class_weight`` /
``scale_pos_weight``), so the ``class_weight`` arm of SAP §5.2 needs no extra
wiring and the SMOTE arm is a clean swap.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from salivary.config import RANDOM_SEED
from salivary.models.resampling import positive_weight

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:  # pragma: no cover
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier

    HAS_LGBM = True
except Exception:  # pragma: no cover
    HAS_LGBM = False

try:
    from catboost import CatBoostClassifier

    HAS_CATBOOST = True
except Exception:  # pragma: no cover
    HAS_CATBOOST = False


# SAP §5.3 names these five; the rest are added comparators.
SAP_MODELS = ("charlson_only", "logistic_elasticnet", "xgboost", "lightgbm", "random_forest")


def build_estimator(name: str, y_train: np.ndarray, seed: int = RANDOM_SEED, **overrides: Any) -> Any:
    """Return one unfitted estimator by name, sized for the given class balance."""
    spw = positive_weight(y_train)

    if name == "logistic_elasticnet":
        # SAP §5.3: ElasticNet penalty; saga is the only solver supporting it.
        est = LogisticRegression(
            solver="saga",
            penalty="elasticnet",
            l1_ratio=0.5,
            C=0.5,
            max_iter=5000,
            tol=1e-3,
            class_weight="balanced",
            random_state=seed,
        )
    elif name == "logistic_l2":
        est = LogisticRegression(
            solver="lbfgs", C=0.5, max_iter=4000, class_weight="balanced", random_state=seed
        )
    elif name == "random_forest":
        est = RandomForestClassifier(
            n_estimators=500,
            max_depth=14,
            min_samples_leaf=15,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
    elif name == "extra_trees":
        est = ExtraTreesClassifier(
            n_estimators=600,
            max_depth=16,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
    elif name == "hist_gradient_boosting":
        est = HistGradientBoostingClassifier(
            max_depth=6,
            learning_rate=0.05,
            max_iter=400,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            class_weight="balanced",
            random_state=seed,
        )
    elif name == "gradient_boosting":
        est = GradientBoostingClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed
        )
    elif name == "xgboost":
        if not HAS_XGB:
            raise ImportError("xgboost is not installed")
        est = XGBClassifier(
            n_estimators=800,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.7,
            min_child_weight=5,
            reg_lambda=2.0,
            reg_alpha=0.1,
            scale_pos_weight=spw,
            eval_metric="aucpr",  # SAP §5.2(a)
            random_state=seed,
            n_jobs=-1,
        )
    elif name == "lightgbm":
        if not HAS_LGBM:
            raise ImportError("lightgbm is not installed")
        est = LGBMClassifier(
            n_estimators=800,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=2.0,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        )
    elif name == "catboost":
        if not HAS_CATBOOST:
            raise ImportError("catboost is not installed")
        est = CatBoostClassifier(
            iterations=800,
            depth=6,
            learning_rate=0.03,
            l2_leaf_reg=3.0,
            auto_class_weights="Balanced",
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
        )
    elif name == "mlp":
        est = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            alpha=1e-3,
            learning_rate_init=1e-3,
            max_iter=300,
            early_stopping=True,
            random_state=seed,
        )
    elif name == "stacking":
        est = build_stacking(
            y_train, seed=seed, base_params=overrides.pop("base_params", None),
            bases=overrides.pop("bases", None),
        )
    else:
        raise KeyError(f"Unknown model: {name}")

    if overrides:
        est.set_params(**overrides)
    return est


# Diverse by construction: a linear model, two boosters with different splitting
# strategies, and a bagged learner. Stacking gains come from decorrelated errors,
# so near-duplicate boosters (lightgbm + catboost + xgboost) would add cost
# without adding signal.
STACK_BASE = ("logistic_elasticnet", "hist_gradient_boosting", "xgboost", "random_forest")


def build_stacking(
    y_train: np.ndarray,
    seed: int = RANDOM_SEED,
    base_params: dict[str, dict[str, Any]] | None = None,
    bases: tuple[str, ...] | None = None,
) -> Any:
    """Out-of-fold stacking over diverse base learners.

    The meta-learner is a plain, *unweighted* logistic regression on the base
    models' out-of-fold positive-class probabilities. That choice is deliberate:
    the base learners are class-weighted, so their probabilities are inflated, and
    an unweighted meta-learner fitted on out-of-fold scores maps them back onto the
    natural prevalence scale. Stacking therefore arrives already calibrated and
    does not need the CalibratedClassifierCV wrapper the single models use — which
    also avoids multiplying an already expensive fit by another 5.
    """
    from sklearn.ensemble import StackingClassifier

    base_params = base_params or {}
    names = [n for n in (bases or STACK_BASE) if n in set(available_models())]
    estimators = [
        (n, build_estimator(n, y_train, seed=seed, **base_params.get(n, {}))) for n in names
    ]
    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=2000, random_state=seed),
        stack_method="predict_proba",
        cv=5,
        n_jobs=1,  # base learners already thread internally; nesting would thrash
        passthrough=False,
    )


def available_models() -> list[str]:
    """Model names trainable with the currently installed packages."""
    names = [
        "logistic_elasticnet",
        "logistic_l2",
        "random_forest",
        "extra_trees",
        "hist_gradient_boosting",
        "mlp",
    ]
    names.append("xgboost" if HAS_XGB else "gradient_boosting")
    if HAS_LGBM:
        names.append("lightgbm")
    if HAS_CATBOOST:
        names.append("catboost")
    return names


def default_model_set() -> list[str]:
    """SAP §5.3 required models (minus the separately-handled Charlson baseline)."""
    return [m for m in available_models() if m in SAP_MODELS or m == "logistic_l2"]
