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

"""SAP §5.2 class-imbalance strategies.

The plan asks for SMOTE applied *within each CV fold, training folds only*, and
compared against class-weighted loss. That "training folds only" clause is the
whole game: oversampling before the split leaks synthetic neighbours of test
positives into training and inflates every downstream metric. Using imblearn's
Pipeline (not sklearn's) is what enforces it — imblearn samplers are skipped
automatically at ``transform``/``predict`` time, so the test fold is never resampled.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from salivary.config import RANDOM_SEED

try:
    from imblearn.over_sampling import SMOTE, SMOTENC
    from imblearn.pipeline import Pipeline as ImbPipeline

    HAS_IMBLEARN = True
except Exception:  # pragma: no cover
    HAS_IMBLEARN = False
    ImbPipeline = None  # type: ignore
    SMOTE = SMOTENC = None  # type: ignore


def positive_weight(y: np.ndarray) -> float:
    """neg/pos ratio for scale_pos_weight-style parameters."""
    pos = max(int(np.sum(np.asarray(y) == 1)), 1)
    neg = max(int(np.sum(np.asarray(y) == 0)), 1)
    return neg / pos


def make_smote(seed: int = RANDOM_SEED, k_neighbors: int = 5) -> Any:
    """SMOTE over the one-hot encoded feature block.

    Placed after the preprocessor in the pipeline, so it interpolates in the
    encoded numeric space. That is the standard construction, though it does mean
    synthetic rows can carry fractional one-hot values — which is one reason the
    SAP asks for the class-weight comparison rather than trusting SMOTE alone.
    """
    if not HAS_IMBLEARN:
        raise ImportError("imbalanced-learn is required for the SMOTE arm")
    return SMOTE(random_state=seed, k_neighbors=k_neighbors)


def build_pipeline(
    preprocessor: Any,
    estimator: Any,
    imbalance: str = "class_weight",
    seed: int = RANDOM_SEED,
) -> Any:
    """Assemble preprocessing -> (optional SMOTE) -> classifier.

    ``imbalance='class_weight'`` relies on the estimator's own weighting (set in
    :mod:`salivary.models.zoo`); ``imbalance='smote'`` inserts the sampler between
    preprocessing and the classifier so it fits on training folds only.
    """
    if imbalance == "smote":
        if not HAS_IMBLEARN:
            raise ImportError("imbalanced-learn is required for imbalance='smote'")
        return ImbPipeline(
            [("prep", preprocessor), ("smote", make_smote(seed)), ("clf", estimator)]
        )

    from sklearn.pipeline import Pipeline

    return Pipeline([("prep", preprocessor), ("clf", estimator)])


IMBALANCE_STRATEGIES = ("class_weight", "smote")
