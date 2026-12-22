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

"""SAP §7.2 subgroup fairness audit.

Computed on the held-out test set only. The SAP is explicit that underpowered
subgroups are reported as underpowered and interpreted with caution — never
suppressed — so every metric here carries its own ``adequately_powered`` flag and
nothing is silently dropped.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from salivary.config import (
    FAIRNESS_GAP_FLAG,
    FAIRNESS_MIN_POSITIVES,
    FAIRNESS_SUBGROUPS,
    TARGET_SPECIFICITY,
)
from salivary.evaluation.calibration import calibration_slope_intercept
from salivary.evaluation.metrics import classification_metrics, threshold_at_specificity


def confusion_rates(y_true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """TPR, FPR, PPV and their counts for one subgroup at a fixed threshold."""
    y_true = np.asarray(y_true).astype(int)
    pred = np.asarray(pred).astype(int)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    return {
        "tpr": round(tp / max(tp + fn, 1), 4),
        "fpr": round(fp / max(fp + tn, 1), 4),
        "ppv": round(tp / max(tp + fp, 1), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def subgroup_audit(
    y_true: np.ndarray,
    proba: np.ndarray,
    groups: pd.Series,
    variable: str,
    threshold: float | None = None,
    min_positives: int = FAIRNESS_MIN_POSITIVES,
) -> dict[str, Any]:
    """Per-level AUROC, calibration, and equalized-odds / PPV-parity gaps.

    One threshold is applied across every level — chosen globally at 90%
    specificity to match the SAP §6.1 operating point. Using a per-subgroup
    threshold would define the disparity away, since equalized odds is precisely
    the question of what happens when one rule is applied to everyone.
    """
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    groups = pd.Series(groups).astype("string").fillna("UNKNOWN").to_numpy()

    if threshold is None:
        threshold = threshold_at_specificity(y_true, proba, TARGET_SPECIFICITY)
    pred = (proba >= threshold).astype(int)

    levels: dict[str, Any] = {}
    for lvl in pd.unique(groups):
        m = groups == lvl
        n_pos = int(y_true[m].sum())
        entry: dict[str, Any] = {
            "n": int(m.sum()),
            "n_positives": n_pos,
            "adequately_powered": bool(n_pos >= min_positives),
        }
        if len(np.unique(y_true[m])) > 1:
            metrics = classification_metrics(y_true[m], proba[m])
            entry["auroc"] = metrics["auroc"]
            entry["auprc"] = metrics["auprc"]
            entry["brier"] = metrics["brier"]
            entry["event_rate"] = metrics["event_rate"]
            entry["calibration"] = calibration_slope_intercept(y_true[m], proba[m])
        entry.update(confusion_rates(y_true[m], pred[m]))
        levels[str(lvl)] = entry

    # Gaps are measured across adequately-powered levels only; a level with 3
    # positives can produce a 1.0 TPR gap that means nothing.
    powered = {k: v for k, v in levels.items() if v["adequately_powered"] and "auroc" in v}

    def gap(key: str) -> dict[str, Any]:
        vals = {k: v[key] for k, v in powered.items() if key in v}
        if len(vals) < 2:
            return {"gap": None, "note": "fewer than 2 adequately-powered levels"}
        hi_k = max(vals, key=lambda k: vals[k])
        lo_k = min(vals, key=lambda k: vals[k])
        g = vals[hi_k] - vals[lo_k]
        return {
            "gap": round(float(g), 4),
            "max_level": hi_k,
            "max_value": vals[hi_k],
            "min_level": lo_k,
            "min_value": vals[lo_k],
            "flagged": bool(g > FAIRNESS_GAP_FLAG),
        }

    slopes = {
        k: v["calibration"]["slope"]
        for k, v in powered.items()
        if "calibration" in v and np.isfinite(v["calibration"].get("slope", np.nan))
    }

    return {
        "variable": variable,
        "threshold": round(float(threshold), 4),
        "threshold_rule": f"global threshold at {TARGET_SPECIFICITY:.0%} specificity",
        "levels": levels,
        "n_levels": len(levels),
        "n_levels_powered": len(powered),
        "underpowered_levels": [k for k, v in levels.items() if not v["adequately_powered"]],
        "auroc_gap": gap("auroc"),
        # SAP §7.2 "equalized odds gap" — the larger of the TPR and FPR disparities.
        "equalized_odds": {
            "tpr_gap": gap("tpr"),
            "fpr_gap": gap("fpr"),
        },
        "positive_predictive_parity": gap("ppv"),
        "calibration_slopes": slopes,
        "all_slopes_within_bounds": bool(
            slopes and all(0.8 <= s <= 1.2 for s in slopes.values())
        ),
    }


def fairness_report(
    y_true: np.ndarray,
    proba: np.ndarray,
    test_frame: pd.DataFrame,
    subgroups: list[str] | None = None,
) -> dict[str, Any]:
    """Run the audit across every equity-relevant subgroup (SAP §7.2)."""
    subgroups = subgroups or FAIRNESS_SUBGROUPS
    threshold = threshold_at_specificity(y_true, proba, TARGET_SPECIFICITY)

    report: dict[str, Any] = {"threshold": round(float(threshold), 4), "subgroups": {}}
    flagged: list[str] = []
    for var in subgroups:
        if var not in test_frame.columns:
            continue
        audit = subgroup_audit(y_true, proba, test_frame[var], var, threshold=threshold)
        report["subgroups"][var] = audit
        if audit["equalized_odds"]["tpr_gap"].get("flagged"):
            flagged.append(f"{var}: TPR gap {audit['equalized_odds']['tpr_gap']['gap']}")
        if audit["positive_predictive_parity"].get("flagged"):
            flagged.append(f"{var}: PPV gap {audit['positive_predictive_parity']['gap']}")

    total = sum(a["n_levels"] for a in report["subgroups"].values())
    powered = sum(a["n_levels_powered"] for a in report["subgroups"].values())
    report["flagged_disparities"] = flagged
    report["n_levels_total"] = total
    report["n_levels_powered"] = powered
    # SAP §7.2 fallback: if most subgroups are underpowered the audit is
    # exploratory and the equity claim rests on the §7.1 ablation.
    report["audit_is_exploratory"] = bool(total and powered / total < 0.5)
    return report
