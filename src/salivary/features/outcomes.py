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

"""SAP §2 outcome construction and composite missingness rules."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from salivary.config import (
    LOS_INVALID_MIN,
    LOS_SENSITIVITY_THRESHOLDS,
    LOS_THRESHOLD_DAYS,
    MISSING_CODES,
)

COMPONENT_COLS = ["OUT_MORT_30", "OUT_MORT_90", "OUT_READMIT_UNPLANNED", "OUT_HIGH_LOS"]
CORE_COLS = ["OUT_MORT_30", "OUT_MORT_90", "OUT_READMIT_UNPLANNED"]


def _missing_mask(s: pd.Series) -> pd.Series:
    v = s.astype("string").str.strip().str.upper()
    return v.isin(MISSING_CODES) | v.isna()


def _binary_event(raw: pd.Series, positive: set[str]) -> pd.Series:
    """0/1 with NA where the registry code means unknown."""
    s = raw.astype("string").str.strip()
    event = s.isin(positive).astype("Int64")
    return event.mask(_missing_mask(s), pd.NA)


def length_of_stay_days(raw: pd.Series) -> pd.Series:
    """Surgical LOS in days, with NCDB unknown sentinels (8888/9999) removed."""
    los = pd.to_numeric(raw.replace("", pd.NA), errors="coerce")
    return los.mask(los >= LOS_INVALID_MIN)


def extended_los(los: pd.Series, threshold_days: int = LOS_THRESHOLD_DAYS) -> pd.Series:
    """SAP §2.1 extended-LOS component.

    The SAP text is truncated mid-definition and never states a threshold; the
    investigator-confirmed primary cutoff lives in ``config.LOS_THRESHOLD_DAYS``
    (>=3 days). This function is threshold-parameterized so §8's sensitivity arms
    can re-derive the composite without touching the pipeline.
    """
    out = pd.Series(pd.NA, index=los.index, dtype="Int64")
    return out.mask(los.notna(), (los >= threshold_days).astype("Int64"))


def _compose(components: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """SAP §2.2 composite rules.

    Any component == 1              -> 1
    All components known and 0      -> 0
    Any component missing, none 1   -> excluded from the primary analysis

    The asymmetry is deliberate: one confirmed event settles the composite
    regardless of what else is unknown, but a clean zero requires every component
    to be observed. Returns ``(y, analytic_mask)``.
    """
    any_pos = (components == 1).any(axis=1)
    all_known_zero = components.notna().all(axis=1) & (components == 0).all(axis=1)
    excluded = components.isna().any(axis=1) & ~any_pos

    y = pd.Series(pd.NA, index=components.index, dtype="Int64")
    y = y.mask(any_pos, 1)
    y = y.mask(all_known_zero, 0)
    return y, (~excluded).astype(int)


def build_outcomes(
    df: pd.DataFrame, los_threshold: int = LOS_THRESHOLD_DAYS
) -> pd.DataFrame:
    """Attach the four components, both composites, and the OS endpoint."""
    out = df.copy()

    out["OUT_MORT_30"] = _binary_event(out["PUF_30_DAY_MORT_CD"], {"1"})
    out["OUT_MORT_90"] = _binary_event(out["PUF_90_DAY_MORT_CD"], {"1"})

    # SAP §2.1: 1 = unplanned and 3 = both planned and unplanned are events;
    # 2 = planned readmission is explicitly not an event; 9 is missing.
    readm = out["READM_HOSP_30_DAYS"].astype("string").str.strip()
    readmit = pd.Series(pd.NA, index=out.index, dtype="Int64")
    readmit = readmit.mask(readm.isin(["1", "3"]), 1)
    readmit = readmit.mask(readm.isin(["0", "2"]), 0)
    out["OUT_READMIT_UNPLANNED"] = readmit

    los = length_of_stay_days(out["SURG_DISCHARGE_DAYS"])
    out["LOS_DAYS"] = los
    out["LOS_THRESHOLD"] = los_threshold
    out["OUT_HIGH_LOS"] = extended_los(los, los_threshold)

    y_full, analytic_full = _compose(out[COMPONENT_COLS])
    y_core, analytic_core = _compose(out[CORE_COLS])

    out["Y_COMPOSITE_MORBIDITY"] = y_full
    out["ANALYTIC_PRIMARY"] = analytic_full
    out["Y_COMPOSITE_CORE"] = y_core
    out["ANALYTIC_CORE"] = analytic_core
    out["OUTCOME_COMPONENT_MISSING"] = out[COMPONENT_COLS].isna().any(axis=1).astype(int)

    # SAP §2.3 overall survival. PUF_VITAL_STATUS: 0 = dead (event), 1 = alive.
    out["OS_MONTHS"] = pd.to_numeric(out["DX_LASTCONTACT_DEATH_MONTHS"], errors="coerce")
    vital = out["PUF_VITAL_STATUS"].astype("string").str.strip()
    os_event = vital.eq("0").astype("Int64")
    out["OS_EVENT"] = os_event.mask(~vital.isin(["0", "1"]), pd.NA)

    return out


def outcome_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Prevalence of every component and composite, plus LOS threshold sensitivity."""
    summary: dict[str, Any] = {"n": int(len(df))}

    components: dict[str, Any] = {}
    for col in COMPONENT_COLS:
        s = pd.to_numeric(df[col], errors="coerce")
        components[col] = {
            "n_observed": int(s.notna().sum()),
            "n_missing": int(s.isna().sum()),
            "n_events": int(s.sum()) if s.notna().any() else 0,
            "event_rate": round(float(s.mean()), 4) if s.notna().any() else None,
        }
    summary["components"] = components

    for col, mask_col in [
        ("Y_COMPOSITE_MORBIDITY", "ANALYTIC_PRIMARY"),
        ("Y_COMPOSITE_CORE", "ANALYTIC_CORE"),
    ]:
        analytic = df.loc[df[mask_col] == 1, col]
        y = pd.to_numeric(analytic, errors="coerce")
        summary[col] = {
            "n_analytic": int(len(analytic)),
            "n_excluded_missing": int((df[mask_col] == 0).sum()),
            "n_events": int(y.sum()),
            "event_rate": round(float(y.mean()), 4) if len(y) else None,
        }

    # How much of the composite each component supplies, among analytic rows.
    analytic = df[df["ANALYTIC_PRIMARY"] == 1]
    positives = analytic[analytic["Y_COMPOSITE_MORBIDITY"] == 1]
    if len(positives):
        summary["composite_attribution"] = {
            col: {
                "n": int(pd.to_numeric(positives[col], errors="coerce").sum()),
                "share_of_positives": round(
                    float(pd.to_numeric(positives[col], errors="coerce").sum())
                    / len(positives),
                    4,
                ),
            }
            for col in COMPONENT_COLS
        }

    los = pd.to_numeric(df["LOS_DAYS"], errors="coerce")
    summary["los"] = {
        "n_observed": int(los.notna().sum()),
        "n_missing": int(los.isna().sum()),
        "median": float(los.median()) if los.notna().any() else None,
        "p90": float(los.quantile(0.90)) if los.notna().any() else None,
        "primary_threshold_days": int(df["LOS_THRESHOLD"].iloc[0]) if len(df) else None,
        "threshold_sensitivity": {
            f">={t}d": {
                "n": int((los >= t).sum()),
                "rate": round(float((los >= t).mean()), 4),
            }
            for t in sorted({LOS_THRESHOLD_DAYS, *LOS_SENSITIVITY_THRESHOLDS})
        },
    }
    return summary
