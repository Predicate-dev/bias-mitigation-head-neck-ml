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

"""SAP §4.2 missingness audit.

A note on a trap this module exists to avoid. The SAP §4.3 strategy for
categorical predictors is to *create an explicit "Unknown" category*, and the
transforms in :mod:`salivary.features.predictors` do exactly that. If the audit
then runs on the transformed frame and looks for registry missing-codes (blank,
9, 99), it finds none — every missing value has already been renamed to a
perfectly valid-looking string. The previous pipeline had this ordering bug and
consequently reported GRADE as 0% missing when it is 52.5% missing.

So :func:`missingness_audit` treats the ``UNKNOWN_LABELS`` vocabulary as missing
alongside the raw registry codes, and :func:`audit_frame` reports the raw and
post-transform views side by side.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

from salivary.config import MISSING_CODES, MISSING_FLAG_THRESHOLD, UNKNOWN_LABELS


def missing_mask(s: pd.Series) -> pd.Series:
    """True where a value carries no information, however it is encoded."""
    if pd.api.types.is_numeric_dtype(s):
        return s.isna()
    v = s.astype("string").str.strip().str.upper()
    return v.isna() | v.isin(MISSING_CODES) | v.isin(UNKNOWN_LABELS)


def missing_fraction(s: pd.Series) -> float:
    return round(float(missing_mask(s).mean()), 4)


def missingness_audit(
    df: pd.DataFrame,
    columns: Iterable[str],
    year_col: str = "YEAR_NUM",
    facility_type_col: str = "FACILITY_TYPE_CD",
    corr_threshold: float = 0.30,
) -> dict[str, Any]:
    """The four-part report SAP §4.2 requires.

    (a) overall proportion missing
    (b) missingness by diagnosis year   — catches coding-rule changes
    (c) missingness by facility type    — reveals structural registry bias
    (d) pairwise correlation of missingness indicators — reveals clustering
    """
    cols = [c for c in columns if c in df.columns]

    overall = {c: missing_fraction(df[c]) for c in cols}
    flagged = sorted([c for c, p in overall.items() if p > MISSING_FLAG_THRESHOLD])

    by_year: dict[str, dict[str, float]] = {}
    if year_col in df.columns:
        for yr, g in df.groupby(year_col, dropna=True):
            by_year[str(int(yr))] = {c: missing_fraction(g[c]) for c in cols}

    by_facility: dict[str, dict[str, float]] = {}
    if facility_type_col in df.columns:
        for ft, g in df.groupby(facility_type_col, dropna=False):
            by_facility[str(ft)] = {c: missing_fraction(g[c]) for c in cols}

    indicators = pd.DataFrame({c: missing_mask(df[c]).astype(float) for c in cols})
    # Constant indicators (never missing / always missing) have no variance and
    # would come back as NaN correlations; drop them rather than emit null noise.
    varying = indicators.loc[:, indicators.std(numeric_only=True) > 0]
    corr = varying.corr() if varying.shape[1] > 1 else pd.DataFrame()

    clusters = []
    if not corr.empty:
        seen = set()
        for a in corr.columns:
            for b in corr.columns:
                if a >= b or (a, b) in seen:
                    continue
                seen.add((a, b))
                r = corr.loc[a, b]
                if pd.notna(r) and abs(r) >= corr_threshold:
                    clusters.append({"a": a, "b": b, "r": round(float(r), 3)})
        clusters.sort(key=lambda d: -abs(d["r"]))

    return {
        "n": int(len(df)),
        "overall_missing_fraction": dict(
            sorted(overall.items(), key=lambda kv: -kv[1])
        ),
        "flagged_gt_30pct": flagged,
        "flag_threshold": MISSING_FLAG_THRESHOLD,
        "missingness_by_year": by_year,
        "missingness_by_facility_type": by_facility,
        "missingness_indicator_corr": {
            k: {kk: (None if pd.isna(vv) else round(float(vv), 3)) for kk, vv in v.items()}
            for k, v in corr.to_dict().items()
        },
        "correlated_missingness_pairs": clusters,
    }


def year_trend(audit: dict[str, Any], column: str) -> dict[str, float]:
    """Missingness of one column across diagnosis years, for plotting §4.2(b)."""
    return {
        yr: vals.get(column, float("nan"))
        for yr, vals in sorted(audit.get("missingness_by_year", {}).items())
    }


def audit_frame(
    frame: pd.DataFrame,
    raw_cohort: pd.DataFrame | None = None,
    columns: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Full §4.2 audit of the modeling frame, with a raw-field comparison.

    ``raw_cohort`` is the pre-transform cohort. Including it makes the effect of
    harmonization and staging recovery legible: a variable can be 57% missing as a
    raw PUF field and 27% missing after recovery, and the report should show both
    rather than only whichever is flattering.
    """
    from salivary.config import FEATURE_COLS, HIGH_MISSING_FEATURES

    # The §5.5-excluded variables are audited even though they are no longer
    # features: their measured missingness *is* the justification for dropping them,
    # so it has to stay on the record rather than vanish with them.
    cols = (
        list(columns)
        if columns is not None
        else list(FEATURE_COLS) + list(HIGH_MISSING_FEATURES)
    )
    outcome_cols = [
        c
        for c in [
            "Y_COMPOSITE_MORBIDITY",
            "OUT_MORT_30",
            "OUT_MORT_90",
            "OUT_READMIT_UNPLANNED",
            "OUT_HIGH_LOS",
            "OS_MONTHS",
            "OS_EVENT",
        ]
        if c in frame.columns
    ]

    report: dict[str, Any] = {
        "modeling_frame": missingness_audit(frame, cols + outcome_cols),
    }

    if raw_cohort is not None:
        raw_fields = [
            "TNM_CLIN_T",
            "TNM_CLIN_N",
            "TNM_CLIN_STAGE_GROUP",
            "AJCC_TNM_CLIN_T",
            "AJCC_TNM_CLIN_N",
            "AJCC_TNM_CLIN_STG_GRP",
            "GRADE",
            "GRADE_CLIN",
            "TUMOR_SIZE",
            "TUMOR_SIZE_SUMMARY_2016",
            "CROWFLY",
            "CDCC_TOTAL_BEST",
            "INSURANCE_STATUS",
            "RACE",
            "UR_CD_13",
            "UR_CD_23",
            "FACILITY_TYPE_CD",
        ]
        present = [c for c in raw_fields if c in raw_cohort.columns]
        report["raw_puf_fields"] = {
            c: missing_fraction(raw_cohort[c]) for c in present
        }

    # SAP §5.5: variables over the threshold are excluded with justification and a
    # sensitivity analysis re-including them is reported.
    flagged = report["modeling_frame"]["flagged_gt_30pct"]
    report["sap_5_5_decision"] = {
        "flagged": flagged,
        "excluded_from_primary": list(HIGH_MISSING_FEATURES),
        "action": (
            "Flagged variables are EXCLUDED from the primary feature set per SAP §5.5, "
            "on investigator instruction. They were previously retained with an explicit "
            "Unknown level (§4.3). The two cases differ and the difference is the main "
            "caveat on the primary model. RX_HOSP_SURG_APPR_2010 (88.4% missing, ~84% "
            "even within its post-2010 valid era, SHAP rank 18/36) costs nothing. "
            "GRADE_PREOP (48.9% missing; 21-38% through 2017, 87-91% from 2018) was the "
            "#1 SHAP feature and its signal is genuine, not an era artefact: within every "
            "diagnosis year high grade carries a 20-30 pp higher event rate than low "
            "grade. Excluding it therefore sacrifices real prognostic information because "
            "grade is unobserved for ~90% of 2018+ patients. Clinical stage is retained: "
            "its missingness is independent of grade's (r=+0.046) and the two are only "
            "moderately associated (Cramer V=0.44). Both dropped variables remain in the "
            "frame and are re-included in the pre-specified §5.5 sensitivity arm. "
            "See config.HIGH_MISSING_FEATURES."
        ),
    }
    return report
