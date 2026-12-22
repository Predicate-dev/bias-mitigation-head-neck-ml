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

"""Site-general modeling frame for the pooled head and neck cohort.

Reuses the salivary feature transforms wholesale, with two deliberate departures:

1. **No stage derivation cascade.** `salivary.features.staging` recovers clinical T
   from tumor size and the stage group from cT/cN using AJCC *major salivary gland*
   rules. Those rules do not transfer — T category at the pharyngeal sites is defined
   by anatomic extent, not by size — so this frame uses recorded, era-harmonized
   staging only and leaves the rest `Unknown`. Conservative by construction: the
   pooled cohort therefore carries *more* staging missingness than the salivary
   paper did, which is itself a fact about registry data worth reporting.

2. **Site and histology come from the head and neck registry**, not from the
   salivary label maps, and `HIST_RISK` is dropped (its ordinal risk tiers were
   assigned for salivary subtypes only). Histology enters as a 15-level categorical
   plus a squamous/non-squamous family flag.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from hn.sites import HISTOLOGY_BY_CODE
from salivary.config import (
    FACILITY_FEATURES,
    LOS_THRESHOLD_DAYS,
    SDOH_FEATURES,
)
from salivary.features.engineering import add_engineered_features
from salivary.features.harmonize import harmonization_gain, harmonize_staging
from salivary.features.outcomes import build_outcomes, outcome_summary
from salivary.features.predictors import build_predictors
from salivary.features.staging import _N_ORDER, _STAGE_ORDER, _T_ORDER

# Site-general analogue of config.CLINICAL_FEATURES. SITE_GROUP is replaced by the
# head and neck anatomic grouping and HISTOLOGY_LABEL by the 15-level registry.
HN_CLINICAL_FEATURES = [
    "AGE_NUM",
    "SEX",
    "CDCC",
    "SITE_GROUP_HN",
    "HIST_LABEL",
    "HIST_FAMILY",
    "CT_STAGE",
    "CN_STAGE",
    "CSTAGE_GROUP",
    "TUMOR_SIZE_LOG",
    "TNM_EDITION_NUMBER",
    "RX_SUMM_SURGRAD_SEQ",
    "RX_SUMM_SYSTEMIC_SUR_SEQ",
    "RX_SUMM_SCOPE_REG_LN",
    "YEAR_NUM",
]

HN_ENGINEERED_FEATURES = [
    "AGE_SQ",
    "AGE_CDCC",
    "VOL_LOG",
    "STAGE_ORD",
    "T_ORD",
    "N_ORD",
    "STAGE_UNRECOVERABLE",
    "ACADEMIC",
]

HN_FEATURE_COLS = (
    HN_CLINICAL_FEATURES + SDOH_FEATURES + FACILITY_FEATURES + HN_ENGINEERED_FEATURES
)

# Extends config.NUMERIC_FEATURES with nothing new, but stated explicitly so the
# numeric/categorical split does not depend on the salivary registry staying in sync.
HN_NUMERIC_FEATURES = [
    "AGE_NUM",
    "TUMOR_SIZE_LOG",
    "CROWFLY_LOG",
    "FACILITY_ANNUAL_CASE_VOLUME",
    "YEAR_NUM",
    "AGE_SQ",
    "AGE_CDCC",
    "VOL_LOG",
    "STAGE_ORD",
    "T_ORD",
    "N_ORD",
    "STAGE_UNRECOVERABLE",
    "ACADEMIC",
]

_CONTEXT_COLS = [
    "PUF_CASE_ID",
    "PUF_FACILITY_ID",
    "PRIMARY_SITE",
    "HISTOLOGY",
    # Hispanic origin and race as separate variables (the model feature is the
    # combined RACE_ETHNICITY). The fairness comparisons read these so that an
    # unknown on one does not remove the patient from the other.
    "HISPANIC_ORIGIN",
    "RACE_GROUP",
    # Surgery of primary site is a cohort *filter*, never a predictor — every case
    # here had a definitive resection, so it carries no information the models are
    # allowed to use. It is carried through as context because the §7.3
    # volume-outcome analysis cannot be interpreted without it: extended LOS is
    # largely a measure of operative magnitude, and a volume effect estimated
    # without adjusting for the extent of the operation is case mix.
    "RX_SUMM_SURG_PRIM_SITE",
    "RX_SUMM_SURG_PRIM_SITE_2023",
    "SITE_KEY",
    "SITE_LABEL",
    "TUMOR_SIZE_MM",
    "CT_RAW",
    "CN_RAW",
    "CSTAGE_RAW",
    "GRADE_PREOP",
    "GRADE_PREOP_RAW",
]

_OUTCOME_COLS = [
    "Y_COMPOSITE_MORBIDITY",
    "Y_COMPOSITE_CORE",
    "ANALYTIC_PRIMARY",
    "ANALYTIC_CORE",
    "OUT_MORT_30",
    "OUT_MORT_90",
    "OUT_READMIT_UNPLANNED",
    "OUT_HIGH_LOS",
    "LOS_DAYS",
    "OS_MONTHS",
    "OS_EVENT",
]


def attach_recorded_staging(df: pd.DataFrame) -> pd.DataFrame:
    """Site-general staging: recorded era-harmonized values only, no derivation."""
    out = df.copy()
    ct = out["CT_RAW"].astype("string").fillna("")
    cn = out["CN_RAW"].astype("string").fillna("")
    stage = out["CSTAGE_RAW"].astype("string").fillna("")

    out["CT_STAGE"] = ct.replace("", "Unknown")
    out["CN_STAGE"] = cn.replace("", "Unknown")
    out["CSTAGE_GROUP"] = stage.replace("", "Unknown")
    out["STAGE_SOURCE"] = np.where(stage.ne(""), "recorded", "unknown")
    out["STAGE_DERIVED"] = 0
    out["STAGE_UNRECOVERABLE"] = stage.eq("").astype(int)

    out["T_ORD"] = ct.map(_T_ORDER).astype(float)
    out["N_ORD"] = cn.map(_N_ORDER).astype(float)
    out["STAGE_ORD"] = stage.map(_STAGE_ORDER).astype(float)
    return out


# Extended length of stay is a stay at or above the 90th percentile of the
# cohort's distribution (salivary SAP §2.1). The salivary and mandibular cohorts
# put that at 3 days, which `salivary.config.LOS_THRESHOLD_DAYS` still records;
# in the pooled head and neck cohort the 90th percentile of postoperative stay
# is 12 days (LOS_DAYS over 218,384 operations: median 2, 75th 7, 90th 12,
# 95th 17), so the pooled models use 12. Changed 2026-11-09; every result on
# `OUT_HIGH_LOS` dated before that is on the 3-day label.
HN_LOS_THRESHOLD_DAYS = 12


def relabel_extended_los(
    frame: pd.DataFrame, los_threshold: int = HN_LOS_THRESHOLD_DAYS
) -> pd.DataFrame:
    """Re-derive `OUT_HIGH_LOS` and both composites from the stored components.

    `build_outcomes` reads the raw registry fields, which the modeling frame no
    longer carries, but the outcome block is a deterministic function of
    `LOS_DAYS` and the other component columns, which it does. Relabelling here
    gives the frame `build_modeling_frame` would produce at the new threshold.
    """
    from salivary.features.outcomes import (
        COMPONENT_COLS, CORE_COLS, _compose, extended_los,
    )

    out = frame.copy()
    los = pd.to_numeric(out["LOS_DAYS"], errors="coerce")
    out["LOS_THRESHOLD"] = los_threshold
    out["OUT_HIGH_LOS"] = extended_los(los, los_threshold)
    for col in COMPONENT_COLS:
        out[col] = out[col].astype("Int64")
    y_full, analytic_full = _compose(out[COMPONENT_COLS])
    y_core, analytic_core = _compose(out[CORE_COLS])
    out["Y_COMPOSITE_MORBIDITY"] = y_full
    out["ANALYTIC_PRIMARY"] = analytic_full
    out["Y_COMPOSITE_CORE"] = y_core
    out["ANALYTIC_CORE"] = analytic_core
    # The modeling frame keeps only the columns above; the two bookkeeping
    # columns are refreshed where a caller passes a frame that still has them.
    if "OUTCOME_COMPONENT_MISSING" in out.columns:
        out["OUTCOME_COMPONENT_MISSING"] = out[COMPONENT_COLS].isna().any(axis=1).astype(int)
    if "LOS_THRESHOLD" not in frame.columns:
        out = out.drop(columns=["LOS_THRESHOLD"])
    return out


def build_modeling_frame(
    cohort: pd.DataFrame, los_threshold: int = HN_LOS_THRESHOLD_DAYS
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """harmonize -> recorded staging -> predictors -> engineer -> outcomes."""
    df = harmonize_staging(cohort)
    df = attach_recorded_staging(df)

    provenance = {"harmonization_gain": harmonization_gain(df)}

    df = build_predictors(df)

    # build_predictors maps SITE_GROUP and HISTOLOGY_LABEL through the salivary
    # registries, which produce NaN for every head and neck site. Restore the
    # head and neck values, which the cohort builder already attached.
    df["HIST_LABEL"] = df["HISTOLOGY"].map(
        {c: h.label for c, h in HISTOLOGY_BY_CODE.items()}
    )
    df["HIST_FAMILY"] = df["HISTOLOGY"].map(
        {c: h.family for c, h in HISTOLOGY_BY_CODE.items()}
    )

    df = add_engineered_features(df)
    df = build_outcomes(df, los_threshold=los_threshold)

    keep = df["AGE_NUM"].notna() & df["SEX"].notna()
    provenance["dropped_blank_age_or_sex9"] = int((~keep).sum())
    df = df.loc[keep].reset_index(drop=True)

    provenance["outcomes"] = outcome_summary(df)
    provenance["staging_missingness"] = {
        col: round(float(df[col].eq("Unknown").mean()), 4)
        for col in ["CT_STAGE", "CN_STAGE", "CSTAGE_GROUP"]
    }

    cols = list(dict.fromkeys(_CONTEXT_COLS + HN_FEATURE_COLS + _OUTCOME_COLS))
    present = [c for c in cols if c in df.columns]
    missing = [c for c in HN_FEATURE_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"Modeling frame is missing declared features: {missing}")
    return df[present], provenance
