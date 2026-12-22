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

"""Manuscript labels for the pooled head and neck model's variables.

Figures and tables for publication must not carry NCDB field names, so every
predictor in `hn.frame.HN_FEATURE_COLS` has a plain-language label here, plus the
block (clinical/tumor versus social/facility) it belongs to for colour coding.
"""

from __future__ import annotations

from hn.equity import SDOH_AND_FACILITY_HN

VARIABLE_LABELS: dict[str, str] = {
    # Patient and tumor
    "AGE_NUM": "Age",
    "AGE_SQ": "Age (squared)",
    "SEX": "Sex",
    "CDCC": "Charlson-Deyo comorbidity score",
    "AGE_CDCC": "Age × comorbidity score",
    "SITE_GROUP_HN": "Primary site",
    "HIST_LABEL": "Histology",
    "HIST_FAMILY": "Histology family",
    "CT_STAGE": "Clinical T category",
    "CN_STAGE": "Clinical N category",
    "CSTAGE_GROUP": "Clinical stage group",
    "T_ORD": "Clinical T category (ordinal)",
    "N_ORD": "Clinical N category (ordinal)",
    "STAGE_ORD": "Clinical stage group (ordinal)",
    "STAGE_UNRECOVERABLE": "Stage not recoverable",
    "TUMOR_SIZE_LOG": "Tumor size (log)",
    "TNM_EDITION_NUMBER": "AJCC staging edition",
    "RX_SUMM_SURGRAD_SEQ": "Radiation–surgery sequence",
    "RX_SUMM_SYSTEMIC_SUR_SEQ": "Systemic therapy–surgery sequence",
    "RX_SUMM_SCOPE_REG_LN": "Scope of regional lymph node surgery",
    "YEAR_NUM": "Year of diagnosis",
    # Social
    "RACE_ETHNICITY": "Race and ethnicity",
    "INSURANCE_STATUS": "Insurance status",
    "MED_INC_QUAR_MATCHED": "Area median household income (quartile)",
    "NO_HSD_QUAR_MATCHED": "Area education, no high school diploma (quartile)",
    "UR_CD_MATCHED": "Urban–rural residence",
    "CROWFLY_LOG": "Distance to facility (log miles)",
    # Facility
    "FACILITY_TYPE_CD": "Facility type",
    "FACILITY_ANNUAL_CASE_VOLUME": "Facility annual case volume",
    "VOL_LOG": "Facility annual case volume (log)",
    "VOL_TERTILE": "Facility volume tertile",
    "PUF_MEDICAID_EXPN_CODE": "State Medicaid expansion status",
    "ACADEMIC": "Academic facility",
}

# Endpoints the pooled model is reported on. `label` is the phrase a figure axis
# or caption uses; `slug` is the sub-directory the endpoint's figures land in
# (the primary endpoint keeps the bare `outputs/figures/`).
OUTCOME_LABELS: dict[str, dict[str, str]] = {
    "OUT_HIGH_LOS": {"label": "extended length of stay", "slug": ""},
    "OUT_READMIT_UNPLANNED": {"label": "unplanned 30-day readmission", "slug": "readmission"},
    "Y_COMPOSITE_CORE": {"label": "mortality or unplanned readmission", "slug": "complication"},
}


def outcome_label(target: str) -> str:
    return OUTCOME_LABELS.get(target, {}).get("label", target.replace("_", " ").lower())


def outcome_slug(target: str) -> str:
    return OUTCOME_LABELS.get(target, {}).get("slug", target.lower())


BLOCK_CLINICAL = "Clinical and tumor"
BLOCK_SOCIAL = "Social and facility"


def label(variable: str) -> str:
    """Plain-language label, falling back to a tidied field name."""
    return VARIABLE_LABELS.get(variable, variable.replace("_", " ").title())


def block(variable: str) -> str:
    return BLOCK_SOCIAL if variable in set(SDOH_AND_FACILITY_HN) else BLOCK_CLINICAL
