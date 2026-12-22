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

"""SAP §1 inclusion / exclusion predicates."""

from __future__ import annotations

import re

import pandas as pd

from salivary.config import (
    CLASS_OF_CASE_MAX,
    CLASS_OF_CASE_MIN,
    HISTOLOGY_LABELS,
    LAST_ANALYTIC_DX_YEAR,
    MAJOR_SALIVARY_SITES,
    PALLIATIVE_CODES,
)

SCC_HISTOLOGIES = {f"807{i}" for i in range(9)}  # SAP §1.2(a)

# SAP §1.1(c) names the procedures but not the codes. STORE site-specific surgery
# for major salivary gland: 30-80 span parotidectomy and gland excision variants
# (20s are local excision only, 90/99 are unknown). 2023 switched to A-prefixed
# alphanumerics with the same structure.
DEFINITIVE_SURGERY_LEGACY = {f"{i:02d}" for i in range(30, 81)}
_DEFINITIVE_SURGERY_2023 = re.compile(r"A[3-8][0-9]{2}")
UNKNOWN_SURGERY_CODES = {"90", "99"}
UNKNOWN_SURGERY_2023 = {"A900", "A990"}

_M0_OR_UNKNOWN = {
    "", "X", "88", "99", "C88", "C99", "P88", "P99", "888", "999",
    "0", "M0", "CM0", "PM0", "C0", "P0",
}
_M1_RE = re.compile(r"M1|^C?P?1[ABCD]?$")


def _s(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("").str.strip().str.upper()


def is_major_salivary_site(primary_site: pd.Series) -> pd.Series:
    """SAP §1.1(a): C07.9, C08.0, C08.1, C08.8, C08.9."""
    return _s(primary_site).isin(MAJOR_SALIVARY_SITES)


def is_salivary_histology(histology: pd.Series) -> pd.Series:
    """SAP §1.1(b): the eight confirmed salivary carcinoma morphologies."""
    return _s(histology).isin(set(HISTOLOGY_LABELS))


def is_scc(histology: pd.Series) -> pd.Series:
    """SAP §1.2(a): squamous cell carcinoma 8070-8078."""
    return _s(histology).isin(SCC_HISTOLOGIES)


def is_malignant_behavior(behavior: pd.Series) -> pd.Series:
    """SAP §1.1(b): behavior /3."""
    return _s(behavior).eq("3")


def is_definitive_surgery(legacy: pd.Series, code_2023: pd.Series) -> pd.Series:
    """SAP §1.1(c), querying both the pre-2023 and 2023 surgery variables."""
    leg = _s(legacy).isin(DEFINITIVE_SURGERY_LEGACY)
    new = _s(code_2023).str.fullmatch(_DEFINITIVE_SURGERY_2023.pattern).fillna(False)
    return leg | new


def is_unknown_surgery(legacy: pd.Series, code_2023: pd.Series) -> pd.Series:
    """SAP §1.2(d): unknown / missing surgical procedure."""
    return _s(legacy).isin(UNKNOWN_SURGERY_CODES) | _s(code_2023).isin(UNKNOWN_SURGERY_2023)


def is_analytic_class(class_of_case: pd.Series) -> pd.Series:
    """SAP §1.1(e): CLASS_OF_CASE 10-22."""
    coc = pd.to_numeric(class_of_case, errors="coerce")
    return coc.between(CLASS_OF_CASE_MIN, CLASS_OF_CASE_MAX).fillna(False)


def is_analytic_year(year: pd.Series) -> pd.Series:
    """SAP §1.2(e): exclude 2023 diagnoses (mortality fields blank)."""
    y = pd.to_numeric(year, errors="coerce")
    return y.le(LAST_ANALYTIC_DX_YEAR).fillna(False)


def _m1_code(val: str) -> bool:
    v = (val or "").strip().upper().replace(" ", "")
    if v in _M0_OR_UNKNOWN:
        return False
    return bool(_M1_RE.search(v))


def is_m1(df: pd.DataFrame) -> pd.Series:
    """SAP §1.2(b): M1 on any clinical or pathologic M field."""
    fields = ["TNM_CLIN_M", "TNM_PATH_M", "AJCC_TNM_CLIN_M", "AJCC_TNM_PATH_M"]
    out = pd.Series(False, index=df.index)
    for f in fields:
        if f in df.columns:
            out = out | df[f].map(_m1_code)
    return out


def is_stage_4c(df: pd.DataFrame) -> pd.Series:
    """SAP §1.2(b): stage group 4C / IVC."""
    fields = [
        "TNM_CLIN_STAGE_GROUP",
        "TNM_PATH_STAGE_GROUP",
        "AJCC_TNM_CLIN_STG_GRP",
        "AJCC_TNM_PATH_STG_GRP",
    ]
    out = pd.Series(False, index=df.index)
    for f in fields:
        if f in df.columns:
            v = _s(df[f]).str.replace(" ", "", regex=False)
            out = out | v.isin({"4C", "IVC"}) | v.str.endswith("4C") | v.str.contains("IVC")
    return out


def is_palliative(df: pd.DataFrame) -> pd.Series:
    """SAP §1.2(c): palliative-intent codes 1-7 in either palliative field."""
    out = pd.Series(False, index=df.index)
    for f in ["PALLIATIVE_CARE", "PALLIATIVE_CARE_HOSP"]:
        if f in df.columns:
            out = out | _s(df[f]).isin(PALLIATIVE_CODES)
    return out


def radiation_before_surgery(seq: pd.Series) -> pd.Series:
    """Proxy for salvage surgery (SAP §1.2(d)).

    NCDB has no salvage-surgery field. Neoadjuvant radiation is the closest
    available signal, but it also captures genuine planned neoadjuvant treatment,
    so it is reported as an optional attrition step rather than applied by default.
    """
    return _s(seq).isin({"2", "4"})
