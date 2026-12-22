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

"""Read NCDB PUF fixed-width .dat files and declare which fields we pull.

The column registry is split by role so that ``POSTOP_COLUMNS`` stays visibly
separate from everything a preoperative model is allowed to see (SAP §3).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from salivary.config import SALIVARY_PUF, SAS_LAYOUT
from salivary.io.layout import cached_layout, pandas_colspecs

# Identifiers, demography, SDoH, facility, treatment, outcomes.
BASE_COLUMNS = [
    "PUF_CASE_ID",
    "PUF_FACILITY_ID",
    "FACILITY_TYPE_CD",
    "AGE",
    "SEX",
    "RACE",
    "SPANISH_HISPANIC_ORIGIN",
    "INSURANCE_STATUS",
    "MED_INC_QUAR_00",
    "MED_INC_QUAR_12",
    "MED_INC_QUAR_2016",
    "MED_INC_QUAR_2020",
    "NO_HSD_QUAR_00",
    "NO_HSD_QUAR_12",
    "NO_HSD_QUAR_2016",
    "NO_HSD_QUAR_2020",
    "UR_CD_13",
    "UR_CD_23",
    "CROWFLY",
    "CDCC_TOTAL_BEST",
    "CLASS_OF_CASE",
    "YEAR_OF_DIAGNOSIS",
    "PRIMARY_SITE",
    "HISTOLOGY",
    "BEHAVIOR",
    "RX_SUMM_SURG_PRIM_SITE",
    "RX_SUMM_SURG_PRIM_SITE_2023",
    "RX_HOSP_SURG_APPR_2010",
    "RX_SUMM_SURGRAD_SEQ",
    "RX_SUMM_SYSTEMIC_SUR_SEQ",
    # Another era pair: _SUR spans the whole PUF, _2012 only 2012+ diagnoses.
    "RX_SUMM_SCOPE_REG_LN_SUR",
    "RX_SUMM_SCOPE_REG_LN_2012",
    "PALLIATIVE_CARE",
    "PALLIATIVE_CARE_HOSP",
    "PUF_MEDICAID_EXPN_CODE",
    "SURG_DISCHARGE_DAYS",
    "READM_HOSP_30_DAYS",
    "PUF_30_DAY_MORT_CD",
    "PUF_90_DAY_MORT_CD",
    "DX_LASTCONTACT_DEATH_MONTHS",
    "PUF_VITAL_STATUS",
]

# Staging, grade and size. NCDB splits several of these into era-specific field
# families that never overlap (see features.harmonize): TNM_CLIN_* carries AJCC
# 6th/7th for pre-2018 diagnoses, AJCC_TNM_CLIN_* carries AJCC 8th for 2018+, and
# TUMOR_SIZE / TUMOR_SIZE_SUMMARY_2016 split at 2016. Pulling only one member of a
# pair makes a variable look ~40-57% missing when the information is actually there.
STAGING_COLUMNS = [
    "TNM_CLIN_T",
    "TNM_CLIN_N",
    "TNM_CLIN_M",
    "TNM_CLIN_STAGE_GROUP",
    "TNM_EDITION_NUMBER",
    "AJCC_TNM_CLIN_T",
    "AJCC_TNM_CLIN_N",
    "AJCC_TNM_CLIN_M",
    "AJCC_TNM_CLIN_STG_GRP",
    "TUMOR_SIZE",
    "TUMOR_SIZE_SUMMARY_2016",
    "CS_EXTENSION",
    "CS_METS_AT_DX",
    "GRADE",
    "GRADE_CLIN",
]

# SAP §3 bars these from every primary model. Loaded anyway for three reasons: the
# post-hoc arm, validating recovered clinical stage, and the SAP §1.2(b) M1
# exclusion — which legitimately reads pathologic M, since deciding who enters the
# study is not the same as predicting from information a surgeon lacks.
POSTOP_COLUMNS = [
    "TNM_PATH_T",
    "TNM_PATH_N",
    "TNM_PATH_M",
    "TNM_PATH_STAGE_GROUP",
    "AJCC_TNM_PATH_T",
    "AJCC_TNM_PATH_N",
    "AJCC_TNM_PATH_M",
    "AJCC_TNM_PATH_STG_GRP",
    "ANALYTIC_STAGE_GROUP",
    "GRADE_PATH",
    "RX_SUMM_SURGICAL_MARGINS",
    "REGIONAL_NODES_POSITIVE",
    "REGIONAL_NODES_EXAMINED",
    "LYMPH_VASCULAR_INVASION",
]

ANALYSIS_COLUMNS = list(dict.fromkeys(BASE_COLUMNS + STAGING_COLUMNS + POSTOP_COLUMNS))


def read_puf_file(
    path: str | Path,
    layout: list[tuple[str, int, int]] | None = None,
    columns: list[str] | None = None,
    sas_path: str | Path = SAS_LAYOUT,
) -> pd.DataFrame:
    """Read one fixed-width PUF .dat file, selecting only the columns we need."""
    lay = list(layout) if layout is not None else list(cached_layout(str(sas_path)))
    cols = columns or ANALYSIS_COLUMNS
    colspecs, names = pandas_colspecs(lay, cols)
    df = pd.read_fwf(
        path,
        colspecs=colspecs,
        names=names,
        dtype=str,
        encoding="latin-1",
        na_filter=False,
    )
    for c in df.columns:
        df[c] = df[c].astype(str).str.strip()
    return df


def load_salivary(
    path: str | Path = SALIVARY_PUF,
    columns: list[str] | None = None,
    sas_path: str | Path = SAS_LAYOUT,
) -> pd.DataFrame:
    """Load the major salivary gland PUF file with the full analysis column set."""
    return read_puf_file(path, columns=columns, sas_path=sas_path)
