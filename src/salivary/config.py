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

"""Central SAP parameters, paths, and variable registries.

Every tunable the Statistical Analysis Plan pins down lives here, so a reader can
diff this file against the SAP instead of grepping the pipeline. Where the SAP is
silent or self-contradictory the constant carries a ``SAP-GAP`` note naming the
decision that was made and why.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "NCDB_PUF_DATA_Jul-17-2026"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

SAS_LAYOUT = DATA_DIR / "ncdb-puf-sas-labels-2024.sas"
SALIVARY_PUF = DATA_DIR / "NCDBPUF_SalivGld.0.2024.0.dat"
SEER_HISTOLOGY_PDF = ROOT / "SEER Histology Codes.pdf"

# --------------------------------------------------------------------------
# SAP §1 — cohort definition
# --------------------------------------------------------------------------

MAJOR_SALIVARY_SITES = {"C079", "C080", "C081", "C088", "C089"}

SITE_LABELS = {
    "C079": "parotid",
    "C080": "submandibular",
    "C081": "sublingual",
    "C088": "overlapping_major",
    "C089": "major_NOS",
}

# SAP §1.1(b). The plan says "and related salivary-type codes" but never
# enumerates them; this is the eight-code list the cohort builder has always
# used and matches what Dr. Chow signed off on in the histology ranking CSV.
HISTOLOGY_LABELS = {
    "8430": "mucoepidermoid",
    "8200": "adenoid_cystic",
    "8550": "acinic_cell",
    "8500": "salivary_duct",
    "8140": "adenocarcinoma_NOS",
    "8525": "polymorphous",
    "8562": "epithelial_myoepithelial",
    "8941": "ca_in_pleomorphic_adenoma",
}

CLASS_OF_CASE_MIN, CLASS_OF_CASE_MAX = 10, 22
PALLIATIVE_CODES = set("1234567")
LAST_ANALYTIC_DX_YEAR = 2022  # SAP §1.2(e): 2023 has blank mortality fields

# --------------------------------------------------------------------------
# SAP §2 — outcomes
# --------------------------------------------------------------------------

PRIMARY_TARGET = "Y_COMPOSITE_MORBIDITY"
CORE_TARGET = "Y_COMPOSITE_CORE"

COMPONENT_TARGETS = {
    "OUT_MORT_30": "30-day mortality",
    "OUT_MORT_90": "90-day mortality",
    "OUT_READMIT_UNPLANNED": "Unplanned 30-day readmission",
    "OUT_HIGH_LOS": "Extended length of stay",
}

BINARY_TARGETS = {
    PRIMARY_TARGET: "Composite perioperative morbidity (primary)",
    CORE_TARGET: "Core morbidity (mortality + unplanned readmission)",
    **COMPONENT_TARGETS,
}

SURVIVAL_DURATION = "OS_MONTHS"
SURVIVAL_EVENT = "OS_EVENT"

# SAP-GAP: §2.1 reads "Extended length of stay (conditional inclusion):" and the
# definition is truncated — the plan never states a threshold. Confirmed with the
# investigator on 2026-07-29: primary is >=3 days. Rationale: 69.6% of this
# cohort is discharged same-day or after one night, so >=3d is the first cutoff
# that reads as a genuinely prolonged stay. The distribution is lumpy enough that
# a data-driven P90 lands at >=4d, which is retained as a sensitivity arm.
LOS_THRESHOLD_DAYS = 3
LOS_SENSITIVITY_THRESHOLDS = (4, 5, 7)
LOS_INVALID_MIN = 8888  # 8888/9999 are NCDB "unknown" sentinels, not day counts

# --------------------------------------------------------------------------
# SAP §4 — missing data
# --------------------------------------------------------------------------

MISSING_FLAG_THRESHOLD = 0.30  # SAP §4.2
MEDIAN_IMPUTE_MAX = 0.05  # SAP §4.3: <5% -> median
MICE_COMPARE_MAX = 0.30  # SAP §4.3: 5-30% -> median vs MICE sensitivity

# Registry codes that mean "missing/unknown" rather than a real value.
# Deliberately excludes "NONE": several transforms emit a legitimate "none"
# category (no neoadjuvant radiation, no neck dissection), and upper-casing it into
# this set would count a real, informative answer as missing. Only the Python/pandas
# null reprs belong here.
MISSING_CODES = {
    "",
    "9",
    "99",
    "999",
    "9999",
    "88",
    "888",
    "8888",
    "99999",
    "X",
    "XX",
    "NAN",
    "<NA>",
}

# Post-transform labels that also represent absent information. The §4.2 audit
# counts these as missing so the report is not silently deflated by the transforms
# that turn code 9 into a readable string.
UNKNOWN_LABELS = {"UNKNOWN", "OTHER/UNKNOWN", "MISSING", "NOT_APPLICABLE"}

# --------------------------------------------------------------------------
# SAP §5 — model development
# --------------------------------------------------------------------------

TEST_SIZE = 0.20  # §5.1
CV_FOLDS = 5  # §5.1
RANDOM_SEED = 42
TEMPORAL_TRAIN_MAX_YEAR = 2017  # §5.1 temporal split: train 2004-2017
TEMPORAL_TEST_MIN_YEAR = 2018  # test 2018-2022
OPTUNA_TRIALS = 100  # §5.4
TUNING_METRIC = "auprc"  # §5.2(a)

# --------------------------------------------------------------------------
# SAP §6 — evaluation
# --------------------------------------------------------------------------

N_BOOTSTRAP = 1000  # §6.1
CALIBRATION_BINS = 10  # §6.1 "by decile"
TARGET_SPECIFICITY = 0.90  # §6.1
DCA_THRESHOLD_RANGE = (0.05, 0.30)  # §6.1 "5-30% risk range"

# --------------------------------------------------------------------------
# SAP §7 — equity
# --------------------------------------------------------------------------

FAIRNESS_MIN_POSITIVES = 50  # §7.2 underpowered-subgroup threshold
FAIRNESS_GAP_FLAG = 0.10  # §7.2 flag threshold
CALIBRATION_SLOPE_BOUNDS = (0.8, 1.2)  # §7.2

FAIRNESS_SUBGROUPS = [
    "RACE_ETHNICITY",
    "INSURANCE_STATUS",
    "MED_INC_QUAR_MATCHED",
    "NO_HSD_QUAR_MATCHED",
    "UR_CD_MATCHED",
]

# --------------------------------------------------------------------------
# Feature registry
# --------------------------------------------------------------------------

# Predictors available at preoperative planning (SAP §3). Anything sourced from
# the specimen (margins, pathologic T/N, node counts) is deliberately absent and
# lives in POSTOP_ONLY below.
CLINICAL_FEATURES = [
    "AGE_NUM",
    "SEX",
    "CDCC",
    "SITE_GROUP",
    "HISTOLOGY_LABEL",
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

# SAP §5.5 exclusion, applied on investigator instruction (2026-07-29). Both breach
# the §4.2 30% flag threshold. The two cases are NOT equivalent, and the difference is
# recorded here because it is the main caveat on the primary model:
#
#   RX_HOSP_SURG_APPR_2010 — 88.4% missing overall. The field did not exist before
#     2010, so 2004-2009 is 100% missing by construction, and it is still ~84% missing
#     in every year of its own valid era. Ranked 18/36 by SHAP (0.109). No subset makes
#     it usable and nothing is lost by dropping it.
#   GRADE_PREOP — 48.9% missing overall, a pooled figure that describes no single year:
#     21-38% through 2017, then a step change to 87-91% from 2018 on. Dropping this one
#     DOES cost real signal. Grade was the #1 SHAP feature (0.335), and that rank is
#     earned rather than an era artefact: within every one of the 19 diagnosis years,
#     high grade carries a 20-30 pp higher event rate than low grade (e.g. 2017:
#     36.2% vs 10.1%; 2022: 53.7% vs 24.1%). Holding era fixed does not attenuate it,
#     so the exclusion is a missingness decision, not a no-signal decision. The cost is
#     quantified by the §5.5 re-inclusion arm; grade is only observed for ~10% of
#     2018+ patients, which is what makes it unusable going forward.
#
# Grade's missingness is independent of stage missingness (r=+0.046 with CSTAGE_GROUP),
# so clinical stage does not inherit this problem and is retained. Grade and stage are
# only moderately associated (Cramer V=0.44 with CSTAGE_GROUP, 0.33 with CT_STAGE), so
# stage does not stand in for grade either.
#
# Both are still built by features.predictors and remain in the frame: GRADE_PREOP
# defines the high-grade sensitivity restriction, and the §5.5 re-inclusion arm needs
# both. They are barred only from the primary feature set.
HIGH_MISSING_FEATURES = [
    "GRADE_PREOP",
    "RX_HOSP_SURG_APPR_2010",
]

SDOH_FEATURES = [
    "RACE_ETHNICITY",
    "INSURANCE_STATUS",
    "MED_INC_QUAR_MATCHED",
    "NO_HSD_QUAR_MATCHED",
    "UR_CD_MATCHED",
    "CROWFLY_LOG",
]

FACILITY_FEATURES = [
    "FACILITY_TYPE_CD",
    "FACILITY_ANNUAL_CASE_VOLUME",
    "VOL_TERTILE",
    "PUF_MEDICAID_EXPN_CODE",
]

# Derived, still strictly preoperative. STAGE_DERIVED / STAGE_SOURCE let the model
# distinguish a recovered stage from a directly recorded one.
ENGINEERED_FEATURES = [
    "AGE_SQ",
    "AGE_CDCC",
    "VOL_LOG",
    "STAGE_ORD",
    "T_ORD",
    "N_ORD",
    "STAGE_DERIVED",
    "STAGE_UNRECOVERABLE",
    "HIST_RISK",
    "ACADEMIC",
]

FEATURE_COLS = CLINICAL_FEATURES + SDOH_FEATURES + FACILITY_FEATURES + ENGINEERED_FEATURES

# SAP §5.5 requires that an exclusion be paired with a sensitivity analysis that
# re-includes what was dropped. This is the feature set for that arm.
FEATURE_COLS_WITH_HIGH_MISSING = FEATURE_COLS + HIGH_MISSING_FEATURES

NUMERIC_FEATURES = [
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
    "STAGE_DERIVED",
    "STAGE_UNRECOVERABLE",
    "HIST_RISK",
    "ACADEMIC",
]

CATEGORICAL_FEATURES = [c for c in FEATURE_COLS if c not in NUMERIC_FEATURES]

# SAP §7.1 ablation: the "clinical-only" arm drops these.
SDOH_AND_FACILITY = SDOH_FEATURES + FACILITY_FEATURES + ["VOL_LOG", "ACADEMIC"]
CLINICAL_ONLY_FEATURES = [c for c in FEATURE_COLS if c not in SDOH_AND_FACILITY]

# Staging variables, for the SAP §5.5 "drop >30% missing" sensitivity arm.
STAGING_FEATURES = ["CT_STAGE", "CN_STAGE", "CSTAGE_GROUP", "STAGE_ORD", "T_ORD", "N_ORD"]

# SAP §3: recorded but postoperative, so barred from every primary model. Kept in
# the frame purely for the post-hoc arm and for validating recovered clinical stage.
POSTOP_ONLY = [
    "TNM_PATH_T",
    "TNM_PATH_N",
    "TNM_PATH_STAGE_GROUP",
    "AJCC_TNM_PATH_T",
    "AJCC_TNM_PATH_N",
    "AJCC_TNM_PATH_STG_GRP",
    "ANALYTIC_STAGE_GROUP",
    "GRADE_PATH",
    "RX_SUMM_SURGICAL_MARGINS",
    "REGIONAL_NODES_POSITIVE",
    "REGIONAL_NODES_EXAMINED",
    "LYMPH_VASCULAR_INVASION",
]
