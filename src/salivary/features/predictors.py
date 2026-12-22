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

"""SAP §3 predictor transforms — preoperative information only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from salivary.config import HISTOLOGY_LABELS, SITE_LABELS


def _s(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("").str.strip()


def match_ses_quartile(
    year: pd.Series,
    q00: pd.Series,
    q12: pd.Series,
    q2016: pd.Series,
    q2020: pd.Series,
) -> pd.Series:
    """Year-matched zip-level SES quartile (income or education).

    NCDB re-baselines these against a new census vintage every few years and keeps
    each vintage in its own column, so the correct value depends on diagnosis year
    (SAP §3, "create MED_INC_QUAR_MATCHED by pulling the year-appropriate variable").
    """
    y = pd.to_numeric(year, errors="coerce")
    out = pd.Series(pd.NA, index=year.index, dtype="object")
    out = out.mask(y.le(2007), q00)
    out = out.mask(y.between(2008, 2012), q12)
    out = out.mask(y.between(2013, 2017), q2016)
    out = out.mask(y.ge(2018), q2020)
    return out.replace({"": pd.NA, "9": pd.NA, "99": pd.NA})


# NAACCR item 190, Spanish/Hispanic origin (NCDB 2024 dictionary, p. 24):
# 0 non-Spanish/non-Hispanic; 1 Mexican, 2 Puerto Rican, 3 Cuban, 4 South or
# Central American, 5 other specified, 6 Spanish NOS, 8 Dominican Republic;
# 7 Spanish surname only (the only evidence is the surname); 9 unknown.
# Code 7 is neither an explicit statement of Hispanic origin nor of its absence,
# so it is carried as unknown rather than assigned to either group.
_HISPANIC_CODES = frozenset("1234568")
_NON_HISPANIC_CODE = "0"

# NCDB RACE codes grouped as the SAP §3 levels. 98 is "other race" and 99 is
# unknown; 96 and 97 are other Asian and Pacific Islander NOS.
_RACE_GROUPS = {
    "01": "White", "02": "Black", "03": "AI/AN", "98": "Other", "99": "Unknown",
    **{c: "Asian/PI" for c in (
        "04", "05", "06", "07", "08", "10", "11", "12", "13", "14", "15", "16",
        "17", "20", "21", "22", "25", "26", "27", "28", "30", "31", "32", "96", "97",
    )},
}


def hispanic_origin(hispanic: pd.Series) -> pd.Series:
    """Hispanic / Non-Hispanic / Unknown from SPANISH_HISPANIC_ORIGIN.

    Only code 0 is Non-Hispanic; codes 7 (surname only) and 9 (not stated) and
    blanks are Unknown, so a patient whose origin was never recorded is not
    counted as non-Hispanic anywhere downstream.
    """
    h = _s(hispanic)
    out = pd.Series("Unknown", index=hispanic.index, dtype="object")
    out = out.mask(h.eq(_NON_HISPANIC_CODE).fillna(False), "Non-Hispanic")
    out = out.mask(h.isin(_HISPANIC_CODES).fillna(False), "Hispanic")
    return out


def race_group(race: pd.Series) -> pd.Series:
    """White / Black / AI/AN / Asian/PI / Other / Unknown from RACE, independent of origin."""
    r = _s(race).str.zfill(2)
    return r.map(_RACE_GROUPS).fillna("Unknown").astype(object)


def race_ethnicity(race: pd.Series, hispanic: pd.Series) -> pd.Series:
    """SAP §3: NH White, NH Black, Hispanic, Asian/PI, AI/AN, Other/Unknown.

    The non-Hispanic levels require origin explicitly coded 0. A patient with
    unknown origin (9), surname-only evidence (7) or unknown race is
    Other/Unknown. Until 2026-11-14 unknown origin was read as non-Hispanic,
    which put 6,949 unknown-origin and 232 surname-only patients into the
    non-Hispanic levels of the pooled head and neck frame.
    """
    origin = hispanic_origin(hispanic)
    group = race_group(race)
    out = pd.Series("Other/Unknown", index=race.index, dtype="object")
    nh = origin.eq("Non-Hispanic")
    out = out.mask(nh & group.eq("White"), "NH White")
    out = out.mask(nh & group.eq("Black"), "NH Black")
    out = out.mask(nh & group.eq("AI/AN"), "AI/AN")
    out = out.mask(nh & group.eq("Asian/PI"), "Asian/PI")
    out = out.mask(origin.eq("Hispanic"), "Hispanic")
    return out


def insurance_group(ins: pd.Series) -> pd.Series:
    """SAP §3: Private, Medicaid, Medicare, Uninsured, Other/Unknown."""
    mapping = {
        "0": "Uninsured",
        "1": "Private",
        "2": "Medicaid",
        "3": "Medicare",
        "4": "Other/Unknown",  # other government
        "9": "Other/Unknown",
    }
    return _s(ins).map(mapping).fillna("Other/Unknown")


def cdcc_ordinal(cdcc: pd.Series) -> pd.Series:
    """SAP §3: Charlson-Deyo as 0 / 1 / 2+."""
    x = pd.to_numeric(cdcc.replace("", pd.NA), errors="coerce")
    out = pd.Series("Unknown", index=cdcc.index, dtype="object")
    out = out.mask(x.eq(0), "0")
    out = out.mask(x.eq(1), "1")
    out = out.mask(x.ge(2), "2+")
    return out


def radiation_before_surgery(seq: pd.Series) -> pd.Series:
    """SAP §3: radiation before surgery (2,4,6,7) vs none (0,3)."""
    s = _s(seq)
    out = pd.Series("Unknown", index=seq.index, dtype="object")
    out = out.mask(s.isin({"2", "4", "6", "7"}), "before")
    out = out.mask(s.isin({"0", "3"}), "none")
    return out


def systemic_sequence(seq: pd.Series) -> pd.Series:
    """SAP §3: neoadjuvant / adjuvant / both / none."""
    s = _s(seq)
    out = pd.Series("Unknown", index=seq.index, dtype="object")
    out = out.mask(s.eq("0"), "none")
    out = out.mask(s.isin({"2", "5", "6"}), "neoadjuvant")
    out = out.mask(s.eq("3"), "adjuvant")
    out = out.mask(s.isin({"4", "7"}), "both")
    return out


def neck_dissection(scope_sur: pd.Series, scope_2012: pd.Series | None = None) -> pd.Series:
    """SAP §3: any lymph-node surgery vs none.

    Another era-split pair. ``RX_SUMM_SCOPE_REG_LN_SUR`` is populated across the
    whole PUF, while ``RX_SUMM_SCOPE_REG_LN_2012`` is blank for every pre-2012
    diagnosis — reading only the latter would report this variable as 35% missing
    when it is in fact complete.
    """
    s = _s(scope_sur)
    if scope_2012 is not None:
        alt = _s(scope_2012)
        s = s.mask(s.eq("") | s.eq("9"), alt)

    out = pd.Series("Unknown", index=s.index, dtype="object")
    out = out.mask(s.eq("0"), "none")
    out = out.mask(s.isin(list("1234567")), "any")
    return out


def urban_rural(ur23: pd.Series, ur13: pd.Series) -> pd.Series:
    """SAP §3: Metro / Urban / Rural, preferring the 2023 vintage where present.

    USDA rural-urban continuum codes as the NCDB 2024 dictionary groups them
    (pp. 37 and 39): 1-3 metro, 4-7 urban, 8-9 rural, blank not available.
    Until 2026-11-14 code 7 was grouped with rural, and the nullable masks let
    a blank code fall through every step into Rural; in the pooled head and
    neck frame that put 4,753 code-7 and 12,541 blank records in the rural
    group.
    """
    picked = _s(ur23).replace("", pd.NA).fillna(_s(ur13))
    x = pd.to_numeric(picked.replace("", pd.NA), errors="coerce")
    out = pd.Series("Unknown", index=ur23.index, dtype="object")
    out = out.mask(x.between(1, 3).fillna(False).astype(bool), "Metro")
    out = out.mask(x.between(4, 7).fillna(False).astype(bool), "Urban")
    out = out.mask(x.between(8, 9).fillna(False).astype(bool), "Rural")
    return out


def surgical_approach(approach: pd.Series) -> pd.Series:
    """SAP §3 surgical approach.

    RX_HOSP_SURG_APPR_2010: 0 open/NOS, 1 robotic, 2 robotic converted to open,
    3 endoscopic, 4 endoscopic converted to open, 5 not applicable / not collected,
    9 unknown. Code 5 is kept distinct from Unknown — it means the field did not
    apply, which is different from an unrecorded value, and the field is blank for
    pre-2010 diagnoses.
    """
    s = _s(approach)
    out = pd.Series("Unknown", index=approach.index, dtype="object")
    out = out.mask(s.eq("0"), "open")
    out = out.mask(s.isin({"1", "2"}), "robotic")
    out = out.mask(s.isin({"3", "4"}), "endoscopic")
    out = out.mask(s.eq("5"), "not_applicable")
    return out


def facility_annual_volume(df: pd.DataFrame) -> pd.Series:
    """SAP §3: qualifying cases per facility per year, within the analytic cohort."""
    key = ["PUF_FACILITY_ID", "YEAR_OF_DIAGNOSIS"]
    counts = df.groupby(key, dropna=False).size().rename("vol")
    return df.set_index(key).index.map(counts).to_series(index=df.index).astype(float)


def build_predictors(df: pd.DataFrame) -> pd.DataFrame:
    """Apply every SAP §3 transform.

    Expects :func:`salivary.features.harmonize.harmonize_staging` and
    :func:`salivary.features.staging.recover_staging` to have run already, so that
    staging, grade and tumor size are era-merged and recovered.
    """
    out = df.copy()

    out["AGE_NUM"] = pd.to_numeric(out["AGE"], errors="coerce")
    sex = _s(out["SEX"])
    out["SEX"] = sex.mask(sex.eq("9") | sex.eq(""), pd.NA)  # SAP §3: exclude code 9
    out["YEAR_NUM"] = pd.to_numeric(out["YEAR_OF_DIAGNOSIS"], errors="coerce")
    out["CDCC"] = cdcc_ordinal(out["CDCC_TOTAL_BEST"])

    crow = pd.to_numeric(out["CROWFLY"].replace("", pd.NA), errors="coerce")
    crow = crow.mask(crow >= 9999)  # NCDB unknown sentinel
    out["CROWFLY_NUM"] = crow
    out["CROWFLY_LOG"] = np.log1p(crow.clip(lower=0))  # SAP §3: log if right-skewed

    out["MED_INC_QUAR_MATCHED"] = match_ses_quartile(
        out["YEAR_OF_DIAGNOSIS"],
        out["MED_INC_QUAR_00"],
        out["MED_INC_QUAR_12"],
        out["MED_INC_QUAR_2016"],
        out["MED_INC_QUAR_2020"],
    )
    out["NO_HSD_QUAR_MATCHED"] = match_ses_quartile(
        out["YEAR_OF_DIAGNOSIS"],
        out["NO_HSD_QUAR_00"],
        out["NO_HSD_QUAR_12"],
        out["NO_HSD_QUAR_2016"],
        out["NO_HSD_QUAR_2020"],
    )
    out["UR_CD_MATCHED"] = urban_rural(out["UR_CD_23"], out["UR_CD_13"])

    out["SITE_GROUP"] = _s(out["PRIMARY_SITE"]).str.upper().map(SITE_LABELS)
    out["HISTOLOGY"] = _s(out["HISTOLOGY"])
    out["HISTOLOGY_LABEL"] = out["HISTOLOGY"].map(HISTOLOGY_LABELS)

    # Grade comes from the era-harmonized preoperative field, never GRADE_PATH.
    out["GRADE_PREOP"] = out["GRADE_PREOP_RAW"].replace("", "Unknown")

    out["RACE_ETHNICITY"] = race_ethnicity(out["RACE"], out["SPANISH_HISPANIC_ORIGIN"])
    # The two components, kept separately so a comparison on one can leave the
    # other's unknowns in the cohort.
    out["HISPANIC_ORIGIN"] = hispanic_origin(out["SPANISH_HISPANIC_ORIGIN"])
    out["RACE_GROUP"] = race_group(out["RACE"])
    out["INSURANCE_STATUS"] = insurance_group(out["INSURANCE_STATUS"])
    out["RX_SUMM_SURGRAD_SEQ"] = radiation_before_surgery(out["RX_SUMM_SURGRAD_SEQ"])
    out["RX_SUMM_SYSTEMIC_SUR_SEQ"] = systemic_sequence(out["RX_SUMM_SYSTEMIC_SUR_SEQ"])
    out["RX_SUMM_SCOPE_REG_LN"] = neck_dissection(
        out["RX_SUMM_SCOPE_REG_LN_SUR"], out.get("RX_SUMM_SCOPE_REG_LN_2012")
    )
    out["RX_HOSP_SURG_APPR_2010"] = surgical_approach(out["RX_HOSP_SURG_APPR_2010"])

    out["FACILITY_ANNUAL_CASE_VOLUME"] = facility_annual_volume(out)

    return out
