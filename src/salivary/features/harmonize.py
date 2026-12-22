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

"""Merge NCDB's era-split field families into single analysis variables.

NCDB retires a field and opens a replacement when a coding standard changes, and
the PUF keeps both columns forever. The two members of a pair are perfectly
complementary — every row is blank in exactly one of them — so reading only the
older member makes a well-populated variable look catastrophically missing:

    field                     all    2004-17   2018+
    TNM_CLIN_T               40.3%     11.0%    100%     <- AJCC 6th/7th
    AJCC_TNM_CLIN_T          75.3%      100%   25.1%     <- AJCC 8th
    -> harmonized            ~15.6%

The pairs handled here:

    clinical T/N/M/group   TNM_CLIN_*         (<=2017)  | AJCC_TNM_CLIN_*   (2018+)
    tumor size             TUMOR_SIZE         (<=2015)  | TUMOR_SIZE_SUMMARY_2016 (2016+)
    grade                  GRADE              (<=2017)  | GRADE_CLIN        (2018+)

The two eras also use different *notation* for the same concept (``c1`` vs
``cT1``, numeric grade vs letter grade), so each harmonizer normalizes to one
vocabulary rather than just coalescing the raw strings.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

# Values meaning "not assessable / unknown", as opposed to a real category.
_T_UNKNOWN = {"", "X", "TX", "88", "99", "888", "999", "NA"}
_STAGE_UNKNOWN = {"", "88", "99", "888", "999", "UNK", "NA"}

# NCDB tumor-size sentinels. Sizes are recorded in millimetres.
_SIZE_UNKNOWN = {"", "989", "990", "991", "992", "993", "994", "995", "996", "997", "998", "999"}

# Largest credible major-salivary tumor dimension; see harmonize_tumor_size_mm.
IMPLAUSIBLE_SIZE_MM = 200.0


def _clean(s: pd.Series) -> pd.Series:
    return s.astype("string").fillna("").str.strip().str.upper()


def coalesce_era(
    early: pd.Series,
    late: pd.Series,
    unknown: set[str],
) -> tuple[pd.Series, pd.Series]:
    """Combine an early-era and late-era field, preferring whichever holds a real value.

    Returns ``(value, source)`` where source is ``early`` / ``late`` / ``none`` so
    downstream code can audit which registry era supplied each row.
    """
    e, l = _clean(early), _clean(late)
    e_ok = ~e.isin(unknown)
    l_ok = ~l.isin(unknown)

    value = pd.Series("", index=early.index, dtype="string")
    source = pd.Series("none", index=early.index, dtype="object")

    # Prefer the early field where present; late fills the rest. The families do
    # not overlap in practice, so precedence only matters for stray dual-coded rows.
    value = value.mask(l_ok, l)
    source = source.mask(l_ok, "late")
    value = value.mask(e_ok, e)
    source = source.mask(e_ok, "early")
    return value, source


def normalize_t(raw: pd.Series) -> pd.Series:
    """Normalize clinical T to T0/T1/T2/T3/T4a/T4b/Tis, or '' when not assessable.

    Handles both AJCC 6th/7th notation (``c1``, ``c4A``) and 8th (``cT1``, ``cT4a``).
    """
    s = _clean(raw)
    s = s.str.replace(r"^[CP]", "", regex=True)  # strip c/p prefix
    s = s.str.replace(r"^T", "", regex=True)  # strip T
    s = s.str.replace(r"\s", "", regex=True)

    out = pd.Series("", index=raw.index, dtype="string")
    out = out.mask(s.eq("IS"), "Tis")
    out = out.mask(s.eq("0"), "T0")
    out = out.mask(s.eq("1"), "T1")
    out = out.mask(s.eq("2"), "T2")
    out = out.mask(s.eq("3"), "T3")
    out = out.mask(s.eq("4A"), "T4a")
    out = out.mask(s.eq("4B"), "T4b")
    # Bare "4" without a/b subdivision — keep as T4 rather than guessing.
    out = out.mask(s.eq("4"), "T4")
    return out


def normalize_n(raw: pd.Series) -> pd.Series:
    """Normalize clinical N to N0/N1/N2/N2a/N2b/N2c/N3/N3a/N3b, or '' if not assessable."""
    s = _clean(raw)
    s = s.str.replace(r"^[CP]", "", regex=True)
    s = s.str.replace(r"^N", "", regex=True)
    s = s.str.replace(r"\s", "", regex=True)

    valid = {"0", "1", "2", "2A", "2B", "2C", "3", "3A", "3B"}
    out = pd.Series("", index=raw.index, dtype="string")
    ok = s.isin(valid)
    # "2B" -> "N2b"
    normalized = "N" + s.str[0] + s.str[1:].str.lower()
    out = out.mask(ok, normalized)
    return out


def normalize_stage_group(raw: pd.Series) -> pd.Series:
    """Normalize AJCC stage group to 0/I/II/III/IVA/IVB, or '' when unknown."""
    s = _clean(raw).str.replace(r"\s", "", regex=True)
    mapping = {
        "0": "0",
        "1": "I",
        "I": "I",
        "1A": "I",
        "1B": "I",
        "2": "II",
        "II": "II",
        "2A": "II",
        "2B": "II",
        "3": "III",
        "III": "III",
        "4": "IVA",
        "4A": "IVA",
        "IVA": "IVA",
        "4B": "IVB",
        "IVB": "IVB",
    }
    out = pd.Series("", index=raw.index, dtype="string")
    for k, v in mapping.items():
        out = out.mask(s.eq(k), v)
    return out


def harmonize_tumor_size_mm(
    size_early: pd.Series,
    size_late: pd.Series,
    year: pd.Series,
) -> pd.Series:
    """Clinical tumor size in millimetres, or NaN when unknown.

    ``TUMOR_SIZE`` covers diagnoses through 2015; ``TUMOR_SIZE_SUMMARY_2016``
    takes over from 2016. NCDB codes 000 as "no mass" and 990-999 as
    range/unknown descriptors, none of which are usable as a measurement.
    """
    e, l = _clean(size_early), _clean(size_late)
    yr = pd.to_numeric(year, errors="coerce")

    picked = pd.Series("", index=size_early.index, dtype="string")
    picked = picked.mask(yr.lt(2016), e)
    picked = picked.mask(yr.ge(2016), l)
    # If the era-appropriate field is empty, fall back to the other one.
    other = pd.Series("", index=size_early.index, dtype="string")
    other = other.mask(yr.lt(2016), l)
    other = other.mask(yr.ge(2016), e)
    picked = picked.mask(picked.isin(_SIZE_UNKNOWN), other)

    mm = pd.to_numeric(picked, errors="coerce")
    # 000 = no mass found. 989 means "989 mm or larger" and 990-998 are range
    # descriptors — all sentinels, not measurements, so none is usable as a size.
    mm = mm.mask(mm.le(0))
    mm = mm.mask(mm.ge(989))

    # Winsorize implausible sizes. A major salivary gland tumor above ~20 cm is not
    # anatomically credible; the 82 such rows here run to 90 cm, which is the
    # signature of a cm-entered-as-mm transcription error. Capping preserves their
    # rank as "large" without letting a 90 cm value dominate a scaled feature —
    # dropping them would discard genuinely large tumors along with the typos.
    mm = mm.clip(upper=IMPLAUSIBLE_SIZE_MM)
    return mm


def harmonize_grade(
    grade_early: pd.Series,
    grade_clin: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Preoperative grade as low/high, plus the source era.

    ``GRADE`` (numeric 1-4) covers <=2017; ``GRADE_CLIN`` (letter A-D) covers 2018+.
    SAP §3 groups well/moderate as low and poor/undifferentiated as high. Note that
    ``GRADE_PATH`` is deliberately NOT consulted here — it is derived from the
    resection specimen and so is unavailable at preoperative planning.
    """
    e = _clean(grade_early)
    c = _clean(grade_clin)

    num = pd.Series("", index=grade_early.index, dtype="string")
    num = num.mask(e.isin({"1", "2"}), "low")
    num = num.mask(e.isin({"3", "4"}), "high")

    letter = pd.Series("", index=grade_early.index, dtype="string")
    letter = letter.mask(c.isin({"A", "B"}), "low")
    letter = letter.mask(c.isin({"C", "D"}), "high")

    out = pd.Series("", index=grade_early.index, dtype="string")
    source = pd.Series("none", index=grade_early.index, dtype="object")
    out = out.mask(letter.ne(""), letter)
    source = source.mask(letter.ne(""), "grade_clin")
    out = out.mask(num.ne(""), num)
    source = source.mask(num.ne(""), "grade_numeric")
    return out, source


def harmonize_staging(df: pd.DataFrame) -> pd.DataFrame:
    """Attach harmonized clinical T/N/M, stage group, size and grade.

    Adds ``*_RAW`` columns holding the normalized-but-not-yet-recovered values so
    that :mod:`salivary.features.staging` can measure exactly how much its
    derivation cascade recovers on top of plain harmonization.
    """
    out = df.copy()
    year = out["YEAR_OF_DIAGNOSIS"]

    t_raw, t_src = coalesce_era(out["TNM_CLIN_T"], out["AJCC_TNM_CLIN_T"], _T_UNKNOWN)
    n_raw, n_src = coalesce_era(out["TNM_CLIN_N"], out["AJCC_TNM_CLIN_N"], _T_UNKNOWN)
    m_raw, _ = coalesce_era(out["TNM_CLIN_M"], out["AJCC_TNM_CLIN_M"], _T_UNKNOWN)
    g_raw, g_src = coalesce_era(
        out["TNM_CLIN_STAGE_GROUP"], out["AJCC_TNM_CLIN_STG_GRP"], _STAGE_UNKNOWN
    )

    out["CT_RAW"] = normalize_t(t_raw)
    out["CN_RAW"] = normalize_n(n_raw)
    out["CM_RAW"] = _clean(m_raw)
    out["CSTAGE_RAW"] = normalize_stage_group(g_raw)
    out["CT_ERA_SOURCE"] = t_src
    out["CN_ERA_SOURCE"] = n_src
    out["CSTAGE_ERA_SOURCE"] = g_src

    out["TUMOR_SIZE_MM"] = harmonize_tumor_size_mm(
        out["TUMOR_SIZE"], out["TUMOR_SIZE_SUMMARY_2016"], year
    )
    out["TUMOR_SIZE_CM"] = out["TUMOR_SIZE_MM"] / 10.0
    # Even within the plausible range, size is right-skewed (most tumors 1-4 cm with
    # a long upper tail), so SAP §3's "log-transform if right-skewed" rule applies
    # here just as it does to CROWFLY. The log form is what enters the model.
    out["TUMOR_SIZE_LOG"] = np.log1p(out["TUMOR_SIZE_MM"])

    grade, grade_src = harmonize_grade(out["GRADE"], out["GRADE_CLIN"])
    out["GRADE_PREOP_RAW"] = grade
    out["GRADE_ERA_SOURCE"] = grade_src

    return out


def harmonization_gain(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Before/after missingness for every harmonized variable.

    The "before" figures apply the *same* normalizer to each era field in
    isolation, so the comparison is apples-to-apples. Reading the raw column and
    counting only blanks would understate the baseline, because notations like
    ``cX``/``cTX`` ("cannot be assessed") carry no stage information but are not
    blank. Reported in the §4.2 audit so the recovery is auditable, not asserted.
    """

    def frac_blank(s: pd.Series) -> float:
        return round(float(_clean(s).eq("").mean()), 4)

    gains: dict[str, dict[str, float]] = {}
    pairs = [
        ("clinical_T", "TNM_CLIN_T", "AJCC_TNM_CLIN_T", "CT_RAW", normalize_t),
        ("clinical_N", "TNM_CLIN_N", "AJCC_TNM_CLIN_N", "CN_RAW", normalize_n),
        (
            "clinical_stage_group",
            "TNM_CLIN_STAGE_GROUP",
            "AJCC_TNM_CLIN_STG_GRP",
            "CSTAGE_RAW",
            normalize_stage_group,
        ),
    ]
    for label, early, late, merged, norm in pairs:
        if merged not in df.columns:
            continue
        before_e = frac_blank(norm(df[early]))
        after = frac_blank(df[merged])
        gains[label] = {
            "missing_early_field_alone": before_e,
            "missing_late_field_alone": frac_blank(norm(df[late])),
            "missing_after_harmonization": after,
            "absolute_gain": round(before_e - after, 4),
        }

    if "GRADE_PREOP_RAW" in df.columns:
        solo, _ = harmonize_grade(df["GRADE"], pd.Series("", index=df.index))
        before = frac_blank(solo)
        after = frac_blank(df["GRADE_PREOP_RAW"])
        gains["grade_preop"] = {
            "missing_early_field_alone": before,
            "missing_late_field_alone": frac_blank(
                harmonize_grade(pd.Series("", index=df.index), df["GRADE_CLIN"])[0]
            ),
            "missing_after_harmonization": after,
            "absolute_gain": round(before - after, 4),
        }

    if "TUMOR_SIZE_MM" in df.columns:
        zero = pd.Series("", index=df.index)
        yr = df["YEAR_OF_DIAGNOSIS"]
        before = round(
            float(harmonize_tumor_size_mm(df["TUMOR_SIZE"], zero, yr).isna().mean()), 4
        )
        after = round(float(df["TUMOR_SIZE_MM"].isna().mean()), 4)
        gains["tumor_size"] = {
            "missing_early_field_alone": before,
            "missing_late_field_alone": round(
                float(
                    harmonize_tumor_size_mm(zero, df["TUMOR_SIZE_SUMMARY_2016"], yr)
                    .isna()
                    .mean()
                ),
                4,
            ),
            "missing_after_harmonization": after,
            "absolute_gain": round(before - after, 4),
        }
    return gains
