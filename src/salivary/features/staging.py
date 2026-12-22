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

"""Recover clinical stage from every preoperative source before falling back to Unknown.

After harmonization (:mod:`salivary.features.harmonize`) a chunk of rows still
carry no stage group — either genuinely blank, or coded ``TX``/``NX``/``99``
meaning "not assessable". Rather than dumping all of those into one Unknown
bucket, this module walks a cascade that recovers what is derivable and records
*how* each value was obtained:

    1. recorded          stage group is present in the registry
    2. derived_from_tnm  group is blank but cT/cN are present -> apply AJCC rules
    3. derived_from_size group and cT are blank but tumor size is -> size-based cT
    4. unknown           nothing preoperative supports a value

Everything here is preoperative by construction. Pathologic T/N and
ANALYTIC_STAGE_GROUP are *not* consulted, because in a fully-resected cohort those
are specimen-derived and SAP §3 restricts predictors to preoperative knowledge.
They are used only by :func:`validate_against_pathologic`, which scores the
recovery rather than feeding it.

AJCC major salivary gland staging (7th/8th; the group rules coincide):

    T1   <=2 cm, no extraparenchymal extension
    T2   >2 to <=4 cm, no extraparenchymal extension
    T3   >4 cm and/or extraparenchymal extension
    T4a  invades skin, mandible, ear canal, or facial nerve
    T4b  invades skull base / pterygoid plates, or encases carotid

    Stage I     T1 N0
    Stage II    T2 N0
    Stage III   T3 N0, or T1-T3 N1
    Stage IVA   T4a N0-N1, or T1-T4a N2
    Stage IVB   T4b any N, or any T N3
    (Stage IVC = M1 — excluded at cohort entry by SAP §1.2(b).)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# Size cutoffs in millimetres.
T1_MAX_MM = 20.0
T2_MAX_MM = 40.0

_T_ORDER = {"T0": 0, "Tis": 0, "T1": 1, "T2": 2, "T3": 3, "T4": 4, "T4a": 4, "T4b": 4}
_N_ORDER = {
    "N0": 0,
    "N1": 1,
    "N2": 2,
    "N2a": 2,
    "N2b": 2,
    "N2c": 2,
    "N3": 3,
    "N3a": 3,
    "N3b": 3,
}
_STAGE_ORDER = {"0": 0, "I": 1, "II": 2, "III": 3, "IVA": 4, "IVB": 5}


def t_from_size(size_mm: pd.Series) -> pd.Series:
    """Infer clinical T from tumor size alone.

    Size discriminates T1 from T2 cleanly, but T3 and T4 both require extension
    findings that size cannot supply. A tumor >4 cm is at least T3, so that is
    what we assign; we never infer T4 from size, which would overstage. The result
    is therefore a floor on T, and rows recovered this way are flagged so the
    conservatism is visible downstream.
    """
    out = pd.Series("", index=size_mm.index, dtype="string")
    out = out.mask(size_mm.le(T1_MAX_MM), "T1")
    out = out.mask(size_mm.gt(T1_MAX_MM) & size_mm.le(T2_MAX_MM), "T2")
    out = out.mask(size_mm.gt(T2_MAX_MM), "T3")
    return out


def stage_group_from_tn(t: pd.Series, n: pd.Series) -> pd.Series:
    """Apply AJCC salivary grouping rules to clinical T and N (M0 assumed).

    M0 is safe to assume: SAP §1.2(b) removes every M1 case at cohort entry.
    """
    t_ord = t.map(_T_ORDER)
    n_ord = n.map(_N_ORDER)
    is_t4b = t.eq("T4b")
    is_t4a = t.isin(["T4a", "T4"])

    out = pd.Series("", index=t.index, dtype="string")
    both = t_ord.notna() & n_ord.notna()

    # Work from the least advanced group upward so later masks win.
    out = out.mask(both & t_ord.eq(1) & n_ord.eq(0), "I")
    out = out.mask(both & t_ord.eq(2) & n_ord.eq(0), "II")
    out = out.mask(both & t_ord.eq(3) & n_ord.eq(0), "III")
    out = out.mask(both & t_ord.le(3) & n_ord.eq(1), "III")
    out = out.mask(both & is_t4a & n_ord.le(1), "IVA")
    out = out.mask(both & t_ord.le(4) & n_ord.eq(2) & ~is_t4b, "IVA")
    out = out.mask(both & is_t4b, "IVB")
    out = out.mask(both & n_ord.eq(3), "IVB")
    # T0/Tis with N0 has no salivary stage group; leave blank rather than invent one.
    return out


def recover_staging(df: pd.DataFrame) -> pd.DataFrame:
    """Run the recovery cascade and attach final staging columns + provenance.

    Adds:
      ``CT_STAGE`` / ``CN_STAGE`` / ``CSTAGE_GROUP``  final values ('Unknown' if unrecoverable)
      ``STAGE_SOURCE``        recorded | derived_from_tnm | derived_from_size | unknown
      ``CT_SOURCE``           recorded | derived_from_size | unknown
      ``STAGE_DERIVED``       1 when the group was computed rather than read
      ``STAGE_UNRECOVERABLE`` 1 when no preoperative source supported a value
      ``STAGE_ORD`` / ``T_ORD`` / ``N_ORD``  ordinal encodings, NaN when unknown
    """
    out = df.copy()

    ct_raw = out["CT_RAW"].astype("string").fillna("")
    cn_raw = out["CN_RAW"].astype("string").fillna("")
    stage_raw = out["CSTAGE_RAW"].astype("string").fillna("")
    size_mm = pd.to_numeric(out["TUMOR_SIZE_MM"], errors="coerce")

    # --- step 1: clinical T, recovering TX/blank from size ---------------------
    ct = ct_raw.copy()
    ct_source = pd.Series("unknown", index=out.index, dtype="object")
    ct_source = ct_source.mask(ct.ne(""), "recorded")

    size_t = t_from_size(size_mm)
    fill_t = ct.eq("") & size_t.ne("")
    ct = ct.mask(fill_t, size_t)
    ct_source = ct_source.mask(fill_t, "derived_from_size")

    # --- step 2: clinical N ----------------------------------------------------
    # NX has no preoperative surrogate: nodal status needs imaging or exam findings
    # that the PUF does not carry, and pathologic N is postoperative. Left unknown.
    cn = cn_raw.copy()
    cn_source = pd.Series("unknown", index=out.index, dtype="object")
    cn_source = cn_source.mask(cn.ne(""), "recorded")

    # --- step 3: stage group ---------------------------------------------------
    stage = stage_raw.copy()
    stage_source = pd.Series("unknown", index=out.index, dtype="object")
    stage_source = stage_source.mask(stage.ne(""), "recorded")

    derived = stage_group_from_tn(ct, cn)
    fill_stage = stage.eq("") & derived.ne("")
    stage = stage.mask(fill_stage, derived)
    # Attribute the derivation to whichever input was itself recovered.
    stage_source = stage_source.mask(
        fill_stage & ct_source.eq("derived_from_size"), "derived_from_size"
    )
    stage_source = stage_source.mask(
        fill_stage & ct_source.ne("derived_from_size"), "derived_from_tnm"
    )

    out["CT_STAGE"] = ct.replace("", "Unknown")
    out["CN_STAGE"] = cn.replace("", "Unknown")
    out["CSTAGE_GROUP"] = stage.replace("", "Unknown")
    out["CT_SOURCE"] = ct_source
    out["CN_SOURCE"] = cn_source
    out["STAGE_SOURCE"] = stage_source
    out["STAGE_DERIVED"] = stage_source.isin(
        ["derived_from_tnm", "derived_from_size"]
    ).astype(int)
    out["STAGE_UNRECOVERABLE"] = stage_source.eq("unknown").astype(int)

    out["T_ORD"] = ct.map(_T_ORDER).astype(float)
    out["N_ORD"] = cn.map(_N_ORDER).astype(float)
    out["STAGE_ORD"] = stage.map(_STAGE_ORDER).astype(float)

    return out


def recovery_report(df: pd.DataFrame) -> dict[str, Any]:
    """Quantify what the cascade recovered, stage by stage."""
    n = int(len(df))

    def share(mask: pd.Series) -> float:
        return round(float(mask.mean()), 4)

    stage_src = df["STAGE_SOURCE"].value_counts()
    ct_src = df["CT_SOURCE"].value_counts()

    return {
        "n": n,
        "stage_group": {
            "counts_by_source": {k: int(v) for k, v in stage_src.items()},
            "missing_before_recovery": share(df["CSTAGE_RAW"].astype("string").fillna("").eq("")),
            "missing_after_recovery": share(df["STAGE_UNRECOVERABLE"].eq(1)),
            "n_recovered": int(df["STAGE_DERIVED"].sum()),
        },
        "clinical_T": {
            "counts_by_source": {k: int(v) for k, v in ct_src.items()},
            "missing_before_recovery": share(df["CT_RAW"].astype("string").fillna("").eq("")),
            "missing_after_recovery": share(df["CT_STAGE"].eq("Unknown")),
        },
        "clinical_N": {
            "missing_after_recovery": share(df["CN_STAGE"].eq("Unknown")),
            "note": "NX has no preoperative surrogate in the PUF; not recovered by design.",
        },
        "tumor_size": {
            "missing": share(df["TUMOR_SIZE_MM"].isna()),
        },
    }


def validate_derivation(df: pd.DataFrame) -> dict[str, Any]:
    """Check derived stage groups against recorded ones where both exist.

    Applies the AJCC rules to rows that already carry a recorded group and asks how
    often the rule reproduces the registry value. Low agreement would mean the
    grouping logic is wrong, and that the derived rows should not be trusted.
    """
    recorded = df["CSTAGE_RAW"].astype("string").fillna("")
    has_recorded = recorded.ne("")
    predicted = stage_group_from_tn(
        df["CT_STAGE"].astype("string").replace("Unknown", ""),
        df["CN_STAGE"].astype("string").replace("Unknown", ""),
    )
    both = has_recorded & predicted.ne("")
    if not both.any():
        return {"n_comparable": 0, "note": "no rows carry both a recorded and derivable group"}

    agree = (recorded[both] == predicted[both])
    confusion = (
        pd.crosstab(recorded[both], predicted[both])
        .astype(int)
        .to_dict()
    )
    return {
        "n_comparable": int(both.sum()),
        "exact_agreement": round(float(agree.mean()), 4),
        "confusion_recorded_by_derived": {
            str(k): {str(kk): int(vv) for kk, vv in v.items()} for k, v in confusion.items()
        },
    }


def validate_against_pathologic(df: pd.DataFrame) -> dict[str, Any]:
    """Compare recovered clinical stage against pathologic stage (post-hoc only).

    Clinical and pathologic stage legitimately disagree — that is upstaging, not
    error — so this is reported as context on the recovery's plausibility, never
    used to correct a value or to select a model.
    """
    if "TNM_PATH_STAGE_GROUP" not in df.columns:
        return {"available": False}

    from salivary.features.harmonize import coalesce_era, normalize_stage_group

    path_raw, _ = coalesce_era(
        df["TNM_PATH_STAGE_GROUP"],
        df.get("AJCC_TNM_PATH_STG_GRP", pd.Series("", index=df.index)),
        {"", "88", "99", "888", "999", "UNK", "NA"},
    )
    path = normalize_stage_group(path_raw)
    clin = df["CSTAGE_GROUP"].astype("string").replace("Unknown", "")

    out: dict[str, Any] = {"available": True}
    for label, mask in [
        ("recorded_clinical", df["STAGE_SOURCE"].eq("recorded")),
        ("derived_clinical", df["STAGE_DERIVED"].eq(1)),
    ]:
        sel = mask & path.ne("") & clin.ne("")
        if not sel.any():
            out[label] = {"n": 0}
            continue
        c_ord = clin[sel].map(_STAGE_ORDER)
        p_ord = path[sel].map(_STAGE_ORDER)
        out[label] = {
            "n": int(sel.sum()),
            "exact_agreement": round(float((clin[sel] == path[sel]).mean()), 4),
            "within_one_group": round(float((c_ord - p_ord).abs().le(1).mean()), 4),
            "mean_signed_gap_clin_minus_path": round(float((c_ord - p_ord).mean()), 4),
        }
    return out
