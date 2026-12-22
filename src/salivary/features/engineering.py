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

"""Derived preoperative features.

Everything here is a transform of variables the surgical team already has at
planning time — no outcome information and nothing specimen-derived, so the
features add no leakage beyond what SAP §3 already permits.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Ordinal risk tier by histology. Salivary duct and adenocarcinoma NOS are the
# aggressive high-grade subtypes; acinic cell is the indolent end of the spectrum.
# Assigned from published subtype behavior rather than from this cohort's event
# rates, which would leak the outcome into a predictor.
HISTOLOGY_RISK = {
    "salivary_duct": 3,
    "adenocarcinoma_NOS": 3,
    "polymorphous": 2,
    "adenoid_cystic": 2,
    "ca_in_pleomorphic_adenoma": 2,
    "mucoepidermoid": 1,
    "epithelial_myoepithelial": 1,
    "acinic_cell": 0,
}

_CDCC_NUM = {"0": 0.0, "1": 1.0, "2+": 2.0, "Unknown": np.nan}


def volume_tertile(volume: pd.Series) -> pd.Series:
    """Facility annual case volume as low/mid/high tertiles (SAP §7.3)."""
    vol = pd.to_numeric(volume, errors="coerce")
    out = pd.Series("Unknown", index=volume.index, dtype="object")
    try:
        binned = pd.qcut(vol.rank(method="first"), 3, labels=["low", "mid", "high"])
        out = binned.astype("object").where(binned.notna(), "Unknown")
    except ValueError:  # too few distinct values to form tertiles
        pass
    return out


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the derived numeric features listed in config.ENGINEERED_FEATURES."""
    out = df.copy()

    age = pd.to_numeric(out["AGE_NUM"], errors="coerce")
    out["AGE_SQ"] = (age / 10.0) ** 2

    cdcc = out["CDCC"].map(_CDCC_NUM)
    # Age-comorbidity interaction: a high Charlson score carries different
    # perioperative weight at 40 than at 80.
    out["AGE_CDCC"] = age * cdcc

    vol = pd.to_numeric(out["FACILITY_ANNUAL_CASE_VOLUME"], errors="coerce")
    out["VOL_LOG"] = np.log1p(vol.fillna(0))
    out["VOL_TERTILE"] = volume_tertile(vol)

    label = out["HISTOLOGY_LABEL"] if "HISTOLOGY_LABEL" in out.columns else out["HISTOLOGY"]
    out["HIST_RISK"] = label.map(HISTOLOGY_RISK).astype(float)

    out["ACADEMIC"] = (
        out["FACILITY_TYPE_CD"].astype("string").str.strip().eq("3").astype(int)
    )
    return out
