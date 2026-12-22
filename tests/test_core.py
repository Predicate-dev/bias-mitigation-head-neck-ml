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

"""Correctness tests for the logic that would fail silently.

Focused on the pieces where a bug produces plausible-looking numbers rather than an
exception: the era-split normalizers, the AJCC grouping rules, the tumor-size
sentinel handling, and the statistical comparisons. Run with:

    PYTHONPATH=src python -m pytest tests/ -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from salivary.evaluation.calibration import calibration_slope_intercept, calibration_table
from salivary.evaluation.comparison import continuous_nri, delong_test
from salivary.evaluation.dca import net_benefit
from salivary.evaluation.metrics import sensitivity_at_specificity
from salivary.features.harmonize import (
    coalesce_era,
    harmonize_tumor_size_mm,
    normalize_n,
    normalize_stage_group,
    normalize_t,
)
from salivary.features.outcomes import _compose, build_outcomes, extended_los
from salivary.features.staging import stage_group_from_tn, t_from_size
from salivary.missing.audit import missing_fraction


# --------------------------------------------------------------------------
# Era-split normalization
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        # AJCC 6th/7th notation (pre-2018) and 8th notation (2018+) must land together.
        (["c1", "cT1"], ["T1", "T1"]),
        (["c4A", "cT4a"], ["T4a", "T4a"]),
        (["c4B", "cT4b"], ["T4b", "T4b"]),
        # "cannot be assessed" carries no stage information and must not become a level.
        (["cX", "cTX", "88", "99", ""], ["", "", "", "", ""]),
    ],
)
def test_normalize_t_handles_both_eras(raw, expected):
    assert list(normalize_t(pd.Series(raw))) == expected


def test_normalize_n_handles_both_eras():
    got = list(normalize_n(pd.Series(["c0", "cN0", "c2B", "cN2b", "c3", "cX", ""])))
    assert got == ["N0", "N0", "N2b", "N2b", "N3", "", ""]


def test_normalize_stage_group():
    got = list(normalize_stage_group(pd.Series(["1", "I", "4A", "IVA", "4B", "99", "88", ""])))
    assert got == ["I", "I", "IVA", "IVA", "IVB", "", "", ""]


def test_coalesce_era_prefers_populated_field_and_records_source():
    early = pd.Series(["c1", "", ""])
    late = pd.Series(["", "cT2", ""])
    value, source = coalesce_era(early, late, {""})
    assert list(value) == ["C1", "CT2", ""]
    assert list(source) == ["early", "late", "none"]


# --------------------------------------------------------------------------
# AJCC salivary staging rules
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "t,n,expected",
    [
        ("T1", "N0", "I"),
        ("T2", "N0", "II"),
        ("T3", "N0", "III"),
        ("T1", "N1", "III"),
        ("T3", "N1", "III"),
        ("T4a", "N0", "IVA"),
        ("T4a", "N1", "IVA"),
        ("T1", "N2b", "IVA"),
        ("T4a", "N2", "IVA"),
        ("T4b", "N0", "IVB"),
        ("T4b", "N2b", "IVB"),
        ("T1", "N3", "IVB"),
        ("T4b", "N3", "IVB"),
    ],
)
def test_stage_group_from_tn(t, n, expected):
    got = stage_group_from_tn(pd.Series([t], dtype="string"), pd.Series([n], dtype="string"))
    assert got.iloc[0] == expected


def test_stage_group_blank_when_input_missing():
    got = stage_group_from_tn(
        pd.Series(["T1", ""], dtype="string"), pd.Series(["", "N0"], dtype="string")
    )
    assert list(got) == ["", ""]


def test_t4b_takes_precedence_over_n2():
    """T4b is stage IVB regardless of N — the N2->IVA rule must not win."""
    got = stage_group_from_tn(
        pd.Series(["T4b"], dtype="string"), pd.Series(["N2b"], dtype="string")
    )
    assert got.iloc[0] == "IVB"


# --------------------------------------------------------------------------
# Size-based T recovery
# --------------------------------------------------------------------------

def test_t_from_size_cutoffs():
    got = list(t_from_size(pd.Series([1.0, 20.0, 20.1, 40.0, 40.1, 150.0, np.nan])))
    assert got == ["T1", "T1", "T2", "T2", "T3", "T3", ""]


def test_t_from_size_never_infers_t4():
    """T4 requires extension findings size cannot supply; inferring it would overstage."""
    got = set(t_from_size(pd.Series(np.arange(1.0, 200.0, 1.0))))
    assert not {"T4", "T4a", "T4b"} & got


# --------------------------------------------------------------------------
# Tumor size sentinels
# --------------------------------------------------------------------------

def test_tumor_size_sentinels_become_nan():
    """000 = no mass, 989 = '989mm or larger', 990-999 = descriptors. None is a size."""
    blank = pd.Series([""] * 5)
    mm = harmonize_tumor_size_mm(
        pd.Series(["020", "000", "989", "999", "998"]), blank, pd.Series([2010] * 5)
    )
    assert mm.iloc[0] == 20.0
    assert mm.iloc[1:].isna().all()


def test_tumor_size_winsorized_at_implausible_threshold():
    blank = pd.Series([""] * 2)
    mm = harmonize_tumor_size_mm(
        pd.Series(["400", "150"]), blank, pd.Series([2010] * 2)
    )
    assert mm.iloc[0] == 200.0  # capped
    assert mm.iloc[1] == 150.0  # untouched


def test_tumor_size_picks_era_appropriate_field():
    early, late = pd.Series(["030", "030"]), pd.Series(["050", "050"])
    mm = harmonize_tumor_size_mm(early, late, pd.Series([2010, 2020]))
    assert list(mm) == [30.0, 50.0]


# --------------------------------------------------------------------------
# Outcome composition (SAP §2.2)
# --------------------------------------------------------------------------

def test_composite_rules():
    comp = pd.DataFrame(
        {
            "a": pd.array([1, 0, 0, 1], dtype="Int64"),
            "b": pd.array([0, 0, pd.NA, pd.NA], dtype="Int64"),
        }
    )
    y, analytic = _compose(comp)
    # any component == 1 -> 1, even with another component missing
    assert y.iloc[0] == 1 and analytic.iloc[0] == 1
    # all known and zero -> 0
    assert y.iloc[1] == 0 and analytic.iloc[1] == 1
    # a missing component with no positive -> excluded
    assert pd.isna(y.iloc[2]) and analytic.iloc[2] == 0
    # a positive settles it despite the missing component
    assert y.iloc[3] == 1 and analytic.iloc[3] == 1


def test_unplanned_readmission_codes():
    """READM_HOSP_30_DAYS: 1 (unplanned) and 3 (planned + unplanned) are events,
    0 (none) and 2 (planned only) are non-events, 9 / blank are missing.

    This is the readmission endpoint of the manuscript, so the mapping is pinned
    here rather than trusted to a comment.
    """
    n = 6
    df = pd.DataFrame({
        "READM_HOSP_30_DAYS": ["0", "1", "2", "3", "9", ""],
        "PUF_30_DAY_MORT_CD": ["0"] * n,
        "PUF_90_DAY_MORT_CD": ["0"] * n,
        "SURG_DISCHARGE_DAYS": ["2"] * n,
        "DX_LASTCONTACT_DEATH_MONTHS": ["12"] * n,
        "PUF_VITAL_STATUS": ["1"] * n,
    })
    got = build_outcomes(df)["OUT_READMIT_UNPLANNED"]
    assert list(got[:4]) == [0, 1, 0, 1]
    assert pd.isna(got.iloc[4]) and pd.isna(got.iloc[5])


def test_extended_los_threshold_and_missing():
    los = pd.Series([0.0, 2.0, 3.0, 10.0, np.nan])
    got = extended_los(los, 3)
    assert list(got[:4]) == [0, 0, 1, 1]
    assert pd.isna(got.iloc[4])


# --------------------------------------------------------------------------
# Missingness audit
# --------------------------------------------------------------------------

def test_audit_counts_unknown_labels_as_missing():
    """The whole point of the audit fix: post-transform 'Unknown' is still missing."""
    s = pd.Series(["low", "high", "Unknown", "Other/Unknown", ""])
    assert missing_fraction(s) == pytest.approx(0.6)


def test_audit_does_not_count_none_category_as_missing():
    """'none' is a real answer (no neoadjuvant RT, no neck dissection), not absence."""
    assert missing_fraction(pd.Series(["none", "before", "none"])) == 0.0


# --------------------------------------------------------------------------
# Statistical comparisons
# --------------------------------------------------------------------------

@pytest.fixture
def paired_predictions():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 900)
    a = np.clip(y * 0.30 + rng.normal(0.5, 0.25, 900), 0, 1)
    b = np.clip(y * 0.12 + rng.normal(0.5, 0.30, 900), 0, 1)
    return y, a, b


def test_delong_auc_matches_sklearn(paired_predictions):
    y, a, b = paired_predictions
    d = delong_test(y, a, b)
    assert d["auc_a"] == pytest.approx(roc_auc_score(y, a), abs=1e-3)
    assert d["auc_b"] == pytest.approx(roc_auc_score(y, b), abs=1e-3)


def test_delong_symmetric_under_swap(paired_predictions):
    y, a, b = paired_predictions
    d1, d2 = delong_test(y, a, b), delong_test(y, b, a)
    assert d1["p_value"] == pytest.approx(d2["p_value"])
    assert d1["auc_difference"] == pytest.approx(-d2["auc_difference"])


def test_delong_identical_models_not_significant(paired_predictions):
    y, a, _ = paired_predictions
    d = delong_test(y, a, a)
    assert d["auc_difference"] == pytest.approx(0.0)
    assert not d.get("significant_at_0.05", False)


def test_nri_antisymmetric_and_zero_against_self(paired_predictions):
    y, a, b = paired_predictions
    n1 = continuous_nri(y, a, b, n_boot=100, seed=1)
    n2 = continuous_nri(y, b, a, n_boot=100, seed=1)
    assert n1["nri"] == pytest.approx(-n2["nri"])
    assert continuous_nri(y, a, a, n_boot=50, seed=1)["nri"] == pytest.approx(0.0)


def test_sensitivity_at_specificity_bounds_and_perfect_case():
    y = np.array([0, 0, 0, 0, 1, 1])
    perfect = np.array([0.1, 0.2, 0.3, 0.4, 0.9, 0.95])
    assert sensitivity_at_specificity(y, perfect, 0.90) == pytest.approx(1.0)
    assert 0.0 <= sensitivity_at_specificity(y, np.full(6, 0.5), 0.90) <= 1.0


def test_net_benefit_treat_all_equals_prevalence_at_zero_threshold():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    # At a vanishing threshold everyone is treated, so net benefit -> prevalence.
    assert net_benefit(y, np.full(10, 1.0), 1e-9) == pytest.approx(0.2, abs=1e-6)


def test_calibration_slope_recovers_unity_on_calibrated_predictions():
    rng = np.random.default_rng(7)
    p = rng.uniform(0.02, 0.95, 6000)
    y = rng.binomial(1, p)
    out = calibration_slope_intercept(y, p)
    assert out["slope"] == pytest.approx(1.0, abs=0.12)
    assert out["intercept"] == pytest.approx(0.0, abs=0.15)


def test_calibration_table_bins_are_balanced():
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 1, 1000)
    y = rng.binomial(1, p)
    tab = calibration_table(y, p, 10)
    assert len(tab) == 10
    assert tab["n"].max() - tab["n"].min() <= 1
    assert int(tab["n"].sum()) == 1000
