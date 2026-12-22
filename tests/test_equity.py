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

"""Correctness tests for the SAP §7 equity machinery and the pooled §5.3 additions.

Same principle as `test_core.py`: cover the places where a bug yields a plausible
number rather than an exception. Fairness metrics are especially exposed to that —
a sign flip in a paired contrast, a subsample that quietly shifts prevalence, or a
gap computed over the wrong set of levels all produce publishable-looking output.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hn.equity import (
    AGE_BAND_CUTPOINT,
    CLINICAL_ONLY_HN,
    SDOH_AND_FACILITY_HN,
    SENSITIVE_ATTRIBUTES,
    _gap,
    _is_unknown,
    _matched_subsample,
    neutral_feature_sets,
    permutation_gap_null,
    subgroup_context,
)
from hn.frame import HN_FEATURE_COLS
from salivary.evaluation.metrics import classification_metrics


# --------------------------------------------------------------------------
# Feature-set bookkeeping: a "neutral" model that still sees the attribute is
# the one failure mode that would invalidate the whole neutral-model arm.
# --------------------------------------------------------------------------

def test_every_neutral_arm_drops_all_of_its_attributes_columns():
    sets = neutral_feature_sets()
    for name, spec in SENSITIVE_ATTRIBUTES.items():
        cols = set(sets[f"neutral_{name}"])
        leaked = [c for c in spec["columns"] if c in cols]
        assert not leaked, f"neutral_{name} still carries {leaked}"


def test_age_neutral_drops_the_derived_age_terms_too():
    # AGE_SQ and AGE_CDCC are functions of age; dropping AGE_NUM alone would leave
    # the model fully age-aware while being labelled age-neutral.
    cols = set(neutral_feature_sets()["neutral_age"])
    assert "AGE_NUM" not in cols
    assert "AGE_SQ" not in cols
    assert "AGE_CDCC" not in cols


def test_clinical_only_arm_is_exactly_the_complement_of_the_sdoh_block():
    assert set(CLINICAL_ONLY_HN) == set(HN_FEATURE_COLS) - set(SDOH_AND_FACILITY_HN)
    assert set(neutral_feature_sets()["neutral_clinical_only"]) == set(CLINICAL_ONLY_HN)


def test_neutral_arms_are_strict_subsets_of_the_full_set():
    sets = neutral_feature_sets()
    full = set(sets["full"])
    assert full == set(HN_FEATURE_COLS)
    for name, cols in sets.items():
        if name == "full":
            continue
        assert set(cols) < full, f"{name} is not a strict subset of the full set"


# --------------------------------------------------------------------------
# Unknown-level detection and the age band
# --------------------------------------------------------------------------

@pytest.mark.parametrize("level", ["UNKNOWN", "Unknown", "Other/Unknown", "9", "99", ""])
def test_registry_unknown_codes_are_recognized(level):
    assert _is_unknown(level)


@pytest.mark.parametrize("level", ["NH White", "Medicaid", "1", "4", "Rural", "65+"])
def test_real_levels_are_not_treated_as_unknown(level):
    assert not _is_unknown(level)


def test_age_band_splits_at_the_cutpoint_and_marks_missing_age_unknown():
    X = pd.DataFrame({"AGE_NUM": [18.0, 64.0, 65.0, 90.0, np.nan]})
    band = subgroup_context(X)["AGE_BAND"].tolist()
    assert AGE_BAND_CUTPOINT == 65
    assert band == ["18-64", "18-64", "65+", "65+", "UNKNOWN"]


# --------------------------------------------------------------------------
# Gaps
# --------------------------------------------------------------------------

def test_gap_is_max_minus_min_and_names_the_right_levels():
    levels = {
        "a": {"auroc": 0.90},
        "b": {"auroc": 0.70},
        "c": {"auroc": 0.80},
    }
    g = _gap(levels, "auroc")
    assert g["auroc_gap"] == pytest.approx(0.20)
    assert g["auroc_max_level"] == "a"
    assert g["auroc_min_level"] == "b"
    # SAP §7.2 flags gaps above 0.10.
    assert g["auroc_flagged"] is True


def test_gap_is_none_with_fewer_than_two_scored_levels():
    assert _gap({"a": {"auroc": 0.9}}, "auroc")["auroc_gap"] is None
    assert _gap({}, "auroc")["auroc_gap"] is None


def test_gap_ignores_levels_missing_the_metric():
    levels = {"a": {"auroc": 0.9}, "b": {"auroc": None}, "c": {"auroc": 0.85}}
    g = _gap(levels, "auroc")
    assert g["auroc_gap"] == pytest.approx(0.05)


# --------------------------------------------------------------------------
# Matched-n control: the arm that separates "stratification hurts" from
# "small training sets hurt" is worthless if the subsample shifts prevalence,
# because AUPRC's floor is the prevalence.
# --------------------------------------------------------------------------

def test_matched_subsample_holds_prevalence_and_size():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.binomial(1, 0.3, size=10_000))
    idx = _matched_subsample(y, 1_000, seed=1)
    assert 950 <= len(idx) <= 1_050
    assert y.loc[idx].mean() == pytest.approx(y.mean(), abs=0.02)


def test_matched_subsample_returns_everything_when_n_exceeds_the_pool():
    y = pd.Series([0, 1, 0, 1])
    assert list(_matched_subsample(y, 99, seed=0)) == list(y.index)


def test_matched_subsample_draws_without_replacement():
    y = pd.Series(np.r_[np.zeros(500), np.ones(500)].astype(int))
    idx = _matched_subsample(y, 400, seed=3)
    assert len(set(idx)) == len(idx)


# --------------------------------------------------------------------------
# The permutation null for subgroup gaps
# --------------------------------------------------------------------------

def _fair_case(n=6000, seed=0):
    """Predictions whose quality does not depend on group membership."""
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, 0.4, size=n)
    proba = np.clip(0.5 + 0.28 * (y - 0.5) + rng.normal(0, 0.16, n), 0.01, 0.99)
    groups = pd.Series(rng.choice(list("abcdef"), size=n))
    return y, proba, groups


def test_permutation_null_does_not_flag_a_gap_when_no_group_is_disadvantaged():
    y, proba, groups = _fair_case()
    rows = permutation_gap_null(
        y, proba, groups, "grp", n_perm=60, seed=0, min_positives=10
    )
    auroc = next(r for r in rows if r["metric"] == "auroc")
    # The observed gap is nonzero — it is a maximum over six cells — but it should
    # sit inside the null it is being compared against.
    assert auroc["observed_gap"] > 0
    assert auroc["exceeds_null_p95"] is False
    assert auroc["perm_p"] > 0.05


def test_permutation_null_flags_a_group_the_model_actually_fails():
    y, proba, groups = _fair_case()
    # Make the predictions pure noise inside one group, leaving every other group
    # and all the cell sizes untouched.
    rng = np.random.default_rng(7)
    broken = (groups == "f").to_numpy()
    proba = proba.copy()
    proba[broken] = rng.uniform(0.01, 0.99, broken.sum())
    rows = permutation_gap_null(
        y, proba, groups, "grp", n_perm=60, seed=0, min_positives=10
    )
    auroc = next(r for r in rows if r["metric"] == "auroc")
    assert auroc["exceeds_null_p95"] is True
    assert auroc["perm_p"] <= 0.05
    assert auroc["excess_over_null_mean"] > 0


def test_permutation_p_value_can_never_be_exactly_zero():
    y, proba, groups = _fair_case()
    rows = permutation_gap_null(y, proba, groups, "grp", n_perm=20, seed=0, min_positives=10)
    assert all(r["perm_p"] > 0 for r in rows if r.get("perm_p") is not None)


def test_permutation_null_preserves_the_number_of_scored_cells():
    # If shuffling changed how many cells clear the power threshold, the null
    # would be an extremum over a different number of draws than the observation.
    y, proba, groups = _fair_case()
    rows = permutation_gap_null(y, proba, groups, "grp", n_perm=40, seed=0, min_positives=10)
    r = rows[0]
    assert r["mean_levels_scored_null"] == pytest.approx(r["n_levels_scored"], abs=0.5)


# --------------------------------------------------------------------------
# Regression: the SAP §6.1 metric key. `pooled.py` and `experiment.py` read this
# name out of the metrics dict, and reading the wrong one silently wrote NaN into
# the sensitivity-at-90%-specificity column of every results table.
# --------------------------------------------------------------------------

def test_classification_metrics_exposes_sens_at_90_spec():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.4, size=2000)
    proba = np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.2, 2000), 0.01, 0.99)
    m = classification_metrics(y, proba)
    assert "sens_at_90_spec" in m
    assert 0.0 <= m["sens_at_90_spec"] <= 1.0
    assert not np.isnan(m["sens_at_90_spec"])


def test_charlson_baseline_encodes_the_ordinal_top_level_and_unknown():
    from hn.pooled import _charlson_baseline

    X_tr = pd.DataFrame({"CDCC": ["0", "1", "2+", "UNKNOWN"] * 50})
    y_tr = pd.Series(([0, 0, 1, 0] * 50))
    X_te = pd.DataFrame({"CDCC": ["0", "2+", "UNKNOWN"]})
    proba = _charlson_baseline(X_tr, y_tr, X_te)
    assert proba.shape == (3,)
    assert np.all((proba >= 0) & (proba <= 1))
    # "2+" must read as a higher score than "0"; UNKNOWN falls back to 0, so it
    # gets the same prediction as "0" rather than its own level.
    assert proba[1] > proba[0]
    assert proba[2] == pytest.approx(proba[0])
