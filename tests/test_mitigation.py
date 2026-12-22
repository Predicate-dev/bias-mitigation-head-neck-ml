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

"""Correctness tests for the fairness ratios and the mitigation bookkeeping.

A ratio with numerator and denominator swapped, or taken against the wrong
reference group, is still a number near 1. These tests pin the direction, the
reference and the bounds against cases worked by hand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hn.mitigation import (
    DEFAULT_SCHEME,
    METRO_URBAN,
    NON_PRIVATE,
    NON_WHITE,
    POOLED_SPARSE,
    SUBCOHORT_SCHEMES,
    SUBCOHORTS,
    UNKNOWN,
    balanced_accuracy_threshold,
    fairness_ratios,
    mitigation_groups,
    select_strategy,
    selection_summaries,
    set_cohort_scheme,
    subcohort_labels,
    summarise_ratios,
    within_bounds,
)


@pytest.fixture
def full_scheme():
    """Run a test on every recorded level, then restore the default scheme."""
    set_cohort_scheme("full")
    yield
    set_cohort_scheme(DEFAULT_SCHEME)


def _case():
    # Male (reference): 4 events, 3 found; 6 non-events, 1 flagged.
    # Female: 4 events, 1 found; 6 non-events, 3 flagged.
    y = np.array([1] * 4 + [0] * 6 + [1] * 4 + [0] * 6)
    pred = np.array([1, 1, 1, 0] + [1, 0, 0, 0, 0, 0] + [1, 0, 0, 0] + [1, 1, 1, 0, 0, 0])
    g = np.array(["Male"] * 10 + ["Female"] * 10)
    return y, pred, g


def test_ratios_are_comparison_over_reference():
    y, pred, g = _case()
    rows = {r["level"]: r for r in fairness_ratios(y, pred, g, "sex", min_positives=1)}
    f = rows["Female"]
    assert rows["Male"]["is_reference"] and not f["is_reference"]
    assert f["reference"] == "Male"
    assert f["eor"] == pytest.approx(0.25 / 0.75, abs=1e-4)       # TPR
    assert f["per"] == pytest.approx(0.5 / (1 / 6), abs=1e-3)     # FPR
    assert f["ppr"] == pytest.approx(0.25 / 0.75, abs=1e-4)       # PPV
    assert f["spr"] == pytest.approx(0.4 / 0.4, abs=1e-4)         # selection rate
    assert f["aer"] == pytest.approx(0.4 / 0.8, abs=1e-4)         # accuracy
    assert f["spr_within_bounds"] is True
    assert f["eor_within_bounds"] is False


def test_reference_ratios_are_one():
    y, pred, g = _case()
    ref = next(r for r in fairness_ratios(y, pred, g, "sex") if r["is_reference"])
    assert all(ref[k] == 1.0 for k in ("eor", "per", "ppr", "spr", "aer"))


def test_bounds_are_inclusive_and_reject_undefined():
    assert within_bounds(0.80) and within_bounds(1.25)
    assert within_bounds(0.799) is False and within_bounds(1.251) is False
    assert within_bounds(float("nan")) is None


def test_unknown_rows_do_not_enter_any_rate():
    y, pred, g = _case()
    base = fairness_ratios(y, pred, g, "sex", min_positives=1)
    y2 = np.concatenate([y, [1, 1, 0]])
    p2 = np.concatenate([pred, [0, 0, 1]])
    g2 = np.concatenate([g, [UNKNOWN] * 3])
    assert fairness_ratios(y2, p2, g2, "sex", min_positives=1) == base


def test_a_group_nobody_is_flagged_in_counts_as_outside():
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    pred = np.array([1, 0, 1, 0, 0, 0, 0, 0])
    g = np.array(["Male"] * 4 + ["Female"] * 4)
    rows = fairness_ratios(y, pred, g, "sex", min_positives=1)
    f = next(r for r in rows if r["level"] == "Female")
    assert f["ppr"] is None and f["ppr_within_bounds"] is None
    s = summarise_ratios(rows)
    assert s["n_cells"] == 5
    # EOR 0 and SPR 0, AER 0.5, and PPR and PER undefined: nothing is in range.
    assert s["n_outside"] == 5


def test_underpowered_levels_are_reported_but_not_counted():
    y, pred, g = _case()
    rows = fairness_ratios(y, pred, g, "sex", min_positives=50)
    assert len(rows) == 2
    assert summarise_ratios(rows)["n_cells"] == 0
    assert summarise_ratios(rows, powered_only=False)["n_cells"] == 5


def test_bootstrap_interval_brackets_the_estimate():
    rng = np.random.default_rng(0)
    n = 4000
    g = np.where(rng.random(n) < 0.5, "Male", "Female")
    y = (rng.random(n) < 0.3).astype(int)
    pred = (rng.random(n) < np.where(g == "Male", 0.4, 0.2)).astype(int)
    f = next(r for r in fairness_ratios(y, pred, g, "sex", n_boot=200) if not r["is_reference"])
    assert f["spr_ci_low"] < f["spr"] < f["spr_ci_high"]
    assert f["spr"] == pytest.approx(0.5, abs=0.08)


_X = pd.DataFrame({
    "SEX": [1, 2, 2, 1, 2], "AGE_NUM": [64, 65, np.nan, 70, 40],
    "RACE_ETHNICITY": ["NH Black", "Hispanic", "Other/Unknown", "AI/AN", "NH White"],
    "HISPANIC_ORIGIN": ["Non-Hispanic", "Hispanic", "Unknown", "Non-Hispanic", "Non-Hispanic"],
    "RACE_GROUP": ["Black", "White", "Unknown", "AI/AN", "White"],
    "INSURANCE_STATUS": ["Private", "Medicaid", "Other/Unknown", "Medicare", "Uninsured"],
    "MED_INC_QUAR_MATCHED": ["4", "1.0", "UNKNOWN", "2", "3"],
    "NO_HSD_QUAR_MATCHED": ["1", "4", None, "3", "2"],
    "UR_CD_MATCHED": ["Metro", "Rural", "UNKNOWN", "Urban", "Metro"],
})


def test_binary_scheme_is_the_default_and_has_two_known_levels_per_attribute():
    assert SUBCOHORTS == SUBCOHORT_SCHEMES["binary"]
    lab = subcohort_labels(_X)
    assert list(lab["sex"]) == ["Male", "Female", "Female", "Male", "Female"]
    assert list(lab["age"]) == ["Under 65", "65 or older", UNKNOWN, "65 or older", "Under 65"]
    # Race is still read among non-Hispanic patients; every non-White race is one group.
    assert list(lab["race"]) == [NON_WHITE, UNKNOWN, UNKNOWN, NON_WHITE, "White"]
    assert list(lab["ethnicity"]) == ["Non-Hispanic", "Hispanic", UNKNOWN, "Non-Hispanic", "Non-Hispanic"]
    assert list(lab["insurance"]) == ["Private", NON_PRIVATE, UNKNOWN, NON_PRIVATE, NON_PRIVATE]
    # Median split: quartiles 1-2 below, 3-4 above.
    assert list(lab["income"]) == ["Above median", "Below median", UNKNOWN, "Below median", "Above median"]
    assert list(lab["education"]) == ["Below median", "Above median", UNKNOWN, "Above median", "Below median"]
    assert list(lab["residence"]) == [METRO_URBAN, "Rural", UNKNOWN, METRO_URBAN, METRO_URBAN]
    for name, spec in SUBCOHORTS.items():
        known = set(lab[name]) - {UNKNOWN}
        assert len(known) == 2 and spec["reference"] in known, name


def test_unknown_on_one_attribute_keeps_the_patient_in_the_other():
    X = pd.DataFrame({
        "SEX": [1, 1, 1], "AGE_NUM": [50, 50, 50],
        "RACE_ETHNICITY": ["Other/Unknown", "Other/Unknown", "Hispanic"],
        # origin unknown with race recorded; origin recorded with race unknown;
        # Hispanic with race recorded
        "HISPANIC_ORIGIN": ["Unknown", "Non-Hispanic", "Hispanic"],
        "RACE_GROUP": ["Black", "Unknown", "White"],
        "INSURANCE_STATUS": ["Private"] * 3, "MED_INC_QUAR_MATCHED": ["4"] * 3,
        "NO_HSD_QUAR_MATCHED": ["4"] * 3, "UR_CD_MATCHED": ["Metro"] * 3,
    })
    lab = subcohort_labels(X)
    assert list(lab["ethnicity"]) == [UNKNOWN, "Non-Hispanic", "Hispanic"]
    # Race is compared among explicitly non-Hispanic patients only.
    assert list(lab["race"]) == [UNKNOWN, UNKNOWN, UNKNOWN]


def test_full_scheme_keeps_every_recorded_level(full_scheme):
    lab = subcohort_labels(_X)
    assert list(lab["race"]) == ["Black", UNKNOWN, UNKNOWN, "American Indian or Alaska Native", "White"]
    assert list(lab["income"]) == ["Highest quartile", "Lowest quartile", UNKNOWN, "Second quartile", "Third quartile"]
    assert list(lab["insurance"]) == ["Private", "Medicaid", UNKNOWN, "Medicare", "Uninsured"]
    assert list(lab["residence"]) == ["Metropolitan", "Rural", UNKNOWN, "Urban", "Metropolitan"]


def test_switching_scheme_back_restores_the_binary_labels():
    set_cohort_scheme("full")
    set_cohort_scheme("binary")
    assert list(subcohort_labels(_X)["race"]) == [NON_WHITE, UNKNOWN, UNKNOWN, NON_WHITE, "White"]
    with pytest.raises(ValueError):
        set_cohort_scheme("thirds")


def test_subcohort_labels_split_race_from_ethnicity(full_scheme):
    X = pd.DataFrame({
        "SEX": [1, 2, 2], "AGE_NUM": [64, 65, np.nan],
        "RACE_ETHNICITY": ["NH Black", "Hispanic", "Other/Unknown"],
        "HISPANIC_ORIGIN": ["Non-Hispanic", "Hispanic", "Unknown"],
        "RACE_GROUP": ["Black", "White", "Unknown"],
        "INSURANCE_STATUS": ["Private", "Medicaid", "Other/Unknown"],
        "MED_INC_QUAR_MATCHED": ["4", "1.0", "UNKNOWN"],
        "NO_HSD_QUAR_MATCHED": ["1", "4", None],
        "UR_CD_MATCHED": ["Metro", "Rural", "UNKNOWN"],
    })
    lab = subcohort_labels(X)
    assert list(lab["sex"]) == ["Male", "Female", "Female"]
    assert list(lab["age"]) == ["Under 65", "65 or older", UNKNOWN]
    assert list(lab["race"]) == ["Black", UNKNOWN, UNKNOWN]
    assert list(lab["ethnicity"]) == ["Non-Hispanic", "Hispanic", UNKNOWN]
    assert list(lab["income"]) == ["Highest quartile", "Lowest quartile", UNKNOWN]
    assert list(lab["insurance"]) == ["Private", "Medicaid", UNKNOWN]


@pytest.mark.parametrize("scheme", sorted(SUBCOHORT_SCHEMES))
def test_every_reference_is_a_level_its_own_derivation_can_produce(scheme):
    X = pd.DataFrame({
        "SEX": [1], "AGE_NUM": [50], "RACE_ETHNICITY": ["NH White"],
        "HISPANIC_ORIGIN": ["Non-Hispanic"], "RACE_GROUP": ["White"],
        "INSURANCE_STATUS": ["Private"], "MED_INC_QUAR_MATCHED": ["4"],
        "NO_HSD_QUAR_MATCHED": ["4"], "UR_CD_MATCHED": ["Metro"],
    })
    try:
        set_cohort_scheme(scheme)
        lab = subcohort_labels(X)
        for name, spec in SUBCOHORTS.items():
            assert lab[name].iloc[0] == spec["reference"], name
    finally:
        set_cohort_scheme(DEFAULT_SCHEME)


def test_sparse_levels_are_pooled_and_the_reference_never_is():
    lv = pd.Series(["White"] * 200 + ["Black"] * 100 + ["A"] * 40 + ["B"] * 40)
    y = np.array([1] * 40 + [0] * 160 + [1] * 35 + [0] * 65
                 + [1] * 20 + [0] * 20 + [1] * 15 + [0] * 25)
    m = mitigation_groups(lv, y, "White", min_events=30)
    assert m["White"] == "White" and m["Black"] == "Black"
    assert m["A"] == m["B"] == POOLED_SPARSE

    # One sparse level alone joins the smallest standing comparison group.
    lv2 = pd.Series(["White"] * 200 + ["Black"] * 100 + ["A"] * 10)
    y2 = np.array([1] * 40 + [0] * 160 + [1] * 35 + [0] * 65 + [1] * 2 + [0] * 8)
    m2 = mitigation_groups(lv2, y2, "White", min_events=30)
    assert m2["A"] == "Black" and m2["White"] == "White"

    # A sparse reference still stands alone.
    m3 = mitigation_groups(pd.Series(["White"] * 10 + ["Black"] * 100),
                           np.array([1] * 2 + [0] * 8 + [1] * 40 + [0] * 60), "White")
    assert m3["White"] == "White"


def test_threshold_maximises_balanced_accuracy():
    # At 0.3: sensitivity 1.0, specificity 5/6. At 0.6: 0.75 and 1.0.
    y = np.array([0, 0, 0, 0, 0, 1, 0, 1, 1, 1])
    p = np.array([.05, .1, .15, .2, .25, .3, .35, .6, .7, .8])
    t = balanced_accuracy_threshold(y, p)
    assert t == pytest.approx(0.3)
    assert int((p >= t).sum()) == 5


def test_selection_prefers_fewer_out_of_range_then_closer_to_parity():
    s = {
        "original": {"n_outside": 3, "mean_abs_log_ratio": 0.30},
        "threshold_optimizer": {"n_outside": 1, "mean_abs_log_ratio": 0.20},
        "reduction_tree": {"n_outside": 1, "mean_abs_log_ratio": 0.10},
        "reduction_forest": {"n_outside": 2, "mean_abs_log_ratio": 0.01},
    }
    out = select_strategy(s)
    assert out["selected"] == "reduction_tree" and out["improves_on_original"]
    assert out["mitigation_applied"] is True
    assert out["reason"] == "fewest out-of-range ratios after mitigation"


def test_an_already_fair_attribute_is_not_mitigated():
    # Every original ratio inside the bounds: the original model is kept even
    # though a mitigation sits closer to parity.
    s = {
        "original": {"n_outside": 0, "mean_abs_log_ratio": 0.08},
        "threshold_optimizer": {"n_outside": 0, "mean_abs_log_ratio": 0.02},
        "reduction_tree": {"n_outside": 0, "mean_abs_log_ratio": 0.05},
        "reduction_forest": {"n_outside": 1, "mean_abs_log_ratio": 0.03},
    }
    out = select_strategy(s)
    assert out["selected"] == "original" and out["mitigation_applied"] is False
    assert out["reason"] == "already fair"
    # The best mitigation is still named, so the comparison can be reported.
    assert out["best_mitigation"] == "threshold_optimizer"
    assert out["improves_on_original"] is True


def test_an_unfair_attribute_no_strategy_repairs_stays_with_the_original():
    s = {
        "original": {"n_outside": 1, "mean_abs_log_ratio": 0.10},
        "threshold_optimizer": {"n_outside": 1, "mean_abs_log_ratio": 0.20},
        "reduction_tree": {"n_outside": 2, "mean_abs_log_ratio": 0.05},
        "reduction_forest": {"n_outside": 1, "mean_abs_log_ratio": 0.12},
    }
    out = select_strategy(s)
    assert out["selected"] == "original" and out["mitigation_applied"] is False
    assert out["reason"] == "no strategy improves on the original model"
    assert out["improves_on_original"] is False


def test_selection_falls_back_to_every_cell_when_nothing_is_powered():
    # Four events per group: under the 50-event line, so the powered summary has
    # no cells. Selection must still see the (unfair) ratios.
    y, pred, g = _case()
    rows = {s: fairness_ratios(y, pred, g, "sex") for s in
            ("original", "threshold_optimizer", "reduction_tree", "reduction_forest")}
    summaries, powered = selection_summaries(rows)
    assert powered is False
    assert summaries["original"]["n_cells"] == 5
    assert summaries["original"]["n_outside"] > 0
    assert select_strategy(summaries)["reason"] != "already fair"
