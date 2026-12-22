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

"""The residence and race/ethnicity recodes against the NCDB 2024 dictionary.

Two bugs reached the manuscript tables before these existed: rural-urban code
7 was grouped with rural and blank codes fell through to Rural; and unknown
Hispanic origin was read as non-Hispanic.
"""

from __future__ import annotations

import pandas as pd

from salivary.features.predictors import (
    hispanic_origin,
    race_ethnicity,
    race_group,
    urban_rural,
)


def test_urban_rural_follows_the_dictionary_groupings():
    codes = pd.Series(["1", "2", "3", "4", "5", "6", "7", "8", "9", "", None])
    out = urban_rural(codes, pd.Series([""] * len(codes)))
    assert list(out) == ["Metro"] * 3 + ["Urban"] * 4 + ["Rural"] * 2 + ["Unknown"] * 2


def test_urban_rural_prefers_2023_and_leaves_blanks_unknown():
    ur23 = pd.Series(["", "9", "", None])
    ur13 = pd.Series(["7", "1", "", ""])
    assert list(urban_rural(ur23, ur13)) == ["Urban", "Rural", "Unknown", "Unknown"]


def test_hispanic_origin_only_code_zero_is_non_hispanic():
    codes = pd.Series(["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "", None])
    out = hispanic_origin(codes)
    assert list(out) == (["Non-Hispanic"] + ["Hispanic"] * 6
                         + ["Unknown", "Hispanic", "Unknown", "Unknown", "Unknown"])


def test_race_group_is_independent_of_origin():
    assert list(race_group(pd.Series(["01", "1", "02", "03", "15", "96", "98", "99", ""]))) == [
        "White", "White", "Black", "AI/AN", "Asian/PI", "Asian/PI", "Other", "Unknown", "Unknown",
    ]


def test_race_ethnicity_requires_explicit_non_hispanic_origin():
    race = pd.Series(["01", "01", "01", "01", "02", "15", "99", "01"])
    orig = pd.Series(["0", "9", "7", "6", "0", "0", "0", ""])
    assert list(race_ethnicity(race, orig)) == [
        "NH White", "Other/Unknown", "Other/Unknown", "Hispanic",
        "NH Black", "Asian/PI", "Other/Unknown", "Other/Unknown",
    ]
