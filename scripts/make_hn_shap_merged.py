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

"""SHAP shares with each variable's derived encodings combined.

`make_hn_shap_comparison.py` ranks every model feature separately, so a variable
that enters the model in several forms is split across rows: facility volume
appears as the raw count, its logarithm and its tertile. This script fits the
same models on the same split and sums SHAP values per record across those
forms before taking mean |SHAP|, so each row is one original variable.

Nothing written by `make_hn_shap_comparison.py` is overwritten:

    outputs/figures/shap_merged/Figure2_shap_both_models.png / .pdf
    outputs/hn_shap_endpoint_comparison_merged.csv

    python scripts/make_hn_shap_merged.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_hn_publication_figures as figs  # noqa: E402
from hn.sites import POOLED_MIN_N  # noqa: E402
from salivary.config import FIGURE_DIR, OUTPUT_DIR  # noqa: E402
from salivary.evaluation.shap_analysis import compute_shap  # noqa: E402

OUT = OUTPUT_DIR / "hn_shap_endpoint_comparison_merged.csv"
FIG_DIR = FIGURE_DIR / "shap_merged"
MODEL_NAMES = {"lightgbm": "LightGBM", "xgboost": "XGBoost"}

# Original variable -> the other model features derived from it. The age by
# comorbidity interaction is left alone: it belongs to two variables.
DERIVED = {
    "FACILITY_ANNUAL_CASE_VOLUME": ["VOL_LOG", "VOL_TERTILE"],
    "CT_STAGE": ["T_ORD"],
    "CN_STAGE": ["N_ORD"],
    "CSTAGE_GROUP": ["STAGE_ORD", "STAGE_UNRECOVERABLE"],
    "AGE_NUM": ["AGE_SQ"],
    "HIST_LABEL": ["HIST_FAMILY"],
    "FACILITY_TYPE_CD": ["ACADEMIC"],
}

_split_by_feature = figs._shap_by_variable


def _shap_by_original_variable(shap_out: dict):
    """As `figs._shap_by_variable`, with derived features folded into their source."""
    by_source, raw_value, n = _split_by_feature(shap_out)
    for source, derived in DERIVED.items():
        present = [d for d in derived if d in by_source]
        if source not in by_source and not present:
            continue
        total = by_source.pop(source, np.zeros(n))
        for d in present:
            total = total + by_source.pop(d)
            if source not in raw_value and d in raw_value:
                raw_value[source] = raw_value[d]
            raw_value.pop(d, None)
        by_source[source] = total
    return by_source, raw_value, n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--targets", nargs=2, default=["OUT_HIGH_LOS", "OUT_READMIT_UNPLANNED"])
    ap.add_argument("--model", choices=sorted(MODEL_NAMES), default="lightgbm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-n", type=int, default=POOLED_MIN_N)
    ap.add_argument("--shap-samples", type=int, default=2000)
    ap.add_argument("--top-n", type=int, default=15)
    args = ap.parse_args()

    figs.MODELS = {args.model: MODEL_NAMES[args.model]}
    figs._shap_by_variable = _shap_by_original_variable

    outs = {}
    for target in args.targets:
        print(f"\n{figs.outcome_label(target)}")
        _, X_te, _, pipes, _ = figs.fit_headline_models(args.seed, args.min_n, target=target)
        out = compute_shap(pipes[args.model], X_te, args.model,
                           max_samples=args.shap_samples, seed=args.seed)
        if not out or out.get("error"):
            raise SystemExit(f"SHAP failed: {(out or {}).get('error')}")
        outs[target] = out

    table = figs.fig_shap_two_endpoints(outs, FIG_DIR, top_n=args.top_n)
    table.to_csv(OUT, index=False)
    print(f"  wrote {OUT}\n")
    print(table.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
