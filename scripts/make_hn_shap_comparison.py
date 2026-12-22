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

"""Two-panel SHAP figure: what drives each of the two pooled models.

Fits the manuscript's model (LightGBM by default, the model of the fairness
analysis) on the seed-0 split for each endpoint, exactly as
`make_hn_publication_figures.py` does, and draws the two beeswarms side by side.
Also writes every variable's rank and share of mean |SHAP| in both models.

    outputs/figures/Figure2_shap_both_models.png / .pdf
    outputs/hn_shap_endpoint_comparison.csv

    python scripts/make_hn_shap_comparison.py
    python scripts/make_hn_shap_comparison.py --model xgboost
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_hn_publication_figures as figs  # noqa: E402
from hn.sites import POOLED_MIN_N  # noqa: E402
from salivary.config import FIGURE_DIR, OUTPUT_DIR  # noqa: E402
from salivary.evaluation.shap_analysis import compute_shap  # noqa: E402

OUT = OUTPUT_DIR / "hn_shap_endpoint_comparison.csv"
MODEL_NAMES = {"lightgbm": "LightGBM", "xgboost": "XGBoost"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--targets", nargs=2, default=["OUT_HIGH_LOS", "OUT_READMIT_UNPLANNED"])
    ap.add_argument("--model", choices=sorted(MODEL_NAMES), default="lightgbm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-n", type=int, default=POOLED_MIN_N)
    ap.add_argument("--shap-samples", type=int, default=2000)
    ap.add_argument("--top-n", type=int, default=15)
    args = ap.parse_args()

    # SHAP is read off the uncalibrated pipeline either way, so only the one
    # model is fitted and no calibration slice is carved out.
    figs.MODELS = {args.model: MODEL_NAMES[args.model]}

    outs = {}
    for target in args.targets:
        print(f"\n{figs.outcome_label(target)}")
        _, X_te, _, pipes, _ = figs.fit_headline_models(args.seed, args.min_n, target=target)
        out = compute_shap(pipes[args.model], X_te, args.model,
                           max_samples=args.shap_samples, seed=args.seed)
        if not out or out.get("error"):
            raise SystemExit(f"SHAP failed: {(out or {}).get('error')}")
        outs[target] = out

    table = figs.fig_shap_two_endpoints(outs, FIGURE_DIR, top_n=args.top_n)
    table.to_csv(OUT, index=False)
    print(f"  wrote {OUT}\n")
    print(table.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
