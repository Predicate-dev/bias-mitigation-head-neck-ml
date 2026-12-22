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

"""Paired DeLong tests for the pooled model, against the logistic reference.

The pooled arm reports a paired bootstrap on AUPRC, which is the right test for
AUPRC because it has no analytic variance. AUROC does, and SAP §6.1 and §7.1 both
name DeLong specifically — so the headline model-class contrast should be tested
the way the plan says, not left to the AUPRC bootstrap by proxy.

Run at the tuned hyperparameters as well as the defaults, since the §5.3 decision
rule is about the AUROC margin and the obvious objection to testing it at
defaults is that the boosters were handicapped.

    python scripts/run_hn_pooled_delong.py
    python scripts/run_hn_pooled_delong.py --target Y_COMPOSITE_CORE
    python scripts/run_hn_pooled_delong.py --no-tuned      # default parameters only

The manuscript reports the default-parameter arm only. No tuning cache ships
with this repository, so the tuned arm is skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hn.delong import benjamini_hochberg, delong_vs_reference  # noqa: E402
from hn.frame import HN_FEATURE_COLS  # noqa: E402
from hn.pooled import (  # noqa: E402
    DEFAULT_TARGET,
    POOLED_MAX_CATEGORIES,
    REFERENCE,
    _charlson_baseline,
    assign_pooled_histology,
    target_path,
)
from hn.sites import POOLED_MIN_N  # noqa: E402
from salivary.config import NUMERIC_FEATURES, OUTPUT_DIR  # noqa: E402
from salivary.missing.impute import make_preprocessor, prep_xy  # noqa: E402
from salivary.models.resampling import build_pipeline  # noqa: E402
from salivary.models.zoo import build_estimator  # noqa: E402

FRAME = OUTPUT_DIR / "hn_all_histology_frame.parquet"
CACHE = OUTPUT_DIR / "hn_tuning_cache.json"
OUT = OUTPUT_DIR / "hn_pooled_model_delong.csv"

MODELS = ("logistic_l2", "xgboost", "lightgbm", "random_forest", "mlp")
# SAP §5.3's bar for reporting a booster as the primary model.
GB_MARGIN_AUROC = 0.03


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", default=DEFAULT_TARGET)
    ap.add_argument("--min-n", type=int, default=POOLED_MIN_N)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--no-tuned", action="store_true",
                    help="default-parameter arm only, ignoring any tuning cache")
    args = ap.parse_args()

    t0 = time.time()
    frame = pd.read_parquet(FRAME)
    frame, _ = assign_pooled_histology(frame, args.target, min_n=args.min_n)
    X, y = prep_xy(frame, args.target, HN_FEATURE_COLS)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=args.seed, stratify=y
    )
    numeric = [c for c in HN_FEATURE_COLS if c in NUMERIC_FEATURES]
    categorical = [c for c in HN_FEATURE_COLS if c not in NUMERIC_FEATURES]
    # The tuning cache is endpoint-specific: hyperparameters searched on extended
    # LOS are not the tuned arm for any other endpoint. Without the suffix the
    # readmission run would silently report LOS-tuned models as "tuned".
    cache = target_path(CACHE, args.target)
    tuned_params = (json.loads(cache.read_text())
                    if cache.exists() and not args.no_tuned else {})
    if args.no_tuned:
        print("tuned arm skipped (--no-tuned)\n")
    elif not tuned_params:
        print(f"no tuning cache at {cache.name}; the tuned arm is skipped\n")

    print(f"{len(y_tr):,} train / {len(y_te):,} test, "
          f"{int(y_te.sum()):,} test events\n")

    rows: list[dict] = []
    for arm in ("default", "tuned"):
        probas: dict[str, np.ndarray] = {}
        for model in args.models:
            params = (tuned_params.get(model) or {}).get("best_params", {})
            if arm == "tuned" and not (tuned_params.get(model) or {}).get("tuned"):
                continue  # untuned family has no tuned arm to report
            est = build_estimator(
                model, y_tr.to_numpy(), seed=args.seed,
                **(params if arm == "tuned" else {}),
            )
            pipe = build_pipeline(
                make_preprocessor(numeric, categorical,
                                  max_categories=POOLED_MAX_CATEGORIES),
                est, imbalance="class_weight", seed=args.seed,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(X_tr, y_tr)
                probas[model] = pipe.predict_proba(X_te)[:, 1]
        if arm == "default":
            probas["charlson_only"] = _charlson_baseline(X_tr, y_tr, X_te)
        if REFERENCE not in probas:
            continue

        res = delong_vs_reference(y_te.to_numpy(), probas, reference=REFERENCE)
        # BH within arm: several models tested against one reference is exactly
        # the setting the correction exists for.
        rej, q = benjamini_hochberg(np.array([r["delong_p"] for r in res]))
        for r, qq, rr in zip(res, q, rej):
            r.update({"arm": arm, "delong_q": float(qq), "sig_fdr": bool(rr),
                      "target": args.target, "seed": args.seed,
                      "n_test": int(len(y_te)), "meets_sap_5_3_bar":
                      bool(r["delong_delta"] >= GB_MARGIN_AUROC)})
            rows.append(r)

    out = pd.DataFrame(rows)
    out.to_csv(target_path(OUT, args.target), index=False)

    for arm in out["arm"].unique():
        b = out[out["arm"] == arm]
        print(f"=== {arm}: DeLong vs {REFERENCE} "
              f"(ref AUROC {b['auroc_ref'].iloc[0]:.4f}) ===")
        print(f"{'model':<16}{'AUROC':>9}{'delta':>10}{'95% CI':>22}"
              f"{'p':>12}{'q':>12}  ≥0.03?")
        for _, r in b.sort_values("delong_delta", ascending=False).iterrows():
            ci = f"[{r['delong_lo95']:+.4f}, {r['delong_hi95']:+.4f}]"
            p = f"{r['delong_p']:.3g}"
            print(f"{r['model']:<16}{r['auroc_model']:>9.4f}"
                  f"{r['delong_delta']:>+10.4f}{ci:>22}{p:>12}"
                  f"{r['delong_q']:>12.3g}  "
                  f"{'YES' if r['meets_sap_5_3_bar'] else 'no'}")
        print()

    print(f"Done in {time.time() - t0:.0f}s")
    print(f"Wrote {target_path(OUT, args.target)}")


if __name__ == "__main__":
    main()
