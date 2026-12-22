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

"""One pooled model across every head and neck histology the registry can support.

Histologies with at least --min-n labelled surgical cases each get their own model
level; everything scarcer collapses into a single `Other`. All five model families
are fitted on the same split so the linear-versus-nonlinear contrast is paired, then
bootstrapped, then broken out per histology.

    python scripts/run_hn_pooled_model.py                      # OUT_HIGH_LOS, min-n 100
    python scripts/run_hn_pooled_model.py --min-n 250
    python scripts/run_hn_pooled_model.py --target OUT_READMIT_UNPLANNED
    python scripts/run_hn_pooled_model.py --seeds 3            # spread across splits
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hn.model_grid import paired_bootstrap  # noqa: E402
from hn.pooled import (  # noqa: E402
    assign_pooled_histology,
    calibration_deciles,
    fit_pooled,
    per_histology_breakdown,
)
from hn.sites import POOLED_MIN_N  # noqa: E402
from hn.pooled import target_path  # noqa: E402
from salivary.config import OUTPUT_DIR  # noqa: E402

FRAME = OUTPUT_DIR / "hn_all_histology_frame.parquet"
FITS = OUTPUT_DIR / "hn_pooled_model_fits.csv"
BOOT = OUTPUT_DIR / "hn_pooled_model_bootstrap.csv"
BREAKDOWN = OUTPUT_DIR / "hn_pooled_model_by_histology.csv"
CALIB = OUTPUT_DIR / "hn_pooled_model_calibration.csv"
SUMMARY = OUTPUT_DIR / "hn_pooled_model_summary.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", default="OUT_HIGH_LOS")
    ap.add_argument("--min-n", type=int, default=POOLED_MIN_N)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--n-boot", type=int, default=500)
    args = ap.parse_args()

    if not FRAME.exists():
        raise SystemExit(
            f"{FRAME} not found — run scripts/run_hn_all_histologies.py first to "
            "build the all-histology modeling frame."
        )

    t_start = time.time()
    frame = pd.read_parquet(FRAME)
    frame, hist_summary = assign_pooled_histology(frame, args.target, min_n=args.min_n)

    print(
        f"Pooled cohort: {hist_summary['n_rows_cohort']:,} surgical cases, "
        f"{hist_summary['n_rows_labelled']:,} with a determinate {args.target}\n"
        f"  histologies present: {hist_summary['n_codes_total']}\n"
        f"  own model level (n>={args.min_n}): {hist_summary['n_codes_named']} codes, "
        f"smallest n={hist_summary['smallest_named_code_n']}\n"
        f"  folded into Other:  {hist_summary['n_codes_other']} codes, "
        f"{hist_summary['n_rows_other']:,} rows "
        f"({hist_summary['pct_rows_other']}%), largest "
        f"n={hist_summary['largest_other_code_n']}"
    )

    fit_rows: list[dict] = []
    boot_rows: list[dict] = []
    breakdown: list[dict] = []
    calib_rows: list[dict] = []

    for seed in range(args.seeds):
        print(f"\n[seed {seed}] fitting {args.target}")
        rows, probas, y_te, test_idx = fit_pooled(frame, args.target, seed=seed)
        for r in rows:
            if r.get("error"):
                print(f"    {r['model']:<16} FAILED {r['error'][:70]}")
            else:
                print(
                    f"    {r['model']:<16} AUPRC {r['auprc']:.4f}  AUROC {r['auroc']:.4f}"
                    f"  delta {r.get('delta_vs_ref', 0):+.4f}"
                    f"  slope {r['cal_slope']:.3f}  int {r['cal_intercept']:+.3f}"
                    f"  ({r['fit_seconds']}s)"
                )
        fit_rows.extend({"target": args.target, "min_n": args.min_n, "seed": seed, **r}
                        for r in rows)

        # Bootstrap and subgroup breakdown come off seed 0's split only. Both are
        # descriptions of one fitted model, and repeating them across seeds would
        # cost more than the fits while answering a question the seed spread in the
        # fit table already answers.
        if seed == 0 and len(y_te):
            for b in paired_bootstrap(y_te, probas, n_boot=args.n_boot, seed=seed):
                boot_rows.append({"target": args.target, "min_n": args.min_n, **b})
            breakdown = [
                {"target": args.target, "min_n": args.min_n, **r}
                for r in per_histology_breakdown(frame, test_idx, y_te, probas)
            ]
            calib_rows = [
                {"target": args.target, "min_n": args.min_n, **r}
                for r in calibration_deciles(y_te, probas)
            ]

    fits, boot, breakdown_p, calib_p, summary_p = (
        target_path(p, args.target) for p in (FITS, BOOT, BREAKDOWN, CALIB, SUMMARY)
    )
    pd.DataFrame(fit_rows).to_csv(fits, index=False)
    pd.DataFrame(boot_rows).to_csv(boot, index=False)
    pd.DataFrame(breakdown).to_csv(breakdown_p, index=False)
    pd.DataFrame(calib_rows).to_csv(calib_p, index=False)
    summary_p.write_text(json.dumps(
        {"target": args.target, "seeds": args.seeds, "histology_schema": hist_summary},
        indent=2,
    ))

    if boot_rows:
        print("\nPaired bootstrap vs logistic_l2 (AUPRC difference, seed 0 split):")
        for b in boot_rows:
            print(
                f"    {b['model']:<16} {b['delta_mean']:+.4f}  "
                f"[{b['delta_lo95']:+.4f}, {b['delta_hi95']:+.4f}]  "
                f"p={b['boot_p']}  {'SIGNIFICANT' if b['significant'] else 'ns'}"
            )

    ok = [r for r in fit_rows if r.get("error") is None]
    if ok:
        print("\nCalibration (SAP 6.1), mean over seeds:")
        cal = pd.DataFrame(ok).groupby("model")[
            ["cal_slope", "cal_intercept", "cal_hl_p", "cal_max_decile_dev"]
        ].mean()
        print(f"    {'model':<16} {'slope':>7} {'intercept':>10} {'HL p':>7} {'max dev':>8}")
        for m, r in cal.iterrows():
            print(
                f"    {m:<16} {r['cal_slope']:>7.3f} {r['cal_intercept']:>10.3f} "
                f"{r['cal_hl_p']:>7.3f} {r['cal_max_decile_dev']:>8.4f}"
            )

    if breakdown:
        print("\nPer-histology AUPRC inside the pooled model (seed 0 test set):")
        print(f"    {'histology':<38} {'n_test':>7} {'prev':>6} {'lr_l2':>8} {'xgb':>8}")
        for r in breakdown:
            lr, xgb = r.get("auprc_logistic_l2"), r.get("auprc_xgboost")
            print(
                f"    {r['hist_label'][:37]:<38} {r['n_test']:>7,} "
                f"{r['prevalence'] if r['prevalence'] is not None else 0:>6.3f} "
                + (f"{lr:>8.4f} {xgb:>8.4f}" if lr is not None else f"{'—':>8} {'—':>8}")
            )

    print(f"\nDone in {time.time() - t_start:.0f}s")
    for p in (fits, boot, breakdown_p, calib_p, summary_p):
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
