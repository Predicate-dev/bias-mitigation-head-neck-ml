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

"""Maximum-heterogeneity arm: every head and neck histology, not just the top 15.

The top-15 restriction covers 94.6% of surgical head and neck cases; the remaining
5.4% is a 195-histology tail whose largest member has 1,297 cases. This arm drops the
restriction entirely so the heterogeneity contrast runs at its ceiling.

The feature schema is held identical to every other arm — tail histologies get an
explicit `Other` level rather than 195 new categories — so the only thing that changes
between arms is the biology being pooled, not the model's input width.

If the saved frame carries an extended-LOS threshold other than
`hn.frame.HN_LOS_THRESHOLD_DAYS`, the outcome block is relabelled and the frame
rewritten before anything is fitted. `--frame-only` stops there;
`--rebuild-frame` rebuilds from the PUF files even if a frame exists, keeping
the old one as `*__previous.parquet`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hn.cohort import build_cohort  # noqa: E402
from hn.experiment import fit_cell, histology_entropy, make_cohort  # noqa: E402
from hn.frame import HN_LOS_THRESHOLD_DAYS, build_modeling_frame, relabel_extended_los  # noqa: E402
from salivary.config import OUTPUT_DIR  # noqa: E402

RESULTS = OUTPUT_DIR / "hn_all_histology_results.csv"
FRAME = OUTPUT_DIR / "hn_all_histology_frame.parquet"
TARGET = "OUT_HIGH_LOS"
MATCHED_N = 50_000
SEEDS = (0, 1, 2)


def main() -> None:
    frame_only = "--frame-only" in sys.argv
    rebuild = "--rebuild-frame" in sys.argv
    if rebuild and FRAME.exists():
        # Keep the previous frame beside the new one so the change can be audited.
        prev = FRAME.with_name(FRAME.stem + "__previous.parquet")
        FRAME.rename(prev)
        print(f"Previous frame kept as {prev.name}")
    if FRAME.exists():
        frame = pd.read_parquet(FRAME)
        los = pd.to_numeric(frame["LOS_DAYS"], errors="coerce")
        expected = (los >= HN_LOS_THRESHOLD_DAYS).astype(float)
        stored = frame["OUT_HIGH_LOS"].astype("float")
        if not ((stored == expected) | los.isna()).all():
            # The frame predates a change of the extended-LOS threshold: relabel
            # the outcome block from the stored components and save it back.
            frame = relabel_extended_los(frame, HN_LOS_THRESHOLD_DAYS)
            frame.to_parquet(FRAME, index=False)
            prev = frame["OUT_HIGH_LOS"].mean()
            print(f"Relabelled OUT_HIGH_LOS to stay >= {HN_LOS_THRESHOLD_DAYS} days: "
                  f"prevalence {prev:.4f}, {int(frame['OUT_HIGH_LOS'].sum()):,} events; "
                  f"rewrote {FRAME}")
    else:
        print("Building the all-histology cohort:")
        cohort, summary = build_cohort(all_histologies=True)
        print(f"\nCohort: {len(cohort):,} cases, "
              f"{cohort['HISTOLOGY'].nunique()} distinct histologies")
        frame, _ = build_modeling_frame(cohort)
        frame.to_parquet(FRAME, index=False)

    ent = histology_entropy(frame["HISTOLOGY"])
    print(f"\nAll-histology frame: {len(frame):,} rows, "
          f"{frame['HISTOLOGY'].nunique()} histologies, entropy {ent:.3f}")
    if frame_only:
        return

    rows: list[dict] = []
    codes = set(frame["HISTOLOGY"].dropna().unique())

    cohort = make_cohort(frame, "all_hist", TARGET, codes=codes, name="all_hist_full")
    print(f"\n[all_hist_full] n={len(cohort.frame):,} entropy={cohort.meta['hist_entropy']:.3f}")
    rows.extend(fit_cell(cohort, TARGET))

    for seed in SEEDS:
        c = make_cohort(frame, "all_hist", TARGET, codes=codes, n=MATCHED_N, seed=seed)
        print(f"\n[all_hist_n{MATCHED_N} seed{seed}] n={len(c.frame):,} "
              f"entropy={c.meta['hist_entropy']:.3f}")
        rows.extend(fit_cell(c, TARGET))

    pd.DataFrame(rows).to_csv(RESULTS, index=False)
    print(f"\nWrote {RESULTS}")


if __name__ == "__main__":
    main()
