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

"""Sequential cohort attrition for the all-histology cohort (CONSORT, Figure 1).

Re-reads the ten NCDB PUF head and neck files and applies the eligibility chain
in order, so every record is counted against the first criterion it fails.
The last step, blank age or unclassifiable sex, is applied by the modeling-frame
builder rather than the cohort builder; its count is the difference between the
cohort and the saved frame.

    outputs/hn_consort_attrition.csv
    outputs/hn_consort_attrition.md
    outputs/hn_all_histology_cohort_summary.json

    python scripts/make_hn_consort.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hn.cohort import build_cohort  # noqa: E402
from salivary.config import OUTPUT_DIR  # noqa: E402

FRAME = OUTPUT_DIR / "hn_all_histology_frame.parquet"
OUT_CSV = OUTPUT_DIR / "hn_consort_attrition.csv"
OUT_MD = OUTPUT_DIR / "hn_consort_attrition.md"
OUT_JSON = OUTPUT_DIR / "hn_all_histology_cohort_summary.json"

# Manuscript wording for each step of `hn.cohort.FILTERS`.
WORDING = {
    "All records in the ten PUF files": "Records in the ten NCDB PUF head and neck site files",
    "Malignant behavior /3": "Malignant behaviour (ICD-O-3 behaviour code 3)",
    "Definitive site-directed surgery (30-80 / A300-A800)":
        "Definitive surgery of the primary site (surgery codes 30–80 or A300–A800)",
    "Analytic Class of Case 10-22": "Analytic class of case (10–22)",
    "Exclude diagnosis year >= 2023": "Diagnosed 2004–2022",
    "Exclude M1 / stage IVC": "No distant metastasis (M1) or stage IVC",
    "Exclude palliative-intent surgery": "Surgery not palliative in intent",
    "Exclude unknown surgery code": "Surgery code recorded",
}


def main() -> None:
    t0 = time.time()
    print("Rebuilding the all-histology cohort to count attrition:")
    cohort, summary = build_cohort(all_histologies=True)
    n_cohort = len(cohort)

    frame = pd.read_parquet(FRAME, columns=["PUF_CASE_ID", "OUT_HIGH_LOS", "OUT_READMIT_UNPLANNED"])
    n_frame = len(frame)
    if not set(frame["PUF_CASE_ID"]).issubset(set(cohort["PUF_CASE_ID"])):
        raise SystemExit("the saved frame holds cases the rebuilt cohort does not; "
                         "the PUF files or the filter chain have changed")

    rows = []
    for i, step in enumerate(summary["attrition"]):
        rows.append({
            "step": i,
            "criterion": WORDING.get(step["step"], step["step"]),
            "excluded": int(step["dropped"]),
            "remaining": int(step["n"]),
        })
    rows.append({
        "step": len(rows),
        "criterion": "Age recorded and sex male or female",
        "excluded": int(n_cohort - n_frame),
        "remaining": int(n_frame),
    })
    # Endpoint-specific analytic sets, for the arrows into each model.
    for col, name in (("OUT_HIGH_LOS", "extended length of stay"),
                      ("OUT_READMIT_UNPLANNED", "unplanned 30-day readmission")):
        rows.append({
            "step": len(rows),
            "criterion": f"Outcome recorded: {name} (analytic set for that model)",
            "excluded": int(frame[col].isna().sum()),
            "remaining": int(frame[col].notna().sum()),
            "branch": True,
        })
    att = pd.DataFrame(rows)
    att["branch"] = att["branch"].eq(True) if "branch" in att else False
    att.to_csv(OUT_CSV, index=False)

    L = ["# Cohort attrition, all-histology head and neck cohort", "",
         "Exclusions are sequential: each record is counted against the first "
         "criterion it fails. The two outcome rows are branches from the final "
         "cohort, not further sequential steps.", "",
         "| Step | Criterion | Excluded | Remaining |", "|---:|---|---:|---:|"]
    for _, r in att.iterrows():
        name = r["criterion"] + (" *" if r["branch"] else "")
        L.append(f"| {r['step']} | {name} | {r['excluded']:,} | {r['remaining']:,} |")
    L += ["", "\\* branch from the final cohort (missing outcome), not a sequential step."]
    OUT_MD.write_text("\n".join(L) + "\n")

    summary["n_frame"] = int(n_frame)
    summary["dropped_blank_age_or_sex"] = int(n_cohort - n_frame)
    OUT_JSON.write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "\n".join(L[5:]))
    print(f"\nDone in {time.time() - t0:.0f}s")
    for p in (OUT_CSV, OUT_MD, OUT_JSON):
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
