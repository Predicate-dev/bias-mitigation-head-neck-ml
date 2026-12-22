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

"""Table 1: characteristics of the pooled head and neck cohort, by endpoint.

One column for the whole cohort, then with / without the event for each of the
two modelled endpoints. Continuous variables are median [IQR] compared by
Mann-Whitney U, categorical variables n (%) compared by chi-square. Each
endpoint's columns cover the operations with that endpoint recorded, which is
the population its model was fitted on.

    outputs/tables/Table1_hn_cohort.csv / .md / .docx

    python scripts/make_hn_table1.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hn.labels import outcome_label  # noqa: E402
from hn.mitigation import SUBCOHORT_SCHEMES, UNKNOWN, set_cohort_scheme, subcohort_labels  # noqa: E402
from salivary.config import OUTPUT_DIR, TABLE_DIR  # noqa: E402

FRAME = OUTPUT_DIR / "hn_all_histology_frame.parquet"
TARGETS = ("OUT_HIGH_LOS", "OUT_READMIT_UNPLANNED")
NOT_RECORDED = "Not recorded"
SUPPRESSED = "Withheld (age under 40)"
OTHER_HISTOLOGY = "Other histology, outside the 15 named groups"


def _s(col: pd.Series) -> pd.Series:
    return col.astype("string").str.strip()


def _recode(col: pd.Series, mapping: dict[str, str]) -> pd.Series:
    return _s(col).map(mapping).fillna(NOT_RECORDED)


def _years(col: pd.Series) -> pd.Series:
    y = pd.to_numeric(col, errors="coerce")
    bands = pd.cut(y, [2003, 2009, 2014, 2019, 2022],
                   labels=["2004–2009", "2010–2014", "2015–2019", "2020–2022"])
    return bands.astype("string").fillna(NOT_RECORDED)


def characteristics(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, str, list[str] | None]]]:
    """The table's variables under their manuscript names.

    Returns the derived frame and, per variable, (name, kind, level order); a
    level order of None sorts by frequency.
    """
    # Table 1 reports every recorded level, not the binary groups the fairness
    # analysis compares, so the labeller is switched to the full scheme here and
    # restored afterwards.
    set_cohort_scheme("full")
    try:
        sub = subcohort_labels(frame).replace(UNKNOWN, NOT_RECORDED)
    finally:
        set_cohort_scheme("binary")
    quart = ["Lowest quartile", "Second quartile", "Third quartile", "Highest quartile"]
    d = pd.DataFrame(index=frame.index)
    spec: list[tuple[str, str, list[str] | None]] = []

    def add(name: str, values, kind: str = "cat", order: list[str] | None = None) -> None:
        d[name] = values
        spec.append((name, kind, order))

    add("Age, years", pd.to_numeric(frame["AGE_NUM"], errors="coerce"), "num")
    add("Age group", sub["age"], order=["Under 65", "65 or older"])
    add("Sex", sub["sex"], order=["Male", "Female"])
    add("Hispanic origin", _recode(frame["HISPANIC_ORIGIN"], {
        "Hispanic": "Hispanic", "Non-Hispanic": "Non-Hispanic",
    }), order=["Non-Hispanic", "Hispanic"])
    add("Race", _recode(frame["RACE_GROUP"], {
        "White": "White", "Black": "Black", "Asian/PI": "Asian or Pacific Islander",
        "AI/AN": "American Indian or Alaska Native", "Other": "Other",
    }), order=["White", "Black", "Asian or Pacific Islander",
               "American Indian or Alaska Native", "Other"])
    add("Insurance", sub["insurance"], order=["Private", "Medicare", "Medicaid", "Uninsured"])
    add("Area median household income", sub["income"], order=quart)
    add("Area educational attainment", sub["education"], order=quart)
    add("Residence", sub["residence"], order=["Metropolitan", "Urban", "Rural"])
    add("Charlson-Deyo comorbidity score", _recode(frame["CDCC"], {"0": "0", "1": "1", "2+": "2 or more"}),
        order=["0", "1", "2 or more"])
    add("Primary site", _s(frame["SITE_LABEL"]).fillna(NOT_RECORDED))
    # HIST_FAMILY is blank for the 194 histologies outside the 15 named groups
    # (the model's `Other` level), which is a real category, not a missing value.
    add("Histology", _s(frame["HIST_FAMILY"]).map({
        "squamous": "Squamous cell carcinoma", "non_squamous": "Other named histology",
    }).fillna(OTHER_HISTOLOGY),
        order=["Squamous cell carcinoma", "Other named histology", OTHER_HISTOLOGY])
    add("Clinical stage group", _recode(frame["CSTAGE_GROUP"], {
        k: k for k in ("0", "I", "II", "III", "IVA", "IVB")
    }), order=["0", "I", "II", "III", "IVA", "IVB"])
    add("Tumor size, mm", pd.to_numeric(frame["TUMOR_SIZE_MM"], errors="coerce"), "num")
    add("Regional lymph node surgery", _recode(frame["RX_SUMM_SCOPE_REG_LN"], {
        "any": "Performed", "none": "Not performed",
    }), order=["Performed", "Not performed"])
    # The registry withholds facility type for patients under 40; every blank in
    # this cohort is one of them, so the level is named for what it is.
    add("Facility type", _recode(frame["FACILITY_TYPE_CD"], {
        "1": "Community cancer program",
        "2": "Comprehensive community cancer program",
        "3": "Academic or research program",
        "4": "Integrated network cancer program",
    }).replace(NOT_RECORDED, SUPPRESSED), order=["Academic or research program", "Comprehensive community cancer program",
               "Integrated network cancer program", "Community cancer program",
               SUPPRESSED])
    add("Facility annual case volume",
        pd.to_numeric(frame["FACILITY_ANNUAL_CASE_VOLUME"], errors="coerce"), "num")
    add("Year of diagnosis", _years(frame["YEAR_NUM"]),
        order=["2004–2009", "2010–2014", "2015–2019", "2020–2022"])
    return d, spec


def _p(p: float) -> str:
    if not np.isfinite(p):
        return ""
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _num(s: pd.Series) -> str:
    s = s.dropna()
    if s.empty:
        return "—"
    return f"{s.median():.0f} [{s.quantile(0.25):.0f}–{s.quantile(0.75):.0f}]"


def _count(n: int, total: int) -> str:
    return f"{n:,} ({100 * n / total:.1f})" if total else "—"


def build(frame: pd.DataFrame) -> pd.DataFrame:
    d, spec = characteristics(frame)
    groups: list[tuple[str, pd.Index]] = [("All operations", d.index)]
    pairs: list[tuple[str, pd.Index, pd.Index]] = []
    for target in TARGETS:
        y = pd.to_numeric(frame[target], errors="coerce")
        name = outcome_label(target)
        name = name[0].upper() + name[1:]
        yes, no = y.index[y == 1], y.index[y == 0]
        groups += [(f"{name}: yes", yes), (f"{name}: no", no)]
        pairs.append((f"{name}: P", yes, no))

    columns = ["Characteristic", *[g for g, _ in groups[:1]]]
    for i, (pname, _, _) in enumerate(pairs):
        columns += [groups[1 + 2 * i][0], groups[2 + 2 * i][0], pname]

    rows = [{"Characteristic": "Operations, n",
             **{g: f"{len(idx):,}" for g, idx in groups},
             **{p: "" for p, _, _ in pairs}}]

    for name, kind, order in spec:
        col = d[name]
        if kind == "num":
            row = {"Characteristic": f"{name}, median [IQR]"}
            row.update({g: _num(col.loc[idx]) for g, idx in groups})
            for pname, yes, no in pairs:
                a, b = col.loc[yes].dropna(), col.loc[no].dropna()
                row[pname] = _p(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
            rows.append(row)
            continue

        present = col.value_counts()
        levels = [v for v in (order or present.index.tolist()) if v in present.index]
        if NOT_RECORDED in present.index and NOT_RECORDED not in levels:
            levels.append(NOT_RECORDED)
        elif NOT_RECORDED in levels:
            levels = [v for v in levels if v != NOT_RECORDED] + [NOT_RECORDED]

        head = {"Characteristic": f"{name}, n (%)", **{g: "" for g, _ in groups}}
        for pname, yes, no in pairs:
            both = yes.union(no)
            ct = pd.crosstab(col.loc[both], both.isin(yes))
            head[pname] = _p(stats.chi2_contingency(ct).pvalue) if min(ct.shape) > 1 else ""
        rows.append(head)
        for lvl in levels:
            row = {"Characteristic": f"    {lvl}"}
            row.update({g: _count(int((col.loc[idx] == lvl).sum()), len(idx)) for g, idx in groups})
            row.update({p: "" for p, _, _ in pairs})
            rows.append(row)

    return pd.DataFrame(rows)[columns]


def to_markdown(table: pd.DataFrame) -> str:
    cols = list(table.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "|---|" + "---:|" * (len(cols) - 1)]
    for _, r in table.iterrows():
        first = r["Characteristic"]
        first = "&nbsp;&nbsp;&nbsp;&nbsp;" + first.strip() if first.startswith(" ") else f"**{first}**"
        lines.append("| " + " | ".join([first, *[str(r[c]) for c in cols[1:]]]) + " |")
    return "\n".join(lines) + "\n"


def to_docx(table: pd.DataFrame, path: Path, title: str, footnote: str) -> None:
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.shared import Pt

    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    doc.add_paragraph().add_run(title).bold = True

    t = doc.add_table(rows=1, cols=len(table.columns))
    t.style = "Light Grid Accent 1"
    for cell, name in zip(t.rows[0].cells, table.columns):
        cell.text = name
    for _, r in table.iterrows():
        cells = t.add_row().cells
        for cell, c in zip(cells, table.columns):
            cell.text = str(r[c])
        if not r["Characteristic"].startswith(" "):
            for run in cells[0].paragraphs[0].runs:
                run.bold = True
    for row in t.rows:
        for cell in row.cells:
            for par in cell.paragraphs:
                for run in par.runs:
                    run.font.size = Pt(8)
    note = doc.add_paragraph().add_run(footnote)
    note.font.size = Pt(8)
    doc.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", type=Path, default=TABLE_DIR)
    args = ap.parse_args()

    if not FRAME.exists():
        raise SystemExit(f"{FRAME} not found — run scripts/run_hn_all_histologies.py first.")
    table = build(pd.read_parquet(FRAME))

    title = "Table 1. Characteristics of the head and neck surgical cohort, by outcome"
    footnote = (
        "Values are n (%) unless stated. IQR, interquartile range. P values compare "
        "operations with and without the outcome: chi-square test for categorical "
        "variables, Mann-Whitney U test for continuous variables. Each outcome's "
        "columns include the operations for which that outcome was recorded. Area "
        "income and education are quartiles of the patient's residential area; "
        "education is ranked by the share of adults with a high school diploma. "
        "The registry withholds facility type for patients younger than 40."
    )
    args.outdir.mkdir(parents=True, exist_ok=True)
    stem = args.outdir / "Table1_hn_cohort"
    table.to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".md").write_text(f"**{title}**\n\n{to_markdown(table)}\n{footnote}\n")
    to_docx(table, stem.with_suffix(".docx"), title, footnote)
    for ext in (".csv", ".md", ".docx"):
        print(f"Wrote {stem.with_suffix(ext)}")
    print()
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
