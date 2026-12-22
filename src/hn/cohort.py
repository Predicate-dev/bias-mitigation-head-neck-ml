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

"""Multi-site head and neck cohort extraction.

Same fixed-order filter chain as the salivary builder (`salivary.cohort.build`),
with the salivary-specific site and histology predicates replaced by the top-15
histology registry, and with every case tagged by the PUF file it came from.

Files are read and filtered one chunk at a time: the ten .dat files total ~690 MB
of fixed-width text and roughly 1.5M records, but only ~250k survive the surgical
restriction, so filtering before concatenation keeps peak memory bounded.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterator

import pandas as pd

from hn.sites import (
    HISTOLOGY_BY_CODE,
    SITES,
    SQUAMOUS_CODES,
    Site,
    TOP15_CODES,
    site_path,
)
from salivary.cohort import criteria as crit
from salivary.config import OUTPUT_DIR, SAS_LAYOUT
from salivary.io.layout import cached_layout, pandas_colspecs
from salivary.io.puf import ANALYSIS_COLUMNS

CHUNK_ROWS = 200_000


def _read_chunks(
    path: Path, columns: list[str], sas_path: Path = SAS_LAYOUT
) -> Iterator[pd.DataFrame]:
    layout = list(cached_layout(str(sas_path)))
    colspecs, names = pandas_colspecs(layout, columns)
    reader = pd.read_fwf(
        path,
        colspecs=colspecs,
        names=names,
        dtype=str,
        encoding="latin-1",
        na_filter=False,
        chunksize=CHUNK_ROWS,
    )
    for chunk in reader:
        for c in chunk.columns:
            chunk[c] = chunk[c].astype(str).str.strip()
        yield chunk


# The filter chain, in fixed order. Each entry is (name, predicate). Applied
# identically to every site so the CONSORT counts are comparable across files.
FILTERS: list[tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
    ("Malignant behavior /3", lambda d: crit.is_malignant_behavior(d["BEHAVIOR"])),
    (
        "Top-15 head and neck histology",
        lambda d: d["HISTOLOGY"].astype("string").str.strip().isin(TOP15_CODES),
    ),
    (
        "Definitive site-directed surgery (30-80 / A300-A800)",
        lambda d: crit.is_definitive_surgery(
            d["RX_SUMM_SURG_PRIM_SITE"], d["RX_SUMM_SURG_PRIM_SITE_2023"]
        ),
    ),
    ("Analytic Class of Case 10-22", lambda d: crit.is_analytic_class(d["CLASS_OF_CASE"])),
    (
        "Exclude diagnosis year >= 2023",
        lambda d: crit.is_analytic_year(d["YEAR_OF_DIAGNOSIS"]),
    ),
    ("Exclude M1 / stage IVC", lambda d: ~(crit.is_m1(d) | crit.is_stage_4c(d))),
    ("Exclude palliative-intent surgery", lambda d: ~crit.is_palliative(d)),
    (
        "Exclude unknown surgery code",
        lambda d: ~crit.is_unknown_surgery(
            d["RX_SUMM_SURG_PRIM_SITE"], d["RX_SUMM_SURG_PRIM_SITE_2023"]
        ),
    ),
]


def _apply_chain(
    chunk: pd.DataFrame, counts: list[int], filters: list | None = None
) -> pd.DataFrame:
    """Run the filter chain over one chunk, accumulating per-step survivor counts."""
    df = chunk
    counts[0] += len(df)
    for i, (_, predicate) in enumerate(filters if filters is not None else FILTERS, start=1):
        df = df.loc[predicate(df).fillna(False)]
        counts[i] += len(df)
    return df.copy()


def build_site_cohort(
    site: Site,
    columns: list[str] | None = None,
    data_dir: Path | None = None,
    all_histologies: bool = False,
) -> tuple[pd.DataFrame, list[int]]:
    """Read one PUF file in chunks and return the surviving cases plus step counts.

    ``all_histologies=True`` drops the top-15 restriction, keeping the full
    210-histology surgical population. Used for the maximum-heterogeneity arm.
    """
    cols = columns or ANALYSIS_COLUMNS
    path = site_path(site) if data_dir is None else data_dir / site.filename

    filters = [f for f in FILTERS if not (all_histologies and f[0].startswith("Top-15"))]
    counts = [0] * (len(filters) + 1)
    kept: list[pd.DataFrame] = []
    for chunk in _read_chunks(path, cols):
        survivors = _apply_chain(chunk, counts, filters)
        if len(survivors):
            kept.append(survivors)

    if kept:
        df = pd.concat(kept, ignore_index=True)
    else:
        df = pd.DataFrame(columns=cols)

    df["SITE_KEY"] = site.key
    df["SITE_LABEL"] = site.label
    df["SITE_GROUP_HN"] = site.group
    return df, counts


def build_cohort(
    sites: tuple[Site, ...] = SITES,
    columns: list[str] | None = None,
    all_histologies: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the pooled head and neck surgical cohort across every site."""
    frames: list[pd.DataFrame] = []
    per_site: dict[str, Any] = {}
    n_filters = len(FILTERS) - (1 if all_histologies else 0)
    total = [0] * (n_filters + 1)

    for site in sites:
        df, counts = build_site_cohort(
            site, columns=columns, all_histologies=all_histologies
        )
        frames.append(df)
        per_site[site.key] = {
            "label": site.label,
            "records_read": counts[0],
            "n_final": counts[-1],
        }
        total = [a + b for a, b in zip(total, counts)]
        print(f"  {site.label:<32} read {counts[0]:>8,}  kept {counts[-1]:>7,}")

    cohort = pd.concat(frames, ignore_index=True)
    cohort["HISTOLOGY"] = cohort["HISTOLOGY"].astype("string").str.strip()
    cohort["HIST_LABEL"] = cohort["HISTOLOGY"].map(
        {c: h.label for c, h in HISTOLOGY_BY_CODE.items()}
    )
    cohort["HIST_FAMILY"] = cohort["HISTOLOGY"].map(
        {c: h.family for c, h in HISTOLOGY_BY_CODE.items()}
    )
    if all_histologies:
        cohort["HIST_LABEL"] = cohort["HIST_LABEL"].fillna("Other")
        cohort["HIST_FAMILY"] = cohort["HIST_FAMILY"].fillna("other")

    step_names = ["All records in the ten PUF files"] + [
        name for name, _ in FILTERS
        if not (all_histologies and name.startswith("Top-15"))
    ]
    attrition = [
        {
            "step": name,
            "n": n,
            "dropped": (total[i - 1] - n) if i else 0,
        }
        for i, (name, n) in enumerate(zip(step_names, total))
    ]

    summary = {
        "attrition": attrition,
        "n_final": int(len(cohort)),
        "per_site": per_site,
        "by_histology": {
            HISTOLOGY_BY_CODE[c].label: int(v)
            for c, v in cohort["HISTOLOGY"].value_counts().items()
            if c in HISTOLOGY_BY_CODE
        },
        "by_family": {
            k: int(v) for k, v in cohort["HIST_FAMILY"].value_counts().items()
        },
        "by_site_group": {
            k: int(v) for k, v in cohort["SITE_GROUP_HN"].value_counts().items()
        },
        "n_squamous": int(cohort["HISTOLOGY"].isin(SQUAMOUS_CODES).sum()),
        "surgery_definition": (
            "RX_SUMM_SURG_PRIM_SITE 30-80 OR RX_SUMM_SURG_PRIM_SITE_2023 A300-A800, "
            "applied uniformly across all ten sites. NOTE: STORE site-specific surgery "
            "codes are not identical across primary sites; 30-80 spans radical/major "
            "resection everywhere but the exact procedures differ. Requires surgeon "
            "review before any clinical claim."
        ),
    }
    return cohort, summary


def run(output_dir: Path = OUTPUT_DIR) -> tuple[pd.DataFrame, dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cohort, summary = build_cohort()
    cohort.to_parquet(output_dir / "hn_cohort.parquet", index=False)
    (output_dir / "hn_cohort_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return cohort, summary
