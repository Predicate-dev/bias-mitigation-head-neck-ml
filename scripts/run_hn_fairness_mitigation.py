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

"""Fairness ratios before and after bias mitigation, pooled head and neck model.

Five ratios (equal opportunity, predictive parity, statistical parity, accuracy
equality, predictive equality) for every subcohort against its reference group,
on the original model and on three fairlearn mitigation strategies trialled
separately per protected attribute. Uses the same train / calibration / test
split built by `hn.equity.make_split`. The original model defaults to LightGBM, the best
discriminating model of the pooled comparison on both endpoints; subcohorts are
binary by default (`--cohorts full` keeps every recorded level). An attribute
whose ratios are already inside 0.80-1.25 on the calibration slice is reported
unmitigated.

    hn_fairness_subcohorts.csv    subcohorts and their sizes
    hn_fairness_metrics.csv       the five metrics, defined
    hn_fairness_ratios.csv        every strategy x attribute x level, test set
    hn_fairness_performance.csv   what each strategy costs in discrimination
    hn_fairness_selection.csv     the strategy chosen per attribute, and why
    hn_fairness_tables.md         the manuscript tables, out-of-range in bold

    python scripts/run_hn_fairness_mitigation.py
    python scripts/run_hn_fairness_mitigation.py --target OUT_READMIT_UNPLANNED
    python scripts/run_hn_fairness_mitigation.py --model xgboost        # -> *__xgboost.*
    python scripts/run_hn_fairness_mitigation.py --cohorts full         # -> *__full.*
    python scripts/run_hn_fairness_mitigation.py --subsample 30000 --max-iter 10

Outputs for the default model and scheme keep their bare names; any other
model or scheme is suffixed, after the endpoint suffix, so a sensitivity run
cannot overwrite the primary one.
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

from hn.equity import fit_arm, make_split  # noqa: E402
from hn.frame import HN_FEATURE_COLS  # noqa: E402
from hn.labels import outcome_label  # noqa: E402
from hn.mitigation import (  # noqa: E402
    COMPARATORS,
    DEFAULT_SCHEME,
    FAIRNESS_METRICS,
    MITIGATIONS,
    RATIO_BOUNDS,
    STRATEGIES,
    SUBCOHORT_SCHEMES,
    SUBCOHORTS,
    fairness_ratios,
    mitigate_attribute,
    performance,
    prepare_original,
    select_strategy,
    selection_summaries,
    set_cohort_scheme,
    subcohort_table,
    summarise_ratios,
)
from hn.pooled import assign_pooled_histology, target_path  # noqa: E402
from hn.sites import POOLED_MIN_N  # noqa: E402
from salivary.config import OUTPUT_DIR  # noqa: E402

FRAME = OUTPUT_DIR / "hn_all_histology_frame.parquet"
OUT = {
    "subcohorts": OUTPUT_DIR / "hn_fairness_subcohorts.csv",
    "metrics": OUTPUT_DIR / "hn_fairness_metrics.csv",
    "ratios": OUTPUT_DIR / "hn_fairness_ratios.csv",
    "performance": OUTPUT_DIR / "hn_fairness_performance.csv",
    "selection": OUTPUT_DIR / "hn_fairness_selection.csv",
    "tables": OUTPUT_DIR / "hn_fairness_tables.md",
    "summary": OUTPUT_DIR / "hn_fairness_summary.json",
}
# Column order of the manuscript tables, as the reference paper lists them.
TABLE_METRICS = ("eor", "ppr", "spr", "aer", "per")
# The model the primary outputs are written for; the best discriminator of the
# pooled comparison (`hn_pooled_model_fits*.csv`) on both endpoints.
DEFAULT_MODEL = "lightgbm"
NO_MITIGATION = "None applied (original model)"


def out_path(path: Path, target: str, model: str, cohorts: str) -> Path:
    """Endpoint suffix first, then model and scheme suffixes for non-default runs."""
    path = target_path(path, target)
    for value, default in ((model, DEFAULT_MODEL), (cohorts, DEFAULT_SCHEME)):
        if value != default:
            path = path.with_name(f"{path.stem}__{value}{path.suffix}")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", default="OUT_HIGH_LOS")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--cohorts", choices=sorted(SUBCOHORT_SCHEMES), default=DEFAULT_SCHEME,
                    help="binary: two groups per attribute (default); full: every level")
    ap.add_argument("--attributes", nargs="+", default=list(SUBCOHORTS))
    ap.add_argument("--strategies", nargs="+", default=list(MITIGATIONS))
    ap.add_argument("--min-n", type=int, default=POOLED_MIN_N)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--max-iter", type=int, default=50,
                    help="exponentiated-gradient iterations per reduction")
    ap.add_argument("--eps", type=float, default=0.01,
                    help="allowed equalized-odds violation in the reductions")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--no-comparators", action="store_true")
    # Smoke test only.
    ap.add_argument("--subsample", type=int, default=0)
    args = ap.parse_args()

    if not FRAME.exists():
        raise SystemExit(f"{FRAME} not found — run scripts/run_hn_all_histologies.py first.")
    set_cohort_scheme(args.cohorts)

    t_start = time.time()
    frame = pd.read_parquet(FRAME)
    if args.subsample:
        frame = frame.sample(n=min(args.subsample, len(frame)), random_state=args.seed)
        print(f"*** SMOKE TEST on {len(frame):,} sampled rows — not a reportable run ***")
    frame, _ = assign_pooled_histology(frame, args.target, min_n=args.min_n)
    split = make_split(frame, args.target, HN_FEATURE_COLS, seed=args.seed)
    d = split.describe()
    print(
        f"{outcome_label(args.target)}: {d['n_train']:,} train / {d['n_calib']:,} "
        f"calibration / {d['n_test']:,} test, {d['n_test_events']:,} test events "
        f"(prevalence {d['prevalence']:.3f})"
    )

    fit = fit_arm(split, HN_FEATURE_COLS, args.model, arm="full", seed=args.seed)
    original = prepare_original(split, fit)
    print(
        f"Original model ({args.model}): AUROC {fit.metrics['auroc']:.4f}, "
        f"AUPRC {fit.metrics['auprc']:.4f}; threshold {original.threshold:.4f} "
        f"(maximum balanced accuracy on the calibration slice)"
    )

    subcohorts = subcohort_table(
        original.labels,
        {"train": split.y_train, "calib": split.y_calib, "test": split.y_test},
    )

    ratio_rows: list[dict] = []
    perf_rows: list[dict] = []
    selection_rows: list[dict] = []
    groups_used: dict = {}

    for attribute in args.attributes:
        print(f"\n=== {SUBCOHORTS[attribute]['label']} ===")
        res = mitigate_attribute(
            split, original, attribute,
            strategies=tuple(args.strategies),
            comparators=not args.no_comparators,
            seed=args.seed, max_iter=args.max_iter, eps=args.eps, n_jobs=args.jobs,
        )
        groups_used[attribute] = res["mitigator_groups"]

        calib_rows: dict = {}
        for strategy, pred in res["predictions"].items():
            # Selection reads the calibration slice; the test set is for reporting.
            calib = fairness_ratios(
                res["y"]["calib"], pred["calib"], res["levels"]["calib"], attribute
            )
            if strategy in STRATEGIES:
                calib_rows[strategy] = calib

            test = fairness_ratios(
                res["y"]["test"], pred["test"], res["levels"]["test"], attribute,
                n_boot=args.n_boot, seed=args.seed,
            )
            for row in test:
                ratio_rows.append({"strategy": strategy, **row})
            perf_rows.append({
                "strategy": strategy,
                "attribute": attribute,
                **performance(res["y"]["test"], pred["test"]),
                **{f"test_{k}": v for k, v in summarise_ratios(test).items()},
                "fit_seconds": res["fit_seconds"].get(strategy),
            })

        if any(m in calib_rows for m in MITIGATIONS):
            select_on, powered = selection_summaries(calib_rows)
            chosen = select_strategy(select_on)
            if not powered:
                chosen["reason"] += " (no adequately powered comparison on the calibration slice; selected on every cell)"
            selection_rows.append({"attribute": attribute, "selection_on_powered_cells": powered, **chosen})
            print(f"    selected: {chosen['selected']}  ({chosen['reason']})")

    ratios = pd.DataFrame(ratio_rows)
    perf = pd.DataFrame(perf_rows)
    selection = pd.DataFrame(selection_rows)

    out = {k: out_path(v, args.target, args.model, args.cohorts) for k, v in OUT.items()}
    if args.subsample:
        out = {k: v.with_name(f"smoke_{v.name}") for k, v in out.items()}
    subcohorts.to_csv(out["subcohorts"], index=False)
    metric_table().to_csv(out["metrics"], index=False)
    ratios.to_csv(out["ratios"], index=False)
    perf.to_csv(out["performance"], index=False)
    selection.to_csv(out["selection"], index=False)
    out["tables"].write_text(render_tables(args, d, fit, subcohorts, ratios, perf, selection))
    out["summary"].write_text(json.dumps({
        "target": args.target,
        "model": args.model,
        "cohorts": args.cohorts,
        "split": d,
        "original_auroc": fit.metrics["auroc"],
        "original_auprc": fit.metrics["auprc"],
        "threshold": original.threshold,
        "threshold_rule": "maximum balanced accuracy on the calibration slice",
        "ratio_bounds": RATIO_BOUNDS,
        "reduction": {"constraint": "equalized odds", "eps": args.eps,
                      "max_iter": args.max_iter},
        "mitigator_groups": groups_used,
        "selection_rule": "original model kept where every ratio is within bounds on the "
                          "calibration slice, or where no mitigation improves on it; "
                          "otherwise fewest out-of-range ratios, then smallest mean "
                          "absolute log ratio, on the calibration slice",
        "selection": {r["attribute"]: {"selected": r["selected"], "reason": r["reason"]}
                      for r in selection_rows},
        "n_boot": args.n_boot,
        "runtime_seconds": round(time.time() - t_start),
    }, indent=2, default=str))

    print(f"\nDone in {time.time() - t_start:.0f}s")
    for p in out.values():
        print(f"Wrote {p}")


def metric_table() -> pd.DataFrame:
    return pd.DataFrame([
        {"metric": m["name"], "abbreviation": k.upper(), "rate_compared": m["rate_name"],
         "formula": m["formula"], "interpretation": m["meaning"]}
        for k, m in ((k, FAIRNESS_METRICS[k]) for k in TABLE_METRICS)
    ])


# --------------------------------------------------------------------------
# Manuscript tables
# --------------------------------------------------------------------------


def _cell(row: pd.Series, key: str, ci: bool = False) -> str:
    v = row.get(key)
    if v is None or pd.isna(v):
        return "**n/e**"
    text = f"{v:.2f}"
    lo, hi = row.get(f"{key}_ci_low"), row.get(f"{key}_ci_high")
    if ci and lo is not None and pd.notna(lo):
        text += f" ({lo:.2f}–{hi:.2f})"
    inside = RATIO_BOUNDS[0] <= v <= RATIO_BOUNDS[1]
    return text if inside else f"**{text}**"


def _ratio_table(block: pd.DataFrame, extra: str | None = None, ci: bool = False) -> list[str]:
    head = ["Attribute", "Subcohort (vs reference)"]
    if extra:
        head.append(extra)
    head += [k.upper() for k in TABLE_METRICS]
    lines = ["| " + " | ".join(head) + " |",
             "|" + "---|" * 2 + ("---|" if extra else "") + "---:|" * len(TABLE_METRICS)]
    for _, r in block.iterrows():
        name = f"{r['level']} (vs {r['reference']})" + ("" if r["adequately_powered"] else " †")
        cells = [r["attribute_label"], name]
        if extra:
            cells.append(str(r["_extra"]))
        cells += [_cell(r, k, ci) for k in TABLE_METRICS]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render_tables(args, d, fit, subcohorts, ratios, perf, selection) -> str:
    label = outcome_label(args.target)
    names = {**STRATEGIES, **COMPARATORS}
    comp = ratios[~ratios["is_reference"]].copy()
    lo, hi = RATIO_BOUNDS
    scheme = ("binary subcohorts, one comparison group per attribute"
              if args.cohorts == "binary" else "every recorded level of each attribute")
    L: list[str] = [
        f"# Fairness of the {label} model, before and after bias mitigation",
        "",
        f"Original model: {args.model}, AUROC {fit.metrics['auroc']:.3f}, "
        f"AUPRC {fit.metrics['auprc']:.3f}. Test set {d['n_test']:,} operations, "
        f"{d['n_test_events']:,} events; {scheme}. Ratios are the subcohort's rate "
        f"over the reference group's. **Bold** marks a ratio outside {lo:.2f}–{hi:.2f}; "
        "n/e, not estimable (a rate of zero in the reference group or no positive "
        "predictions); † fewer than 50 events in the test set.",
        "",
        "## Subcohorts included",
        "",
        "| Attribute | Subcohort | Role | Test operations | Test events | Event rate |",
        "|---|---|---|---:|---:|---:|",
    ]
    for _, r in subcohorts.iterrows():
        rate = "" if pd.isna(r["event_rate_test"]) else f"{100 * r['event_rate_test']:.1f}%"
        flag = "" if r["adequately_powered"] or r["role"] == "excluded" else " †"
        L.append(f"| {r['attribute_label']} | {r['level']}{flag} | {r['role']} | "
                 f"{r['n_test']:,} | {r['events_test']:,} | {rate} |")

    L += ["", "## Overview of fairness metrics", "",
          "| Metric | Abbreviation | Rate compared | Formula | Interpretation |",
          "|---|---|---|---|---|"]
    for _, r in metric_table().iterrows():
        L.append(f"| {r['metric']} | {r['abbreviation']} | {r['rate_compared']} | "
                 f"{r['formula']} | {r['interpretation']} |")

    L += ["", f"## Fairness of the original {label} model", ""]
    L += _ratio_table(comp[comp["strategy"] == "original"], ci=True)

    if not selection.empty:
        chosen = dict(zip(selection["attribute"], selection["selected"]))
        reason = dict(zip(selection["attribute"], selection["reason"]))
        after = comp[[chosen.get(a) == s for a, s in zip(comp["attribute"], comp["strategy"])]].copy()
        after["_extra"] = [
            NO_MITIGATION if s == "original" else names[s] for s in after["strategy"]
        ]
        n_kept = sum(s == "original" for s in chosen.values())
        L += ["", f"## Fairness of the {label} model after bias mitigation", "",
              "Mitigation is applied only where the original model has a ratio outside "
              f"{lo:.2f}–{hi:.2f} on the calibration slice; such an attribute gets the "
              "strategy with the fewest out-of-range ratios there, kept only if it "
              "improves on the original model. "
              + (f"{n_kept} of {len(chosen)} attributes were already fair and are "
                 "reported unmitigated." if n_kept else
                 "Every attribute had at least one ratio out of range."), ""]
        L += _ratio_table(after, extra="Strategy", ci=True)
        L += ["", "| Attribute | Outcome | Why |", "|---|---|---|"]
        for a in chosen:
            L.append(f"| {SUBCOHORTS[a]['label']} | "
                     f"{NO_MITIGATION if chosen[a] == 'original' else names[chosen[a]]} | "
                     f"{reason[a]} |")

        L += ["", "## What each strategy costs", "",
              "| Attribute | Strategy | Ratios out of range | Sensitivity | Specificity | "
              "Balanced accuracy | PPV | Flagged |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
        for _, r in perf.iterrows():
            mark = " *" if chosen.get(r["attribute"]) == r["strategy"] else ""
            L.append(
                f"| {SUBCOHORTS[r['attribute']]['label']} | {names[r['strategy']]}{mark} | "
                f"{r['test_n_outside']} / {r['test_n_cells']} | {r['sensitivity']:.3f} | "
                f"{r['specificity']:.3f} | {r['balanced_accuracy']:.3f} | "
                f"{_fmt(r['ppv'])} | {100 * r['selection_rate']:.1f}% |"
            )
        L += ["", "\\* the strategy reported for the attribute, which is the original "
              "model where mitigation was not needed. Ratios out of range are counted "
              "over adequately powered subcohorts, test set."]

    L += ["", "## Every strategy, side by side", ""]
    side = comp.copy()
    side["_extra"] = side["strategy"].map(names)
    order = {s: i for i, s in enumerate(names)}
    attr_order = {a: i for i, a in enumerate(SUBCOHORTS)}
    side = side.sort_values(
        by=["attribute", "level", "strategy"],
        key=lambda c: c.map(attr_order) if c.name == "attribute"
        else c.map(order) if c.name == "strategy" else c,
        kind="stable",
    )
    L += _ratio_table(side, extra="Strategy")
    return "\n".join(L) + "\n"


def _fmt(v) -> str:
    return "n/e" if v is None or pd.isna(v) else f"{v:.3f}"


if __name__ == "__main__":
    main()
