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

"""The four fairness figures of the manuscript, drawn from `hn_fairness_*`.

Reads the outputs of `run_hn_fairness_mitigation.py` for both endpoints and
writes, as .png, .pdf and .svg:

    Fairness_mitigation_overview             out-of-range ratio counts, before and after
    Fairness_and_balanced_accuracy_overview  the same beside balanced accuracy per attribute
    Fairness_readmission_before_after        every ratio, before and after, readmission
    Fairness_LOS_before_after                the same for extended length of stay

Attributes the selection rule left unmitigated are drawn as such, not as a
repair. Figures are written to outputs/figures/fairness/ by default.

    python scripts/make_hn_fairness_figures.py
    python scripts/make_hn_fairness_figures.py --model xgboost --outdir outputs/figures/fairness_xgboost
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hn.mitigation import (  # noqa: E402
    DEFAULT_SCHEME,
    FAIRNESS_METRICS,
    RATIO_BOUNDS,
    SUBCOHORT_SCHEMES,
    SUBCOHORTS,
    set_cohort_scheme,
)
from run_hn_fairness_mitigation import DEFAULT_MODEL, OUT, out_path  # noqa: E402

TARGETS = {
    "OUT_READMIT_UNPLANNED": "Unplanned 30-day readmission",
    "OUT_HIGH_LOS": "Extended length of stay",
}
SHORT = {"OUT_READMIT_UNPLANNED": "Readmission", "OUT_HIGH_LOS": "Extended LOS"}
FILE_TAG = {"OUT_READMIT_UNPLANNED": "readmission", "OUT_HIGH_LOS": "LOS"}
MODEL_NAMES = {"lightgbm": "LightGBM", "xgboost": "XGBoost",
               "logistic_l2": "Penalized logistic regression"}
STRATEGY_SHORT = {
    "original": "Not mitigated",
    "threshold_optimizer": "Threshold optimizer",
    "reduction_tree": "Tree reduction",
    "reduction_forest": "Forest reduction",
}
# Column order and sub-labels of the ratio tables.
METRIC_COLS = [
    ("eor", "True-positive\nrate"), ("per", "False-positive\nrate"),
    ("ppr", "Precision\n(PPV)"), ("spr", "Selection\nrate"), ("aer", "Accuracy"),
]

# Okabe-Ito vermillion and blue, the pair the other manuscript figures use, plus
# a grey for attributes that were left alone. Validated with the dataviz checker.
BEFORE, AFTER, NEUTRAL = "#D55E00", "#0072B2", "#8A8A8A"
NAVY, INK, MUTED = "#1B3A57", "#222222", "#555555"
WITHIN, UNDEFINED = "#E9F1EE", "#DDDDDD"
LOW_PALE, LOW_DEEP = "#CCDCF0", "#4F86C6"      # ratio under 0.80
HIGH_PALE, HIGH_DEEP = "#F9E0C4", "#E8964A"    # ratio over 1.25

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 16,
    "axes.labelsize": 12, "axes.edgecolor": "#333333", "axes.spines.top": False,
    "axes.spines.right": False, "savefig.facecolor": "white",
})


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def load(target: str, model: str, cohorts: str) -> dict:
    paths = {k: out_path(v, target, model, cohorts) for k, v in OUT.items()}
    missing = [p for p in paths.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing {missing[0]} — run scripts/run_hn_fairness_mitigation.py "
                         f"--target {target} --model {model} --cohorts {cohorts} first")
    ratios = pd.read_csv(paths["ratios"])
    perf = pd.read_csv(paths["performance"])
    sel = pd.read_csv(paths["selection"])
    chosen = dict(zip(sel["attribute"], sel["selected"]))

    attr_order = {a: i for i, a in enumerate(SUBCOHORTS)}
    comp = ratios[~ratios["is_reference"]].copy()
    comp["_o"] = comp["attribute"].map(attr_order)
    comp = comp.sort_values(["_o", "level"], kind="stable")
    before = comp[comp["strategy"] == "original"].reset_index(drop=True)
    after = comp[[chosen.get(a) == s for a, s in zip(comp["attribute"], comp["strategy"])]]
    after = after.set_index(["attribute", "level"]).loc[
        list(zip(before["attribute"], before["level"]))].reset_index()

    perf["_o"] = perf["attribute"].map(attr_order)
    perf = perf.sort_values("_o", kind="stable")
    p_before = perf[perf["strategy"] == "original"].set_index("attribute")
    p_after = perf[[chosen.get(a) == s for a, s in zip(perf["attribute"], perf["strategy"])]]
    p_after = p_after.set_index("attribute").loc[p_before.index]

    return {
        "before": before, "after": after,
        "perf_before": p_before, "perf_after": p_after,
        "chosen": chosen, "summary": json.loads(paths["summary"].read_text()),
    }


def counts(block: pd.DataFrame) -> tuple[int, int]:
    """Out-of-range cells and cells, over adequately powered rows."""
    pw = block[block["adequately_powered"]]
    n_cells = len(pw) * len(FAIRNESS_METRICS)
    n_out = 0
    for k in FAIRNESS_METRICS:
        col = pw[f"{k}_within_bounds"]
        n_out += int((~col.fillna(False).astype(bool)).sum())
    return n_out, n_cells


def row_label(r: pd.Series) -> str:
    return f"{r['attribute_label']}: {r['level']} vs {r['reference']}" + (
        "" if r["adequately_powered"] else " †")


# --------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------


def _save(fig, name: str, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("png", {"dpi": 260}), ("pdf", {}), ("svg", {})):
        fig.savefig(outdir / f"{name}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"  wrote {outdir / name}.png / .pdf / .svg")


def _blend(a: str, b: str, t: float) -> str:
    ca, cb = (np.array(matplotlib.colors.to_rgb(c)) for c in (a, b))
    return matplotlib.colors.to_hex(ca + (cb - ca) * float(np.clip(t, 0, 1)))


def cell_style(v) -> tuple[str, bool]:
    """Fill colour and whether the cell is outside the bounds."""
    if v is None or not np.isfinite(v):
        return UNDEFINED, True
    lo, hi = RATIO_BOUNDS
    if lo <= v <= hi:
        return WITHIN, False
    if v < lo:
        return _blend(LOW_PALE, LOW_DEEP, (lo - v) / 0.5), True
    return _blend(HIGH_PALE, HIGH_DEEP, (v - hi) / 1.0), True


def _bar_panel(ax, before_n, after_n, n_cells, title=None):
    vals = [100 * before_n / n_cells, 100 * after_n / n_cells]
    bars = ax.bar(["Before", "After selected\nmitigation"], vals,
                  color=[BEFORE, AFTER], width=0.55)
    for b, n in zip(bars, (before_n, after_n)):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8,
                f"{n}/{n_cells} ({100 * n / n_cells:.1f}%)",
                ha="center", va="bottom", fontsize=13, fontweight="bold", color=INK)
    ax.set_ylim(0, 40)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_ylabel("Fairness ratios outside 0.80–1.25")
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=13)
    if title:
        ax.set_title(title, pad=14)


def _footnotes(fig, lines: list[str], y0: float = 0.04, dy: float = 0.03) -> None:
    for i, line in enumerate(lines):
        fig.text(0.05, y0 - i * dy, line, fontsize=10.5, color=MUTED, ha="left", va="top")


def _mitigated_count(d: dict) -> int:
    return sum(s != "original" for s in d["chosen"].values())


# --------------------------------------------------------------------------
# Figure: out-of-range counts, before and after
# --------------------------------------------------------------------------


def fig_overview(data: dict, outdir: Path, model: str, cohorts: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.8))
    fig.subplots_adjust(top=0.78, bottom=0.2, wspace=0.35, left=0.08, right=0.97)
    for ax, target in zip(axes, TARGETS):
        d = data[target]
        nb, nc = counts(d["before"])
        na, _ = counts(d["after"])
        _bar_panel(ax, nb, na, nc, TARGETS[target])
    fig.text(0.05, 0.93, "Out-of-range fairness ratios before and after bias mitigation",
             fontsize=22, fontweight="bold", color=NAVY, ha="left", va="top")
    n_attr = len(data["OUT_HIGH_LOS"]["chosen"])
    scheme = ("one binary comparison per attribute"
              if cohorts == "binary" else "every recorded level of each attribute")
    nb_r, nc_r = counts(data["OUT_READMIT_UNPLANNED"]["before"])
    nb_l, nc_l = counts(data["OUT_HIGH_LOS"]["before"])
    _footnotes(fig, [
        f"{MODEL_NAMES.get(model, model)} model; {n_attr} attributes, {scheme}, five ratios each "
        f"({nc_r} cells for readmission, {nc_l} for length of stay). Held-out test set, seed 0.",
        "Mitigation was applied only to attributes with a ratio outside 0.80–1.25 on the "
        f"calibration slice: {_mitigated_count(data['OUT_READMIT_UNPLANNED'])} of {n_attr} "
        f"for readmission, {_mitigated_count(data['OUT_HIGH_LOS'])} of {n_attr} for length of stay.",
        "After results combine separate attribute-specific interventions. Better ratio "
        "parity does not establish improved clinical outcomes.",
    ], y0=0.09)
    _save(fig, "Fairness_mitigation_overview", outdir)


# --------------------------------------------------------------------------
# Figure: counts beside balanced accuracy per attribute
# --------------------------------------------------------------------------


def fig_balanced_accuracy(data: dict, outdir: Path, model: str, cohorts: str) -> None:
    fig = plt.figure(figsize=(17, 9.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35], left=0.06, right=0.9,
                          top=0.78, bottom=0.22, wspace=0.3)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])

    # Panel A: grouped bars.
    x = np.arange(len(TARGETS))
    w = 0.34
    for i, target in enumerate(TARGETS):
        d = data[target]
        nb, nc = counts(d["before"])
        na, _ = counts(d["after"])
        for j, (n, colour) in enumerate(((nb, BEFORE), (na, AFTER))):
            xx = x[i] + (j - 0.5) * (w + 0.04)
            ax_a.bar(xx, 100 * n / nc, width=w, color=colour)
            ax_a.text(xx, 100 * n / nc + 0.8, f"{n}/{nc}\n({100 * n / nc:.1f}%)",
                      ha="center", va="bottom", fontsize=12, fontweight="bold", color=INK)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([SHORT[t] for t in TARGETS], fontsize=13)
    ax_a.set_ylim(0, 40)
    ax_a.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax_a.set_ylabel("Fairness ratios outside 0.80–1.25")
    ax_a.grid(axis="y", color="#E6E6E6", linewidth=0.8)
    ax_a.set_axisbelow(True)
    ax_a.set_title("A   Fairness disparities", loc="left", fontweight="bold", pad=18)

    # Panel B: balanced accuracy dumbbells, one block per endpoint.
    ys, labels = [], []
    y = 0.0
    blocks = []
    for target in TARGETS:
        d = data[target]
        blocks.append((y, SHORT[target]))
        y -= 1.0
        for attr in d["perf_before"].index:
            b = float(d["perf_before"].loc[attr, "balanced_accuracy"])
            a = float(d["perf_after"].loc[attr, "balanced_accuracy"])
            mitigated = d["chosen"][attr] != "original"
            if mitigated:
                ax_b.plot([b, a], [y, y], color="#B0B8C0", linewidth=2.5, zorder=1)
                ax_b.scatter([b], [y], color=BEFORE, s=70, zorder=3)
                ax_b.scatter([a], [y], color=AFTER, s=70, zorder=3)
                note = f"{b:.3f} → {a:.3f}"
            else:
                ax_b.scatter([b], [y], color=NEUTRAL, s=70, zorder=3)
                note = f"{b:.3f}  (not mitigated)"
            ax_b.text(1.01, y, note, transform=ax_b.get_yaxis_transform(),
                      va="center", ha="left", fontsize=11, color=INK)
            ys.append(y)
            labels.append(SUBCOHORTS[attr]["label"])
            y -= 1.0
        y -= 0.6
    for yb, name in blocks:
        ax_b.text(-0.02, yb, name, transform=ax_b.get_yaxis_transform(), ha="right",
                  va="center", fontsize=13, fontweight="bold", color=NAVY)
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels(labels, fontsize=12)
    ax_b.set_ylim(y + 0.6, 0.6)
    ax_b.set_xlim(0.55, 0.80)
    ax_b.set_xlabel("Balanced accuracy (higher is better)")
    ax_b.grid(axis="x", color="#E6E6E6", linewidth=0.8)
    ax_b.set_axisbelow(True)
    ax_b.spines["left"].set_visible(False)
    ax_b.tick_params(axis="y", length=0)
    ax_b.set_title("B   Balanced accuracy by mitigation target", loc="left",
                   fontweight="bold", pad=18)
    ax_b.text(1.01, 1.0, "Before → After", transform=ax_b.transAxes, ha="left",
              va="bottom", fontsize=11, fontweight="bold", color=INK)

    fig.text(0.05, 0.95, "Fairness improved where mitigation was applied, at a cost in "
             "balanced accuracy", fontsize=22, fontweight="bold", color=NAVY,
             ha="left", va="top")
    fig.text(0.05, 0.885, f"{MODEL_NAMES.get(model, model)} baseline versus the mitigation "
             "selected separately for each attribute; attributes already within range "
             "were not mitigated", fontsize=13.5, color=MUTED, ha="left", va="top")
    fig.legend(handles=[
        Line2D([], [], marker="o", color=BEFORE, linestyle="", markersize=10,
               label="Before mitigation"),
        Line2D([], [], marker="o", color=AFTER, linestyle="", markersize=10,
               label="After selected mitigation"),
        Line2D([], [], marker="o", color=NEUTRAL, linestyle="", markersize=10,
               label="Not mitigated (already within range)"),
    ], loc="lower center", ncol=3, frameon=False, fontsize=13, bbox_to_anchor=(0.5, 0.125))
    _footnotes(fig, [
        "Balanced accuracy = (sensitivity + specificity) / 2. Each pair uses the same "
        "attribute-eligible test patients; baseline values therefore vary slightly.",
        "Panel A counts every ratio of every attribute; panel B shows overall "
        "performance within each attribute analysis, not subgroup accuracy.",
        "Mitigation selected on the calibration slice and evaluated on the held-out "
        "test set (seed 0). Better ratio parity does not establish improved clinical outcomes.",
    ], y0=0.095, dy=0.028)
    _save(fig, "Fairness_and_balanced_accuracy_overview", outdir)


# --------------------------------------------------------------------------
# Figure: every ratio, before and after, one endpoint
# --------------------------------------------------------------------------


def fig_ratio_table(d: dict, target: str, outdir: Path, model: str, cohorts: str) -> None:
    before, after = d["before"], d["after"]
    n = len(before)
    nb, nc = counts(before)
    na, _ = counts(after)

    # Layout in inches.
    label_w, cell_w, cell_h, gap_w, strat_w = 5.4, 1.12, 0.52, 0.7, 2.1
    block_w = cell_w * len(METRIC_COLS)
    top_h, head_h, foot_h = 1.7, 1.05, 1.9
    W = label_w + 2 * block_w + gap_w + strat_w + 0.4
    H = top_h + head_h + n * cell_h + foot_h
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    ax.text(0.35, 0.45, TARGETS[target], fontsize=24, fontweight="bold", color=NAVY, va="top")
    ax.text(0.35, 1.05, "Fairness ratios before and after the mitigation selected for each "
            f"attribute ({MODEL_NAMES.get(model, model)} model)", fontsize=14, color=MUTED, va="top")

    x_before = label_w
    x_after = label_w + block_w + gap_w
    x_strat = x_after + block_w + 0.25
    y_head = top_h
    y_rows = top_h + head_h

    for x0, title, n_out in ((x_before, "Before mitigation", nb),
                             (x_after, "After selected mitigation", na)):
        ax.text(x0, y_head - 0.02, f"{title}   |   {n_out}/{nc} outside range",
                fontsize=15.5, fontweight="bold", color=NAVY, va="bottom")
        for j, (k, sub) in enumerate(METRIC_COLS):
            ax.text(x0 + (j + 0.5) * cell_w, y_head + 0.5, f"{k.upper()}\n{sub}",
                    ha="center", va="center", fontsize=10, color=INK, linespacing=1.15)
    ax.text(x_strat, y_head + 0.5, "Strategy", ha="left", va="center", fontsize=11,
            fontweight="bold", color=INK)

    for i in range(n):
        rb, ra = before.iloc[i], after.iloc[i]
        yc = y_rows + (i + 0.5) * cell_h
        ax.text(label_w - 0.15, yc, row_label(rb), ha="right", va="center", fontsize=11.5,
                color=INK)
        for x0, r in ((x_before, rb), (x_after, ra)):
            for j, (k, _) in enumerate(METRIC_COLS):
                v = r[k]
                fill, outside = cell_style(v)
                ax.add_patch(Rectangle((x0 + j * cell_w + 0.03, yc - cell_h / 2 + 0.03),
                                       cell_w - 0.06, cell_h - 0.06, facecolor=fill,
                                       edgecolor="#333333" if outside else "none",
                                       linewidth=1.6 if outside else 0))
                ax.text(x0 + (j + 0.5) * cell_w, yc,
                        "n/e" if v is None or not np.isfinite(v) else f"{v:.2f}",
                        ha="center", va="center", fontsize=11.5,
                        fontweight="bold" if outside else "normal", color=INK)
        strategy = d["chosen"][rb["attribute"]]
        ax.text(x_strat, yc, STRATEGY_SHORT.get(strategy, strategy), ha="left", va="center",
                fontsize=11, color=MUTED if strategy == "original" else INK,
                style="italic" if strategy == "original" else "normal")
        if i < n - 1 and before.iloc[i + 1]["attribute"] != rb["attribute"]:
            ax.plot([x_before, x_strat + strat_w - 0.3], [yc + cell_h / 2] * 2,
                    color="#9AA3AB", linewidth=0.8)

    # Legend and footnotes.
    y_leg = y_rows + n * cell_h + 0.45
    handles = [Patch(facecolor=LOW_DEEP, label="Ratio <0.80"),
               Patch(facecolor=WITHIN, label="Within 0.80–1.25"),
               Patch(facecolor=HIGH_DEEP, label="Ratio >1.25"),
               Patch(facecolor="white", edgecolor="#333333", linewidth=1.6,
                     label="Outlined: outside range")]
    fig.legend(handles=handles, loc="center", ncol=4, frameon=False, fontsize=12,
               bbox_to_anchor=(0.5, 1 - y_leg / H))
    n_unmit = sum(s == "original" for s in d["chosen"].values())
    notes = [
        "Ratio = subgroup rate / reference-group rate; 1.00 is parity. Colour intensity "
        "shows distance beyond the bounds. Point estimates; 95% bootstrap intervals are in "
        "the source tables.",
        "Outlines use unrounded values, so a displayed 0.80 or 1.25 can be outside range. "
        "† Fewer than 50 test events: displayed but excluded from counts.",
        f"Mitigation was applied only where a ratio was outside 0.80–1.25 on the calibration "
        f"slice; {n_unmit} of {len(d['chosen'])} attributes were already within range and "
        "repeat their before values.",
        "Selected on the calibration slice; reported on the held-out test set (seed 0). "
        "These are fairness ratios, not measures of clinical benefit.",
    ]
    for i, line in enumerate(notes):
        ax.text(0.35, y_leg + 0.45 + i * 0.3, line, fontsize=10.5, color=MUTED, va="top")
    _save(fig, f"Fairness_{FILE_TAG[target]}_before_after", outdir)


# --------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--cohorts", choices=sorted(SUBCOHORT_SCHEMES), default=DEFAULT_SCHEME)
    ap.add_argument("--outdir", type=Path, default=ROOT / "outputs" / "figures" / "fairness")
    args = ap.parse_args()
    set_cohort_scheme(args.cohorts)

    data = {t: load(t, args.model, args.cohorts) for t in TARGETS}
    for t, d in data.items():
        nb, nc = counts(d["before"])
        na, _ = counts(d["after"])
        print(f"{TARGETS[t]}: {nb}/{nc} out of range before, {na}/{nc} after; "
              f"{_mitigated_count(d)} of {len(d['chosen'])} attributes mitigated")
    fig_overview(data, args.outdir, args.model, args.cohorts)
    fig_balanced_accuracy(data, args.outdir, args.model, args.cohorts)
    for t in TARGETS:
        fig_ratio_table(data[t], t, args.outdir, args.model, args.cohorts)


if __name__ == "__main__":
    main()
