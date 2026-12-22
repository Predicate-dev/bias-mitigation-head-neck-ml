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

"""Publication figures for the pooled head and neck model (all sites, all histologies).

All figures are read off the same seed-0 split the pooled results tables use:

    Figure1_roc_pr              ROC and precision-recall, LightGBM vs penalized
                                logistic regression, bootstrap 95% CIs
    Figure2_shap_beeswarm       SHAP beeswarm, coloured by variable block
    Figure2_shap_both_models    the same for two endpoints side by side
                                (scripts/make_hn_shap_comparison.py)
    FigureS1_calibration        observed vs predicted risk by decile, both models
    FigureS2_decision_curve     net benefit across thresholds, both models

    python scripts/make_hn_publication_figures.py
    python scripts/make_hn_publication_figures.py --target OUT_READMIT_UNPLANNED --calibrate

`--target` picks the endpoint; any endpoint other than the primary writes into its
own sub-directory of `outputs/figures/` (see `hn.labels.OUTCOME_LABELS`).
`--calibrate` carves a calibration slice out of the training rows and
Platt-recalibrates both models before anything reads a probability. Both
endpoints are rare (10.7% and 3.0%), and class weighting puts the uncalibrated
predicted risk well above the truth, so an uncalibrated calibration plot or
decision curve measures the weighting rather than the model. Discrimination
(Figure 1) and SHAP (Figure 2) do not depend on calibration.

The script can also draw a variable-removal figure from equity tables
(`hn_equity_arms.csv`, `hn_equity_gaps.csv`). That analysis is not part of the
manuscript and the tables are not in this repository, so the step is skipped.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from hn.delong import delong_vs_reference  # noqa: E402
from hn.frame import HN_FEATURE_COLS, HN_NUMERIC_FEATURES  # noqa: E402
from hn.labels import (  # noqa: E402
    BLOCK_CLINICAL,
    BLOCK_SOCIAL,
    block,
    label,
    outcome_label,
    outcome_slug,
)
from hn.pooled import (  # noqa: E402
    DEFAULT_TARGET,
    POOLED_MAX_CATEGORIES,
    assign_pooled_histology,
    target_path,
)
from hn.sites import POOLED_MIN_N  # noqa: E402
from salivary.config import FIGURE_DIR, NUMERIC_FEATURES, OUTPUT_DIR  # noqa: E402
from salivary.evaluation.shap_analysis import compute_shap, map_encoded_to_source  # noqa: E402
from salivary.missing.impute import make_preprocessor, prep_xy  # noqa: E402
from salivary.models.resampling import build_pipeline  # noqa: E402
from salivary.models.zoo import build_estimator  # noqa: E402

FRAME = OUTPUT_DIR / "hn_all_histology_frame.parquet"
EQUITY_ARMS = OUTPUT_DIR / "hn_equity_arms.csv"
EQUITY_GAPS = OUTPUT_DIR / "hn_equity_gaps.csv"

ML_NAMES = {"xgboost": "XGBoost", "lightgbm": "LightGBM"}
# The headline machine-learning model, set once by `set_ml_model`; penalized
# logistic regression is always the reference it is compared with.
ML_MODEL = "lightgbm"
MODELS = {ML_MODEL: ML_NAMES[ML_MODEL], "logistic_l2": "Penalized logistic regression"}


def set_ml_model(name: str) -> None:
    global ML_MODEL
    if name not in ML_NAMES:
        raise ValueError(f"unknown headline model {name!r}; one of {sorted(ML_NAMES)}")
    ML_MODEL = name
    MODELS.clear()
    MODELS.update({name: ML_NAMES[name], "logistic_l2": "Penalized logistic regression"})

# Okabe-Ito blue and vermillion: colourblind-safe, distinct in greyscale.
BLUE = "#0072B2"
VERMILLION = "#D55E00"
INK = "#222222"
MUTED = "#6B6B6B"
GRID = {"color": "#DDDDDD", "linewidth": 0.6}


def _style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": INK,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _save(fig: plt.Figure, name: str, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote {outdir / name}.png / .pdf")


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------

def fit_headline_models(seed: int, min_n: int, target: str = DEFAULT_TARGET,
                        calibrate: bool = False, calib_size: float = 0.15):
    """Fit both headline models on the pooled split the results tables use.

    The first split (80/20, stratified, `random_state=seed`) is identical to the
    one behind `hn_pooled_model_*` for the same target, so the test rows here are
    the test rows there. With `calibrate`, a calibration slice is then carved out
    of the *training* rows — the test set is untouched — and each fitted pipeline
    is wrapped in a prefit Platt recalibration before predicting. SHAP is always
    computed on the underlying pipeline: Platt scaling is an affine map of the
    log-odds, so it rescales every SHAP value by one constant and changes no
    ranking.
    """
    frame = pd.read_parquet(FRAME)
    frame, _ = assign_pooled_histology(frame, target, min_n=min_n)
    X, y = prep_xy(frame, target, HN_FEATURE_COLS)
    X_fit, X_te, y_fit, y_te = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )
    if calibrate:
        X_tr, X_cal, y_tr, y_cal = train_test_split(
            X_fit, y_fit, test_size=calib_size, random_state=seed, stratify=y_fit
        )
    else:
        X_tr, y_tr, X_cal, y_cal = X_fit, y_fit, None, None
    numeric = [c for c in HN_FEATURE_COLS if c in NUMERIC_FEATURES]
    categorical = [c for c in HN_FEATURE_COLS if c not in NUMERIC_FEATURES]
    print(f"  {len(y_tr):,} train / {len(y_cal) if y_cal is not None else 0:,} calibration / "
          f"{len(y_te):,} test rows; {int(y_te.sum()):,} test events "
          f"(prevalence {y_te.mean():.3f})")

    pipes, probas = {}, {}
    for name in MODELS:
        t0 = time.time()
        pipe = build_pipeline(
            make_preprocessor(numeric, categorical, max_categories=POOLED_MAX_CATEGORIES),
            build_estimator(name, y_tr.to_numpy(), seed=seed),
            imbalance="class_weight", seed=seed,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(X_tr, y_tr)
            scorer = pipe
            if calibrate:
                from sklearn.calibration import CalibratedClassifierCV
                from sklearn.frozen import FrozenEstimator

                scorer = CalibratedClassifierCV(FrozenEstimator(pipe), method="sigmoid")
                scorer.fit(X_cal, y_cal)
            probas[name] = scorer.predict_proba(X_te)[:, 1]
        pipes[name] = pipe
        print(f"  {name:<14} AUROC {roc_auc_score(y_te, probas[name]):.4f}  "
              f"AUPRC {average_precision_score(y_te, probas[name]):.4f}  "
              f"({time.time() - t0:.0f}s)")
    return frame, X_te, y_te.to_numpy(), pipes, probas


# --------------------------------------------------------------------------
# Figure 5: ROC / PR with bootstrap confidence intervals
# --------------------------------------------------------------------------

def bootstrap_curves(y: np.ndarray, probas: dict[str, np.ndarray], n_boot: int, seed: int):
    """Paired bootstrap over test rows: AUROC/AUPRC per model plus curve bands."""
    rng = np.random.default_rng(seed)
    n = len(y)
    fpr_grid = np.linspace(0, 1, 201)
    rec_grid = np.linspace(0, 1, 201)
    stats = {m: {"auroc": [], "auprc": [], "tpr": [], "prec": []} for m in probas}
    deltas = {"auroc": [], "auprc": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        au = {}
        for m, p in probas.items():
            pb = p[idx]
            au[m] = (roc_auc_score(yb, pb), average_precision_score(yb, pb))
            stats[m]["auroc"].append(au[m][0])
            stats[m]["auprc"].append(au[m][1])
            fpr, tpr, _ = roc_curve(yb, pb)
            stats[m]["tpr"].append(np.interp(fpr_grid, fpr, tpr))
            prec, rec, _ = precision_recall_curve(yb, pb)
            # precision_recall_curve returns recall descending; interp needs ascending
            stats[m]["prec"].append(np.interp(rec_grid, rec[::-1], prec[::-1]))
        deltas["auroc"].append(au[ML_MODEL][0] - au["logistic_l2"][0])
        deltas["auprc"].append(au[ML_MODEL][1] - au["logistic_l2"][1])

    out = {}
    for m, s in stats.items():
        out[m] = {
            "auroc_ci": np.percentile(s["auroc"], [2.5, 97.5]),
            "auprc_ci": np.percentile(s["auprc"], [2.5, 97.5]),
            "tpr_band": np.percentile(np.vstack(s["tpr"]), [2.5, 97.5], axis=0),
            "prec_band": np.percentile(np.vstack(s["prec"]), [2.5, 97.5], axis=0),
        }
    out["_grid"] = (fpr_grid, rec_grid)
    out["_delta"] = {k: np.percentile(v, [2.5, 97.5]) for k, v in deltas.items()}
    return out


def fig_roc_pr(y: np.ndarray, probas: dict[str, np.ndarray], boot: dict, outdir: Path) -> dict:
    _style()
    colors = {ML_MODEL: BLUE, "logistic_l2": VERMILLION}
    fpr_grid, rec_grid = boot["_grid"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.5))
    point = {}

    for m, p in probas.items():
        c = colors[m]
        auroc = roc_auc_score(y, p)
        auprc = average_precision_score(y, p)
        lo_r, hi_r = boot[m]["auroc_ci"]
        lo_p, hi_p = boot[m]["auprc_ci"]
        point[m] = {"auroc": auroc, "auprc": auprc, "auroc_ci": (lo_r, hi_r),
                    "auprc_ci": (lo_p, hi_p)}

        fpr, tpr, _ = roc_curve(y, p)
        ax1.fill_between(fpr_grid, *boot[m]["tpr_band"], color=c, alpha=0.18, lw=0)
        ax1.plot(fpr, tpr, color=c, lw=1.4,
                 label=f"{MODELS[m]}\nAUROC {auroc:.3f} (95% CI {lo_r:.3f}–{hi_r:.3f})")

        prec, rec, _ = precision_recall_curve(y, p)
        ax2.fill_between(rec_grid, *boot[m]["prec_band"], color=c, alpha=0.18, lw=0)
        ax2.plot(rec, prec, color=c, lw=1.4,
                 label=f"{MODELS[m]}\nAUPRC {auprc:.3f} (95% CI {lo_p:.3f}–{hi_p:.3f})")

    ax1.plot([0, 1], [0, 1], ls=(0, (2, 3)), color="#999999", lw=0.8)
    ax1.set_xlabel("1 − specificity")
    ax1.set_ylabel("Sensitivity")
    ax1.set_title("A", pad=8)
    ax1.legend(loc="lower right", handlelength=1.6, labelspacing=0.9)

    prev = float(y.mean())
    ax2.axhline(prev, ls=(0, (2, 3)), color="#999999", lw=0.8)
    ax2.text(0.99, prev + 0.012, f"Prevalence {prev:.2f}", fontsize=7.5, color=MUTED,
             ha="right", va="bottom")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("B", pad=8)
    # At a balanced endpoint precision never drops below ~0.4 and the interesting
    # region is the top of the axis; at a rare endpoint the whole curve sits in
    # the bottom fifth, so the axis has to start at zero and the legend move out
    # of the way.
    rare = prev < 0.20
    ax2.set_ylim(0.0 if rare else 0.20, 1.02)
    ax2.legend(loc="upper right" if rare else "lower left", handlelength=1.6,
               labelspacing=0.9)

    for ax in (ax1, ax2):
        ax.set_xlim(-0.01, 1.01)
        ax.grid(True, **GRID)
        ax.set_axisbelow(True)
        ax.tick_params(length=3, width=0.8)
    ax1.set_ylim(-0.01, 1.01)

    # Insets: the point estimates with their CIs side by side, so the non-overlap
    # is visible rather than inferred from the legend.
    for ax, key, xlab in ((ax1, "auroc", "AUROC"), (ax2, "auprc", "AUPRC")):
        if ax is ax1:
            pos = [0.47, 0.40, 0.45, 0.13]
        else:
            pos = [0.10, 0.44, 0.45, 0.13] if not rare else [0.47, 0.44, 0.45, 0.13]
        ins = ax.inset_axes(pos)
        ys = {ML_MODEL: 1, "logistic_l2": 0}
        for m in probas:
            est = point[m][key]
            lo, hi = point[m][f"{key}_ci"]
            ins.errorbar(est, ys[m], xerr=[[est - lo], [hi - est]], fmt="o", ms=3.2,
                         color=colors[m], ecolor=colors[m], elinewidth=1.1, capsize=2)
        lo_all = min(point[m][f"{key}_ci"][0] for m in probas)
        hi_all = max(point[m][f"{key}_ci"][1] for m in probas)
        pad = (hi_all - lo_all) * 0.35
        ins.set_xlim(lo_all - pad, hi_all + pad)
        ins.set_ylim(-0.7, 1.7)
        ins.set_yticks([])
        ins.set_xlabel(f"{xlab} (95% CI)", fontsize=7, labelpad=1.5)
        ins.tick_params(labelsize=6.5, length=2, pad=1.5)
        ins.xaxis.set_major_locator(plt.MaxNLocator(4))
        for s in ("top", "right", "left"):
            ins.spines[s].set_visible(False)
        ins.patch.set_alpha(0)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "Figure1_roc_pr", outdir)
    return point


# --------------------------------------------------------------------------
# Figure 13: SHAP beeswarm coloured by variable block
# --------------------------------------------------------------------------

def _shap_by_variable(shap_out: dict):
    """Sum encoded-column SHAP values back onto the source variables."""
    values = np.asarray(shap_out["shap_values"])
    names = list(shap_out["encoded_names"])
    X_enc = np.asarray(shap_out["X_encoded"], dtype=float)
    n = min(values.shape[0], X_enc.shape[0])
    values, X_enc = values[:n], X_enc[:n]
    mapping = map_encoded_to_source(names, HN_FEATURE_COLS)

    by_source: dict[str, np.ndarray] = {}
    raw_value: dict[str, np.ndarray] = {}
    for j, col in enumerate(names):
        src = mapping[col]
        by_source[src] = by_source.get(src, np.zeros(n)) + values[:, j]
        if src in HN_NUMERIC_FEATURES:
            raw_value[src] = X_enc[:, j]
    return by_source, raw_value, n


# One sequential ramp per block: light -> dark carries the feature value for
# numeric variables; categorical variables sit at a single mid-tone.
def _shap_ramps() -> dict:
    return {
        BLOCK_CLINICAL: LinearSegmentedColormap.from_list("clin", ["#BFD7EA", "#5B9BD5", BLUE, "#003E66"]),
        BLOCK_SOCIAL: LinearSegmentedColormap.from_list("soc", ["#F6CDB3", "#EE9B62", VERMILLION, "#7A3300"]),
    }


def _draw_beeswarm(ax, shap_out: dict, top_n: int, xlabel: str) -> list[str]:
    by_source, raw_value, n = _shap_by_variable(shap_out)
    order = sorted(by_source, key=lambda k: -np.abs(by_source[k]).mean())[:top_n]
    ramps = _shap_ramps()
    rng = np.random.default_rng(0)

    for row, src in enumerate(order):
        sv = by_source[src]
        cmap = ramps[block(src)]
        if src in raw_value:
            cv = raw_value[src]
            finite = np.isfinite(cv)
            lo, hi = np.nanpercentile(cv[finite], [5, 95])
            norm = np.clip((cv - lo) / (hi - lo), 0, 1) if hi > lo else np.full(n, 0.55)
            colors = cmap(norm)
        else:
            colors = np.tile(cmap(0.62), (n, 1))
        ypos = len(order) - row - 1 + rng.uniform(-0.17, 0.17, n)
        ax.scatter(sv, ypos, c=colors, s=4.5, alpha=0.55, linewidths=0, rasterized=True)

    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([label(s) for s in order[::-1]], fontsize=8.3)
    for tick, src in zip(ax.get_yticklabels(), order[::-1]):
        tick.set_color(INK)
    ax.set_xlabel(xlabel)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.grid(True, axis="x", **GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=3, width=0.8)
    return order


def _beeswarm_legend(fig, ax) -> None:
    # Legend: two colourbars, one per block, each labelled low -> high.
    for i, (name, cmap) in enumerate(_shap_ramps().items()):
        cax = ax.inset_axes([1.03, 0.64 - 0.38 * i, 0.03, 0.26])
        fig.colorbar(plt.cm.ScalarMappable(cmap=cmap), cax=cax, ticks=[0, 1])
        cax.set_yticklabels(["Low", "High"], fontsize=7)
        cax.tick_params(length=0, pad=2)
        cax.set_title(name, fontsize=8, loc="left", pad=9, fontweight="normal")
    ax.text(1.03, 0.0, "Shade: feature value\n(numeric variables)",
            transform=ax.transAxes, fontsize=7, color=MUTED, va="bottom")


def fig_shap_beeswarm(shap_out: dict, outdir: Path, top_n: int = 20,
                      target: str = DEFAULT_TARGET) -> list[str]:
    _style()
    n_rows = min(top_n, len(_shap_by_variable(shap_out)[0]))
    fig, ax = plt.subplots(figsize=(6.8, 0.30 * n_rows + 1.3))
    order = _draw_beeswarm(
        ax, shap_out, top_n,
        f"SHAP value (change in predicted log-odds of {outcome_label(target)})",
    )
    _beeswarm_legend(fig, ax)
    _save(fig, "Figure2_shap_beeswarm", outdir)
    return order


def fig_shap_two_endpoints(shap_outs: dict[str, dict], outdir: Path,
                           top_n: int = 15) -> pd.DataFrame:
    """One beeswarm per endpoint, side by side, each ranked by its own model.

    Returns every variable's rank and mean |SHAP| in both models. The x-axes are
    not shared: the two models are on different log-odds scales, and a shared
    axis would flatten the rarer endpoint into a line.
    """
    _style()
    targets = list(shap_outs)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 0.30 * top_n + 1.5))
    fig.subplots_adjust(wspace=0.95)
    for ax, target, letter in zip(axes, targets, "AB"):
        _draw_beeswarm(ax, shap_outs[target], top_n, "SHAP value (change in predicted log-odds)")
        name = outcome_label(target)
        ax.set_title(f"{letter}  {name[0].upper()}{name[1:]}")
    _beeswarm_legend(fig, axes[-1])
    _save(fig, "Figure2_shap_both_models", outdir)

    cols = {}
    for target in targets:
        by_source, _, _ = _shap_by_variable(shap_outs[target])
        imp = pd.Series({k: float(np.abs(v).mean()) for k, v in by_source.items()})
        slug = outcome_slug(target) or "length_of_stay"
        cols[f"mean_abs_shap_{slug}"] = imp.round(4)
        cols[f"share_{slug}"] = (imp / imp.sum()).round(4)
        cols[f"rank_{slug}"] = imp.rank(ascending=False).astype(int)
    table = pd.DataFrame(cols)
    ranks = [c for c in table.columns if c.startswith("rank_")]
    table["rank_change"] = table[ranks[0]] - table[ranks[1]]
    table.insert(0, "variable", [label(v) for v in table.index])
    table.insert(1, "block", [block(v) for v in table.index])
    return table.sort_values(ranks[0]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Figure 16: utility and equity effects of variable removal
# --------------------------------------------------------------------------

def _dumbbell(ax, rows, x_full, x_removed, labels, fmt, note_fmt, xlim, xlabel,
              legend_removed: str):
    y = np.arange(len(rows))[::-1]
    span = xlim[1] - xlim[0]
    for yi, a, b, lab in zip(y, x_full, x_removed, labels):
        ax.plot([a, b], [yi, yi], color="#BBBBBB", lw=1.6, zorder=1)
        ax.scatter([a], [yi], s=58, color=BLUE, zorder=3, edgecolor="white", linewidth=0.8)
        ax.scatter([b], [yi], s=58, color=VERMILLION, zorder=3, edgecolor="white", linewidth=0.8)
        # Value labels sit centred above their point unless the two points are
        # so close that the labels would collide, in which case they are pushed
        # outward, each away from the other.
        if abs(a - b) < 0.16 * span:
            lo, hi = sorted((a, b))
            ax.text(lo - 0.015 * span, yi + 0.28, fmt(lo), ha="right", va="bottom",
                    fontsize=8, color=INK)
            ax.text(hi + 0.015 * span, yi + 0.28, fmt(hi), ha="left", va="bottom",
                    fontsize=8, color=INK)
        else:
            ax.text(a, yi + 0.28, fmt(a), ha="center", va="bottom", fontsize=8, color=INK)
            ax.text(b, yi + 0.28, fmt(b), ha="center", va="bottom", fontsize=8, color=INK)
        ax.text((a + b) / 2, yi - 0.30, note_fmt(a, b), ha="center", va="top",
                fontsize=7.5, color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_ylim(-0.85, len(rows) - 0.15)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    ax.grid(True, axis="x", **GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=3, width=0.8)
    handles = [
        Line2D([], [], marker="o", ls="", ms=7, color=BLUE, label="Full model"),
        Line2D([], [], marker="o", ls="", ms=7, color=VERMILLION, label=legend_removed),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=1,
              handletextpad=0.4, borderaxespad=0)


def _nice_limits(values, pad_frac: float = 0.35, floor: float | None = None,
                 ceil: float | None = None) -> tuple[float, float]:
    """Axis limits with room for the value labels above each point."""
    lo, hi = float(min(values)), float(max(values))
    pad = max((hi - lo) * pad_frac, 0.02)
    lo, hi = lo - pad, hi + pad
    if floor is not None:
        lo = max(lo, floor)
    if ceil is not None:
        hi = min(hi, ceil)
    return lo, hi


def fig_variable_removal(gap_model: str, outdir: Path, suffix: str = "",
                         target: str = DEFAULT_TARGET) -> dict:
    arms = pd.read_csv(target_path(EQUITY_ARMS, target))
    gaps = pd.read_csv(target_path(EQUITY_GAPS, target))

    xg = arms[arms["model"] == "xgboost"].set_index("arm")
    full, clin = xg.loc["full"], xg.loc["neutral_clinical_only"]
    a_full = [full["auroc"], full["auprc"]]
    a_clin = [clin["auroc"], clin["auprc"]]

    g = gaps[(gaps["model"] == gap_model) & (gaps["scope"] == "known_levels")]
    pick = lambda arm, var: float(g[(g["arm"] == arm) & (g["variable"] == var)]["tpr_gap"].iloc[0])
    b_full = [pick("full", "RACE_ETHNICITY"), pick("full", "INSURANCE_STATUS")]
    b_neut = [pick("neutral_race", "RACE_ETHNICITY"), pick("neutral_insurance", "INSURANCE_STATUS")]

    _style()
    # At a balanced endpoint AUROC and AUPRC sit within 0.1 of each other and
    # share one axis. At a rare endpoint AUPRC is an order of magnitude below
    # AUROC, one axis squashes both dumbbells into unreadable pairs, and each
    # metric gets its own row with its own scale instead.
    split_rows = (max(a_full + a_clin) - min(a_full + a_clin)) > 0.30
    fig = plt.figure(figsize=(7.2, 3.0))
    if split_rows:
        gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], hspace=1.1, wspace=0.55)
        ax_roc = fig.add_subplot(gs[0, 0])
        ax_prc = fig.add_subplot(gs[1, 0])
        ax2 = fig.add_subplot(gs[:, 1])
        for ax, name, full_v, clin_v, last in (
            (ax_roc, "AUROC", a_full[0], a_clin[0], False),
            (ax_prc, "AUPRC", a_full[1], a_clin[1], True),
        ):
            _dumbbell(
                ax, [name], [full_v], [clin_v], [name],
                fmt=lambda v: f"{v:.3f}",
                note_fmt=lambda a, b: f"−{a - b:.3f}",
                xlim=_nice_limits([full_v, clin_v], pad_frac=0.6, floor=0.0, ceil=1.0),
                xlabel="Discrimination (XGBoost)" if last else "",
                legend_removed="Social and facility variables removed",
            )
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
            if last:
                # The stacked rows leave less room under the axis label.
                ax.get_legend().set_bbox_to_anchor((0.5, -0.95))
            else:
                ax.get_legend().remove()
        ax_roc.set_title("A", pad=8)
        ax1 = ax_roc
    else:
        gs = fig.add_gridspec(1, 2, wspace=0.55)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        _dumbbell(
            ax1, ["AUROC", "AUPRC"], a_full, a_clin, ["AUROC", "AUPRC"],
            fmt=lambda v: f"{v:.3f}",
            note_fmt=lambda a, b: f"−{a - b:.3f}",
            xlim=_nice_limits(a_full + a_clin, floor=0.0, ceil=1.0),
            xlabel="Discrimination (XGBoost)",
            legend_removed="Social and facility variables removed",
        )
        ax1.set_title("A", pad=8)

    _dumbbell(
        ax2, ["Race and ethnicity", "Insurance status"], b_full, b_neut,
        ["Race and ethnicity", "Insurance status"],
        fmt=lambda v: f"{v:.3f}",
        note_fmt=lambda a, b: f"−{100 * (a - b) / a:.1f}%",
        xlim=(0.0, _nice_limits(b_full + b_neut, pad_frac=0.25)[1]),
        xlabel="True-positive-rate gap across groups "
               f"({'XGBoost' if gap_model == 'xgboost' else 'logistic regression'})",
        legend_removed="Protected attribute removed",
    )
    ax2.set_title("B", pad=8)

    if not split_rows:
        fig.tight_layout(w_pad=2.5)
    _save(fig, f"Figure3_variable_removal{suffix}", outdir)
    return {"utility": dict(zip(["auroc", "auprc"], zip(a_full, a_clin))),
            "gaps": {"race": (b_full[0], b_neut[0]), "insurance": (b_full[1], b_neut[1])}}


# --------------------------------------------------------------------------
# Supplementary: calibration and decision curve
# --------------------------------------------------------------------------

def fig_calibration(y: np.ndarray, probas: dict[str, np.ndarray], outdir: Path) -> None:
    from salivary.config import CALIBRATION_BINS
    from salivary.evaluation.calibration import calibration_table

    _style()
    colors = {ML_MODEL: BLUE, "logistic_l2": VERMILLION}
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    for m, p in probas.items():
        tab = calibration_table(y, p, CALIBRATION_BINS)
        ax.errorbar(
            tab["mean_predicted"], tab["observed"],
            yerr=[tab["observed"] - tab["observed_ci_low"],
                  tab["observed_ci_high"] - tab["observed"]],
            marker="o", ms=3.8, lw=1.3, capsize=2, color=colors[m], label=MODELS[m],
        )
    ax.plot([0, 1], [0, 1], ls=(0, (2, 3)), color="#999999", lw=0.8, label="Perfect calibration")
    # A balanced endpoint fills the unit square; a rare one lives in its bottom
    # corner, so the square is cut to the range the deciles actually span.
    top = 1.0
    if float(y.mean()) < 0.20:
        tabs = [calibration_table(y, p, CALIBRATION_BINS) for p in probas.values()]
        top = min(1.0, 1.15 * max(max(t["mean_predicted"].max(), t["observed_ci_high"].max())
                                  for t in tabs))
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_aspect("equal")
    ax.set_xlabel("Mean predicted risk (decile)")
    ax.set_ylabel("Observed event rate")
    ax.legend(loc="upper left", handlelength=1.6)
    ax.grid(True, **GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.8)
    _save(fig, "FigureS1_calibration", outdir)


def fig_decision_curve(y: np.ndarray, probas: dict[str, np.ndarray], outdir: Path) -> None:
    from hn.utility import THRESHOLDS
    from salivary.evaluation.dca import decision_curve

    _style()
    colors = {ML_MODEL: BLUE, "logistic_l2": VERMILLION}
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    for i, (m, p) in enumerate(probas.items()):
        dc = decision_curve(y, p, thresholds=THRESHOLDS)
        ax.plot(dc["threshold"], dc["net_benefit_model"], color=colors[m], lw=1.4,
                label=MODELS[m])
        if i == 0:
            ax.plot(dc["threshold"], dc["net_benefit_treat_all"], color="#555555",
                    lw=1.0, ls=(0, (4, 2)), label="Treat all")
            ax.axhline(0, color="#999999", lw=0.8, ls=(0, (2, 3)), label="Treat none")
    prev = float(y.mean())
    # Thresholds above ~3x prevalence are never in play for a rare endpoint, and
    # a fixed -0.05 floor would swallow a 3%-prevalence curve entirely.
    if prev < 0.20:
        from salivary.config import DCA_THRESHOLD_RANGE
        ax.set_xlim(0, DCA_THRESHOLD_RANGE[1])
        ax.set_ylim(-0.25 * prev, prev * 1.10)
    else:
        ax.set_xlim(0, 0.9)
        ax.set_ylim(-0.05, prev * 1.08)
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(MODELS[m]) for m in probas] + \
            [labels.index("Treat all"), labels.index("Treat none")]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="upper right", handlelength=1.8)
    ax.grid(True, **GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.8)
    _save(fig, "FigureS2_decision_curve", outdir)


# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=sorted(ML_NAMES), default=ML_MODEL,
                    help="the headline machine-learning model (Figures 1, 2, S1, S2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-n", type=int, default=POOLED_MIN_N)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--shap-samples", type=int, default=2000)
    ap.add_argument("--gap-model", default="logistic_l2", choices=["logistic_l2", "xgboost"],
                    help="which model's TPR gaps Figure 16B shows (both are written)")
    ap.add_argument("--target", default=DEFAULT_TARGET,
                    help="endpoint column; non-primary endpoints write to their own "
                         "sub-directory of outputs/figures")
    ap.add_argument("--calibrate", action="store_true",
                    help="Platt-recalibrate on a slice of the training rows before "
                         "drawing anything that reads a probability (required at a "
                         "rare endpoint)")
    ap.add_argument("--outdir", type=Path, default=None,
                    help="defaults to outputs/figures[/<endpoint slug>]")
    ap.add_argument("--skip-fit", action="store_true", help="only redraw Figure 3")
    args = ap.parse_args()
    set_ml_model(args.model)

    target = args.target
    outdir = args.outdir or (FIGURE_DIR / outcome_slug(target) if outcome_slug(target)
                             else FIGURE_DIR)
    print(f"Endpoint {target} ({outcome_label(target)}) -> {outdir}")

    t0 = time.time()
    print("Figure 3: variable removal (from committed equity tables)")
    main_gap = args.gap_model
    alt_gap = "xgboost" if main_gap == "logistic_l2" else "logistic_l2"
    if target_path(EQUITY_ARMS, target).exists() and target_path(EQUITY_GAPS, target).exists():
        res16 = fig_variable_removal(main_gap, outdir, target=target)
        fig_variable_removal(alt_gap, outdir, suffix=f"_alt_{alt_gap}_gaps", target=target)
        print(f"  utility: {res16['utility']}\n  gaps ({main_gap}): {res16['gaps']}")
    else:
        print(f"  skipped: {target_path(EQUITY_ARMS, target).name} / "
              f"{target_path(EQUITY_GAPS, target).name} not found "
              f"(not part of the manuscript)")
    if args.skip_fit:
        return

    print("\nFitting headline models on the pooled split"
          + (" with Platt recalibration" if args.calibrate else ""))
    frame, X_te, y_te, pipes, probas = fit_headline_models(
        args.seed, args.min_n, target=target, calibrate=args.calibrate
    )
    if float(y_te.mean()) < 0.20 and not args.calibrate:
        print("  WARNING: rare endpoint without --calibrate; Figures S1 and S2 will "
              "show the class-weighting offset, not the model's calibration")

    print(f"\nFigure 1: bootstrapping {args.n_boot} resamples of {len(y_te):,} test rows")
    boot = bootstrap_curves(y_te, probas, args.n_boot, args.seed)
    point = fig_roc_pr(y_te, probas, boot, outdir)
    dl = delong_vs_reference(y_te, probas, reference="logistic_l2")[0]
    for m, r in point.items():
        print(f"  {MODELS[m]:<32} AUROC {r['auroc']:.4f} [{r['auroc_ci'][0]:.4f}, {r['auroc_ci'][1]:.4f}]"
              f"  AUPRC {r['auprc']:.4f} [{r['auprc_ci'][0]:.4f}, {r['auprc_ci'][1]:.4f}]")
    print(f"  paired ΔAUROC {boot['_delta']['auroc'][0]:+.4f} to {boot['_delta']['auroc'][1]:+.4f} (bootstrap); "
          f"DeLong {dl['delong_delta']:+.4f} [{dl['delong_lo95']:+.4f}, {dl['delong_hi95']:+.4f}], p={dl['delong_p']:.2g}")
    print(f"  paired ΔAUPRC {boot['_delta']['auprc'][0]:+.4f} to {boot['_delta']['auprc'][1]:+.4f} (bootstrap)")

    print(f"\nFigure 2: TreeSHAP on {args.shap_samples:,} test rows")
    out = compute_shap(pipes[ML_MODEL], X_te, ML_MODEL, max_samples=args.shap_samples,
                       seed=args.seed)
    if not out or out.get("error"):
        raise SystemExit(f"SHAP failed: {(out or {}).get('error')}")
    order = fig_shap_beeswarm(out, outdir, target=target)
    print("  top variables: " + ", ".join(label(v) for v in order[:6]))

    print("\nSupplementary: calibration and decision curve")
    fig_calibration(y_te, probas, outdir)
    fig_decision_curve(y_te, probas, outdir)
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
