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

"""DeLong's test for two correlated ROC curves, fast midrank algorithm.

Complements the paired AUPRC bootstrap in `model_grid.py`. The two answer different
questions and neither substitutes for the other:

- AUPRC is the primary metric here because the endpoints are imbalanced, and there is
  no closed-form covariance for average precision, so its inference has to be
  resampled.
- AUROC has one — DeLong, Delong & Clarke-Pearson (1988), computed here via the
  O(n log n) midrank formulation of Sun & Xu (2014) rather than the original O(n^2).
  It is what the clinical-prediction literature expects to see, and being closed form
  it carries no resampling noise, so it is an independent route to the same verdict.

Both are *paired*: every model in a cell is scored on the same test rows, so the
covariance between correlated ROC curves is estimated rather than assumed away. An
unpaired comparison at these effect sizes (~0.01 AUROC) would be dominated by split
noise.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def _midrank(x: np.ndarray) -> np.ndarray:
    """Midranks of x, averaging ranks within tied blocks."""
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n, dtype=float)
    out[order] = t
    return out


def _fast_delong(scores: np.ndarray, n_pos: int) -> tuple[np.ndarray, np.ndarray]:
    """Structural components for k models scored on the same cases.

    `scores` is (k, n) with the n_pos positive cases first. Returns the k AUROCs and
    their k x k covariance matrix.
    """
    m, n = n_pos, scores.shape[1] - n_pos
    k = scores.shape[0]
    pos, neg = scores[:, :m], scores[:, m:]

    tx = np.empty((k, m)); ty = np.empty((k, n)); tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(pos[r])
        ty[r] = _midrank(neg[r])
        tz[r] = _midrank(scores[r])

    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01, ddof=1) / m + np.cov(v10, ddof=1) / n
    return aucs, np.atleast_2d(cov)


def delong_vs_reference(
    y_true: np.ndarray,
    probas: dict[str, np.ndarray],
    reference: str,
) -> list[dict[str, Any]]:
    """Paired DeLong test of every model's AUROC against `reference`.

    One record per non-reference model: the AUROC difference, its analytic 95% CI and
    two-sided p-value. Returns [] if the cell is degenerate (one class, or fewer than
    two models).
    """
    names = [m for m in probas if m != reference]
    if reference not in probas or not names:
        return []

    y = np.asarray(y_true).astype(int)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        return []

    # DeLong requires positives first; apply one ordering to every model's scores so
    # the curves stay aligned case-for-case.
    order = np.argsort(-y, kind="mergesort")
    labels = [reference] + names
    scores = np.vstack([np.asarray(probas[m], dtype=float)[order] for m in labels])

    aucs, cov = _fast_delong(scores, n_pos)

    out: list[dict[str, Any]] = []
    for i, name in enumerate(labels[1:], start=1):
        contrast = np.zeros(len(labels))
        contrast[i], contrast[0] = 1.0, -1.0
        var = float(contrast @ cov @ contrast)
        diff = float(aucs[i] - aucs[0])
        if var <= 0:
            # Identical or perfectly correlated predictions: the difference has no
            # sampling variability to speak of, so report it without a test.
            se, z, p = 0.0, np.nan, 1.0 if diff == 0 else 0.0
            lo = hi = diff
        else:
            se = float(np.sqrt(var))
            z = diff / se
            p = float(2 * stats.norm.sf(abs(z)))
            lo, hi = diff - 1.96 * se, diff + 1.96 * se
        out.append({
            "model": name,
            "auroc_ref": float(aucs[0]),
            "auroc_model": float(aucs[i]),
            "delong_delta": diff,
            "delong_se": se,
            "delong_lo95": lo,
            "delong_hi95": hi,
            "delong_z": float(z) if np.isfinite(z) else np.nan,
            "delong_p": p,
        })
    return out


def benjamini_hochberg(pvals: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """BH step-up. Returns (rejected, q-values) aligned to the input order.

    NaN p-values are carried through as non-rejected with NaN q, so a degenerate cell
    does not shrink the effective number of tests for everything else.
    """
    p = np.asarray(pvals, dtype=float)
    ok = np.isfinite(p)
    rejected = np.zeros(len(p), dtype=bool)
    q = np.full(len(p), np.nan)
    if not ok.any():
        return rejected, q

    idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx])]
    m = len(order)
    ranked = p[order]
    # Monotone step-up: q_(i) = min over j>=i of m/j * p_(j)
    qvals = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    qvals = np.clip(qvals, 0, 1)
    q[order] = qvals
    rejected[order] = qvals <= alpha
    return rejected, q
