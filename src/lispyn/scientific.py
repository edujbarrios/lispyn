"""Binary evaluation and seeded, paired statistical summaries.

Copyright 2026 Eduardo J. Barrios. SPDX-License-Identifier: Apache-2.0.
No model fitting, automatic threshold selection or claims of causal inference.
"""
from __future__ import annotations

import numpy as np


def numeric(values, name, ndim):
    """Validate bounded real finite arrays, including detached torch tensors."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    arr = np.asarray(values)
    if arr.ndim != ndim or arr.size == 0 or arr.size > 2_000_000:
        raise ValueError(f"{name} must be a nonempty {ndim}D array with at most 2M elements")
    if arr.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    arr = arr.astype(float)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain finite values")
    return arr


def binary_inputs(actual, scores, *, probabilities=False, both=False):
    y = numeric(actual, "actual", 1)
    s = numeric(scores, "scores", 1)
    if y.shape != s.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("actual and scores must have matching binary labels")
    if both and len(np.unique(y)) != 2:
        raise ValueError("Both classes are required")
    if probabilities and not ((s >= 0) & (s <= 1)).all():
        raise ValueError("Probabilities must be in [0, 1]")
    return y, s


def binary_curves(actual, scores):
    """Tie-aware ROC AUC and stepwise average precision, from binary scores."""
    y, s = binary_inputs(actual, scores, both=True)
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    ends = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]
    tp = np.cumsum(y)[ends]
    fp = ends + 1 - tp
    recall = np.r_[0., tp / y.sum()]
    fpr = np.r_[0., fp / (len(y) - y.sum())]
    precision = np.r_[1., tp / (tp + fp)]
    auc = np.sum(np.diff(fpr) * (recall[1:] + recall[:-1]) / 2)
    ap = np.sum(np.diff(recall) * precision[1:])
    return {"samples": len(y), "prevalence": float(y.mean()),
            "roc_auc": float(auc), "average_precision": float(ap),
            "fpr": fpr.tolist(), "recall": recall.tolist(),
            "precision": precision.tolist(), "thresholds": s[ends].tolist()}


def calibration_report(actual, probabilities, *, bins=10):
    """Equal-width reliability bins, Brier score and bin-dependent ECE."""
    y, p = binary_inputs(actual, probabilities, probabilities=True)
    if isinstance(bins, bool) or not isinstance(bins, int) or not 2 <= bins <= 100:
        raise ValueError("bins must be an integer from 2 to 100")
    indices = np.minimum((p * bins).astype(int), bins - 1)
    rows = []
    ece = 0.
    for index in range(bins):
        selected = indices == index
        count = int(selected.sum())
        if not count:
            continue
        confidence = float(p[selected].mean())
        frequency = float(y[selected].mean())
        ece += count / len(y) * abs(confidence - frequency)
        rows.append({"lower": index / bins, "upper": (index + 1) / bins,
                     "count": count, "confidence": confidence, "frequency": frequency})
    return {"samples": len(y), "bins": bins, "rows": rows,
            "brier": float(np.mean((p - y) ** 2)), "ece": float(ece)}


def _bootstrap(values, confidence, resamples, seed):
    if isinstance(resamples, bool) or not isinstance(resamples, int) or not 200 <= resamples <= 20_000:
        raise ValueError("resamples must be an integer from 200 to 20000")
    if not isinstance(confidence, (int, float)) or not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    n, width = values.shape
    if n < 2:
        raise ValueError("At least two independent observations are required")
    if n * width * resamples > 50_000_000:
        raise ValueError("Bootstrap workload too large; reduce resamples or array size")
    rng = np.random.default_rng(seed)
    means = np.empty((resamples, width))
    chunk = max(1, min(128, 1_000_000 // (n * width)))
    for start in range(0, resamples, chunk):
        end = min(start + chunk, resamples)
        indices = rng.integers(0, n, size=(end - start, n))
        means[start:end] = values[indices].mean(axis=1)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha], axis=0)
    return values.mean(axis=0), low, high


def bootstrap_ci(values, *, confidence=.95, resamples=2000, seed=42):
    """Percentile bootstrap interval for an independent-sample mean."""
    x = numeric(values, "values", 1)
    mean, low, high = _bootstrap(x[:, None], confidence, resamples, seed)
    return {"n": len(x), "mean": float(mean[0]), "lower": float(low[0]),
            "upper": float(high[0]), "confidence": confidence,
            "resamples": resamples, "seed": seed, "method": "percentile bootstrap"}


def paired_comparison(baseline, candidate, **options):
    """Bootstrap the mean of matched differences (candidate minus baseline)."""
    a, b = numeric(baseline, "baseline", 1), numeric(candidate, "candidate", 1)
    if a.shape != b.shape:
        raise ValueError("Baseline and candidate need matched observations")
    result = bootstrap_ci(b - a, **options)
    return {**result, "baseline_mean": float(a.mean()), "candidate_mean": float(b.mean()),
            "difference": "candidate minus baseline"}


def confidence_curve(runs, *, confidence=.95, resamples=2000, seed=42):
    """Pointwise bootstrap mean intervals; rows are independent matched runs."""
    arr = numeric(runs, "runs", 2)
    mean, low, high = _bootstrap(arr, confidence, resamples, seed)
    return {"n": len(arr), "mean": mean.tolist(), "lower": low.tolist(),
            "upper": high.tolist(), "confidence": confidence,
            "resamples": resamples, "seed": seed}
