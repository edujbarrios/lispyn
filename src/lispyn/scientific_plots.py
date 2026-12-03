"""Opt-in scientific plots returning native Matplotlib figures.

Copyright 2026 Eduardo J. Barrios. SPDX-License-Identifier: Apache-2.0.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import math

import numpy as np
from .scientific import binary_curves, calibration_report, confidence_curve, numeric
from .plots import THEMES


@contextmanager
def _figure(*, theme="paper", save=None, rows=1, cols=1, figsize=(6.5, 4.5)):
    import matplotlib.pyplot as plt

    if theme not in THEMES:
        raise ValueError(f"Unknown plot theme: {theme}")
    if save is not None:
        save = Path(save)
        if save.suffix.lower() not in (".png", ".svg", ".pdf"):
            raise ValueError("Plot output must be PNG, SVG or PDF")
    colors = THEMES[theme]
    fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False,
                             facecolor=colors["background"])
    try:
        for ax in axes.flat:
            ax.set_facecolor(colors["axes"])
            ax.tick_params(colors=colors["foreground"])
            ax.xaxis.label.set_color(colors["foreground"])
            ax.yaxis.label.set_color(colors["foreground"])
            ax.title.set_color(colors["foreground"])
            for spine in ax.spines.values():
                spine.set_color(colors["grid"])
        yield fig, axes, colors
        fig.tight_layout()
        if save is not None:
            save.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save, dpi=180, facecolor=fig.get_facecolor())
    except BaseException:
        plt.close(fig)
        raise


def plot_roc(actual, scores, **style):
    r = binary_curves(actual, scores)
    with _figure(**style) as (fig, axes, c):
        ax = axes[0, 0]
        ax.plot(r["fpr"], r["recall"], color=c["train"])
        ax.plot([0, 1], [0, 1], "--", color=c["grid"])
        ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate",
               ylabel="True positive rate", title=f"ROC — AUC {r['roc_auc']:.3f}")
    return fig


def plot_pr(actual, scores, **style):
    r = binary_curves(actual, scores)
    with _figure(**style) as (fig, axes, c):
        ax = axes[0, 0]
        ax.step(r["recall"], r["precision"], where="pre", color=c["train"])
        ax.axhline(r["prevalence"], linestyle="--", color=c["grid"])
        ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision",
               title=f"Precision–recall — AP {r['average_precision']:.3f}")
    return fig


def plot_calibration(actual, probabilities, *, bins=10, **style):
    r = calibration_report(actual, probabilities, bins=bins)
    with _figure(**style) as (fig, axes, c):
        ax = axes[0, 0]
        ax.plot([0, 1], [0, 1], "--", color=c["grid"])
        ax.scatter([row["confidence"] for row in r["rows"]],
                   [row["frequency"] for row in r["rows"]],
                   s=[30 + 180 * row["count"] / r["samples"] for row in r["rows"]],
                   color=c["train"])
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability",
               ylabel="Observed positive fraction", title=f"Calibration — Brier {r['brier']:.3f}, ECE {r['ece']:.3f}")
    return fig


def plot_confidence(runs, *, confidence=.95, resamples=2000, seed=42, **style):
    r = confidence_curve(runs, confidence=confidence, resamples=resamples, seed=seed)
    x = np.arange(1, len(r["mean"]) + 1)
    with _figure(**style) as (fig, axes, c):
        ax = axes[0, 0]
        ax.fill_between(x, r["lower"], r["upper"], color=c["train"], alpha=.22)
        ax.plot(x, r["mean"], color=c["train"])
        ax.set(xlabel="Epoch", ylabel="Metric",
               title=f"Mean and {confidence:.0%} pointwise bootstrap intervals (n={r['n']})")
    return fig


def plot_embeddings(coordinates, *, labels=None, **style):
    """Plot precomputed two-dimensional embeddings, e.g. PCA or UMAP."""
    xy = numeric(coordinates, "coordinates", 2)
    if xy.shape[1] != 2:
        raise ValueError("Supply precomputed N x 2 embedding coordinates")
    if labels is not None:
        labels = np.asarray(labels)
        if labels.ndim != 1 or len(labels) != len(xy) or labels.dtype.kind not in "iufUS":
            raise ValueError("Supply one numeric or string class label per row")
        if labels.dtype.kind in "iuf" and not np.isfinite(labels).all():
            raise ValueError("Labels must be finite")
        unique = np.unique(labels)
        if len(unique) > 30:
            raise ValueError("At most 30 classes are supported")
    with _figure(**style) as (fig, axes, c):
        ax = axes[0, 0]
        if labels is None:
            ax.scatter(*xy.T, s=12, color=c["train"])
        else:
            for label in unique:
                ax.scatter(*xy[labels == label].T, s=12, label=str(label))
            ax.legend(fontsize=8, facecolor=c["axes"], labelcolor=c["foreground"])
        ax.set(xlabel="Component 1", ylabel="Component 2", title="Embedding coordinates")
    return fig


def plot_loss_landscape(x, y, losses, **style):
    """Plot an explicitly supplied loss grid; never perturb model weights."""
    x, y = numeric(x, "x", 1), numeric(y, "y", 1)
    z = numeric(losses, "losses", 2)
    if len(x) < 2 or len(y) < 2 or z.shape != (len(y), len(x)):
        raise ValueError("losses must have shape (len(y), len(x)), with at least two coordinates each")
    if not (np.diff(x) > 0).all() or not (np.diff(y) > 0).all():
        raise ValueError("Landscape coordinates must be strictly increasing")
    with _figure(**style) as (fig, axes, c):
        ax = axes[0, 0]
        im = ax.contourf(x, y, z, levels=20, cmap="viridis")
        fig.colorbar(im, ax=ax, label="Loss").ax.tick_params(colors=c["foreground"])
        ax.set(xlabel="Direction 1", ylabel="Direction 2", title="Supplied loss landscape")
    return fig


def plot_attention(weights, **style):
    """Visualize an explicitly selected 2D attention matrix."""
    a = numeric(weights, "weights", 2)
    with _figure(**style) as (fig, axes, c):
        ax = axes[0, 0]
        fig.colorbar(ax.imshow(a, aspect="auto", cmap="viridis"), ax=ax)
        ax.set(xlabel="Key position", ylabel="Query position", title="Attention weights")
    return fig


def plot_activations(activations, *, max_channels=16, **style):
    a = numeric(activations, "activations", 3)
    if isinstance(max_channels, bool) or not isinstance(max_channels, int) or not 1 <= max_channels <= 32:
        raise ValueError("max_channels must be an integer from 1 to 32")
    n = min(len(a), max_channels)
    cols = min(n, 4)
    rows = math.ceil(n / cols)
    with _figure(rows=rows, cols=cols, figsize=(2.5 * cols, 2.5 * rows), **style) as (fig, axes, c):
        for i, ax in enumerate(axes.flat):
            ax.set_axis_off()
            if i < n:
                ax.imshow(a[i], cmap="viridis")
                ax.set_title(f"Channel {i}")
    return fig


def plot_grad_cam(heatmap, *, image=None, **style):
    h = numeric(heatmap, "heatmap", 2)
    if not ((h >= 0) & (h <= 1)).all():
        raise ValueError("Grad-CAM heatmap must be normalized to [0,1]")
    if image is not None:
        image = np.asarray(image)
        if image.shape[:2] != h.shape or image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (3, 4)):
            raise ValueError("Image must have the heatmap's spatial size (H,W[,3 or 4])")
        if image.dtype.kind not in "iuf" or not np.isfinite(image).all():
            raise ValueError("Image must contain finite real numbers")
        if image.ndim == 3 and not ((image >= 0) & (image <= 1)).all():
            raise ValueError("RGB(A) image must be scaled to [0,1]")
    with _figure(**style) as (fig, axes, c):
        ax = axes[0, 0]
        if image is not None:
            ax.imshow(image, cmap="gray")
        im = ax.imshow(h, cmap="inferno", vmin=0, vmax=1, alpha=.55 if image is not None else 1)
        fig.colorbar(im, ax=ax)
        ax.set(title="Grad-CAM — class localization")
        ax.set_axis_off()
    return fig


def plot_feature_importance(values, *, names=None, top=20, **style):
    """Plot mean absolute per-feature attributions (including external SHAP)."""
    a = numeric(values, "attributions", 2)
    if isinstance(top, bool) or not isinstance(top, int) or not 1 <= top <= 50:
        raise ValueError("top must be an integer from 1 to 50")
    if names is None:
        names = [f"Feature {i}" for i in range(a.shape[1])]
    if len(names) != a.shape[1] or not all(isinstance(n, str) for n in names):
        raise ValueError("Provide one feature name per column")
    importance = np.abs(a).mean(axis=0)
    idx = np.argsort(importance)[-top:]
    with _figure(**style) as (fig, axes, c):
        ax = axes[0, 0]
        ax.barh([names[i] for i in idx], importance[idx], color=c["train"])
        ax.set(xlabel="Mean absolute attribution", title="Feature attributions")
    return fig
