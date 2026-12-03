# Scientific & Explainable AI

Lispyn 0.45.0 provides explicit scientific evaluation and diagnostic tools, not automatic evidence of model quality or causal explanations.

## Binary evaluation

```hy
(require lispyn.macros [binary-curves calibration-report plot-roc plot-pr plot-calibration])
(setv actual [0 1 0 1])
(setv scores [0.1 0.9 0.4 0.8])
(print (binary-curves actual scores))
(print (calibration-report actual scores :bins 5))
(plot-roc actual scores :save "roc.svg")
(plot-pr actual scores :save "pr.pdf")
(plot-calibration actual scores)
```

ROC and average precision require both binary classes. Ties are grouped, ROC AUC uses trapezoidal area, and AP is the stepwise precision-recall sum (not trapezoidal PR area). Ranking scores need not be probabilities; calibration inputs must be probabilities in [0,1]. ECE depends on binning; empty bins are excluded. Use a held-out test set for final evaluation and validation data for tuning. Do not select thresholds on test labels.

## Statistical evaluation

```hy
(require lispyn.macros [bootstrap-ci paired-comparison confidence-curve plot-confidence])
(print (bootstrap-ci [0.81 0.84 0.82 0.85] :seed 42))
(print (paired-comparison [0.81 0.82 0.83] [0.85 0.84 0.86]))
(plot-confidence [[1.0 0.7] [1.1 0.8] [0.9 0.6]] :save "confidence.pdf")
```

These are seeded approximate percentile bootstrap intervals for means, not guaranteed coverage, hypothesis tests or p-values. Supply independent observations or independent matched pairs. Rows of a curve matrix are independent runs with aligned epochs; intervals are pointwise, not simultaneous. Correlated cross-validation folds and multiple examples from a single patient are not automatically independent. A few runs can give misleading intervals. Paired differences are candidate minus baseline. No adjustment for multiple comparisons is implied. Workload is bounded.

## Explainability

```hy
(require lispyn.macros [grad-cam integrated-gradients plot-grad-cam])
(import torch)
(setv conv (torch.nn.Conv2d 1 4 3 :padding 1))
(setv model (torch.nn.Sequential conv (torch.nn.ReLU)
  (torch.nn.AdaptiveAvgPool2d 1) (torch.nn.Flatten) (torch.nn.Linear 4 2)))
(setv image (torch.ones [1 1 8 8]))
(setv heat (grad-cam model conv image 0))
(plot-grad-cam heat :save "cam.png")
(setv attribution (integrated-gradients model image 0 :steps 32))
```

Both methods require an explicit class index, floating-point batch-size-one input and a native model returning [1, classes] scores. Grad-CAM requires a once-executed NCHW layer. Avoid in-place modifications of the selected activation downstream. Integrated gradients uses trapezoidal integration along a straight path from a supplied matching baseline (zero by default). Choice of baseline, target and layer affects results. Both use eval mode, restore each module's training flag, remove hooks and avoid accumulating parameter gradients; custom model side effects are not rolled back. Do not call inside inference_mode. Inputs and model must already be on compatible devices. CUDA/MPS behavior is not covered by CPU tests.

Attention weights, activation maps and attributions are diagnostic, not causal proof. Visualizations accept one selected attention matrix or CHW activation tensor. For external SHAP or Captum computations, pass precomputed numeric N x F attribution arrays to plot-feature-importance; no fitting or third-party explainer installation happens implicitly. For multidimensional attributions, deliberately choose how to aggregate or reshape them first.

## Scientific graphics

All new plotting helpers return native Matplotlib figures and accept theme and save (PNG/SVG/PDF). Close figures when finished. plot-embeddings takes precomputed N x 2 coordinates (e.g. PCA/UMAP); plot-loss-landscape takes an explicit coordinate grid and evaluated losses, never changes model weights. Images for Grad-CAM overlay must have the same spatial dimensions as the map and RGB(A) inputs must be in [0,1].

See the [complete macro catalog](supported_macros/README.md) and [offline synthetic example](examples/scientific_ai.hy).
