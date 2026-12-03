"""Explicit single-input PyTorch explanations without parameter gradient writes.

Copyright 2026 Eduardo J. Barrios. SPDX-License-Identifier: Apache-2.0.
"""
from __future__ import annotations

from contextlib import contextmanager


@contextmanager
def _evaluation(model):
    import torch

    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be torch.nn.Module")
    if torch.is_inference_mode_enabled():
        raise ValueError("Explanations require autograd; exit inference_mode first")
    states = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.enable_grad():
            yield
    finally:
        for module, training in states:
            module.training = training


def _input(value):
    import torch
    if not isinstance(value, torch.Tensor) or not value.is_floating_point() or value.ndim < 2 or value.shape[0] != 1:
        raise ValueError("Supply a floating-point tensor with batch size one")
    if value.numel() > 2_000_000 or not torch.isfinite(value).all():
        raise ValueError("Input must be finite and contain at most 2M elements")
    return value.detach()


def _score(output, target):
    import torch
    if not isinstance(output, torch.Tensor) or output.ndim != 2 or output.shape[0] != 1:
        raise ValueError("Model must return a [1, classes] score tensor")
    if isinstance(target, bool) or not isinstance(target, int) or not 0 <= target < output.shape[1]:
        raise ValueError("Target must be a valid class index")
    score = output[0, target]
    if not torch.isfinite(score):
        raise ValueError("Target score is nonfinite")
    return score


def grad_cam(model, layer, inputs, target):
    """Grad-CAM for a single NCHW image and a once-called NCHW target layer."""
    import torch
    from torch.nn import functional as F

    x = _input(inputs)
    if x.ndim != 4:
        raise ValueError("Grad-CAM requires NCHW input")
    if not isinstance(layer, torch.nn.Module) or not any(layer is module for module in model.modules()):
        raise ValueError("Target layer must belong to model")
    captured = []
    def hook(module, args, output):
        if captured:
            raise ValueError("Target layer must execute exactly once")
        if not isinstance(output, torch.Tensor) or output.ndim != 4 or output.shape[0] != 1:
            raise ValueError("Target layer must output an NCHW tensor")
        captured.append(output)

    with _evaluation(model):
        handle = layer.register_forward_hook(hook)
        try:
            score = _score(model(x.clone().requires_grad_(True)), target)
            if len(captured) != 1:
                raise ValueError("Target layer was not executed")
            activation = captured[0]
            gradient, = torch.autograd.grad(score, activation)
            a, g = activation.detach().float(), gradient.detach().float()
            heat = (a * g.mean(dim=(2, 3), keepdim=True)).sum(dim=1, keepdim=True).relu()
            heat = F.interpolate(heat, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            if not torch.isfinite(heat).all():
                raise ValueError("Nonfinite Grad-CAM heatmap")
            maximum = heat.max()
            return (heat / maximum if maximum > 0 else heat).cpu()
        finally:
            handle.remove()


def integrated_gradients(model, inputs, target, *, baseline=None, steps=32):
    """Trapezoid integrated gradients along the straight path from baseline."""
    import torch
    x = _input(inputs)
    if isinstance(steps, bool) or not isinstance(steps, int) or not 2 <= steps <= 512:
        raise ValueError("steps must be an integer from 2 to 512")
    if baseline is None:
        base = torch.zeros_like(x)
    else:
        base = _input(baseline)
        if base.shape != x.shape or base.dtype != x.dtype or base.device != x.device:
            raise ValueError("Baseline must match input shape, dtype and device")
    delta = x - base
    total = torch.zeros_like(x, dtype=torch.float64 if x.dtype == torch.float64 else torch.float32)
    with _evaluation(model):
        for i in range(steps + 1):
            point = (base + (i / steps) * delta).detach().requires_grad_(True)
            score = _score(model(point), target)
            g, = torch.autograd.grad(score, point)
            total += g.detach().to(total.dtype) * (.5 if i in (0, steps) else 1.)
    result = delta.to(total.dtype) * (total / steps)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite integrated gradients")
    return result.detach().cpu()
