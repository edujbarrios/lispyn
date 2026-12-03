"""Explicit PyTorch device selection, without moving tensors or changing defaults.

Copyright 2026 Eduardo J. Barrios. SPDX-License-Identifier: Apache-2.0.
"""
from __future__ import annotations


def resolve_device(requested="auto"):
    """Return a native torch.device; explicit unavailable requests fail clearly."""
    import torch

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError("Requested CUDA device index is unavailable")
    elif device.type == "mps":
        if getattr(torch.backends, "mps", None) is None or not torch.backends.mps.is_available():
            raise ValueError("MPS was requested but is unavailable")
        if device.index not in (None, 0):
            raise ValueError("MPS supports only device index 0")
    elif device.type != "cpu":
        raise ValueError("Supported devices are auto, cpu, cuda and mps")
    return device
