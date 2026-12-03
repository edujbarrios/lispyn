"""Native PyTorch model factories. Import only with optional torch installed."""
from __future__ import annotations

import math
from numbers import Real
import torch
from torch import nn


def _positive(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _widths(values, label, allow_empty=False):
    if not isinstance(values, (tuple, list)) or (not values and not allow_empty):
        raise ValueError(f"{label} must be a list or tuple of widths")
    return [_positive(value, label) for value in values]


def _activation(factory):
    module = factory()
    if not isinstance(module, nn.Module):
        raise TypeError("activation must construct a torch.nn.Module")
    return module


def _dropout(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value < 1:
        raise ValueError("dropout must be finite and in [0, 1)")
    return float(value)


def make_mlp(*, input, hidden, output, activation=nn.ReLU, dropout=0.0):
    """Fresh Sequential MLP with an unactivated final linear layer."""
    widths = [_positive(input, "input"), *_widths(hidden, "hidden", True), _positive(output, "output")]
    dropout = _dropout(dropout)
    layers = []
    for index, (left, right) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(left, right))
        if index < len(widths) - 2:
            layers.append(_activation(activation))
            if dropout:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


def make_cnn(*, in_channels, channels, classes, activation=nn.ReLU, dropout=0.0):
    """2D classifier with same-padded convolutions and global average pooling."""
    widths = [_positive(in_channels, "in_channels"), *_widths(channels, "channels")]
    classes = _positive(classes, "classes")
    dropout = _dropout(dropout)
    layers = []
    for left, right in zip(widths, widths[1:]):
        layers.extend((nn.Conv2d(left, right, 3, padding=1), _activation(activation)))
    layers.extend((nn.AdaptiveAvgPool2d(1), nn.Flatten()))
    if dropout:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(widths[-1], classes))
    return nn.Sequential(*layers)


class Residual(nn.Module):
    """Explicit additive residual block; shape mismatch never broadcasts."""
    def __init__(self, branch, projection=None):
        super().__init__()
        if not isinstance(branch, nn.Module) or (projection is not None and not isinstance(projection, nn.Module)):
            raise TypeError("branch and projection must be torch.nn.Module objects")
        self.branch = branch
        self.projection = nn.Identity() if projection is None else projection

    def forward(self, inputs):
        branch, skip = self.branch(inputs), self.projection(inputs)
        if not isinstance(branch, torch.Tensor) or not isinstance(skip, torch.Tensor):
            raise TypeError("Residual branches must return tensors")
        if branch.shape != skip.shape:
            raise ValueError("Residual branch and projection shapes must match")
        return branch + skip


def make_attention(embed_dim, num_heads, **options):
    """Native MultiheadAttention; caller supplies query/key/value and masks."""
    options.setdefault("batch_first", True)
    return nn.MultiheadAttention(embed_dim, num_heads, **options)


def make_transformer(d_model, nhead, *, layers=1, **options):
    """Native TransformerEncoder; caller provides position information and masks."""
    _positive(layers, "layers")
    options.setdefault("batch_first", True)
    layer = nn.TransformerEncoderLayer(d_model, nhead, **options)
    return nn.TransformerEncoder(layer, num_layers=layers)
