"""Declarative native PyTorch networks; dimensions exclude the batch axis."""
from __future__ import annotations

import math
from .architectures import Residual, _positive, _dropout


def _options(tokens, allowed):
    if len(tokens) % 2:
        raise ValueError("Layer options must be keyword/value pairs")
    options = {}
    for key, value in zip(tokens[::2], tokens[1::2]):
        if key not in allowed or key in options:
            raise ValueError(f"Unknown or duplicate layer option: {key}")
        options[key] = value
    return options


def _nonnegative(n):
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("padding must be a nonnegative integer")
    return n


def _layers(shape, specs, depth=0):
    from torch import nn
    if depth > 16 or len(specs) > 256:
        raise ValueError("Network declaration exceeds structural limits")
    modules, trace = [], []
    for spec in specs:
        if not isinstance(spec, (list, tuple)) or not spec:
            raise ValueError("Expected a nonempty layer declaration")
        kind, *args = spec
        before = shape
        if kind in ("conv2d", "max-pool"):
            if len(shape) != 3 or not args:
                raise ValueError(f"{kind} requires CHW input and a positive width or kernel")
            c, h, w = shape
            value = _positive(args[0], kind)
            options = _options(args[1:], {":kernel", ":stride", ":padding"} if kind == "conv2d" else {":stride", ":padding"})
            kernel = _positive(options.get(":kernel", 3), "kernel") if kind == "conv2d" else value
            stride = _positive(options.get(":stride", 1 if kind == "conv2d" else kernel), "stride")
            padding = _nonnegative(options.get(":padding", 0))
            if kind == "max-pool" and padding > kernel // 2:
                raise ValueError("max-pool padding exceeds half the kernel")
            h, w = ((n + 2 * padding - kernel) // stride + 1 for n in (h, w))
            if min(h, w) <= 0:
                raise ValueError(f"{kind} produces nonpositive spatial dimensions")
            if kind == "conv2d":
                module = nn.Conv2d(c, value, kernel, stride=stride, padding=padding)
                shape = (value, h, w)
            else:
                module = nn.MaxPool2d(kernel, stride=stride, padding=padding)
                shape = (c, h, w)
        elif kind == "linear":
            if len(shape) != 1 or len(args) != 1:
                raise ValueError("linear requires flat input and one output width")
            width = _positive(args[0], "linear output")
            module, shape = nn.Linear(shape[0], width), (width,)
        elif kind == "flatten" and not args:
            module, shape = nn.Flatten(), (math.prod(shape),)
        elif kind == "global-average-pool" and not args and len(shape) == 3:
            module, shape = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten()), (shape[0],)
        elif kind == "batch-norm" and not args and len(shape) in (1, 3):
            module = (nn.BatchNorm1d if len(shape) == 1 else nn.BatchNorm2d)(shape[0])
        elif kind in ("relu", "gelu", "identity") and not args:
            module = {"relu": nn.ReLU, "gelu": nn.GELU, "identity": nn.Identity}[kind]()
        elif kind == "dropout" and len(args) == 1:
            module = nn.Dropout(_dropout(args[0]))
        elif kind == "residual" and args:
            projection = None
            skip_shape = shape
            skip_trace = []
            if isinstance(args[0], (list, tuple)) and args[0] and args[0][0] == "projection":
                projection_specs = args[0][1:]
                if not projection_specs or len(args) == 1:
                    raise ValueError("residual projection and main branch must contain layers")
                skip, skip_shape, skip_trace = _layers(shape, projection_specs, depth + 1)
                projection = nn.Sequential(*skip)
                args = args[1:]
            branch, final, child_trace = _layers(shape, args, depth + 1)
            if final != skip_shape:
                raise ValueError(f"residual shape mismatch: branch {final} vs skip {skip_shape}")
            module = Residual(nn.Sequential(*branch), projection)
            shape = final
        else:
            raise ValueError(f"Invalid or unsupported layer: {kind}")
        row = {"layer": kind, "input": list(before), "output": list(shape)}
        if kind == "residual":
            row["children"] = child_trace
            if skip_trace:
                row["projection"] = skip_trace
        modules.append(module)
        trace.append(row)
    return modules, shape, trace


def make_network(input_shape, layers):
    """Build fresh nn.Sequential with static shape validation and DOT diagram."""
    from torch import nn
    if not isinstance(input_shape, (list, tuple)) or len(input_shape) not in (1, 3):
        raise ValueError("input shape must be [features] or [channels height width]")
    shape = tuple(_positive(n, "input dimension") for n in input_shape)
    if not layers:
        raise ValueError("Network must contain at least one layer")
    modules, final, trace = _layers(shape, layers)
    model = nn.Sequential(*modules)
    model.network_shapes = trace
    model.network_input_shape = shape
    model.network_output_shape = final
    lines = ['digraph network {', '  rankdir=LR;', f'  input [label="input {shape}"];']
    previous = "input"
    for i, row in enumerate(trace):
        node = f"n{i}"
        lines.append(f'  {node} [label="{row["layer"]} {tuple(row["output"])}"];')
        lines.append(f"  {previous} -> {node};")
        if row["layer"] == "residual":
            label = "projection" if "projection" in row else "skip"
            lines.append(f'  {previous} -> {node} [style=dashed,label="{label}"];')
        previous = node
    lines.append("}")
    model.network_dot = "\n".join(lines)
    return model
