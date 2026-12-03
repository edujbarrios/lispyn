"""Explicit sequential composition and exception-safe PyTorch hooks."""
from __future__ import annotations
from contextlib import contextmanager, ExitStack


def _named_pairs(pairs):
    entries = list(pairs)
    names = set()
    for entry in entries:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError("Expected pairs of [name, object]")
        name = entry[0]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Names must be nonempty unique strings")
        names.add(name)
    return entries


def run_pipeline(value, stages):
    """Pass each output to the next callable and retain named intermediates."""
    stages = _named_pairs(stages)
    if not stages or not all(callable(stage) for _, stage in stages):
        raise ValueError("A pipeline needs at least one callable stage")
    results = {}
    for name, stage in stages:
        value = stage(value)
        results[name] = value
    return {"result": value, "stages": results}


def mixed_precision(device, dtype):
    """Native autocast for selected device; no implicit gradient scaling."""
    import torch
    from .devices import resolve_device
    return torch.autocast(device_type=resolve_device(device).type, dtype=dtype)


@contextmanager
def forward_hooks(hooks):
    """Install module/callback pairs and remove handles on all exits."""
    import torch
    hooks = list(hooks)
    for entry in hooks:
        if (not isinstance(entry, (list, tuple)) or len(entry) != 2
                or not isinstance(entry[0], torch.nn.Module) or not callable(entry[1])):
            raise ValueError("Hooks must be [torch.nn.Module, callable] pairs")
    with ExitStack() as stack:
        for module, callback in hooks:
            stack.callback(module.register_forward_hook(callback).remove)
        yield


@contextmanager
def activation_capture(layers, *, max_calls=8, max_elements=100_000):
    """Collect bounded detached CPU copies of tensor outputs."""
    import torch
    for value in (max_calls, max_elements):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("Capture limits must be positive integers")
    layers = _named_pairs(layers)
    if not all(isinstance(module, torch.nn.Module) for _, module in layers):
        raise TypeError("Capture layers must be torch.nn.Module objects")
    captures = {name: [] for name, _ in layers}
    count = 0

    def make_hook(name):
        def hook(module, inputs, output):
            nonlocal count
            if len(captures[name]) >= max_calls:
                raise ValueError(f"Activation call limit exceeded: {name}")
            if not isinstance(output, torch.Tensor):
                raise TypeError("Activation capture supports tensor outputs only")
            if count + output.numel() > max_elements:
                raise ValueError("Activation element budget exceeded")
            captures[name].append(output.detach().cpu().clone())
            count += output.numel()
        return hook

    with forward_hooks([(module, make_hook(name)) for name, module in layers]):
        yield captures
