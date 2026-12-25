"""Versioned epoch-boundary checkpoints using native state_dicts."""
from __future__ import annotations
import json
import os
from pathlib import Path
import random
import tempfile

_FORMAT = "lispyn.training-state.v1"


def _epoch(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("epoch must be a nonnegative completed-epoch count")
    return value


def save_training_state(model, optimizer, path, *, epoch, scheduler=None, scaler=None, history=None, include_cuda_rng=False, sampler=None):
    """Save caller-managed state atomically at a completed epoch boundary."""
    import numpy as np
    import torch
    if not isinstance(include_cuda_rng, bool):
        raise TypeError("include_cuda_rng must be bool")
    if include_cuda_rng and not torch.cuda.is_available():
        raise ValueError("CUDA RNG capture requested but CUDA is unavailable")
    np_state = np.random.get_state()
    state = {
        "format": _FORMAT,
        "epoch": _epoch(epoch),
        "sampler": None if sampler is None else sampler.state_dict(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": None if scheduler is None else scheduler.state_dict(),
        "scaler": None if scaler is None else scaler.state_dict(),
        "history": json.loads(json.dumps(history, allow_nan=False)),
        "python_rng": random.getstate(),
        "numpy_rng": [np_state[0], np_state[1].tolist(), *np_state[2:]],
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if include_cuda_rng else None,
    }
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".lispyn-state-", dir=path.parent)
    os.close(fd)
    try:
        with open(temporary, "wb") as handle:
            torch.save(state, handle)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return path


def resume_training(model, optimizer, path, *, scheduler=None, scaler=None, restore_rng=True, sampler=None):
    """Restore matching objects, returning completed epoch and JSON history.

    Use trusted local files. Loading is not transactional if supplied objects
    are incompatible; samplers must implement state_dict/load_state_dict.
    """
    import numpy as np
    import torch
    if not isinstance(restore_rng, bool):
        raise TypeError("restore_rng must be bool")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format") != _FORMAT:
        raise ValueError("Not a Lispyn training-state v1 checkpoint")
    epoch = _epoch(state["epoch"])
    for name, obj in (("scheduler", scheduler), ("scaler", scaler)):
        if (state[name] is None) != (obj is None):
            raise ValueError(f"Checkpoint and supplied {name} must agree")
    if restore_rng and state["cuda_rng"] is not None:
        if not torch.cuda.is_available() or len(state["cuda_rng"]) != torch.cuda.device_count():
            raise ValueError("CUDA RNG restoration requires the original device count")
    if (state.get("sampler") is None) != (sampler is None):
        raise ValueError("Checkpoint and supplied sampler must agree")
    if sampler is not None:
        sampler.load_state_dict(state["sampler"])
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])
    if scaler is not None:
        scaler.load_state_dict(state["scaler"])
    if restore_rng:
        random.setstate(state["python_rng"])
        kind, values, position, has_gauss, cached = state["numpy_rng"]
        np.random.set_state((kind, np.array(values, dtype=np.uint32), position, has_gauss, cached))
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    return {"epoch": epoch, "history": state["history"]}


def auto_resume(model, optimizer, path, **options):
    """Opt in to CLI --resume. Call after constructing matching training objects."""
    if os.environ.get("LISPYN_RESUME") != "1":
        return {"epoch": 0, "history": None}
    return resume_training(model, optimizer, Path(path).expanduser(), **options)
