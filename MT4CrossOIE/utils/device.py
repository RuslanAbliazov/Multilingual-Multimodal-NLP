"""Device selection for CUDA, Apple Silicon (MPS) and CPU.

The original code assumed CUDA and fell back to CPU whenever
``torch.cuda.is_available()`` was false, which left Apple Silicon machines on CPU.
``pick_device`` keeps an explicit request when the backend is really there and
otherwise walks down cuda -> mps -> cpu.  ``MT4CROSSOIE_DEVICE`` overrides everything.
"""

import os

import torch


def _available(name):
    name = str(name)
    if name.startswith("cuda"):
        return torch.cuda.is_available()
    if name.startswith("mps"):
        return torch.backends.mps.is_available()
    return name.startswith("cpu")


def pick_device(requested=None):
    """Return a torch.device, honouring MT4CROSSOIE_DEVICE, then `requested`, then autodetection."""
    env = os.environ.get("MT4CROSSOIE_DEVICE")
    if env:
        return torch.device(env)
    if requested is not None and _available(requested):
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
