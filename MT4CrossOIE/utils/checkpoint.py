"""Loading of the released checkpoints on modern PyTorch.

The published models (`model.bin` in the authors' Google Drive bundles) were saved
with torch 1.4, i.e. in the pre-1.6 non-zipfile format.  Since torch 2.6
``torch.load`` defaults to ``weights_only=True``, which refuses that format
outright.  ``load_state_dict`` tries the safe path first and only then falls back,
printing what it did.
"""

import torch


def load_state_dict(path, map_location="cpu"):
    """Return the state dict stored in `path`, with modern and pre-1.6 checkpoints alike."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:
        if "zipfile format" not in str(exc) and "weights_only" not in str(exc):
            raise
        print("[checkpoint] %s is a pre-1.6 torch file; loading with weights_only=False" % path)
        return torch.load(path, map_location=map_location, weights_only=False)
