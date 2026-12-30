"""Device selection helpers for tests."""

import torch


def preferred_device() -> torch.device:
    """Return the best available torch device (CUDA, MPS or CPU)."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')
