"""Read OpenAI CLIP checkpoints for the standard and A-FINE encoders."""

import warnings

import torch


def load_clip_checkpoint(path, device, jit):
    """Return a scripted model for JIT execution or weights for eager execution."""
    # PyTorch 2.16 removed torch.jit.load and torch.jit.trace. Its torch.load
    # also rejects TorchScript archives, including the original CLIP weights.
    load_archive = getattr(torch.jit, 'load', None)
    if load_archive is None:
        from torch.jit._serialization import load as load_archive

    if jit and not hasattr(torch.jit, 'trace'):
        warnings.warn(
            'TorchScript tracing is unavailable. Using eager CLIP instead.',
            stacklevel=2,
        )
        jit = False

    try:
        model = load_archive(path, map_location=device if jit else 'cpu')
    except RuntimeError:
        # Local checkpoints can also be ordinary torch.save state dictionaries.
        # Reopen by path so a failed archive read cannot advance the file cursor.
        if jit:
            warnings.warn(
                f'{path} is a state dictionary. Using eager CLIP instead.', stacklevel=2
            )
        return None, torch.load(path, map_location='cpu')

    if jit:
        return model.eval(), None
    return None, model.state_dict()
