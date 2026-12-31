"""Batch image metrics without changing image sizes or output order."""

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from pyiqa.utils.img_util import imread2tensor


class _Images(Dataset):
    def __init__(self, targets, refs):
        self.targets = targets
        self.refs = refs

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        target = imread2tensor(self.targets[index], rgb=True)
        ref = imread2tensor(self.refs[index], rgb=True) if self.refs else None
        return index, target, ref


def _group_shapes(samples):
    """Group within one loader batch to bound memory even for unique image sizes."""
    groups = {}
    for index, target, ref in samples:
        key = (target.shape, ref.shape if ref is not None else None)
        groups.setdefault(key, []).append((index, target, ref))

    batches = []
    for group in groups.values():
        if len(group) == 1:
            index, target, ref = group[0]
            batches.append(
                ((index,), target[None], ref[None] if ref is not None else None)
            )
            continue
        indices, targets, refs = zip(*group)
        refs = torch.stack(refs) if refs[0] is not None else None
        batches.append((indices, torch.stack(targets), refs))
    return batches


def evaluate_images(metrics, targets, refs, batch_size, num_workers, *, paired=None):
    """Return scalar scores in target path order for each image metric.

    ``paired`` identifies metrics requiring reference images. The CLI resolves
    this once for the entire run. Standalone callers can supply FR/NR models
    directly. Sequential groups without paired metrics skip reference decoding.
    """
    if paired is None:
        paired = {name for name, model in metrics.items() if model.metric_mode == 'FR'}
    if paired.isdisjoint(metrics):
        refs = None
    loader = DataLoader(
        _Images(targets, refs),
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=_group_shapes,
        generator=torch.Generator(),
    )
    scores = {name: [None] * len(targets) for name in metrics}
    with tqdm(total=len(targets), desc=', '.join(metrics), unit='image') as progress:
        for groups in loader:
            for indices, target, ref in groups:
                for name, model in metrics.items():
                    result = model(target, ref) if name in paired else model(target)
                    if not torch.is_tensor(result) or result.numel() != len(indices):
                        raise ValueError(
                            f'{name} must return one scalar per image. '
                            'Try --batch-size 1 or use the Python API for structured outputs.'
                        )
                    for i, value in zip(indices, result.detach().reshape(-1).tolist()):
                        scores[name][i] = float(value)
                progress.update(len(indices))
    return scores
