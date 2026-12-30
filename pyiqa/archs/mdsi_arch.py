"""MDSI, Nafchi et al. MATLAB Central submission 59809, default sum model."""

import torch
from torch import nn

from pyiqa.matlab_utils.statistics import (
    average_subsample,
    gradient_magnitude,
    similarity,
)
from pyiqa.utils.color_util import rgb2lhm
from pyiqa.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register()
class MDSI(nn.Module):
    """Compute the Mean Deviation Similarity Index (MDSI)."""

    def forward(self, x, y):
        """Compute MDSI scores for distorted and reference image batches.

        Args:
            x (torch.Tensor): Distorted images shaped ``(N, C, H, W)``.
            y (torch.Tensor): Reference images with the same shape.

        Returns:
            torch.Tensor: MDSI scores, one per image in the batch.
        """
        images = average_subsample(torch.cat([y, x]) * 255)
        if images.size(1) == 1:
            images = images.expand(-1, 3, -1, -1)
        ref, dist = rgb2lhm(images).chunk(2)
        a, b = ref[:, :1], dist[:, :1]
        r, d, f = gradient_magnitude(
            torch.cat([a, b, (a + b) / 2]), prewitt=True
        ).chunk(3)
        gs = similarity(r, d, 140) + similarity(d, f, 55) - similarity(r, f, 55)
        u, v = ref[:, 1:], dist[:, 1:]
        cs = (2 * (u * v).sum(1, True) + 550) / (
            (u.square() + v.square()).sum(1, True) + 550
        )
        # MATLAB takes the principal fourth root, including for negative scores.
        z = (0.6 * gs + 0.4 * cs).flatten(1)
        root = z.abs().clamp_min(1e-32).pow(0.25)
        imag = torch.where(z < 0, root * 2**-0.5, 0)
        parts = torch.stack([torch.where(z < 0, imag, root), imag], 1)
        mad = torch.linalg.vector_norm(parts - parts.mean(2, True), dim=1).mean(1)
        return torch.where(mad == 0, 0, mad.clamp_min(1e-32).pow(0.25))
