"""Universal quality index (UQI) metric.

Refer to:
    https://ece.uwaterloo.ca/~z70wang/research/quality_index/img_qi.m
"""

import torch
import torch.nn.functional as F
from torch import nn

from pyiqa.matlab_utils import matlab_gray
from pyiqa.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register()
class UQI(nn.Module):
    """Compute the Universal Quality Index between distorted and reference images.

    Args:
        block_size (int): Size of the sliding block for local statistics. Default: 8.
    """

    def __init__(self, block_size=8):
        """Initialize the UQI metric.

        Args:
            block_size (int): Size of the sliding block for local statistics.
        """
        super().__init__()
        self.block_size = block_size

    def forward(self, x, y):
        """Compute the UQI score between distorted and reference images.

        Args:
            x (torch.Tensor): Distorted image tensor with shape (N, C, H, W).
            y (torch.Tensor): Reference image tensor with shape (N, C, H, W).

        Returns:
            torch.Tensor: UQI scores for each image pair.
        """
        a, b = matlab_gray(torch.cat([x, y])).chunk(2)
        if min(x.shape[-2:]) < self.block_size:
            raise ValueError('UQI block exceeds image dimensions.')
        # Center the second moments near mid-gray to preserve integer precision.
        u, v = a - 128, b - 128
        mu, mv, uu, vv, uv = F.avg_pool2d(
            torch.cat([u, v, u * u, v * v, u * v]), self.block_size, 1
        ).chunk(5)
        p, q = mu + 128, mv + 128
        means = p.square() + q.square()
        var = (uu - mu.square()) + (vv - mv.square())
        lum = torch.where(means > 0, 2 * p * q / means.clamp_min(1e-12), 1)
        cs = torch.where(var > 0, 2 * (uv - mu * mv) / var.clamp_min(1e-12), 1)
        return (lum * cs).mean((1, 2, 3))
