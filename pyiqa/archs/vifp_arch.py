"""Pixel-domain VIF from LIVE's vifp_mscale.m."""

import torch
import torch.nn.functional as F
from torch import nn

from pyiqa.matlab_utils import fspecial, matlab_gray
from pyiqa.matlab_utils.statistics import local_moments
from pyiqa.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register()
class VIFp(nn.Module):
    """Compute the pixel-domain Visual Information Fidelity metric."""

    def forward(self, x, y):
        """Compute the pixel-domain VIF score between distorted and reference images.

        Args:
            x (torch.Tensor): Distorted image tensor with shape (N, C, H, W).
            y (torch.Tensor): Reference image tensor with shape (N, C, H, W).

        Returns:
            torch.Tensor: VIFp scores for each image pair.
        """
        if min(x.shape[-2:]) < 41:
            raise ValueError('VIFp needs images at least 41 pixels on each side.')
        pair = matlab_gray(torch.cat([y, x]))
        # Center before filtering to reduce cancellation in the local variance.
        pair = pair - pair.mean((-2, -1), True)
        num = den = 0
        for size in (17, 9, 5, 3):
            window = fspecial(size, size / 5, dtype=x.dtype).to(x)
            if size != 17:
                pair = F.conv2d(pair, window, stride=2)
            _, _, vr, vd, cov = local_moments(*pair.chunk(2), window)
            gain = torch.where(
                (vr >= 1e-10) & (vd >= 1e-10), cov / (vr + 1e-10), 0
            ).clamp_min(0)
            noise = (vd - gain * cov).clamp_min(1e-10)
            num = num + torch.log1p(gain.square() * vr / (noise + 2)).sum((1, 2, 3))
            den = den + torch.log1p(vr / 2).sum((1, 2, 3))
        return torch.where(
            den > 0, num / den.clamp_min(1e-12), (x == y).flatten(1).all(1).to(x)
        )
