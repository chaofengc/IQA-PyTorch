"""PSNR-HVS and PSNR-HVS-M metrics.

Tables and masking rule from https://www.ponomarenko.info/psnrhvsm.m.
"""

import torch
from torch import nn

from pyiqa.matlab_utils import block_dct2, matlab_gray
from pyiqa.utils.registry import ARCH_REGISTRY

_CSF = [
    [1.608443, 2.339554, 2.573509, 1.608443, 1.072295, 0.643377, 0.504610, 0.421887],
    [2.144591, 2.144591, 1.838221, 1.354478, 0.989811, 0.443708, 0.428918, 0.467911],
    [1.838221, 1.979622, 1.608443, 1.072295, 0.643377, 0.451493, 0.372972, 0.459555],
    [1.838221, 1.513829, 1.169777, 0.887417, 0.504610, 0.295806, 0.321689, 0.415082],
    [1.429727, 1.169777, 0.695543, 0.459555, 0.378457, 0.236102, 0.249855, 0.334222],
    [1.072295, 0.735288, 0.467911, 0.402111, 0.317717, 0.247453, 0.227744, 0.279729],
    [0.525206, 0.402111, 0.329937, 0.295806, 0.249855, 0.212687, 0.214459, 0.254803],
    [0.357432, 0.279729, 0.270896, 0.262603, 0.229778, 0.257351, 0.249855, 0.259950],
]
_MASK = [
    [0.390625, 0.826446, 1.000000, 0.390625, 0.173611, 0.062500, 0.038447, 0.026874],
    [0.694444, 0.694444, 0.510204, 0.277008, 0.147929, 0.029727, 0.027778, 0.033058],
    [0.510204, 0.591716, 0.390625, 0.173611, 0.062500, 0.030779, 0.021004, 0.031888],
    [0.510204, 0.346021, 0.206612, 0.118906, 0.038447, 0.013212, 0.015625, 0.026015],
    [0.308642, 0.206612, 0.073046, 0.031888, 0.021626, 0.008417, 0.009426, 0.016866],
    [0.173611, 0.081633, 0.033058, 0.024414, 0.015242, 0.009246, 0.007831, 0.011815],
    [0.041649, 0.024414, 0.016437, 0.013212, 0.009426, 0.006830, 0.006944, 0.009803],
    [0.019290, 0.011815, 0.011080, 0.010412, 0.007972, 0.010000, 0.009426, 0.010203],
]


@ARCH_REGISTRY.register()
class PSNR_HVS(nn.Module):
    """Compute PSNR-HVS(-M) between distorted and reference image batches."""

    def __init__(self, masking=False, step=8):
        """Initialize the PSNR-HVS metric.

        Args:
            masking (bool): Whether to apply contrast masking correction (PSNR-HVS-M).
            step (int): Stride in pixels between adjacent 8x8 DCT blocks.
        """
        super().__init__()
        self.masking = masking
        self.step = step

    def forward(self, x, y):
        """Compute PSNR-HVS(-M) between distorted and reference images.

        Args:
            x (torch.Tensor): Distorted images of shape ``(N, C, H, W)`` in ``[0, 1]``.
            y (torch.Tensor): Reference images with the same shape as ``x``.

        Returns:
            torch.Tensor: Per-image scores of shape ``(N,)``; higher is better.
        """
        if min(x.shape[-2:]) < 8:
            raise ValueError('PSNR-HVS needs at least one 8x8 block.')
        images = matlab_gray(torch.cat([x, y]))
        blocks = images.unfold(2, 8, self.step).unfold(3, 8, self.step)
        coeff = block_dct2(blocks)
        a, b = coeff.chunk(2)
        delta = (a - b).abs()
        if self.masking:
            mask = x.new_tensor(_MASK)
            # The DC term contributes to error but never to contrast masking.
            energy = (coeff.square() * mask).flatten(-2)[..., 1:].sum(-1)
            quarters = blocks.unfold(-2, 4, 4).unfold(-2, 4, 4)
            within = quarters.var((-1, -2)).mean((-1, -2))
            ratio = within / blocks.var((-1, -2)).clamp_min(1e-12)
            ma, mb = (energy * ratio).clamp_min(1e-24).sqrt().chunk(2)
            threshold = 1 / mask
            threshold[0, 0] = 0
            delta = (
                delta - torch.maximum(ma, mb)[..., None, None] * threshold / 32
            ).clamp_min(0)
        mse = (delta * x.new_tensor(_CSF)).square().flatten(1).mean(1)
        return torch.where(
            mse == 0, 100000, 10 * (255**2 / mse.clamp_min(1e-30)).log10()
        )
