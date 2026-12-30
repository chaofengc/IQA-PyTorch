"""DCT subband similarity (Balanov et al., ICIP 2015).

Adapted from Yair Moshe's dss_index.m (MATLAB File Exchange 53708).
See THIRD_PARTY_NOTICES.md for the license.
"""

import torch
from torch import nn
from torch.nn import functional as F

from pyiqa.matlab_utils import block_dct2, fspecial, matlab_gray
from pyiqa.utils.registry import ARCH_REGISTRY


def _local_statistics(bands):
    """Return per-band variances and DC covariance for the stacked image pair."""
    padded = F.pad(bands, (1, 1, 1, 1))
    patches = padded.unfold(2, 3, 1).unfold(3, 3, 1).flatten(-2)
    window = fspecial(3, 1.5, dtype=bands.dtype).to(bands).flatten()
    # Center first to avoid cancellation on nearly constant DC patches in float32.
    centered = patches - (patches * window).sum(-1, keepdim=True)
    variances = (centered.square() * window).sum(-1).flatten(2)
    dc_x, dc_y = centered[:, 0].chunk(2)
    covariance = (dc_x * dc_y * window).sum(-1).flatten(1)
    return (*variances.chunk(2), covariance)


def _worst_mean(values):
    """Pool the lowest 5%, rounding half up and retaining at least one block."""
    k = max(1, (values.size(-1) + 10) // 20)
    return values.topk(k, largest=False).values.mean(-1)


@ARCH_REGISTRY.register()
class DSS(nn.Module):
    """Compare complete 8x8 blocks using local DCT contrast and DC correlation."""

    def __init__(self):
        """Initialize the DCT subband indices and weights."""
        super().__init__()
        freq = (torch.arange(8, dtype=torch.float64) + 0.5).square()
        weights = torch.exp(-(freq[:, None] + freq) / (2 * 1.55**2)).flatten()
        indices = torch.where(weights >= 0.01)[0]
        weights = weights[indices]
        self.register_buffer('indices', indices)
        self.register_buffer('weights', (weights / weights.sum()).float())

    def forward(self, x, y):
        """Compute the DSS index between two images.

        Args:
            x (torch.Tensor): First image tensor with shape (N, C, H, W).
            y (torch.Tensor): Second image tensor with the same shape as ``x``.

        Returns:
            torch.Tensor: DSS similarity score for each image pair.
        """
        if x.shape != y.shape or min(x.shape[-2:]) < 8:
            raise ValueError('DSS requires matching images of at least 8x8 pixels.')

        images = torch.cat((x, y))
        gray = matlab_gray(images if images.is_mps else images.double())
        blocks = gray[:, 0].unfold(1, 8, 8).unfold(2, 8, 8)
        bands = block_dct2(blocks).flatten(-2).index_select(-1, self.indices)

        var_x, var_y, dc_cov = _local_statistics(bands.movedim(-1, 1))
        # Keep the square-root derivative finite on flat blocks.
        product = var_x * var_y
        std_product = product.clamp_min(torch.finfo(product.dtype).tiny).sqrt()
        std_product = torch.where(product > 0, std_product, 0)

        # DC and AC bands use different stabilizers.
        stabilizer = gray.new_full((1, self.weights.numel(), 1), 300)
        stabilizer[:, 0] = 1000
        contrast = _worst_mean(
            (2 * std_product + stabilizer) / (var_x + var_y + stabilizer)
        )
        # The worst DC correlations and contrasts can occur in different blocks.
        dc = _worst_mean((dc_cov + 1000) / (std_product[:, 0] + 1000))
        scores = torch.cat((contrast[:, :1] * dc[:, None], contrast[:, 1:]), 1)
        return (scores * self.weights).sum(1).to(x)
