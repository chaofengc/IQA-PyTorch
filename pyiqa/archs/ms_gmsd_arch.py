"""Multi-scale GMSD and its color extension (Zhang et al., ICASSP 2017)."""

import torch
from torch import nn

from pyiqa.matlab_utils.statistics import average_subsample, gradient_magnitude
from pyiqa.utils.color_util import rgb2yiq
from pyiqa.utils.registry import ARCH_REGISTRY


def _masked_deviation(luminance):
    """Compute the population standard deviation of the masked similarity map at one scale."""
    gx, gy = gradient_magnitude(luminance, prewitt=True).chunk(2)
    # With alpha=0.5, this form gives exactly one for identical gradients.
    denominator = gx.square() + gy.square() - 0.5 * gx * gy + 170
    similarity = 1 - (gx - gy).square() / denominator
    return similarity.flatten(1).std(1, unbiased=False)


@ARCH_REGISTRY.register()
class MS_GMSD(nn.Module):
    """Four-scale masked gradient deviation, optionally including YIQ chroma."""

    def __init__(self, chromatic=False):
        """Initialize the MS-GMSD metric.

        Args:
            chromatic (bool): Whether to include YIQ chroma channels in the score.
        """
        super().__init__()
        self.chromatic = chromatic

    def forward(self, x, y):
        """Compute the MS-GMSD score between distorted and reference images.

        Args:
            x (torch.Tensor): Distorted images of shape ``(N, C, H, W)`` in ``[0, 1]``.
            y (torch.Tensor): Reference images with the same shape as ``x``.

        Returns:
            torch.Tensor: Per-image MS-GMSD scores of shape ``(N,)``; lower is better.
        """
        if x.shape != y.shape or min(x.shape[-2:]) < 8:
            raise ValueError('MS-GMSD requires matching images of at least 8x8 pixels.')
        if x.size(1) not in (1, 3) or (self.chromatic and x.size(1) != 3):
            raise ValueError(
                'Expected RGB inputs or grayscale for luminance-only MS-GMSD.'
            )

        images = torch.cat((x, y)) * 255
        if images.size(1) == 3:
            images = rgb2yiq(images)
        if not self.chromatic:
            images = images[:, :1]

        weights = x.new_tensor([0.096, 0.596, 0.289, 0.019])
        deviations = [_masked_deviation(images[:, :1])]
        for _ in range(1, len(weights)):
            images = average_subsample(images, factor=2)
            deviations.append(_masked_deviation(images[:, :1]))

        score = torch.linalg.vector_norm(
            torch.stack(deviations, 1) * weights.sqrt(), dim=1
        )
        if not self.chromatic:
            return score

        chroma_x, chroma_y = images[:, 1:].chunk(2)
        pixels = images.size(2) * images.size(3)
        chroma_rmse = (
            torch.linalg.vector_norm((chroma_x - chroma_y).flatten(1), dim=1)
            / pixels**0.5
        )
        gamma = 2 / (1 + 0.32 * torch.exp(-15 * score)) - 1
        return gamma * score + (1 - gamma) * 0.01 * chroma_rmse
