"""SR-SIM metric.

Reference: https://cslinzhang.github.io/home/SR-SIM/Files/SR_SIM.m
"""

import torch
import torch.nn.functional as F
from torch import nn

from pyiqa.matlab_utils import fspecial, imfilter, imresize
from pyiqa.matlab_utils.statistics import (
    average_subsample,
    gradient_magnitude,
    similarity,
    weighted_mean,
)
from pyiqa.utils.registry import ARCH_REGISTRY


def spectral_residual(x):
    """Compute the spectral residual saliency map of a batch of images.

    Args:
        x: Input image batch shaped ``(N, C, H, W)``.

    Returns:
        Saliency map resized to the input spatial resolution.
    """
    if min(x.shape[-2:]) < 16:
        raise ValueError('SR-SIM needs images at least 16 pixels on each side.')
    spectrum = torch.fft.fft2(imresize(x, scale=0.25))
    amplitude = spectrum.abs().clamp_min(1e-8)
    log_amp = amplitude.log()
    residual = log_amp - F.avg_pool2d(F.pad(log_amp, (1,) * 4, mode='replicate'), 3, 1)
    saliency = torch.fft.ifft2(residual.exp() * (spectrum / amplitude)).abs().square()
    saliency = imfilter(saliency, fspecial(10, 3.8, dtype=x.dtype).to(x))
    saliency = saliency - saliency.amin((-2, -1), True)
    saliency = saliency / saliency.amax((-2, -1), True).clamp_min(1e-20)
    return imresize(saliency, sizes=x.shape[-2:])


@ARCH_REGISTRY.register()
class SRSIM(nn.Module):
    """SR-SIM style similarity metric for a pair of images."""

    def forward(self, x, y):
        """Compute SR-SIM between a pair of image batches.

        Args:
            x (torch.Tensor): Distorted images shaped ``(N, C, H, W)``.
            y (torch.Tensor): Reference images with the same shape.

        Returns:
            torch.Tensor: Per-image SR-SIM scores.
        """
        images = torch.cat([x, y]) * 255
        if images.size(1) == 3:
            images = (
                images * images.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]
            ).sum(1, True)
        images = average_subsample(images)
        s, t = spectral_residual(images).chunk(2)
        a, b = gradient_magnitude(images).chunk(2)
        return weighted_mean(
            similarity(s, t, 0.4) * similarity(a, b, 225).sqrt(), torch.maximum(s, t)
        )
