"""HaarPSI metric, Reisenhofer et al. https://www.math.uni-bremen.de/cda/HaarPSI/."""

import torch
import torch.nn.functional as F
from torch import nn

from pyiqa.matlab_utils import conv2d
from pyiqa.matlab_utils.statistics import average_subsample, similarity, weighted_mean
from pyiqa.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register()
class HaarPSI(nn.Module):
    """Compute the Haar wavelet-based perceptual similarity index (HaarPSI)."""

    def __init__(self, subsample=True):
        """Configure optional subsampling of the input images.

        Args:
            subsample (bool): Downsample images by a factor of two before computing HaarPSI.
        """
        super().__init__()
        self.subsample = subsample

    def forward(self, x, y):
        """Compute HaarPSI scores for distorted and reference image batches.

        Args:
            x (torch.Tensor): Distorted images shaped ``(N, C, H, W)``.
            y (torch.Tensor): Reference images with the same shape.

        Returns:
            torch.Tensor: HaarPSI dissimilarity scores, one per image in the batch.
        """
        images = torch.cat((x, y)) * 255
        if images.size(1) == 3:
            yiq = images.new_tensor(
                [[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]]
            )
            images = F.conv2d(images, yiq[:, :, None, None])
        if self.subsample:
            images = average_subsample(images, 2)
        scores = []
        for size in (2, 4, 8):
            haar = images.new_full((size, size), 1 / size)
            haar[: size // 2] *= -1
            a, b = (
                conv2d(images[:, :1], torch.stack([haar, haar.T])[:, None])
                .abs()
                .chunk(2)
            )
            if size < 8:
                scores.append(similarity(a, b, 30))
        weight = torch.maximum(a, b)
        score = (scores[0] + scores[1]) / 2
        if images.size(1) == 3:
            a, b = F.avg_pool2d(F.pad(images[:, 1:], (0, 1, 0, 1)), 2, 1).abs().chunk(2)
            score = torch.cat([score, similarity(a, b, 30).mean(1, True)], 1)
            weight = torch.cat([weight, weight.mean(1, True)], 1)
        pooled = weighted_mean(torch.sigmoid(4.2 * score), weight)
        return (torch.logit(pooled) / 4.2).square()
