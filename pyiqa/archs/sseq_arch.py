"""Spatial and spectral entropy (SSEQ) metric.

Reference: https://github.com/utlive/SSEQ
"""

import torch
from torch import nn

from pyiqa.matlab_utils import block_dct2, imresize_uint8, matlab_gray, padded_blocks
from pyiqa.matlab_utils.libsvm import DistortionSVM, load_mat_model
from pyiqa.utils.registry import ARCH_REGISTRY

_URL = 'https://codeload.github.com/utlive/SSEQ/zip/21e98c951d2bc834388d86e18d0fb34f27b612e7'


def _statistics(prob):
    entropy = (-(prob * prob.clamp_min(1e-30).log2()).sum(-1)).sort(1).values
    n = entropy.size(1)
    trimmed = entropy[:, (n - 1) // 5 : (4 * n + 4) // 5].mean(1)
    centered = entropy - entropy.mean(1, True)
    skew = (
        (centered / centered.square().mean(1, True).clamp_min(1e-16).sqrt())
        .pow(3)
        .mean(1)
    )
    return trimmed, skew


def sseq_features(x):
    """Extract spatial and spectral entropy features over three image scales.

    Args:
        x: Input image batch shaped ``(N, C, H, W)`` with at least 16 pixels per side.

    Returns:
        torch.Tensor: Feature tensor shaped ``(N, 12)``.
    """
    if min(x.shape[-2:]) < 16:
        raise ValueError('SSEQ requires at least 16 pixels along each axis.')
    image = matlab_gray(x)
    values = []
    for level in range(3):
        blocks = padded_blocks(image, 8)
        pixels = blocks.flatten(2)
        counts = pixels.new_zeros(*pixels.shape[:2], 256)
        counts.scatter_add_(2, pixels.long(), torch.ones_like(pixels))
        values.extend(_statistics(counts / 64))
        freq = block_dct2(blocks - blocks.mean((-2, -1), True)).flatten(2)
        power = torch.cat(
            [torch.full_like(freq[:, :, :1], 1e-16), freq[:, :, 1:].square()], 2
        )
        prob = power / power.sum(2, True)
        values.extend(_statistics(torch.where(prob == 0, 1e-8, prob)))
        if level < 2:
            image = imresize_uint8(image, scale=0.5)
    return torch.stack(values, 1)


@ARCH_REGISTRY.register()
class SSEQ(nn.Module):
    """Spatial and spectral entropy (SSEQ) no-reference quality metric."""

    def __init__(self, pretrained_model_path=None):
        """Initialize the SSEQ model and load its SVM regression weights.

        Args:
            pretrained_model_path (str, optional): Path to a local MATLAB model
                file. Defaults to downloading the official SSEQ model.
        """
        super().__init__()
        model = load_mat_model(
            pretrained_model_path,
            _URL,
            'SSEQ-8e644e06.zip',
            'SSEQ-21e98c951d2bc834388d86e18d0fb34f27b612e7/model.mat',
        )
        self.svm = DistortionSVM(model['svmmodel'], model['svrmodel'])
        self.register_buffer('minimum', torch.Tensor(model['fmin']))
        self.register_buffer('span', torch.Tensor(model['fmax'] - model['fmin']))

    def forward(self, x):
        """Compute SSEQ scores for a batch of images.

        Args:
            x (torch.Tensor): Input images shaped ``(N, C, H, W)``.

        Returns:
            torch.Tensor: Per-image SSEQ quality scores.
        """
        features = 2 * (sseq_features(x) - self.minimum) / self.span - 1
        return self.svm(features[:, None]) * 50 + 50
