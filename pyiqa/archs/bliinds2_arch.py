"""BLIINDS-II, Saad et al., UT LIVE MATLAB release."""

import re
from zipfile import ZipFile

import torch
from torch import nn

from pyiqa.matlab_utils import block_dct2, matlab_gray, padded_blocks
from pyiqa.matlab_utils.nss_feature import coefficient_variation, ggd_ratio_table
from pyiqa.matlab_utils.pyramid import gaussian_pyramid
from pyiqa.utils.download_util import load_file_from_url
from pyiqa.utils.registry import ARCH_REGISTRY

_URL = 'https://live.ece.utexas.edu/research/Quality/BLIINDS2_release.zip'


def _features(image, table):
    blocks = padded_blocks(image, 3, 1)
    # Removing DC before the transform keeps flat patches exactly flat.
    dct = block_dct2(blocks - blocks[:, :, :1, :1]).flatten(2)
    # Ignore float32 roundoff on constant directions before dividing by 1e-7.
    dct = torch.where(dct.abs() < 1e-4, 0, dct)
    ac = dct[:, :, 1:]
    ratio = ac.var(-1) / ((ac - ac.mean(-1, True)).abs().mean(-1).square() + 1e-7)
    idx = torch.searchsorted(-table, -ratio, right=True) - 1
    shape = torch.where((idx >= 0) & (idx < len(table) - 1), (idx + 30) / 1000, 11)
    low = dct[:, :, [1, 5, 2, 10, 6]].var(-1)
    mid = dct[:, :, [15, 20, 11, 16, 21, 7, 12, 17, 3, 8, 13, 4, 9]].var(-1)
    high = dct[:, :, [14, 18, 22, 19, 23, 24]].var(-1)
    avg = (low + mid) / 2
    # dct_freq_bands.m uses the high band in both denominators.
    energy = (
        (high - avg).abs() / (high + avg + 1e-8)
        + (mid - low).abs() / (high + low + 1e-8)
    ) / 2
    masks = [
        [1, 2, 3, 4, 7, 8, 9, 14],
        [6, 12, 13, 17, 18, 19, 23, 24],
        [5, 10, 15, 20, 11, 16, 21, 22],
    ]
    orientation = torch.stack(
        [coefficient_variation(dct[:, :, m]) for m in masks], -1
    ).var(-1)
    values = torch.stack([coefficient_variation(ac), -shape, energy, orientation], 1)
    tail = values.topk((values.size(2) + 9) // 10).values.mean(-1)
    return (
        torch.stack([values.mean(-1), tail], 2)
        * image.new_tensor([1, -1, 1, 1])[None, :, None]
    ).flatten(1)


@ARCH_REGISTRY.register()
class BLIINDS2(nn.Module):
    """BLIINDS-II no-reference image quality metric.

    Predicts a DMOS-like quality score from natural scene statistics and DCT
    subband features using the MVG distance predictor from the LIVE release.
    """

    def __init__(self, pretrained_model_path=None):
        """Initialize the predictor and load the released coefficients.

        Args:
            pretrained_model_path (str, optional): Path to the released BLIINDS2
                archive. Downloaded automatically when omitted.
        """
        super().__init__()
        path = pretrained_model_path or load_file_from_url(
            _URL, file_name='BLIINDS2-8ca2986f.zip'
        )
        with ZipFile(path) as z:
            text = z.read('Bliinds2_code/bliinds_prediction.m').decode('ascii')

        # The released predictor embeds rounded coefficients in the script.
        # Parse only numeric arrays, never execute downloaded MATLAB code.
        def numbers(key):
            raw = re.search(key + r'\s*=\s*\[([^\]]+)\]', text)[1]
            return torch.tensor([float(v) for v in re.split('[,;]', raw)])

        self.register_buffer('mu', numbers('mu'))
        self.register_buffer('precision', numbers('sigma_inv').reshape(25, 25))
        self.register_buffer('table', ggd_ratio_table(30))

    def features(self, x):
        """Extract multi-scale BLIINDS-II features from a batch of images.

        Args:
            x (torch.Tensor): Input images with shape (N, C, H, W).

        Returns:
            torch.Tensor: Concatenated feature vectors from all pyramid scales.
        """
        if min(x.shape[-2:]) < 4:
            raise ValueError('BLIINDS-II needs three nonempty scales.')
        pyramid = gaussian_pyramid(matlab_gray(x))
        return torch.cat([_features(image, self.table) for image in pyramid], dim=1)

    def forward(self, x):
        """Predict BLIINDS-II scores for a batch of images.

        Args:
            x (torch.Tensor): Input images with shape (N, C, H, W).

        Returns:
            torch.Tensor: Predicted quality scores with shape (N,).
        """
        features = self.features(x)
        grid = torch.arange(1, 100.5, 0.5, device=x.device, dtype=x.dtype)
        diff = (
            torch.cat(
                [
                    features[:, None].expand(-1, len(grid), -1),
                    grid[None, :, None].expand(len(x), -1, 1),
                ],
                2,
            )
            - self.mu
        )
        distance = ((diff @ self.precision) * diff).sum(-1)
        # The reference evaluates 1:0.5:100 but indexes the vector 0:0.5:100.
        return distance.argmin(1).to(x) * 0.5
