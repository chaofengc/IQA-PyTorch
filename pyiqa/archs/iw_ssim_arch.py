"""IW-SSIM and IW-PSNR metrics.

Reference: https://ece.uwaterloo.ca/~z70wang/research/iwssim/
"""

import torch
import torch.nn.functional as F
from torch import nn

from pyiqa.matlab_utils import fspecial, matlab_gray
from pyiqa.matlab_utils.pyramid import laplacian_pyramid
from pyiqa.matlab_utils.statistics import (
    gsm_energy,
    local_moments,
    similarity,
    weighted_mean,
)
from pyiqa.utils.registry import ARCH_REGISTRY


def _enlarge(x):
    # imenlarge2 samples the bilinear grid at alternating positions,
    # extrapolating one sample at either end before decimation.
    size = tuple(4 * n - 3 for n in x.shape[-2:])
    z = F.interpolate(x, size=size, mode='bilinear', align_corners=False)
    for axis in (-2, -1):
        a, b = z.narrow(axis, 0, 2).chunk(2, axis)
        c, d = z.narrow(axis, z.size(axis) - 2, 2).chunk(2, axis)
        z = torch.cat(
            [
                2 * a - b,
                z.index_select(axis, torch.arange(1, z.size(axis), 2, device=x.device)),
                2 * d - c,
            ],
            axis,
        )
    return z


def _information(ref, dist, parent):
    window = ref.new_full((1, 1, 3, 3), 1 / 9)
    _, _, vr, vd, cov = local_moments(ref, dist, window)
    gain = torch.where((vr > 1e-15) & (vd > 1e-15), cov / (vr + 1e-15), 0)
    noise = (vd - gain * cov).clamp_min(0)
    patches = F.unfold(ref, 3).transpose(1, 2)
    if parent is not None:
        p = _enlarge(parent)[:, :, 1 : ref.size(2) - 1, 1 : ref.size(3) - 1]
        patches = torch.cat([patches, p.flatten(2).transpose(1, 2)], 2)
    energy, spectrum = gsm_energy(patches)
    sigma = 0.4
    factor = (noise + (1 + gain.square()) * sigma) * energy.reshape_as(vr)
    info = torch.log1p((factor * spectrum[:, :, None, None] + sigma * noise) / sigma**2)
    return info.sum(1, True)[:, :, 4:-4, 4:-4]


@ARCH_REGISTRY.register()
class IW_SSIM(nn.Module):
    """Compute Information-Weighted SSIM and PSNR metrics.

    Args:
        psnr (bool): Compute IW-PSNR instead of IW-SSIM when True.
        levels (int): Number of Laplacian pyramid levels, between 1 and 5.
    """

    def __init__(self, psnr=False, levels=5):
        """Configure the Information-Weighted metric variant and pyramid depth.

        Args:
            psnr (bool): Compute IW-PSNR instead of IW-SSIM when True.
            levels (int): Number of Laplacian pyramid levels, between 1 and 5.
        """
        super().__init__()
        if not 1 <= levels <= 5:
            raise ValueError('Expected one to five scales.')
        self.levels = levels
        self.psnr = psnr

    def forward(self, x, y):
        """Compute IW-SSIM or IW-PSNR for distorted and reference image batches.

        Args:
            x (torch.Tensor): Distorted images shaped ``(N, C, H, W)``.
            y (torch.Tensor): Reference images with the same shape.

        Returns:
            torch.Tensor: Information-weighted scores, one per batch item.
        """
        if min(x.shape[-2:]) < 11 * 2 ** (self.levels - 1):
            raise ValueError(
                'IW metrics require at least 11 pixels at the coarsest scale.'
            )
        pyramid = laplacian_pyramid(matlab_gray(torch.cat([y, x])), self.levels)
        win = fspecial(11, 1.5, dtype=x.dtype).to(x)
        scores = []
        for i, band in enumerate(pyramid):
            a, b = band.chunk(2)
            if self.psnr:
                score = (a - b).square()[:, :, 5:-5, 5:-5]
            else:
                ma, mb, va, vb, cov = local_moments(a, b, win)
                score = (2 * cov + 7.65**2) / (va + vb + 7.65**2)
                if i == self.levels - 1:
                    score = score * similarity(ma, mb, 2.55**2)
            if i == self.levels - 1:
                scores.append(score.mean((1, 2, 3)))
            else:
                parent = pyramid[i + 1].chunk(2)[0] if i < self.levels - 2 else None
                scores.append(weighted_mean(score, _information(a, b, parent)))
        exponents = x.new_tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])[
            : self.levels
        ]
        values = torch.stack(scores, 1).clamp_min(0)
        # At zero the fractional power has an infinite derivative. Preserve
        # the zero factor while keeping backward finite for identical pairs.
        powers = values.clamp_min(1e-30).pow(exponents / exponents.sum())
        pooled = torch.where(values == 0, 0, powers).prod(1)
        if self.psnr:
            return torch.where(
                pooled == 0, 1000, 10 * (255**2 / pooled.clamp_min(1e-30)).log10()
            )
        return pooled
