"""Local normalization and natural scene statistics for MATLAB IQA models."""

from typing import Tuple

import torch
import torch.nn.functional as F

from .functions import fspecial, imfilter
from .statistics import safe_sqrt

# MATLAB R2026b, 7x7 Gaussian with sigma=7/6. Last-bit differences change
# AGGD sign counts in constant patches. Preserve the one-dimensional factors
# without renormalizing them. See ResultsCalibra/MatlabReproduceNote.md.
_FILTER2_COL = (
    0.012560200468474733,
    0.078827964681730048,
    0.23729607711717063,
    0.34263151546524956,
    0.23729607711717063,
    0.078827964681730048,
    0.012560200468474616,
)
_FILTER2_ROW = (
    0.01256020046847461,
    0.07882796468173002,
    0.2372960771171706,
    0.3426315154652495,
    0.2372960771171706,
    0.078827964681730034,
    0.012560200468474616,
)
_IMFILTER = (
    0.012560200468474612,
    0.07882796468173003,
    0.2372960771171706,
    0.3426315154652495,
    0.2372960771171706,
    0.07882796468173003,
    0.012560200468474612,
)
_IMGAUSSFILT = (
    0.012560200468474614,
    0.07882796468173002,
    0.2372960771171706,
    0.34263151546524945,
    0.2372960771171706,
    0.07882796468173002,
    0.012560200468474614,
)


def live_normalize(img, kernel_size=7, sigma=7 / 6, *, padding, matlab=False):
    """Normalize luminance for the LIVE and MATLAB BRISQUE/NIQE models."""
    radius = kernel_size // 2
    if kernel_size == 7 and sigma == 7 / 6:
        if padding == 'constant':
            col, row = _FILTER2_COL, _FILTER2_ROW
        else:
            col = row = _IMGAUSSFILT if matlab else _IMFILTER
        col, row = img.new_tensor(col), img.new_tensor(row)
    else:
        taps = fspecial(kernel_size, sigma, dtype=torch.float64)[0, 0].sum(0)
        col = row = (taps / taps.sum()).to(img)

    def smooth(x):
        x = F.pad(x, (radius,) * 4, mode=padding)
        x = F.conv2d(x, col.view(1, 1, -1, 1))
        return F.conv2d(x, row.view(1, 1, 1, -1))

    mu = smooth(img)
    std = safe_sqrt((smooth(img.square()) - mu.square()).abs())
    return (img - mu) / (std + 1)


def normalize_img_with_gauss(
    img: torch.Tensor,
    kernel_size: int = 7,
    sigma: float = 7.0 / 6,
    C: int = 1,
    padding: str = 'same',
):
    """Locally subtract Gaussian mean and divide by stabilized local deviation.

    Args:
        img (torch.Tensor): Image tensor filtered by the local Gaussian window.
        kernel_size (int): Side length of the Gaussian filter.
        sigma (float): Gaussian standard deviation.
        C (int): Constant added to the local standard deviation denominator.
        padding (str): Padding mode forwarded to :func:`imfilter`.

    Returns:
        torch.Tensor: Locally normalized image tensor with the input shape.
    """
    kernel = fspecial(kernel_size, sigma, 1).to(img)
    mu = imfilter(img, kernel, padding=padding)
    std = imfilter(img**2, kernel, padding=padding)
    sigma = safe_sqrt((std - mu**2).abs())
    img_normalized = (img - mu) / (sigma + C)
    return img_normalized


def ggd_ratio_table(start):
    """Moment ratios for generalized Gaussian shapes sampled every 0.001."""
    g = torch.arange(start, 10001, dtype=torch.float64) / 1000
    return ggd_moment_ratio(g).float()


def ggd_moment_ratio(g):
    """Ratio of the second moment to the squared absolute first moment."""
    return _log_ggd_ratio(g).exp()


def _log_ggd_ratio(g):
    return torch.lgamma(1 / g) + torch.lgamma(3 / g) - 2 * torch.lgamma(2 / g)


def coefficient_variation(x, eps=1e-7):
    """Sample coefficient of variation of absolute DCT coefficients."""
    magnitude = x.abs()
    return magnitude.std(-1) / (magnitude.mean(-1) + eps)


def estimate_ggd_param(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Estimate general gaussian distribution.

    Args:
        x (Tensor): shape (b, 1, h, w)
    """
    gamma = torch.arange(0.2, 10 + 0.001, 0.001).to(x)
    r_table = ggd_moment_ratio(gamma)

    sigma_sq = x.pow(2).mean(dim=(-1, -2))
    sigma = sigma_sq.sqrt().squeeze(dim=-1)

    assert not torch.isclose(sigma, torch.zeros_like(sigma)).all(), (
        'Expected image with non zero variance of pixel values'
    )

    E = x.abs().mean(dim=(-1, -2))
    rho = sigma_sq / E**2

    indexes = (rho - r_table).abs().argmin(dim=-1)
    solution = gamma[indexes]
    return solution, sigma


def estimate_aggd_param(
    block: torch.Tensor, return_sigma=False, *, include_zero=True
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Estimate AGGD shape and left/right scales for a batch of gray blocks.

    Set return_sigma for standard deviations. The toolbox counts zeros on
    the right, while the LIVE models exclude them from both sides.
    """
    gam = torch.arange(0.2, 10 + 0.001, 0.001).to(block)
    r_gam = (-_log_ggd_ratio(gam)).exp()

    def side_std(mask):
        count = mask.sum(dim=(-1, -2), dtype=torch.float32)
        return ((block * mask).square().sum(dim=(-1, -2)) / count).sqrt()

    left_std = side_std(block < 0)
    right_std = side_std(block >= 0 if include_zero else block > 0)
    gammahat = left_std / right_std
    rhat = block.abs().mean(dim=(-1, -2)).pow(2) / block.pow(2).mean(dim=(-1, -2))
    rhatnorm = (rhat * (gammahat.pow(3) + 1) * (gammahat + 1)) / (
        gammahat.pow(2) + 1
    ).pow(2)
    array_position = (r_gam - rhatnorm).abs().argmin(dim=-1)

    alpha = gam[array_position]
    if return_sigma:
        return alpha, left_std.squeeze(-1), right_std.squeeze(-1)
    scale = (torch.lgamma(1 / alpha) - torch.lgamma(3 / alpha)).exp().sqrt()
    return alpha, left_std.squeeze(-1) * scale, right_std.squeeze(-1) * scale


def compute_nss_features(luma_nrmlzd: torch.Tensor, *, matlab=True) -> torch.Tensor:
    """18 AGGD features with the toolbox or LIVE sign and shift conventions."""
    alpha, betal, betar = estimate_aggd_param(luma_nrmlzd, include_zero=matlab)
    features = [alpha, (betal + betar) / 2]

    shifts = [(0, 1), (1, 0), (1, 1), (-1, 1) if matlab else (1, -1)]

    for shift in shifts:
        shifted_luma_nrmlzd = torch.roll(luma_nrmlzd, shifts=shift, dims=(-2, -1))
        alpha, betal, betar = estimate_aggd_param(
            luma_nrmlzd * shifted_luma_nrmlzd, include_zero=matlab
        )
        distmean = (betar - betal) * torch.exp(
            torch.lgamma(2 / alpha) - torch.lgamma(1 / alpha)
        )
        features.extend((alpha, distmean, betal, betar))

    return torch.stack(features, dim=-1)
