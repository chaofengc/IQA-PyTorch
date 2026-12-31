"""DIIVINE. Moorthy and Bovik, IEEE TIP 2011, LIVE DIIVINE release 1.1."""

import torch
import torch.nn.functional as F
from torch import nn

from pyiqa.matlab_utils import fspecial, imresize, matlab_gray
from pyiqa.matlab_utils.libsvm import DistortionSVM, load_mat_model
from pyiqa.matlab_utils.nss_feature import ggd_ratio_table
from pyiqa.matlab_utils.pyramid import steerable_bands
from pyiqa.matlab_utils.statistics import gsm_energy, local_moments
from pyiqa.utils.registry import ARCH_REGISTRY

_URL = 'https://live.ece.utexas.edu/research/quality/DIIVINE_release.zip'


def _normalize(bands, parent=None):
    guard = 8 if parent is None else 16
    centers = bands[:, :, 1:-1, 1:-1]
    normalized = []
    for i in range(6):
        samples = F.unfold(bands[:, i : i + 1], 3)
        # The strict nband < Nband-Nor test excludes the last orientation.
        count = 9
        if parent is not None and i < 5:
            p = parent[:, i : i + 1, 1 : bands.size(2) - 1, 1 : bands.size(3) - 1]
            samples = torch.cat([samples, p.flatten(2)], 1)
            count += 1
        others = centers[:, [j for j in range(6) if j != i]].flatten(2)
        samples = torch.cat([samples, others], 1)
        energy, _ = gsm_energy(samples.transpose(1, 2))
        # norm_sender_normalized keeps the pre-neighbor divisor.
        energy = energy * (samples.size(1) / count)
        z = centers[:, i]
        z = (z - z.mean((-2, -1), True)) / energy.reshape_as(z).clamp_min(1e-24).sqrt()
        z = z[:, guard:-guard, guard:-guard]
        normalized.append(z - z.mean((-2, -1), True))
    return torch.stack(normalized, 1)


def _spatial_features(x, design, fit):
    # Correlation of 100-bin quantized neighbors equals the correlation from
    # their joint histogram. Count opposite directions by symmetry.
    x = x - x.amin((-2, -1), True)
    x = (100 * x / x.amax((-2, -1), True).clamp_min(1e-20)).floor().clamp_max(99) - 50
    correlations = []

    def total(t):
        return t.sum((-2, -1))

    for d in range(1, 26, 4):
        count = 0
        first = second = product = 0
        for a, b in [
            (x[..., d:], x[..., :-d]),
            (x[:, :, d:], x[:, :, :-d]),
            (x[:, :, d:, d:], x[:, :, :-d, :-d]),
            (x[:, :, d:, :-d], x[:, :, :-d, d:]),
        ]:
            count += a.size(-1) * a.size(-2)
            first = first + total(a) + total(b)
            second = second + total(a.square()) + total(b.square())
            product = product + total(a * b)
        mean_sq = (first / (2 * count)).square()
        correlations.append(
            (product / count - mean_sq)
            / (second / (2 * count) - mean_sq).clamp_min(1e-8)
        )
    rho = torch.stack(correlations, 2)
    coeff = rho @ fit.T
    error = (coeff @ design.T - rho).square().sum(2, True)
    return torch.cat([coeff, error], 2).flatten(1)


def _contrast(a, b, win):
    _, _, u, v, c = local_moments(
        a.flatten(0, 1)[:, None], b.flatten(0, 1)[:, None], win
    )
    return ((2 * c + 7.65**2) / (u + v + 7.65**2)).mean((1, 2, 3)).reshape(a.shape[:2])


@ARCH_REGISTRY.register()
class DIIVINE(nn.Module):
    """DIIVINE no-reference image quality metric.

    Extracts natural scene statistics, orientation, and scale features and
    regresses quality scores with LIVE-trained SVMs.
    """

    def __init__(self, pretrained_model_path=None):
        """Initialize the predictor and load the released SVM parameters.

        Args:
            pretrained_model_path (str, optional): Path to the released DIIVINE
                archive. Downloaded automatically when omitted.
        """
        super().__init__()
        m = load_mat_model(
            pretrained_model_path,
            _URL,
            'DIIVINE-51765d3b.zip',
            'DIIVINE_release/data_live_trained.mat',
        )
        self.svm = DistortionSVM(m['model_class'], m['model_reg'])
        for key in ('a', 'b'):
            self.register_buffer(
                key,
                torch.cat(
                    [
                        torch.Tensor(m[key + '_class'])[None],
                        torch.Tensor(m[key + '_reg']),
                    ]
                ),
            )
        self.register_buffer('table', ggd_ratio_table(200))
        self.register_buffer('win', fspecial(11, 1.5))
        design = torch.vander(torch.arange(1, 26, 4, dtype=torch.float64), 4)
        self.register_buffer('design', design.float())
        self.register_buffer('fit', torch.linalg.pinv(design).float())
        self.register_buffer('pairs', torch.triu_indices(6, 6, 1))

    def _shape(self, values):
        ratio = values.square().mean(-1) / values.abs().mean(-1).square().clamp_min(
            1e-20
        )
        return ((ratio[..., None] - self.table).abs().argmin(-1) + 200) / 1000

    def features(self, x):
        """Extract DIIVINE natural scene statistics features from images.

        Args:
            x (torch.Tensor): Input images with shape (N, C, H, W).

        Returns:
            torch.Tensor: Extracted feature vectors for each image.
        """
        if min(x.shape[-2:]) < 60:
            raise ValueError('DIIVINE requires at least 60 pixels along each axis.')
        gray = matlab_gray(x)
        hp, (fine, coarse) = steerable_bands(gray - gray.mean((-2, -1), True))
        a = _normalize(fine, imresize(coarse, scale=2))
        b = _normalize(coarse)
        u, v = a.flatten(2), b.flatten(2)
        combined = torch.cat([u, v], 2)
        variance = torch.cat([u.square().mean(2), v.square().mean(2)], 1)
        shapes = [
            self._shape(t) for t in (u, v, combined, combined.flatten(1)[:, None])
        ]
        bands = torch.cat([fine, imresize(coarse, sizes=hp.shape[-2:])], 1)
        high = _contrast(bands, hp.expand_as(bands), self.win)
        spatial = _spatial_features(a, self.design, self.fit)
        i, j = self.pairs
        cross = _contrast(a[:, i], a[:, j], self.win)
        return torch.cat([variance, *shapes, high, spatial, cross], 1)

    def forward(self, x):
        """Predict DIIVINE quality scores for a batch of images.

        Args:
            x (torch.Tensor): Input images with shape (N, C, H, W).

        Returns:
            torch.Tensor: Predicted quality scores.
        """
        return self.svm(self.features(x)[:, None] * self.a + self.b)
