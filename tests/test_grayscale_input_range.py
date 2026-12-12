import numpy as np
import torch

from pyiqa.archs.entropy_arch import entropy
from pyiqa.archs.nrqm_arch import NRQM


def _gray_image(seed=0, size=96):
    g = torch.Generator().manual_seed(seed)
    x = torch.nn.functional.avg_pool2d(
        torch.rand(1, 1, size, size, generator=g), 3, 1, 1
    )
    x = (x - x.min()) / (x.max() - x.min())
    # values of an 8-bit image loaded as a [0, 1] tensor
    return torch.round(x * 255) / 255


def test_entropy_of_gray_input_matches_256_bin_histogram_entropy():
    x = _gray_image()
    levels = np.round(x.numpy() * 255).astype(np.int64).ravel()
    p = np.bincount(levels, minlength=256) / levels.size
    p = p[p > 0]
    expected = -(p * np.log2(p)).sum()
    assert np.isclose(entropy(x).item(), expected, atol=1e-4)


def test_entropy_of_gray_input_matches_its_rgb_copy():
    x = _gray_image()
    assert torch.allclose(entropy(x), entropy(x.repeat(1, 3, 1, 1)))


def test_nrqm_of_gray_input_matches_its_rgb_copy():
    # The Y channel of an RGB image with equal channels is the gray image itself.
    x = _gray_image(size=128)
    metric = NRQM()
    assert torch.allclose(metric(x), metric(x.repeat(1, 3, 1, 1)), atol=1e-4)
