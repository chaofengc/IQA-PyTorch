"""Regression checks against MATLAB source run in GNU Octave.

References: utlive/brisque@2e2a5ac, utlive/niqe@d80aead and
chaoma99/sr-metric@51218db. No pretrained weights are needed.
"""

import pytest
import torch

from pyiqa.archs.brisque_arch import (
    _libsvm_features,
    natural_scene_statistics,
    scale_features,
)
from pyiqa.archs.func_util import live_half_scale
from pyiqa.archs.niqe_arch import calculate_niqe
from pyiqa.archs.nrqm_arch import block_dct, global_gsm
from pyiqa.utils.color_util import matlab_gray


def pattern(h, w):
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    return ((x**2 + 3 * y**2 + 7 * x * y + 13 * x) % 256).double()[None, None]


def test_niqe_no_complete_rows_isolated():
    kwargs = dict(mu_pris_param=torch.zeros(36), cov_pris_param=torch.eye(36))
    img = pattern(192, 192) / 255
    actual = calculate_niqe(torch.cat([img, torch.zeros_like(img)]), **kwargs)
    assert torch.isnan(actual[1])
    torch.testing.assert_close(actual[0], calculate_niqe(img, **kwargs))
    with pytest.raises(ValueError, match="96x96"):
        calculate_niqe(pattern(100, 110) / 255, crop_border=4, **kwargs)


def test_brisque_libsvm_text_precision_and_gradient():
    f = torch.linspace(
        0.0123456789, 1.987654321, 36, dtype=torch.float64, requires_grad=True
    )
    raw = f.new_tensor([float(f"{v:.6f}") for v in f.detach().tolist()])
    expected = f.new_tensor([float(f"{v:.6g}") for v in scale_features(raw).tolist()])
    actual = _libsvm_features(f)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), f)[0],
        torch.autograd.grad(scale_features(f).sum(), f)[0],
    )


def test_matlab_gray():
    # MATLAB rgb2gray on uint8 primaries, plus a color near a rounding boundary.
    rgb = torch.tensor([[255, 0, 0], [0, 255, 0], [0, 0, 255], [1, 77, 0]])
    x = rgb.float().T[None, :, None, :] / 255
    torch.testing.assert_close(
        matlab_gray(x).flatten(), torch.tensor([76.0, 150.0, 29.0, 46.0])
    )


def test_brisque_two_scale_features():
    # brisque_feature.m, including the second scale and a diagonal product.
    x = pattern(96, 112)
    features = torch.cat(
        [natural_scene_statistics(z) for z in (x, live_half_scale(x))], dim=1
    )
    expected = x.new_tensor(
        [8.021, 0.78372936, 1.451, 0.4373821, 4.457, -0.07054843, 0.35581258]
    )
    torch.testing.assert_close(
        features[0, [0, 1, 2, 5, 18, 21, 35]], expected, atol=2e-6, rtol=0
    )


def test_niqe_reference_features_with_identity_covariance():
    # computequality.m with a zero pristine mean and identity covariance.
    x = pattern(192, 192) / 255
    score = calculate_niqe(
        x, mu_pris_param=torch.zeros(36), cov_pris_param=torch.eye(36)
    )
    torch.testing.assert_close(score, x.new_tensor(13.85318958), atol=1e-5, rtol=0)


def test_nrqm_partial_dct_blocks():
    # block_dct.m with partial blocks on both axes and a two-pixel border.
    x = pattern(19, 22) / 255
    expected = x.new_tensor(
        [[0.638, 1.14525, 1.40399599, 0.98850607, 0.23453628, 0.06115453]]
    )
    torch.testing.assert_close(block_dct(x), expected, atol=1e-6, rtol=0)


def test_nrqm_gsm_features():
    # global_gsm.m: marginal shapes, cross-scale shapes and signed correlations.
    x = pattern(96, 112)
    expected = x.new_tensor(
        [
            1.941,
            1.818,
            1.828,
            1.358,
            0.02286482,
            0.02266583,
            0.01735571,
            0.69285622,
            0.69954332,
            0.73055068,
        ]
    )
    torch.testing.assert_close(
        global_gsm(x)[0, [0, 5, 11, 17, 18, 23, 28, 30, 42, 44]],
        expected,
        atol=1e-6,
        rtol=0,
    )
