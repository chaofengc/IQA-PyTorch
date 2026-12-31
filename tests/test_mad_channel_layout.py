"""Tests for MAD channel handling and Gabor/CSF helpers."""

import numpy as np
import pytest
import torch

import pyiqa
from pyiqa.archs.mad_arch import gaborconvolve, make_csf


@pytest.fixture(scope='module')
def mad():
    """Create a MAD metric on CPU for the test module."""
    return pyiqa.create_metric('mad', device='cpu')


def image_pair(batch=1, height=128, width=128):
    """Return a (distorted, reference) image pair with fixed noise."""
    gen = torch.Generator().manual_seed(0)
    ref = torch.rand(batch, 3, height, width, generator=gen)
    noise = torch.randn(batch, 3, height, width, generator=gen)
    strength = torch.tensor([0.2, 0.3, 0.4]).view(1, 3, 1, 1)
    return (ref + strength * noise).clamp(0, 1), ref


def test_mad_rgb_equals_mean_of_channels(mad):
    """Test that RGB scoring equals the mean of per-channel scores."""
    dist, ref = image_pair(height=96, width=128)
    per_channel = torch.stack([mad(dist[:, [c]], ref[:, [c]]) for c in range(3)])

    assert (per_channel > 0).all()
    torch.testing.assert_close(mad(dist, ref), per_channel.mean(0))


def test_mad_batch_equals_single_images(mad):
    """Test that batched MAD scoring equals scoring images individually."""
    dist, ref = image_pair(batch=2, height=96, width=128)
    single = torch.cat([mad(dist[i : i + 1], ref[i : i + 1]).view(1) for i in range(2)])

    torch.testing.assert_close(mad(dist, ref).view(2), single)


def test_make_csf_matches_image_shape():
    """Test that the CSF kernel matches the image shape and is symmetric."""
    csf = make_csf(48, 64, 32)

    assert csf.shape == (48, 64)
    np.testing.assert_allclose(csf, np.flipud(csf))
    np.testing.assert_allclose(csf, np.fliplr(csf))


def test_mad_matches_official_calibration(mad):
    """Test that MAD matches the official calibration scores."""
    images = ['I03.bmp', 'I04.bmp', 'I06.bmp', 'I08.bmp', 'I19.bmp']
    expected = [155.2874, 82.8445, 33.6594, 93.5813, 134.4481]
    actual = [
        mad(f'ResultsCalibra/dist_dir/{name}', f'ResultsCalibra/ref_dir/{name}').item()
        for name in images
    ]

    np.testing.assert_allclose(actual, expected, atol=0.05)


@pytest.mark.parametrize('shape', [(49, 64), (48, 65), (49, 65)])
def test_mad_gabor_rejects_dc(shape):
    """Test that Gabor convolutions reject a constant DC image."""
    image = torch.ones(1, 1, *shape, dtype=torch.double)
    for orientation in gaborconvolve(image):
        for response in orientation:
            assert response.abs().max().item() < 1e-12


def test_mad_odd_size_matlab_channels(mad):
    """Test that MAD matches MATLAB on odd-sized individual channels."""
    # MAD_index.m evaluated on individual double RGB channels in [0, 255].
    from pyiqa.utils import imread2tensor

    ref = imread2tensor('ResultsCalibra/ref_dir/S481x321.png')[None]
    dist = imread2tensor('ResultsCalibra/dist_dir/S481x321.png')[None]
    scores = mad(dist.transpose(0, 1), ref.transpose(0, 1))
    expected = scores.new_tensor([13.57488932, 15.16501887, 15.53494538])
    torch.testing.assert_close(scores.flatten(), expected, atol=1e-4, rtol=0)
