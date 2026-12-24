import numpy as np
import pytest
import torch

import pyiqa
from pyiqa.archs.mad_arch import make_csf


@pytest.fixture(scope='module')
def mad():
    return pyiqa.create_metric('mad', device='cpu')


def image_pair(batch=1, size=128):
    gen = torch.Generator().manual_seed(0)
    ref = torch.rand(batch, 3, size, size, generator=gen)
    noise = torch.randn(batch, 3, size, size, generator=gen)
    strength = torch.tensor([0.2, 0.3, 0.4]).view(1, 3, 1, 1)
    return (ref + strength * noise).clamp(0, 1), ref


def test_mad_rgb_equals_mean_of_channels(mad):
    dist, ref = image_pair()
    per_channel = torch.stack([mad(dist[:, [c]], ref[:, [c]]) for c in range(3)])

    assert (per_channel > 0).all()
    torch.testing.assert_close(mad(dist, ref), per_channel.mean(0))


def test_mad_batch_equals_single_images(mad):
    dist, ref = image_pair(batch=2)
    single = torch.cat([mad(dist[i : i + 1], ref[i : i + 1]).view(1) for i in range(2)])

    torch.testing.assert_close(mad(dist, ref).view(2), single)


def test_make_csf_matches_image_shape():
    csf = make_csf(48, 64, 32)

    assert csf.shape == (48, 64)
    np.testing.assert_allclose(csf, np.flipud(csf))
    np.testing.assert_allclose(csf, np.fliplr(csf))
