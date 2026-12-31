"""Tests for LAR-IQA checkpoint selection and preprocessing."""

import pytest
import torch

from pyiqa.archs import lar_iqa_arch
from pyiqa.archs.lar_iqa_arch import LARIQA, KANLinear


def test_default_urls_follow_hf_endpoint(check_model_urls):
    """Test that LAR-IQA default URLs follow the configured HF endpoint."""
    check_model_urls(
        lar_iqa_arch.__name__,
        'abhijay/LAR-IQA',
        {'kan': 'LAR-IQA_KAN-70c243d7.pth', 'mlp': 'LAR-IQA_MLP-68116e2d.pth'},
    )


@pytest.mark.parametrize('head', ['kan', 'mlp'])
def test_checkpoint_selection(head, monkeypatch):
    """Test that LAR-IQA picks default, custom and unpretrained checkpoints."""
    paths = []
    monkeypatch.setattr(
        lar_iqa_arch,
        'load_pretrained_network',
        lambda net, path, **kwargs: paths.append(path),
    )
    LARIQA(head=head)
    LARIQA(head=head, pretrained_model_path='/local/checkpoint.pth')
    LARIQA(head=head, pretrained=False)
    assert paths == [lar_iqa_arch.default_model_urls[head], '/local/checkpoint.pth']


def test_unknown_head():
    """Test that an unknown head raises a ValueError."""
    with pytest.raises(ValueError, match='Unknown LAR-IQA head'):
        LARIQA(head='linear', pretrained=False)


def test_branch_inputs():
    """Small images are padded with black; large ones are center-cropped."""
    net = LARIQA(head='mlp', pretrained=False)
    authentic, synthetic = net.preprocess(torch.ones(1, 3, 100, 1400))
    assert authentic.shape == (1, 3, 384, 384)
    assert synthetic.shape == (1, 3, 1280, 1280)
    restored = synthetic * net.std + net.mean
    torch.testing.assert_close(restored[:, :, 590:690], torch.ones(1, 3, 100, 1280))
    torch.testing.assert_close(
        restored[:, :, :590], torch.zeros(1, 3, 590, 1280), atol=1e-6, rtol=0
    )


def test_spline_bases_partition_unity():
    """B-spline bases sum to one inside the grid and vanish far outside it."""
    layer = KANLinear(4, 2)
    inside = layer.b_splines(torch.linspace(-0.99, 0.99, 40).view(10, 4)).sum(-1)
    torch.testing.assert_close(inside, torch.ones(10, 4))
    assert not layer.b_splines(torch.full((1, 4), 10.0)).any()
