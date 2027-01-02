"""Inputs must follow a metric that is moved after construction."""

import copy

import pytest
import torch

import pyiqa


def test_inputs_follow_moved_metric():
    """The meta device stands in for an accelerator on CPU-only machines."""
    target, ref = torch.rand(2, 1, 3, 16, 16)
    expected = pyiqa.create_metric('psnr', device='cpu')(target, ref)
    # PSNR has no weights, so leaving the meta device loses nothing.
    metric = pyiqa.create_metric('psnr', device='meta').to_empty(device='cpu')
    score = metric(target, ref)
    assert score.device.type == 'cpu'
    torch.testing.assert_close(score, expected)


@pytest.mark.parametrize('metric_device', ['cpu', 'meta'])
def test_device_tracking_adds_no_weights(metric_device):
    """Optimizers, checkpoints and deepcopy must not see the device tracker."""
    metric = copy.deepcopy(pyiqa.create_metric('psnr', device=metric_device))
    assert not list(metric.parameters())
    assert not metric.state_dict()


@pytest.mark.gpu
def test_metric_with_weights_moves_from_accelerator_to_cpu(device):
    """NLPD filters and inputs must end up on the same device."""
    if device.type == 'cpu':
        pytest.skip('No CUDA or MPS device available')
    target, ref = torch.rand(2, 1, 3, 64, 64)
    expected = pyiqa.create_metric('nlpd', device='cpu')(target, ref)
    score = pyiqa.create_metric('nlpd', device=device).to('cpu')(target, ref)
    assert score.device.type == 'cpu'
    torch.testing.assert_close(score, expected)
