"""Tests for ToPIQ Swin layers."""

import torch

from pyiqa.archs.topiq_swin import BasicLayer


def test_checkpointed_swin_matches_outputs_and_gradients():
    """Test that gradient checkpointing matches plain outputs and gradients."""
    layer = BasicLayer(8, 8, (8, 8), depth=2, window_size=4)
    x = torch.randn(2, 64, 8, requires_grad=True)
    inputs = (x, *layer.parameters())
    expected = layer(x)
    expected_grads = torch.autograd.grad(expected.square().mean(), inputs)
    layer.grad_checkpointing = True
    actual = layer(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.square().mean(), inputs), expected_grads
    )
