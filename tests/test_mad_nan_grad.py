"""Tests that MAD gradients stay finite for degenerate inputs."""

import torch

from pyiqa.archs.mad_arch import MAD


def test_mad_gradients_are_finite_for_identical_images():
    """Test that gradients are finite for identical images."""
    torch.manual_seed(0)
    x = torch.rand(2, 3, 96, 96, requires_grad=True)
    score = MAD()(x, x.detach().clone())
    assert torch.allclose(score, torch.zeros_like(score), atol=1e-6)
    score.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_mad_gradients_are_finite_for_near_identical_images():
    """Test that gradients are finite for near-identical images."""
    torch.manual_seed(0)
    x = torch.rand(1, 3, 96, 96, requires_grad=True)
    y = (x.detach() + 0.002 * torch.randn(1, 3, 96, 96)).clamp(0, 1)
    MAD()(x, y).sum().backward()
    assert torch.isfinite(x.grad).all()


def test_mad_gradients_are_finite_for_constant_images():
    """Test that gradients are finite for constant images."""
    x = torch.full((1, 3, 96, 96), 0.5, requires_grad=True)
    score = MAD()(x, x.detach().clone())
    assert torch.allclose(score, torch.zeros_like(score), atol=1e-6)
    score.sum().backward()
    assert torch.isfinite(x.grad).all()
