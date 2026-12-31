"""Tests for NLPD channel handling and gradients."""

import pytest
import torch

from pyiqa.archs.nlpd_arch import NLPD


@pytest.mark.parametrize('size', [(64, 64), (65, 90)])
def test_color_pyramid_handles_channels_independently(size):
    """Test that the color pyramid processes channels independently."""
    torch.manual_seed(0)
    x = torch.rand(2, 3, *size)

    color = NLPD(channels=3, test_y_channel=False)
    gray = NLPD(channels=1)

    color_pyramid = color.pyramid(x)
    for c in range(3):
        for level, expected in zip(color_pyramid, gray.pyramid(x[:, c : c + 1])):
            torch.testing.assert_close(level[:, c : c + 1], expected)


def test_color_score_of_gray_images():
    """Three equal channels give the same score as one of them."""
    torch.manual_seed(0)
    x = torch.rand(2, 1, 64, 64)
    y = torch.rand(2, 1, 64, 64)

    color = NLPD(channels=3, test_y_channel=False)
    score = color(x.repeat(1, 3, 1, 1), y.repeat(1, 3, 1, 1))

    gray = NLPD(channels=1)
    levels = [
        (a - b).pow(2).mean((1, 2, 3)).sqrt()
        for a, b in zip(gray.pyramid(x), gray.pyramid(y))
    ]
    torch.testing.assert_close(score, torch.stack(levels, dim=1).mean(1))


def test_quantized_grayscale_matches_rgb_and_preserves_gradients():
    """Test that quantized grayscale matches RGB and keeps gradients."""
    torch.manual_seed(0)
    x = torch.rand(1, 1, 64, 64, requires_grad=True)
    y = torch.rand_like(x)
    metric = NLPD()
    score = metric(x.expand(-1, 3, -1, -1), y.expand(-1, 3, -1, -1))
    expected = metric((x * 255).round() / 255, (y * 255).round() / 255)
    torch.testing.assert_close(score, expected)
    score.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
