"""Tests for MS-SSIM input size and window validation."""

import pytest
import torch

from pyiqa.archs.ssim_arch import MS_SSIM, ms_ssim


@pytest.mark.parametrize('size', [(96, 96), (160, 160), (200, 160)])
def test_ms_ssim_rejects_inputs_too_small_for_five_levels(size):
    """Test that inputs below the five-level minimum size are rejected."""
    x = torch.rand(1, 3, *size)
    with pytest.raises(
        ValueError, match=rf'{size[0]}x{size[1]} is too small for MS-SSIM'
    ):
        MS_SSIM()(x, x.clone())


@pytest.mark.parametrize('size', [161, 162, 176])
def test_ms_ssim_accepts_minimum_size(size):
    """Test that inputs at the minimum size are accepted."""
    torch.manual_seed(0)
    x = torch.rand(1, 3, size, size)
    y = (x + 0.05).clamp(0, 1)
    score = MS_SSIM()(x, y)
    assert torch.isfinite(score).all()


def test_ms_ssim_shape_mismatch_message_has_shapes():
    """Test that a shape mismatch error reports tensor shapes."""
    with pytest.raises(AssertionError, match='torch.Size'):
        MS_SSIM()(torch.rand(1, 3, 176, 176), torch.rand(1, 3, 177, 177))


@pytest.mark.parametrize(
    'window, minimum', [((6, 11), (81, 161)), ((11, 6), (161, 81))]
)
def test_ms_ssim_rectangular_window_limits(window, minimum):
    """Test that rectangular windows enforce the correct minimum image size."""
    win = torch.ones(1, 1, *window)
    win /= win.sum()
    h, w = minimum
    x = torch.rand(1, 1, h, w)
    torch.testing.assert_close(ms_ssim(x, x, win=win), torch.ones(1))

    for cropped in (x[..., :-1, :], x[..., :, :-1]):
        with pytest.raises(ValueError, match=rf'at least {h}x{w}'):
            ms_ssim(cropped, cropped, win=win)
