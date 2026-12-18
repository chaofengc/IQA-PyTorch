import pytest
import torch

from pyiqa.archs.ssim_arch import MS_SSIM


@pytest.mark.parametrize('size', [(96, 96), (160, 160), (200, 160)])
def test_ms_ssim_rejects_inputs_too_small_for_five_levels(size):
    x = torch.rand(1, 3, *size)
    with pytest.raises(ValueError, match=rf'{size[0]}x{size[1]} is too small for MS-SSIM'):
        MS_SSIM()(x, x.clone())


@pytest.mark.parametrize('size', [161, 162, 176])
def test_ms_ssim_accepts_minimum_size(size):
    torch.manual_seed(0)
    x = torch.rand(1, 3, size, size)
    y = (x + 0.05).clamp(0, 1)
    score = MS_SSIM()(x, y)
    assert torch.isfinite(score).all()


def test_ms_ssim_shape_mismatch_message_has_shapes():
    with pytest.raises(AssertionError, match='torch.Size'):
        MS_SSIM()(torch.rand(1, 3, 176, 176), torch.rand(1, 3, 177, 177))
