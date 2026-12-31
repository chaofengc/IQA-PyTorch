"""Tests for PIQE padding to block-size multiples."""

import pytest
import torch

from pyiqa.archs.piqe_arch import piqe

BLOCK_SIZE = 16


@pytest.mark.parametrize('height, width', [(48, 64), (40, 56), (35, 53), (45, 61)])
def test_piqe_pads_image_to_multiple_of_block_size(height, width):
    """PIQE repeats the last row and column up to a block multiple.

    Scoring an image must therefore match scoring the same image that was
    padded beforehand, and the returned masks must keep the input size.
    """
    torch.manual_seed(0)
    img = torch.rand(2, 1, height, width)
    row_pad = (BLOCK_SIZE - height % BLOCK_SIZE) % BLOCK_SIZE
    col_pad = (BLOCK_SIZE - width % BLOCK_SIZE) % BLOCK_SIZE
    rows = torch.arange(height + row_pad).clamp_max(height - 1)
    cols = torch.arange(width + col_pad).clamp_max(width - 1)
    padded_img = img[:, :, rows[:, None], cols]

    score, *masks = piqe(img, block_size=BLOCK_SIZE)
    expected_score, *expected_masks = piqe(padded_img, block_size=BLOCK_SIZE)

    torch.testing.assert_close(score, expected_score)
    for mask, expected_mask in zip(masks, expected_masks):
        assert mask.shape == (2, 1, height, width)
        torch.testing.assert_close(mask, expected_mask[..., :height, :width])
