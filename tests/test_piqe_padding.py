import pytest
import torch

from pyiqa.archs.piqe_arch import piqe
from pyiqa.matlab_utils import symm_pad

BLOCK_SIZE = 16


@pytest.mark.parametrize('height, width', [(48, 64), (40, 56), (35, 53), (45, 61)])
def test_piqe_pads_image_to_multiple_of_block_size(height, width):
    """PIQE symmetrically pads the bottom/right edges up to a block multiple.

    Scoring an image must therefore match scoring the same image that was
    padded beforehand, and the returned masks must keep the input size.
    """
    torch.manual_seed(0)
    img = torch.rand(2, 1, height, width)
    row_pad = (BLOCK_SIZE - height % BLOCK_SIZE) % BLOCK_SIZE
    col_pad = (BLOCK_SIZE - width % BLOCK_SIZE) % BLOCK_SIZE
    padded_img = symm_pad(img, (0, col_pad, 0, row_pad))

    score, *masks = piqe(img, block_size=BLOCK_SIZE)
    expected_score, *expected_masks = piqe(padded_img, block_size=BLOCK_SIZE)

    torch.testing.assert_close(score, expected_score)
    for mask, expected_mask in zip(masks, expected_masks):
        assert mask.shape == (2, 1, height, width)
        torch.testing.assert_close(mask, expected_mask[..., :height, :width])
